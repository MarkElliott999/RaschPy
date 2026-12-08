from math import log
import warnings
from scipy.stats import chi2, norm, t as t_dist

from raschpy import _progress
from raschpy.base import _disorder_flag, _f_reference
import numpy as np
import pandas as pd

from matplotlib import pyplot as plt
from matplotlib import colors as colors
from matplotlib import cm as cmx
import seaborn as sns
import matplotlib.patheffects as path_effects

from raschpy.base import (
    Rasch,
    _BootstrapWarnings,
    _save_table,
    _calibrate_on_demand,
)
from raschpy import _esf, _rcl


class _ResolvedScaleGroups(dict):
    """calibrate(scale_groups=) as resolved by the last fit (group name -> item names), kept in _calibrate_args for
    refits. A refit on a subset of the items (e.g. global_fit()) keeps each group's items that are present and drops
    groups left with none, without the checks a user's scale_groups gets."""


class PCM(Rasch):

    def __init__(
        self,
        responses,
        max_score_vector=None,
        extreme_persons=True,
        no_of_classes=5,
        validate=True,
        exogenous=None,
        keep_original_data=True,
    ):
        """
        Initialise a Partial Credit Model object.

        Parameters
        ----------
        responses : pandas.DataFrame or PCM_Sim
            Response data with persons as rows and items as columns.
            Cell values should be integers in [0, max_score_vector[item]]
            or NaN for missing. Alternatively, pass a PCM_Sim object to
            instantiate directly from a simulation; generating parameters
            are stored in self.generating.
        max_score_vector : list of int or None, default None
            Maximum possible score for each item, in column order. If None,
            inferred from the observed data maximum per item. Must not be
            less than the observed maximum for any item.
        extreme_persons : bool, default True
            If True, removes only persons with entirely missing data.
            If False, additionally removes persons with all-zero or
            perfect total scores, which cannot be estimated by ML.
        no_of_classes : int, default 5
            Number of class intervals used in observed-data overlays on
            ICC, CRC, and TCC plots.
        validate : bool, default True
            If True, checks whether the item response network is fully
            connected (i.e. all items are linked via common persons).
            Issues a UserWarning if the data is split into disconnected
            sub-networks, which makes item locations incomparable
            across sub-groups.
        exogenous : pandas.DataFrame or None, default None
            Optional person-level covariates (e.g. Gender, L1) for
            differential item functioning analysis, indexed by person
            identifier. Values are kept as raw category labels. Persons
            in responses without a matching exogenous record (and vice
            versa) are allowed — such gaps are common when exogenous
            data is optional (e.g. for GDPR reasons) — and are reported
            via UserWarning plus the exogenous_only_persons /
            no_exogenous_persons attributes, rather than raising.

        keep_original_data : bool, default True
            If True, keeps a copy of the responses as passed in original_data: every edit (drop_items(),
            rescore(), renames, ...) is recorded in self.edits and applied to it, so that undo_edits() and the
            other undo methods can undo them exactly, and a replay script (save(script=True)) starts from them.
            False keeps no copy, for very large data: edits then apply to the current data and cannot be undone.

        Attributes set
        --------------
        responses : pandas.DataFrame
            Filtered response data (invalid/extreme persons removed).
        invalid_responses : pandas.DataFrame
            Rows removed due to all-NaN response patterns.
        extreme_persons : pandas.DataFrame
            Rows removed due to extreme scores (if extreme_persons=False).
        max_score_vector : pandas.Series
            Maximum possible score per item, indexed by item name.
        no_of_items : int
            Number of items in the filtered responses.
        no_of_persons : int
            Number of persons in the filtered responses.
        item_names : pandas.Index
            Item identifiers (column names of responses).
        person_names : pandas.Index
            Person identifiers (index of responses).
        no_of_classes : int
            Number of class intervals (passed through for plot methods).
        connectivity_status : dict
            Result of check_data_connectivity(), present only if
            validate=True. Contains at minimum a 'connected' key (bool)
            and 'components_count' (int).
        exogenous : pandas.DataFrame or None
            Person-level covariates reindexed onto person_names, or None
            if not supplied.
        no_exogenous_persons : pandas.Index
            Persons present in responses with no matching exogenous record.
        exogenous_only_persons : pandas.Index
            Persons present in the exogenous data but not in responses.
        """

        self.model = "PCM"
        self._init_kwargs = dict(
            extreme_persons=extreme_persons,
            no_of_classes=no_of_classes,
            validate=validate,
            exogenous=exogenous,
        )
        self._store_original(responses, keep_original_data)

        # Sim-aware instantiation: store sim attributes in self.generating namespace
        from raschpy.simulation.pcm_sim import PCM_Sim
        from raschpy.simulation.slm_sim import SLM_Sim
        from raschpy.simulation.rsm_sim import RSM_Sim
        from raschpy.base import _SimParams

        if isinstance(responses, (SLM_Sim, RSM_Sim)):
            # Cross-model construction -- lets recovery_stats() compare a
            # PCM fit against another model class's generating data (e.g.
            # for a person-recovery pseudo-estimate check, or an item/
            # threshold nesting check when the pairing is genuinely
            # comparable). PCM has no single max_score_vector to infer
            # from these sim classes, so it must be given explicitly.
            sim = responses
            self.generating = _SimParams()
            for attr, value in vars(sim).items():
                setattr(self.generating, attr, value)
            if max_score_vector is None:
                raise ValueError(
                    f"max_score_vector must be given explicitly when "
                    f"constructing PCM from a {type(sim).__name__} (PCM "
                    f"has no single max_score_vector to infer from one)."
                )
            self.max_score_vector = pd.Series(
                {item: int(ms) for item, ms in zip(sim.item_names, max_score_vector)}
            )
            responses = sim.responses
        elif isinstance(responses, PCM_Sim):
            sim = responses
            self.generating = _SimParams()
            for attr, value in vars(sim).items():
                setattr(self.generating, attr, value)
            # max_score_vector is a raw list in the sim — build as Series
            self.max_score_vector = pd.Series(
                {
                    item: int(ms)
                    for item, ms in zip(sim.item_names, sim.max_score_vector)
                }
            )
            if max_score_vector is not None:
                passed = pd.Series(
                    {
                        item: int(ms)
                        for item, ms in zip(sim.item_names, max_score_vector)
                    }
                )
                mismatches = passed[passed != self.max_score_vector]
                if not mismatches.empty:
                    warnings.warn(
                        f"max_score_vector does not match sim.max_score_vector for items: "
                        f"{mismatches.index.tolist()}. Using passed max_score_vector."
                    )
                self.max_score_vector = passed
            responses = sim.responses
        else:
            if max_score_vector is None:
                self.max_score_vector = pd.Series(
                    {
                        item: int(max_score)
                        for item, max_score in zip(
                            responses.columns, responses.max().to_numpy()
                        )
                    }
                )
            else:
                self.max_score_vector = pd.Series(
                    {
                        item: int(max_score)
                        for item, max_score in zip(responses.columns, max_score_vector)
                    }
                )

        # Validate max_score_vector against observed data
        observed_max = responses.max()
        for item in self.max_score_vector.index:
            item_max = self.max_score_vector[item]
            item_obs = int(observed_max[item]) if not pd.isna(observed_max[item]) else 0
            if item_max < item_obs:
                raise ValueError(
                    f"max_score_vector[{item!r}]={item_max} is less than the maximum "
                    f"observed score ({item_obs}) for that item."
                )

        # Unobserved score categories (bottom, middle or top). The thresholds
        # next to an unobserved category are not identified by the data, so
        # their estimates are set by the smoothing constant.
        unobserved = {}
        for item in self.max_score_vector.index:
            seen = set(responses[item].dropna().astype(int).unique())
            missing_cats = [
                k for k in range(int(self.max_score_vector[item]) + 1) if k not in seen
            ]
            if missing_cats:
                unobserved[item] = missing_cats
        # categories named by this warning (fit_statistics(conditional=True) does not repeat them)
        self._unused_warned = {
            (item, k) for item, cats in unobserved.items() for k in cats
        }
        if unobserved:
            cells = [
                f"item {item}, category {k}: 0 responses"
                for item, cats in unobserved.items()
                for k in cats
            ]
            shown = "; ".join(cells[:20])
            if len(cells) > 20:
                shown += f"; and {len(cells) - 20} more"
            warnings.warn(
                f"Unused score categories ({shown}). The thresholds next to these categories are not "
                f"identified by the data, so their estimates are determined by the "
                f"smoothing constant (PAIR) or the ridge (CML) rather than the responses. Consider collapsing "
                f"unused categories (e.g. reducing that item's max_score_vector entry if "
                f"its top or bottom category is unused) or collecting more data. For the same reason, "
                f"the conditional fit statistics and p-values of those items "
                f"(fit_statistics(conditional=True)) are not reliable; estimation='cml' with "
                f"unused_categories='null' gives an unused category probability zero. With "
                f"calibrate(scale_groups=...), a category unused by an item but used by another item in its "
                f"group is identified through the group's shared thresholds and needs none of this.",
                UserWarning,
                stacklevel=2,
            )

        # Always remove all-NaN rows (truly invalid — no usable data)
        all_nan_mask = responses.isna().all(axis=1)
        self.invalid_responses = responses[all_nan_mask]
        valid = responses[~all_nan_mask]

        if extreme_persons:
            self.extreme_persons = valid.iloc[
                0:0
            ]  # empty; no persons removed as extreme
            self.responses = valid
        else:
            scores = valid.sum(axis=1)
            min_scores, max_scores = self._person_score_bounds(valid)
            extreme_mask = (scores == 0) | (scores == max_scores)
            self.extreme_persons = valid[extreme_mask]
            self.responses = valid[~extreme_mask]

        self.no_of_items = self.responses.shape[1]
        self.item_names = self.responses.columns
        self.no_of_persons = self.responses.shape[0]
        self.person_names = self.responses.index
        self.no_of_classes = no_of_classes

        # Optional person-level covariates for DIF (e.g. Gender, L1)
        if exogenous is not None:
            self.no_exogenous_persons = self.person_names[
                ~self.person_names.isin(exogenous.index)
            ]
            self.exogenous_only_persons = exogenous.index[
                ~exogenous.index.isin(self.person_names)
            ]
            self.exogenous = exogenous.reindex(self.person_names)

            if len(self.no_exogenous_persons) > 0:
                warnings.warn(
                    f"{len(self.no_exogenous_persons)} person(s) in the response data "
                    f"have no matching exogenous record (exogenous data is often "
                    f"optional, e.g. for GDPR reasons). See no_exogenous_persons for "
                    f"the full list. These persons will be excluded from any DIF "
                    f"grouping that relies on the missing covariate(s).",
                    UserWarning,
                    stacklevel=2,
                )

            if len(self.exogenous_only_persons) > 0:
                warnings.warn(
                    f"{len(self.exogenous_only_persons)} person(s) in the exogenous "
                    f"data are not present in the response data and will be ignored. "
                    f"See exogenous_only_persons for the full list.",
                    UserWarning,
                    stacklevel=2,
                )
        else:
            self.exogenous = None
            self.no_exogenous_persons = pd.Index([])
            self.exogenous_only_persons = pd.Index([])

        # RUN AUTOMATIC CONNECTION CHECK VALIDATION
        if validate:
            self.connectivity_status = self.check_data_connectivity()

            # check_data_connectivity() itself warns about disconnection,
            # structural zeros and weak connectivity (one warning per problem).

    """
    Partial Credit Model (Masters 1982) formulation of the polytomous Rasch model,
    with associated methods.
    """

    # ------------------------------------------------------------------
    # Core probability / expected-score functions (scalar, used in plots)
    # ------------------------------------------------------------------

    def cat_prob_centred(self, person_location, item_location, category, thresholds):
        """
        Compute the probability of a response category using centred parameterisation.

        Uses the PCM formulation with a central item location and
        Rasch-Andrich threshold offsets. Vectorised using numpy cumsum for
        performance. P(X=k) = exp(k*(b-d) - cumsum(tau)_k) / sum over all categories,
        where b is person location, d is item location, tau are thresholds (tau[0]=0 by convention).

        Parameters
        ----------
        person_location : float
            Person location estimate on the logit scale.
        item_location : float
            Central item location on the logit scale.
        category : int
            Response category (0 to max_score).
        thresholds : array-like
            Rasch-Andrich threshold offsets, length max_score + 1,
            centred at 0 per item.

        Returns
        -------
        float
            Probability of the specified category, in [0, 1].
        """
        max_score = len(thresholds)
        cats = np.arange(max_score + 1)
        cumsum = -_esf.log_category_weights(thresholds)
        log_nums = cats * (person_location - item_location) - cumsum
        log_nums -= log_nums.max()  # numerical stability
        nums = np.exp(log_nums)
        return nums[category] / nums.sum()

    def cat_prob_uncentred(self, person_location, category, thresholds):
        """
        Compute the probability of a response category using uncentred parameterisation.

        Uses the PCM formulation with uncentred (absolute) item-category thresholds.
        Numerically stabilised via log-sum-exp. P(X=k) = exp(k*b - cumsum(tau)_k) /
        sum over all categories, where b is person location and tau are uncentred thresholds.

        Parameters
        ----------
        person_location : float
            Person location estimate on the logit scale.
        category : int
            Response category (0 to max_score).
        thresholds : array-like
            Uncentred threshold parameters, length equals max_score.

        Returns
        -------
        float
            Probability of the specified category, in [0, 1].
        """
        thresh = np.asarray(thresholds)
        m = len(thresh)
        cats = np.arange(m + 1, dtype=float)
        cumsum = -_esf.log_category_weights(thresh)
        log_nums = cats * person_location - cumsum
        log_nums -= log_nums.max()
        nums = np.exp(log_nums)
        return nums[category] / nums.sum()

    def exp_score_uncentred(self, person_location, thresholds):
        """
        Compute the expected score using uncentred threshold parameterisation.

        Calculates E[X | person location, thresholds] = sum(k * P(X=k)) over all
        categories, using uncentred threshold parameters.

        Parameters
        ----------
        person_location : float
            Person location estimate on the logit scale.
        thresholds : array-like
            Uncentred threshold parameters, length equals max_score.

        Returns
        -------
        float
            Expected score in [0, max_score].
        """
        thresh = np.asarray(thresholds)
        m = len(thresh)
        cats = np.arange(m + 1, dtype=float)
        cumsum = -_esf.log_category_weights(thresh)
        log_nums = cats * person_location - cumsum
        log_nums -= log_nums.max()
        nums = np.exp(log_nums)
        return (cats * nums).sum() / nums.sum()

    def exp_score_centred(self, person_location, item_location, thresholds):
        """
        Compute the expected score using centred parameterisation.

        Calculates E[X | person location, item location, thresholds] using the centred
        PCM formulation with a central item location and Rasch-Andrich offsets.
        Numerically stabilised via log-sum-exp.

        Parameters
        ----------
        person_location : float
            Person location estimate on the logit scale.
        item_location : float
            Central item location on the logit scale.
        thresholds : array-like
            Rasch-Andrich threshold offsets, length max_score + 1.

        Returns
        -------
        float
            Expected score in [0, max_score].
        """
        thresh = np.asarray(thresholds)
        max_score = len(thresh)
        cats = np.arange(max_score + 1, dtype=float)
        cumsum = -_esf.log_category_weights(thresh)
        log_nums = cats * (person_location - item_location) - cumsum
        log_nums -= log_nums.max()
        nums = np.exp(log_nums)
        return (cats * nums).sum() / nums.sum()

    def variance_uncentred(self, person_location, thresholds):
        """
        Compute item variance (Fisher information) using uncentred parameterisation.

        Calculates Var[X | person location, thresholds] = sum((k - E[X])^2 * P(X=k)),
        equal to the Fisher information for the item at the given person location.
        Numerically stabilised via log-sum-exp.

        Parameters
        ----------
        person_location : float
            Person location estimate on the logit scale.
        thresholds : array-like
            Uncentred threshold parameters, length equals max_score.

        Returns
        -------
        float
            Item variance / Fisher information. Always non-negative.
        """
        thresh = np.asarray(thresholds)
        m = len(thresh)
        cats = np.arange(m + 1, dtype=float)
        cumsum = -_esf.log_category_weights(thresh)
        log_nums = cats * person_location - cumsum
        log_nums -= log_nums.max()
        nums = np.exp(log_nums)
        probs = nums / nums.sum()
        expected = (cats * probs).sum()
        return ((cats - expected) ** 2 * probs).sum()

    def variance_centred(self, person_location, item_location, thresholds):
        """
        Compute item variance (Fisher information) using centred parameterisation.

        Calculates Var[X | person location, item location, thresholds] = sum((k - E[X])^2 * P(X=k)).
        Numerically stabilised via log-sum-exp.

        Parameters
        ----------
        person_location : float
            Person location estimate on the logit scale.
        item_location : float
            Central item location on the logit scale.
        thresholds : array-like
            Rasch-Andrich threshold offsets, length max_score + 1.

        Returns
        -------
        float
            Item variance / Fisher information.
        """
        thresh = np.asarray(thresholds)
        max_score = len(thresh)
        cats = np.arange(max_score + 1, dtype=float)
        cumsum = -_esf.log_category_weights(thresh)
        log_nums = cats * (person_location - item_location) - cumsum
        log_nums -= log_nums.max()
        nums = np.exp(log_nums)
        probs = nums / nums.sum()
        expected = (cats * probs).sum()
        return ((cats - expected) ** 2 * probs).sum()

    def kurtosis_uncentred(self, person_location, thresholds):
        """
        Compute the fourth central moment of the response distribution (uncentred).

        Calculates sum((k - E[X])^4 * P(X=k)) using uncentred threshold
        parameterisation. Used in the Wilson-Hilferty approximation for
        standardised fit statistics (Infit Z, Outfit Z).

        Parameters
        ----------
        person_location : float
            Person location estimate on the logit scale.
        thresholds : array-like
            Uncentred threshold parameters, length equals max_score.

        Returns
        -------
        float
            Fourth central moment of the response distribution.
        """
        thresh = np.asarray(thresholds)
        m = len(thresh)
        cats = np.arange(m + 1, dtype=float)
        cumsum = -_esf.log_category_weights(thresh)
        log_nums = cats * person_location - cumsum
        log_nums -= log_nums.max()
        nums = np.exp(log_nums)
        probs = nums / nums.sum()
        expected = (cats * probs).sum()
        return ((cats - expected) ** 4 * probs).sum()

    def kurtosis_centred(self, person_location, item_location, thresholds):
        """
        Compute the fourth central moment of the response distribution (centred).

        Calculates sum((k - E[X])^4 * P(X=k)) using centred PCM parameterisation.

        Parameters
        ----------
        person_location : float
            Person location estimate on the logit scale.
        item_location : float
            Central item location on the logit scale.
        thresholds : array-like
            Rasch-Andrich threshold offsets, length max_score + 1.

        Returns
        -------
        float
            Fourth central moment of the response distribution.
        """
        thresh = np.asarray(thresholds)
        max_score = len(thresh)
        cats = np.arange(max_score + 1, dtype=float)
        cumsum = -_esf.log_category_weights(thresh)
        log_nums = cats * (person_location - item_location) - cumsum
        log_nums -= log_nums.max()
        nums = np.exp(log_nums)
        probs = nums / nums.sum()
        expected = (cats * probs).sum()
        return ((cats - expected) ** 4 * probs).sum()

    # ------------------------------------------------------------------
    # Vectorised cat-probability engine (core internal workhorse)
    # ------------------------------------------------------------------

    def _cat_probs_matrix(self, person_locations, items, thresholds=None):
        """
        Vectorised category probability computation used by person(), warm(),
        fit_statistics(), csem(), and person_lookup_table().

        Replaces five copies of the nested  "for item / for cat / sum()"  loop.

        Returns
        -------
        probs : ndarray, shape (max_max_score+1, N, n_items)
            probs[cat, person_idx, item_idx] = P(X=cat | person location, item)
            Categories beyond an item's max_score are set to 0.
        cats_arr : ndarray, shape (max_max_score+1,)
        """
        if thresholds is None:
            thresholds = self.thresholds_uncentred

        ab = np.asarray(person_locations, dtype=float)  # (N,)
        n = len(ab)
        n_items = len(items)
        max_max_score = int(max(len(thresholds.loc[it].dropna()) for it in items))
        cats_arr = np.arange(max_max_score + 1, dtype=float)  # (C,)

        log_probs = np.full((max_max_score + 1, n, n_items), -np.inf)

        for j, item in enumerate(items):
            thresh = thresholds.loc[item].dropna().values.astype(float)  # (m,)
            m = len(thresh)
            # prefix sums: cumsum[k] = sum(thresh[:k])
            cumsum = -_esf.log_category_weights(thresh)  # (m+1,)
            # log numerator for category k: k*person location - cumsum[k]
            # shape: (m+1, N)
            log_num = cats_arr[: m + 1, None] * ab[None, :] - cumsum[:, None]
            log_probs[: m + 1, :, j] = log_num

        # Numerically stable softmax along category axis
        log_max = np.max(log_probs, axis=0, keepdims=True)  # (1, N, n_items)
        with np.errstate(invalid="ignore"):
            probs = np.exp(log_probs - log_max)
        probs[~np.isfinite(log_probs)] = 0.0
        probs /= probs.sum(axis=0, keepdims=True)

        return probs, cats_arr

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def _build_pairwise_matrix(self):
        """
        Raw (unsmoothed) directed pairwise comparison matrix used by
        calibrate() and check_data_connectivity(). One row/column per
        item-category (not per item): entry (item_1's category i+1,
        item_2's category j) counts persons who scored category i+1 on
        item_1 and category j on item_2.

        Same-item (i == j) cells are forced to zero. PAIR compares pairs of
        distinct items; a same-item cell can never be a real comparison (a
        person has exactly one score per item, so two different categories
        of the same item can't both be true for them). The adjacent-category
        cells (threshold_k vs threshold_k+1 of the same item) still end up
        numerically populated by the row/col one-hot construction below, but
        that's the marginal frequency of category k relabelled as a
        pairwise cell, not a genuine comparison -- including it measurably
        biases both item and threshold recovery upward (beta > 1 in
        simulation) and masks real signal from mixed max_score_vector
        designs, where it also structurally leaves the non-adjacent
        same-item cells at zero regardless of sample size (see
        raschpy_pcm_within_item_bias memory note).

        Returns
        -------
        matrix : numpy.ndarray, shape (D, D), D = sum(max_score_vector)
        row_items : numpy.ndarray, length D
            Item name owning each row/column (repeated per category).
        """
        df_array = self.responses.to_numpy()
        row_blocks = []
        col_blocks = []
        row_items = []

        for item in range(self.no_of_items):
            max_k = self.max_score_vector.iloc[item]
            row_items.extend([self.item_names[item]] * max_k)

            scores = df_array[:, item]
            onehot = np.zeros((df_array.shape[0], max_k + 1), dtype=np.float64)
            valid = ~np.isnan(scores)
            onehot[valid, scores[valid].astype(int)] = 1.0
            row_blocks.append(onehot[:, 1:])  # categories 1..max_k
            col_blocks.append(onehot[:, :max_k])  # categories 0..max_k-1

        row_matrix = np.concatenate(row_blocks, axis=1)
        col_matrix = np.concatenate(col_blocks, axis=1)
        matrix = row_matrix.T @ col_matrix

        row_items = np.array(row_items)
        same_item = row_items[:, None] == row_items[None, :]
        matrix[same_item] = 0.0

        return matrix, row_items

    def _cell_constants(self, n_obs, miss_obs):
        """Per-cell smoothing constants for calibrate(constant=None): cell
        (a, b) of the threshold-pair matrix gets base * (K_a * K_b) ** -0.7,
        base being the data-adaptive rule at K = 1; reduces to the scalar
        rule when all items share one K."""
        row_k = np.repeat(
            self.max_score_vector.to_numpy(dtype=float),
            self.max_score_vector.to_numpy(dtype=int),
        )
        scale = row_k**-0.7
        return self._default_constant(n_obs, miss_obs, 1.0) * np.outer(scale, scale)

    def _unused_category_rows(self, row_items):
        """Rows (item i, threshold k) of the item-category pairwise matrix
        next to an unused category of item i: row (i, k) has no wins when
        nobody scored k, and no losses when nobody scored k - 1."""
        x = self.responses.to_numpy(dtype=float)
        mask = []
        for i, item in enumerate(self.item_names):
            col = x[:, i]
            for k in range(1, int(self.max_score_vector[item]) + 1):
                mask.append((col == k).sum() == 0 or (col == k - 1).sum() == 0)
        return np.array(mask, dtype=bool)

    def _pairwise_harmonic_weights(self):
        """
        Per (item, threshold) harmonic-mean information weight, from the raw
        (unsmoothed, unpowered) pairwise comparison matrix -- row-summed
        element-wise harmonic mean of the matrix and its transpose:
        sum_j 2*wins_ij*losses_ij / (wins_ij+losses_ij).

        For a Bradley-Terry pair this is proportional to n_ij*p_ij*(1-p_ij),
        that pair's Fisher-information contribution -- the same harmonic-mean
        information-weighting idea behind RSM's CPAT total_weight (Elliott &
        Buttery, 2022), expressed in PCM's own cross-item comparison
        structure. Confirmed empirically as the tightest available SE proxy
        for PCM's per-threshold precision (see raschpy_dynamic_n_calibration
        project notes) -- used as the effective sample size for dif_test's
        DCF dynamic SE cap (dcf_cap).

        Returns
        -------
        pandas.Series
            Harmonic weight per item-threshold, indexed by a (Item,
            Category) MultiIndex matching dcf_table's index.
        """
        matrix, row_items = self._build_pairwise_matrix()
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = matrix + matrix.T
            safe_denom = np.where(denom > 0, denom, 1.0)
            hmean = np.where(denom > 0, 2.0 * matrix * matrix.T / safe_denom, 0.0)
        np.fill_diagonal(hmean, 0.0)
        weights = hmean.sum(axis=1)

        categories = []
        running = {}
        for item in row_items:
            running[item] = running.get(item, 0) + 1
            categories.append(running[item])
        index = pd.MultiIndex.from_arrays(
            [row_items, categories], names=["Item", "Category"]
        )
        return pd.Series(weights, index=index)

    @staticmethod
    def _default_constant(no_of_persons, missing, mean_max_score):
        """
        Data-adaptive default smoothing constant for calibrate(constant=None):
        0.1 * N ** 0.15 * (1 - missing) ** 0.75 * K ** -1.4, with N the number
        of persons with at least one response, missing the proportion of
        missing responses among them, and K the mean maximum score. Fitted by
        simulation to keep person-measurement error from item estimation
        (estimated vs. true parameters) close to the best constant for each
        design, and validated out of sample.
        """
        n = max(no_of_persons, 1)
        m = min(max(missing, 0.0), 0.99)
        return 0.1 * n**0.15 * (1 - m) ** 0.75 * max(mean_max_score, 1) ** -1.4

    @_progress.with_progress
    def calibrate(
        self,
        constant=None,
        method="log-lik",
        matrix_power=None,
        log_lik_tol=0.000001,
        estimation=None,
        solver=None,
        unused_categories=None,
        ridge=None,
        scale_groups=None,
        threshold_constant=None,
    ):
        """
        Estimate item thresholds by the full-pattern pairwise conditional
        likelihood (estimation='cp-full-rcl', the default), the PAIR
        (Pairwise) algorithm (estimation='pair'), or conditional maximum
        likelihood (estimation='cml').

        Constructs a joint score-category frequency matrix across all item
        pairs and threshold combinations using vectorised operations, then
        raises it to successive powers to resolve structural zeroes (Choppin's
        matrix power property). A priority vector is extracted from the resolved
        matrix to obtain uncentred threshold estimates. Central item locations
        are derived as the mean of each item's uncentred thresholds, and centred
        thresholds are computed as deviations from this mean.

        Issues a UserWarning if only one item is present, or if constant=0
        and any item has all-maximum scores.

        Parameters
        ----------
        constant : float or None, default None
            Additive smoothing constant applied to the frequency matrix.
            ``None`` resolves to a data-adaptive value,
            0.1 * N ** 0.15 * (1 - missing) ** 0.75 * K ** -1.4, where N is the
            number of persons with at least one response, missing is the
            proportion of missing responses among them, and K is the
            maximum score shared by all items. With mixed maximum scores the
            constant is applied per cell of the threshold-pair matrix:
            cell (a, b) gets 0.1 * N ** 0.15 * (1 - missing) ** 0.75 *
            (K_a * K_b) ** -0.7, which reduces to the formula above when all
            items share one maximum score; the per-cell values are stored as
            self.cell_constants, and self.constant is None. Use 0 to disable smoothing;
            estimation may fail if any item has all-maximum or all-minimum
            scores.
        method : str, default 'log-lik'
            Priority vector extraction method. See base.priority_vector().
        matrix_power : int or None, default None
            Initial matrix power before checking for structural zeroes.
            None resolves to 0 for method='log-lik' (no powering), else 5.
        log_lik_tol : float, default 0.000001
            Log-likelihood convergence tolerance for priority vector extraction.
        estimation : {None, 'cp-full-rcl', 'cpat-rcl', 'pair', 'cml'}, default None
            None: 'cp-full-rcl', or 'pair' when method is 'cos', 'ls' or 'evm'.
            'pair': the pairwise method above. 'cp-full-rcl': the pairwise
            conditional (composite) likelihood over every item pair, from all
            pairs of response patterns with the same pair total, (a, b) against
            (a - 1, b + 1), each a comparison of two thresholds, with the ridge
            below (its 'minimise_bias' rule), maximised from the PAIR
            estimates; a fast approximation to 'cml', in simulations as
            unbiased and a little less precise. 'cpat-rcl': the same composite
            likelihood (and ridge) restricted to CPAT's patterns, the pattern
            pairs whose two thresholds have the same number or adjacent
            numbers, (k, k - 1) against (k - 1, k) and (k, k) against
            (k - 1, k + 1); RSM.model_selection() under 'cpat-rcl' compares
            RSM with this fit. In simulations its thresholds were as unbiased
            as 'cp-full-rcl''s, with RMSE 1-6% higher. 'cml': conditional maximum
            likelihood, conditioning on each person's total score over the
            items they responded to, starting from the 'cp-full-rcl' estimates
            (from the PAIR estimates with ridge=0 or unused_categories='null';
            the other arguments above apply to PAIR); all uncentred thresholds are centred
            to mean 0, as for 'pair'. CML estimates do not exist for an item
            with a category unused by the persons with a non-extreme total,
            or an item not compared with the others in both directions; such
            items are removed from responses (to cml_dropped_responses), with
            a UserWarning, and listed in convergence['dropped_items'] with the
            reason. estimation='pair' keeps them.

        solver : {None, 'newton', 'chord', 'lbfgs'}, default None
            estimation='cml' only: how the maximum is found (all reach the
            same estimates). 'newton': exact Hessian at each step. 'chord':
            one exact Hessian at the start, then steps with it held fixed and
            the exact gradient (the Hessian for standard errors is computed
            by std_errors()). 'lbfgs': quasi-Newton with the exact gradient.
            None: 'chord'.
        unused_categories : {None, 'ridge', 'null', 'drop'}, default None
            estimation='cml' only: an item with a score category that no person
            with a non-extreme total used. 'ridge' keeps it and estimates that
            category's thresholds, which are finite because of the ridge
            (needs ridge > 0). 'null' keeps it, with that category's
            probability zero and the scores unchanged (Wilson and Masters,
            1993): the data identify only the sum of the two thresholds either
            side of it, so the item has one parameter fewer for each such
            category. Such a threshold is stored as inf, and the next
            threshold holds the sum; beyond the lowest (highest) used category
            the thresholds are -inf (inf); cml_unused_categories lists the
            unused categories ('cml' only). 'drop' removes the item (without
            the ridge it has no finite CML estimates), with a UserWarning.
            None: 'ridge' when ridge > 0, else 'drop'. Applies to 'cml',
            'cp-full-rcl' and 'cpat-rcl'.
        ridge : None, 'minimise_bias' or float, default None
            None: 'minimise_bias'.
            estimation='cml', 'cp-full-rcl' and 'cpat-rcl': a penalty on each item's centred thresholds
            (its threshold pattern), pulling them towards the mean pattern of
            the items with the same maximum score, with weight ridge; plus a
            weak penalty (weight 0.3) pulling each such group's mean category
            widths towards the mean width over all groups, which keeps the
            estimates finite when a category is unused by every item in a
            group. It gives finite estimates where plain CML has none (e.g.
            an unused category) and lowers their error with few persons per
            category. 'minimise_bias' (or 'minimize_bias'): ridge =
            2.418 * S ** -0.607 * K ** -0.385, S the mean over items of the
            highest minus the lowest PAIR threshold, K the mean maximum score,
            chosen so that the item locations are neither pulled in nor spread
            out on average. A float sets it directly; 0 gives plain CML. A
            lower ridge spreads the item and threshold estimates out and
            increases their error; a higher one, up to about twice the
            default, lowers the error of the item locations slightly while
            pulling the estimates towards the common pattern; beyond that the
            error increases. The value used is in self.ridge. For
            'cp-full-rcl' and 'cpat-rcl', whose composite likelihoods count each response in
            many pairs, the weights are on a larger scale: 'minimise_bias' is
            17.14 * S ** -0.808 * K ** -0.051 and the group-width weight 3.
            With scale_groups the ridge applies to the items in no group only,
            as it would in a PCM of those items (its 'minimise_bias' weight
            from their PAIR thresholds); the groups are not penalised, so with
            every item in a group there is no ridge.
        scale_groups : None, 'max_score', dict or pandas.Series, default None
            Grouped rating scales (estimation='cml' or 'cp-full-rcl'): the
            items in each group share the same set of centred thresholds,
            with only item locations varying; items in no group have their
            own thresholds, as in PCM. All items in one group is the rating
            scale model. 'max_score': one group per
            maximum score, named 'Max score 2', 'Max score 3', .... A dict,
            group name -> items, each a list of item names and/or positions
            given as range or slice objects (0-based, end excluded, as iloc:
            range(0, 5) is the first five items), or a single range or slice:
            {'Physical': ['Walk', 'Climb', 'Lift'], 'Social': range(3, 5)}.
            Plain integers are item names, not positions. A pandas Series,
            item -> group name, e.g. a column of an item information table;
            NaN means no group. Items in a group must have the same maximum
            score. A group of one item is not a shared scale: its item is in
            no group (with a UserWarning), and if no group has two or more
            items a ValueError is raised (the fit would be PCM). A category no item in a group uses (among the persons with
            a non-extreme total) leaves the group's widths next to it unidentified: they are pulled towards the
            mean of the group's other widths by a ridge (with 'cml', RSM's unused-category width ridge, so one
            group of all items gives RSM's CML estimates; with 'cp-full-rcl', the thin-width ridge below). With
            'cml' and ridge=0 it raises a ValueError, as in RSM. With
            estimation='cp-full-rcl', each group's comparisons are smoothed
            as in RSM: constant / K on the observed comparisons of the group's
            item pairs whose two thresholds have the same number and
            threshold_constant on those whose numbers are adjacent, with
            constant=None giving RSM's rule from the group's persons (those
            responding to any of its items), items and maximum score K
            (scale_group_constants); comparisons involving an item in no
            group, or items in different groups, are not smoothed, as in
            PCM. So one group of all items gives RSM's estimates, and the
            items in no group are fitted as in PCM. The PAIR start then uses
            constant=None.
        threshold_constant : float or None, default None
            scale_groups with estimation='cp-full-rcl' only (ignored
            otherwise, with a UserWarning): the smoothing constant on each
            group's comparisons with adjacent threshold numbers, as RSM's.
            None: 0.03 with constant=None, else constant.

        Attributes set
        --------------
        estimation : str
            The estimation method used.
        convergence : dict or None
            estimation='cml': iterations, whether the fit converged, the
            solver used, the number of Hessians computed, the conditional
            log-likelihood and the items dropped ({item: reason}). None for
            'pair'.
        cml_dropped_responses : pandas.DataFrame
            estimation='cml': responses to the items dropped; empty if none.
        thresholds_uncentred : dict
            {item: numpy.ndarray} of uncentred threshold estimates per item.
        items : pandas.Series
            Central item location (mean of uncentred thresholds) per item.
        thresholds_centred : dict
            {item: numpy.ndarray} of centred threshold offsets per item.
        threshold_list : numpy.ndarray
            Flat array of all uncentred thresholds concatenated.
        constant : float or None
            The additive smoothing constant actually used, after resolving
            ``None``. ``None`` with mixed maximum scores under
            ``constant=None``, where no single constant is applied (see
            cell_constants).
        cell_constants : numpy.ndarray or None
            Per-cell constants applied to the threshold-pair matrix when
            ``constant=None``; ``None`` when an explicit constant is given.
        null_persons : pandas.Index
            Persons dropped prior to calibration due to entirely missing data.
        scale_groups : dict or None
            With scale_groups: {group name: [item names]} as fitted (after any
            items were dropped); None otherwise.
        scale_group_thresholds : pandas.DataFrame or None
            With scale_groups: each group's shared centred thresholds (groups x
            thresholds); None otherwise.
        scale_group_constants : pandas.DataFrame or None
            scale_groups with estimation='cp-full-rcl': per group, the
            smoothing constants used ('Item constant', before division by
            the maximum score, as RSM's constant, and 'Threshold constant');
            None otherwise.
        ridge : float
            estimation='cml': the ridge weight used (0 for plain CML); also in
            convergence, with the weak group-width penalty's weight.
        no_data_parameters : dict
            With the ridge and unused_categories='ridge': {item: dict(thresholds=[k, ...], widths=[k, ...],
            location=bool)} for the parameters the data do not inform (see std_errors(no_data_se=)); empty
            otherwise.
        """
        if estimation is None:
            estimation = "pair" if method in ("cos", "ls", "evm") else "cp-full-rcl"
        if estimation not in ("pair", "cml", "cp-full-rcl", "cpat-rcl"):
            raise ValueError(
                f"estimation must be 'pair', 'cml', 'cp-full-rcl' or 'cpat-rcl', got {estimation!r}."
            )
        groups = self._parse_scale_groups(scale_groups)
        if groups and estimation not in ("cml", "cp-full-rcl"):
            raise ValueError(
                f"scale_groups needs estimation='cml' or 'cp-full-rcl', got estimation={estimation!r} "
                f"(grouped rating scales are fitted only by these)."
            )
        ridge_setting = self._check_ridge(
            "minimise_bias" if ridge is None else ridge, estimation
        )
        if threshold_constant is not None and not (
            groups and estimation == "cp-full-rcl"
        ):
            warnings.warn(
                "threshold_constant applies to scale_groups with estimation='cp-full-rcl' only and is ignored.",
                UserWarning,
                stacklevel=2,
            )
        unused_passed = unused_categories
        if groups and unused_categories == "null":
            raise ValueError(
                "unused_categories='null' is not available with scale_groups; use 'drop' (the default without "
                "the ridge) or 'ridge'."
            )
        if unused_categories is None:
            unused_categories = (
                "ridge" if estimation != "pair" and ridge_setting != 0 else "drop"
            )
        if unused_categories == "null" and estimation in ("cp-full-rcl", "cpat-rcl"):
            raise ValueError(
                f"unused_categories='null' applies to estimation='cml' only; with {estimation!r} "
                "use 'ridge' (the default with the ridge) or 'drop'."
            )
        self._check_unused_categories(
            unused_categories,
            "cml" if estimation in ("cp-full-rcl", "cpat-rcl") else estimation,
            allowed=("drop", "null", "ridge"),
        )
        if unused_categories == "ridge" and ridge_setting == 0:
            raise ValueError(
                "unused_categories='ridge' needs ridge > 0; with ridge=0 use 'drop' or 'null'."
            )
        self._clear_fit_results()
        # arguments as passed, for refits (see _calibration_kw)
        self._calibrate_args = dict(
            constant=constant,
            method=method,
            matrix_power=matrix_power,
            log_lik_tol=log_lik_tol,
            estimation=estimation,
            solver=solver,
            unused_categories=unused_passed,
            ridge=ridge,
            scale_groups=_ResolvedScaleGroups(groups) if groups else None,
            threshold_constant=threshold_constant,
        )
        self.estimation = estimation
        self._scale_groups_request = groups
        self.scale_groups = self.scale_group_thresholds = self.scale_group_constants = (
            None
        )
        self._scale_group_A = None
        self._scale_group_constant_request = (constant, threshold_constant)
        if groups and estimation != "pair":
            constant = None  # the PAIR start; the groups' smoothing constants are resolved in _calibrate_rcl
        if estimation != "cml":  # a CML fit's notes do not describe this fit
            for name in ("cml_dropped_responses", "cml_unused_categories"):
                self.__dict__.pop(name, None)
        self._cml_unused = unused_categories
        self._ridge_setting = ridge_setting
        self.ridge, self._cml_Pb, self._cml_penalty = None, None, None
        self.no_data_parameters = {}
        self._cml_solver = self._check_cml_solver(solver, estimation)
        self.convergence = None

        if len(self.responses.columns) == 1:
            warnings.warn(
                "Only one item detected. This model with a single item reduces to RSM "
                "with raters as items. Consider reconfiguring and using RSM instead.",
                UserWarning,
                stacklevel=2,
            )

        cell_constants = None
        if constant is None:
            observed = self.responses[self.responses.notna().any(axis=1)]
            n_obs = len(observed)
            miss_obs = float(observed.isna().to_numpy().mean()) if n_obs else 0.0
            # Scalar rule (self.constant when all items share one K), and the
            # per-cell constants actually applied: cell (a, b) of the
            # threshold-pair matrix gets base * (K_a * K_b) ** -0.7, which
            # reduces to the scalar rule when all items share one K.
            resolved_constant = self._default_constant(
                n_obs, miss_obs, float(self.max_score_vector.mean())
            )
            cell_constants = self._cell_constants(n_obs, miss_obs)
        else:
            resolved_constant = constant
        if resolved_constant == 0:
            # Unsmoothed PAIR: re-run the structural connectivity check on the
            # data as it stands now (not just at __init__(validate=True)) --
            # constant=0 removes the only thing masking a directionally
            # isolated item or disconnected component, both of which
            # check_data_connectivity() already detects and warns about
            # (does not raise; 'log-lik' tolerates an incomplete comparison
            # graph and still returns an answer for the rest of the items).
            self.check_data_connectivity()

        all_null_mask = self.responses.isnull().all(axis=1)
        self.null_persons = self.responses.index[all_null_mask]
        if all_null_mask.any():
            self.responses = self.responses.loc[~all_null_mask]
        self.no_of_persons = self.responses.shape[0]

        matrix, _ = self._build_pairwise_matrix()

        constant = resolved_constant
        matrix_power = self._resolve_matrix_power(method, matrix_power)

        C = cell_constants if cell_constants is not None else constant
        constant_matrix = ((matrix + matrix.T) > 0).astype(np.float64) * C
        matrix = matrix + constant_matrix
        np.fill_diagonal(
            matrix,
            matrix.diagonal()
            + (np.diag(C) if cell_constants is not None else constant),
        )

        # Sparse/disconnected resamples can blow this up to inf/nan before the zero-check
        # loop below terminates; not a real numerical error, so suppress the noise.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            if matrix_power == 0:
                # No powering: 'log-lik' (Bradley-Terry) consumes structural
                # zeroes directly. Fill remaining off-diagonal zeroes
                # (unobserved threshold pairs) with `constant`.
                mat = np.array(matrix, dtype=np.float64)
                if constant:
                    off_diagonal_mask = ~np.eye(matrix.shape[0], dtype=bool)
                    fill = off_diagonal_mask & (mat == 0)
                    mat[fill] = C[fill] if cell_constants is not None else constant
            else:
                mat = np.linalg.matrix_power(matrix, matrix_power)
                mat_pow = matrix_power
                while 0 in mat:
                    mat = mat @ matrix
                    mat_pow += 1
                    if mat_pow == matrix_power + 5:
                        mat += C
                        break

        # PAIR's Bradley-Terry objective (method='log-lik' on the unpowered smoothed matrix), kept for
        # model_selection()'s composite likelihood ratio test within it
        self._pair_bt_matrix = (
            mat if (method == "log-lik" and matrix_power == 0) else None
        )
        threshold_vector = self.priority_vector(
            mat, method=method, log_lik_tol=log_lik_tol, pcm=True
        )
        # the smoothed matrix, its power and the method behind the estimates, for their influence (_pair_influence)
        self._pair_state = dict(
            M=matrix,
            P=mat,
            power=mat_pow if matrix_power else 0,
            method=method,
            theta=threshold_vector.to_numpy(dtype=float),
        )
        self.threshold_list = threshold_vector
        # with mixed maximum scores no single constant was applied (cell_constants were)
        mixed = cell_constants is not None and self.max_score_vector.nunique() > 1
        self.constant = None if mixed else resolved_constant
        self.cell_constants = cell_constants

        self._store_thresholds(threshold_vector)

        if estimation == "cml":
            self._calibrate_cml()
        elif estimation in ("cp-full-rcl", "cpat-rcl"):
            self._calibrate_rcl()

    def _parse_scale_groups(self, scale_groups):
        """
        calibrate(scale_groups=) -> {group name: [item names, in data order]} (None for no groups), checked:
        'max_score' (one group per maximum score); a dict, group name -> item names and/or positions (range or
        slice objects, 0-based, end excluded; anything else is an item name); or a pandas Series, item -> group
        name (NaN: no group). Raises ValueError for an unknown item, a position past the last item, an item in
        more than one group (or twice in one), an empty group, a group mixing declared maximum scores, or an
        unsupported type; warns for a group of one item (it is an ordinary PCM item).
        """
        if scale_groups is None:
            return None
        names = list(self.item_names)
        if isinstance(
            scale_groups, _ResolvedScaleGroups
        ):  # a refit: keep what is present
            present = set(names)
            out = {
                g: [n for n in items if n in present]
                for g, items in scale_groups.items()
            }
            return {g: items for g, items in out.items() if items} or None
        return self._resolve_scale_groups(
            scale_groups, names, self.max_score_vector.reindex(names), stacklevel=5
        )

    @staticmethod
    def _resolve_scale_groups(scale_groups, names, Kv, stacklevel=4, sim=False):
        """The checks of _parse_scale_groups for item names `names` and maximum scores `Kv` (a Series indexed by
        item); shared with PCM_Sim(scale_groups=) (sim=True words the one-item-group messages for a simulation).
        """
        if isinstance(scale_groups, str):
            if scale_groups != "max_score":
                raise ValueError(
                    f"scale_groups must be 'max_score', a dict (group name -> items) or a pandas Series "
                    f"(item -> group name), got {scale_groups!r}."
                )
            groups = {
                f"Max score {int(K)}": [n for n in names if int(Kv[n]) == int(K)]
                for K in sorted(set(int(k) for k in Kv))
            }
        elif isinstance(scale_groups, pd.Series):
            unknown = [i for i in scale_groups.index if i not in Kv.index]
            if unknown:
                raise ValueError(
                    f"scale_groups: {len(unknown)} item(s) in the Series index are not in the data: "
                    f"{', '.join(map(str, unknown[:10]))}{' ...' if len(unknown) > 10 else ''}."
                )
            groups = {}
            for n in names:
                if n in scale_groups.index and pd.notna(scale_groups[n]):
                    groups.setdefault(scale_groups[n], []).append(n)
        elif isinstance(scale_groups, dict):
            I = len(names)
            groups = {}
            for g, spec in scale_groups.items():
                if isinstance(spec, (range, slice)):
                    spec = [spec]
                if not isinstance(spec, (list, tuple, pd.Index, np.ndarray)):
                    raise ValueError(
                        f"scale_groups[{g!r}] must be a list of item names and/or positions (range or slice "
                        f"objects), or a single range or slice; got {type(spec).__name__}."
                    )
                members = []
                for e in spec:
                    if isinstance(e, (range, slice)):
                        if isinstance(e, slice):
                            if e.step is not None and e.step < 1:
                                raise ValueError(
                                    f"scale_groups[{g!r}]: slice step must be positive, got {e!r}."
                                )
                            start = 0 if e.start is None else e.start
                            stop = I if e.stop is None else e.stop
                            e = range(start, stop, 1 if e.step is None else e.step)
                        if len(e) and (min(e) < 0 or max(e) >= I):
                            raise ValueError(
                                f"scale_groups[{g!r}]: positions {e.start} to {e.stop - 1} run past the items "
                                f"(positions 0 to {I - 1}; ranges and slices are 0-based, end excluded)."
                            )
                        members += [names[k] for k in e]
                    elif e in Kv.index:
                        members.append(e)
                    else:
                        hint = (
                            " Integers are read as item names; give positions as range() or slice()."
                            if isinstance(e, (int, np.integer))
                            and not isinstance(e, bool)
                            else ""
                        )
                        raise ValueError(
                            f"scale_groups[{g!r}]: item {e!r} is not in the data.{hint}"
                        )
                twice = sorted(
                    {n for n in members if members.count(n) > 1}, key=names.index
                )
                if twice:
                    raise ValueError(
                        f"scale_groups[{g!r}] lists {', '.join(map(str, twice))} more than once."
                    )
                if not members:
                    raise ValueError(f"scale_groups[{g!r}] has no items.")
                groups[g] = sorted(members, key=names.index)
        else:
            raise ValueError(
                f"scale_groups must be 'max_score', a dict (group name -> items) or a pandas Series "
                f"(item -> group name), got {type(scale_groups).__name__}."
            )
        seen = {}
        for g, items in groups.items():
            for n in items:
                seen.setdefault(n, []).append(g)
        multi = {n: gs for n, gs in seen.items() if len(gs) > 1}
        if multi:
            shown = "; ".join(
                f"{n} ({', '.join(map(str, gs))})" for n, gs in list(multi.items())[:10]
            )
            raise ValueError(f"scale_groups: items in more than one group: {shown}.")
        for g, items in groups.items():
            Ks = {}
            for n in items:
                Ks.setdefault(int(Kv[n]), []).append(n)
            if len(Ks) > 1:
                shown = "; ".join(
                    f"{', '.join(map(str, its))} ({K})" for K, its in sorted(Ks.items())
                )
                raise ValueError(
                    f"scale_groups: group {g!r} mixes maximum scores: {shown}. Items in a group share their "
                    f"thresholds, so they must have the same maximum score: split the group, or use "
                    f"scale_groups='max_score'."
                )
        clash = [g for g, items in groups.items() if g in Kv.index and g not in items]
        if clash:
            raise ValueError(
                f"scale_groups: group name(s) {', '.join(map(str, clash))} are also names of items outside the group; "
                f"tables label items in no group by their own names, so choose other group names."
            )
        return PCM._drop_single_item_groups(groups, stacklevel=stacklevel, sim=sim)

    @staticmethod
    def _drop_single_item_groups(groups, stacklevel=3, after="", sim=False):
        """scale_groups without its groups of one item (each such item is then in no group, fitted as in PCM),
        with a UserWarning naming them; a ValueError if no group has two or more items (the fit would be PCM).
        """
        single = [g for g, items in groups.items() if len(items) == 1]
        kept = {g: items for g, items in groups.items() if len(items) > 1}
        if not kept:
            raise ValueError(
                f"scale_groups: no scale group has more than one item{after}, so the simulation would be PCM: "
                f"simulate without scale_groups."
                if sim
                else f"scale_groups: no scale group has more than one item{after}, so the fit would be PCM: calibrate "
                f"without scale_groups."
            )
        if single:
            warnings.warn(
                f"scale_groups: {len(single)} group(s) with one item{after} "
                f"({', '.join(map(str, single[:10]))}{' ...' if len(single) > 10 else ''}): a group of one item "
                f"is not a shared scale, so its item is in no group, {'simulated' if sim else 'fitted'} as in PCM.",
                UserWarning,
                stacklevel=stacklevel,
            )
        return kept

    @staticmethod
    def _scale_group_design(names, Ks, groups):
        """Orthonormal design A of the stacked uncentred thresholds b = A theta under grouped rating scales: a
        location per item; a shared centred threshold pattern per group; each ungrouped item's own centred
        pattern; with the common shift of all thresholds removed (the likelihoods depend on differences only).
        """
        p = int(sum(Ks))
        off = np.concatenate([[0], np.cumsum(Ks)]).astype(int)
        pos = {n: i for i, n in enumerate(names)}
        cols = []
        for i in range(len(names)):
            v = np.zeros(p)
            v[off[i] : off[i + 1]] = 1.0
            cols.append(v)
        grouped = {n for items in groups.values() for n in items}
        blocks = [[pos[n] for n in items] for items in groups.values()]
        blocks += [[pos[n]] for n in names if n not in grouped]
        for block in blocks:
            K = int(Ks[block[0]])
            for k in range(K - 1):  # zero-sum patterns e_k - e_{K-1}
                v = np.zeros(p)
                for i in block:
                    v[off[i] + k] += 1.0
                    v[off[i] + K - 1] -= 1.0
                cols.append(v)
        A = np.array(cols).T
        A = A - A.mean(axis=0)
        U, sv, _ = np.linalg.svd(A, full_matrices=False)
        return U[:, sv > 1e-9 * sv[0]]

    def _scale_group_screen(self, groups, drop_unused):
        """screen function for _cml_drop_items() under scale_groups: connectivity as _esf.screen_items(); an
        ungrouped item with a category unused by the persons who contribute (at least two responses, total
        neither 0 nor the maximum) is dropped when drop_unused (unused_categories='drop'), as in PCM, and
        otherwise kept for the ridge, which acts on the ungrouped items only, unless the ridge cannot reach it
        (no other ungrouped item with its maximum score, the ungrouped items all sharing that maximum score,
        and the item using more than two categories); a category unused by every item of a group is recorded in
        self._group_unused for the width ridge, or raises a ValueError when drop_unused (no ridge). Returns (keep, reasons, used), used {item index: boolean
        array over its categories}."""
        member = {n: g for g, items in groups.items() for n in items}

        def reachable(i, idx, Ks, used):
            free = [j for j in idx if names_[j] not in member]
            return (
                any(j != i and Ks[j] == Ks[i] for j in free)
                or len({int(Ks[j]) for j in free}) > 1
                or int(used[i].sum()) <= 2
            )

        names_ = list(self.item_names)

        def screen(X, Ks):
            names = names_
            Ks = np.asarray(Ks).astype(int)
            keep, reasons = _esf.screen_items(X, Ks, per_item_categories=False)[:2]
            while True:
                idx = np.flatnonzero(keep)
                Z = X[:, idx]
                obs = ~np.isnan(Z)
                tot = np.where(obs, Z, 0).sum(1)
                mx = (obs * Ks[idx]).sum(1)
                contrib = (obs.sum(1) >= 2) & (tot > 0) & (tot < mx)
                used = {}
                for i in idx:
                    x = X[contrib, i]
                    x = x[~np.isnan(x)].astype(int)
                    used[i] = np.bincount(x, minlength=Ks[i] + 1)[: Ks[i] + 1] > 0
                changed = False
                for i in idx:
                    if (
                        names[i] not in member
                        and not used[i].all()
                        and (drop_unused or not reachable(i, idx, Ks, used))
                    ):
                        keep[i] = False
                        reasons[i] = (
                            f"unused category {int(np.flatnonzero(~used[i])[0])}"
                        )
                        changed = True
                        break
                if not changed:
                    break
            group_unused = {}
            for g, items in groups.items():
                ii = [names.index(n) for n in items if keep[names.index(n)]]
                if not ii:
                    continue
                pooled = np.logical_or.reduce([used[i] for i in ii])
                if not pooled.all():
                    if drop_unused:
                        # no ridge (ridge=0): as RSM's CML, the thresholds next to the category have no finite estimates
                        cats = ", ".join(str(int(k)) for k in np.flatnonzero(~pooled))
                        raise ValueError(
                            f"scale_groups: no item in group {g!r} has responses in category {cats} among the "
                            f"persons with a non-extreme total, so the group's thresholds next to it have no finite "
                            f"estimates with ridge=0. Use the default ridge, whose width ridge keeps them finite, or "
                            f"collapse the category (rescore the group's items)."
                        )
                    group_unused[g] = [int(k) for k in np.flatnonzero(~pooled)]
            self._group_unused = group_unused
            return keep, reasons, used

        return screen

    def _apply_scale_groups(self, groups, dropped):
        """After the item screen: the groups restricted to the kept items (a group left with none is removed,
        with a UserWarning); sets self.scale_groups."""
        names = set(self.item_names)
        kept = {g: [n for n in items if n in names] for g, items in groups.items()}
        gone = [g for g, items in kept.items() if not items]
        if gone:
            warnings.warn(
                f"scale_groups: group(s) {', '.join(map(str, gone))} lost all their items to the item screen "
                f"(see convergence['dropped_items']) and were removed.",
                UserWarning,
                stacklevel=4,
            )
        kept = {g: items for g, items in kept.items() if items}
        self.scale_groups = self._drop_single_item_groups(
            kept, stacklevel=5, after=" after the item screen"
        )
        return self.scale_groups

    def _scale_group_blocks(self):
        """[(label, [items])] in item order: each scale group (labelled by its name, at its first item) and each
        item in no group (labelled by its name)."""
        member = {
            n: g
            for g, items in (getattr(self, "scale_groups", None) or {}).items()
            for n in items
        }
        blocks, done = [], set()
        for n in self.item_names:
            if n in member:
                g = member[n]
                if g not in done:
                    done.add(g)
                    blocks.append((g, list(self.scale_groups[g])))
            else:
                blocks.append((n, [n]))
        return blocks

    def _scale_group_threshold_fit(self, dt, dexp, dvar, dkur, dres, dstd, dcount, pld):
        """With scale_groups: self.scale_group_threshold_fit, the threshold fit statistics of each scale group
        pooled over its items as RSM pools over all items (sums of the per-item components; an item in no group is
        its own block, with its own statistics), rows (label, threshold); None otherwise.
        """
        if not getattr(self, "scale_groups", None):
            self.scale_group_threshold_fit = None
            return
        ss2 = float((pld**2).sum())
        rows, index = [], []
        for label, items in self._scale_group_blocks():
            for k in range(1, int(self.max_score_vector[items[0]]) + 1):
                r2 = sum(float((dres[i][k] ** 2).sum()) for i in items)
                var = sum(float(dvar[i][k].sum()) for i in items)
                cnt = sum(int(dcount[i][k]) for i in items)
                z2 = sum(float((dstd[i][k] ** 2).sum()) for i in items)
                outfit = z2 / cnt if cnt > 0 else np.nan
                infit = r2 / var if var > 0 else np.nan
                oq = (
                    sum(float((dkur[i][k] / dvar[i][k] ** 2).sum()) for i in items)
                    / cnt**2
                    - 1 / cnt
                    if cnt > 0
                    else np.nan
                ) ** 0.5
                iq = (
                    sum(float((dkur[i][k] - dvar[i][k] ** 2).sum()) for i in items)
                    / var**2
                    if var > 0
                    else np.nan
                ) ** 0.5
                pm_num = sum(
                    float(((dt[i][k] - dt[i][k].mean()) * pld).sum()) for i in items
                )
                pm_den = (
                    sum(float(((dt[i][k] - dt[i][k].mean()) ** 2).sum()) for i in items)
                    * ss2
                ) ** 0.5
                ex = {
                    i: dexp[i][k] - dexp[i][k].mean()
                    for i in items
                    if dexp[i][k].count() > 0
                }
                epm_num = sum(float((ex[i] * pld).sum()) for i in ex)
                epm_den = (
                    sum(float(((ex[i] ** 2) + dvar[i][k]).sum()) for i in ex) * ss2
                ) ** 0.5
                rcount = sum(int(dres[i][k].count()) for i in items)
                d_num = sum(
                    float(
                        (
                            (
                                self.persons
                                - self.thresholds_uncentred.loc[i].dropna().iloc[k - 1]
                            )
                            * dres[i][k]
                        ).sum()
                    )
                    for i in items
                )
                d_den = sum(
                    float(
                        (
                            dvar[i][k]
                            * (
                                self.persons
                                - self.thresholds_uncentred.loc[i].dropna().iloc[k - 1]
                            )
                            ** 2
                        ).sum()
                    )
                    for i in items
                )
                with np.errstate(divide="ignore", invalid="ignore"):
                    rows.append(
                        {
                            "Infit MS": infit,
                            "Infit Z": ((infit ** (1 / 3)) - 1) * (3 / iq) + (iq / 3),
                            "Outfit MS": outfit,
                            "Outfit Z": ((outfit ** (1 / 3)) - 1) * (3 / oq) + (oq / 3),
                            "Discrim": 1 + d_num / d_den if d_den else np.nan,
                            "PM corr": pm_num / pm_den if pm_den else np.nan,
                            "Exp PM corr": epm_num / epm_den if epm_den else np.nan,
                            "RMSR": (r2 / rcount) ** 0.5 if rcount else np.nan,
                        }
                    )
                index.append((label, k))
        self.scale_group_threshold_fit = pd.DataFrame(
            rows,
            index=pd.MultiIndex.from_tuples(index, names=["Scale group", "Threshold"]),
        )

    def _scale_group_centred_se(self, interval):
        """{label: (se, low, high)} of each block's shared centred thresholds (an item in no group, or every item
        without scale_groups: its own centred thresholds); None for a block whose thresholds carry unused-category
        markers or when no standard errors are stored. Analytic standard errors from se_covariance (the contrast b_k - mean(b) of the
        block's first item; the same for every item in a group); bootstrap ones from the centred draws. low/high are
        None when interval is None."""
        out = {}
        z = self._se_quantile(interval)
        boot = getattr(self, "threshold_bootstrap", None)
        V_all = getattr(self, "se_covariance", None)
        for label, items in self._scale_group_blocks():
            i = items[0]
            K = int(self.max_score_vector[i])
            est = self.thresholds.loc[i].dropna().to_numpy(float)
            if (
                len(est) != K
                or not np.all(np.isfinite(est))
                or (not boot and V_all is None)
            ):
                out[label] = (
                    None  # unused-category markers, or no stored standard errors: left as they are
                )
                continue
            if boot:
                draws = boot[i].to_numpy(float)
                draws = draws - draws.mean(axis=1, keepdims=True)
                se = draws.std(axis=0)
                lo = hi = None
                if interval is not None:
                    lo = np.percentile(draws, (1 - interval) * 50, axis=0)
                    hi = np.percentile(draws, (1 + interval) * 50, axis=0)
            else:
                V = V_all.loc[i, i].to_numpy(float)
                if not np.all(np.isfinite(V)):
                    out[label] = None
                    continue
                L = np.eye(K) - 1.0 / K
                se = np.sqrt(np.clip(np.diag(L @ V @ L.T), 0, None))
                lo = hi = None
                if z is not None:
                    lo, hi = est - z * se, est + z * se
            out[label] = (se, lo, hi)
        return out

    def _store_scale_group_thresholds(self):
        """self.scale_group_thresholds: each group's shared centred thresholds (groups x thresholds)."""
        if not getattr(self, "scale_groups", None):
            self.scale_group_thresholds = None
            return
        width = int(self.max_score_vector.max())
        rows = {}
        for g, items in self.scale_groups.items():
            thr = self.thresholds.loc[items[0]].dropna().to_numpy(float)
            row = np.full(width, np.nan)
            row[: len(thr)] = thr
            rows[g] = row
        tab = pd.DataFrame(rows).T
        tab.columns = range(1, width + 1)
        tab.index.name = "Scale group"
        self.scale_group_thresholds = tab

    def _calibrate_rcl(self):
        """'cp-full-rcl' (or 'cpat-rcl') thresholds from the PAIR estimates (_rcl.fit_pcm, with the ridge: RCL_RIDGE_RULE for
        'minimise_bias', RCL_RIDGE_GROUP_WIDTHS), centred to mean 0, with self.convergence; items without finite
        estimates are removed first (unused_categories='drop', or ridge=0), with a UserWarning.
        """
        mode = getattr(self, "_cml_unused", "drop")
        groups = getattr(self, "_scale_groups_request", None)
        dropped = self._cml_drop_items(
            self.max_score_vector.reindex(self.item_names).to_numpy(),
            keep_unused=mode == "ridge",
            screen=self._scale_group_screen(groups, mode == "drop") if groups else None,
        )
        names = list(self.item_names)
        if dropped:
            self.max_score_vector = self.max_score_vector.reindex(names)
        Ks = [int(k) for k in self.max_score_vector.to_numpy()]
        X = np.array(self.responses.loc[:, names], dtype=np.float64)
        b0 = np.concatenate(
            [
                self.thresholds_uncentred.loc[n].dropna().values.astype(float)
                for n in names
            ]
        )
        A = smooth = Pw = None
        self._group_empty = {}
        if groups:
            A = self._scale_group_design(
                names, Ks, self._apply_scale_groups(groups, dropped)
            )
            self._group_empty = self._scale_group_empty(names, Ks, X)
            smooth, Pw = self._scale_group_smoothing(names, Ks, X)
        self._scale_group_A = A
        fit = self._rcl_fit(
            X,
            Ks,
            b0,
            getattr(self, "_ridge_setting", 0.0),
            cpat=self.estimation == "cpat-rcl",
            A=A,
            smooth=smooth,
            Pw=Pw,
        )
        self._rcl_state = fit
        if self.estimation == "cpat-rcl":
            # CPAT compares threshold k of one item with thresholds k - 1, k and k + 1 of another only
            unmatched = [
                f"{n} threshold {k}"
                for i, (n, K) in enumerate(zip(names, Ks))
                for k in range(1, K + 1)
                if not any(k - 1 <= Kj for j, Kj in enumerate(Ks) if j != i)
            ]
            if unmatched:
                warnings.warn(
                    f"estimation='cpat-rcl': {', '.join(unmatched)} {'is' if len(unmatched) == 1 else 'are'} not "
                    f"in any of CPAT's patterns (they compare threshold k of one item only with thresholds k - 1, k and "
                    f"k + 1 of another, and no other item has those), so "
                    f"{'its estimate is' if len(unmatched) == 1 else 'their estimates are'} set by the ridge alone. "
                    f"Use estimation='cp-full-rcl', which compares every pair of thresholds.",
                    UserWarning,
                    stacklevel=3,
                )
        self.no_data_parameters = self._ungrouped_no_data_parameters(names, Ks, mode)
        self._cml_Pb = self._cml_penalty = None
        self._cml_marked, self.cml_unused_categories, self._cml_hessian = None, {}, None
        self.threshold_list = pd.Series(
            fit["b"],
            index=[f"{n}_{k}" for n, K in zip(names, Ks) for k in range(1, K + 1)],
        )
        self._store_thresholds(fit["b"])
        self._store_scale_group_thresholds()
        self.convergence = dict(
            iterations=fit["iterations"],
            converged=fit["converged"],
            solver="newton",
            log_likelihood=fit["ll"],
            dropped_items=dropped,
            ridge=self.ridge,
            ridge_group_widths=self.RCL_RIDGE_GROUP_WIDTHS if self.ridge > 0 else 0.0,
            penalised_log_likelihood=fit["objective"],
        )
        if not fit["converged"]:
            warnings.warn(
                f"The {self.estimation} calibration did not converge in {fit['iterations']} iterations; the "
                f"estimates may be unreliable (with ridge=0 they may not exist: use the default ridge).",
                UserWarning,
                stacklevel=3,
            )

    def _scale_group_empty(self, names, Ks, X):
        """'cp-full-rcl' with scale_groups: {group: its empty score categories} (no response to any of its items),
        with one UserWarning. The thresholds either side of an empty category are not identified separately; the
        thin-width ridge pulls the widths next to it towards the mean of the group's other widths, as in RSM, so
        one group of all items gives RSM's estimates."""
        pos = {n: i for i, n in enumerate(names)}
        out = {}
        for g, items in self.scale_groups.items():
            ii = [pos[n] for n in items]
            K = int(Ks[ii[0]])
            empty = _rcl.empty_categories(_rcl.category_counts(X[None][:, :, ii], K))
            if empty:
                out[g] = [int(c) for c in empty]
        if out:
            parts = []
            for g, cats in out.items():
                K = int(Ks[pos[self.scale_groups[g][0]]])
                thr = sorted({t for c in cats for t in (c, c + 1) if 1 <= t <= K})
                parts.append(
                    f"group {g!r}: categor{'ies' if len(cats) > 1 else 'y'} "
                    f"{', '.join(map(str, cats))} (thresholds {', '.join(map(str, thr))})"
                )
            warnings.warn(
                "scale_groups: score categories with no responses to any item of their group ("
                + "; ".join(parts)
                + "). The data cannot separate the thresholds either side of such a category; with "
                "estimation='cp-full-rcl' the category widths next to it are pulled towards the mean of the "
                "group's other widths by the thin-width ridge, which sets them. Collapse the category (rescore the "
                "group's items) if it is not a genuine response option.",
                UserWarning,
                stacklevel=4,
            )
        return out

    def _group_unused_ridge(self, names, Ks):
        """scale_groups with estimation='cml': RSM's unused-category width ridge (RSM.CML_WIDTH_RIDGE,
        _rcl.width_ridge_rows) on the shared widths of each group with a category none of its items use among the
        persons with a non-extreme total (self._group_unused, from the screen): penalty matrix on the stacked
        uncentred thresholds, or None if no group has one."""
        from raschpy.rsm import RSM

        unused = getattr(self, "_group_unused", None) or {}
        if not unused:
            return None
        off = np.concatenate([[0], np.cumsum(Ks)]).astype(int)
        pos = {n: i for i, n in enumerate(names)}
        P = np.zeros((off[-1], off[-1]))
        for g, cats in unused.items():
            i0 = pos[self.scale_groups[g][0]]
            K = int(Ks[i0])
            if K < 2:
                continue
            R = np.zeros(
                (K - 1, off[-1])
            )  # the group's widths D_k = b[i0, k + 1] - b[i0, k], shared by its items
            for k in range(K - 1):
                R[k, off[i0] + k + 1], R[k, off[i0] + k] = 1.0, -1.0
            rows, _ = _rcl.width_ridge_rows(K, cats, K - 1, slice(0, K - 1))
            M = rows @ R
            P += RSM.CML_WIDTH_RIDGE * M.T @ M
        return P

    def _ungrouped_positions(self, names):
        """Positions in names of the items in no scale group (all of them without scale_groups)."""
        member = {
            n
            for items in (getattr(self, "scale_groups", None) or {}).values()
            for n in items
        }
        return [i for i, n in enumerate(names) if n not in member]

    def _block_ridge(self, names, Ks, b0, setting, rcl):
        """(ridge weight, penalty matrix Pb on the stacked uncentred thresholds or None): PCM's ridge
        (_resolve_ridge, _ridge_penalty). With scale_groups, the ridge of a PCM of the items in no group (weight
        from their PAIR thresholds), placed at their thresholds; the groups are not penalised (weight 0 with no
        such item)."""
        Ks = [int(k) for k in Ks]
        b0 = np.asarray(b0, float)
        free = self._ungrouped_positions(names)
        gw = self.RCL_RIDGE_GROUP_WIDTHS if rcl else None
        two = self._two_categories_used(list(names))
        if len(free) == len(names):
            ridge = self._resolve_ridge(setting, b0, Ks, rcl=rcl)
            return ridge, (
                self._ridge_penalty(Ks, ridge, group_widths=gw, two_used=two)
                if ridge > 0
                else None
            )
        if not free:
            return 0.0, None
        off = np.concatenate([[0], np.cumsum(Ks)]).astype(int)
        pos = np.concatenate([np.arange(off[i], off[i + 1]) for i in free])
        Kf = [Ks[i] for i in free]
        ridge = self._resolve_ridge(setting, b0[pos], Kf, rcl=rcl)
        if ridge <= 0:
            return ridge, None
        Pb = np.zeros((off[-1], off[-1]))
        Pb[np.ix_(pos, pos)] = self._ridge_penalty(
            Kf,
            ridge,
            group_widths=gw,
            two_used=None if two is None else [two[i] for i in free],
        )
        return ridge, Pb

    def _scale_group_smoothing(self, names, Ks, X):
        """scale_groups with 'cp-full-rcl': RSM's regularisation within each group. Returns ((c_item, c_thr), Pw):
        (I, I) smoothing constants for _rcl.fit_pcm (calibrate()'s constant and threshold_constant; constant=None:
        RSM's rule from the persons responding to any of the group's items, its items and maximum score), zero for
        other item pairs; and Pw, the penalty matrix on the stacked uncentred thresholds of RSM's thin-width ridge
        (_rcl.width_ridges from the group's CPAT threshold patterns: a distance between adjacent thresholds with
        fewer than THIN_COUNT patterns is pulled towards the mean of the group's other distances), with one
        UserWarning naming those distances. Sets self.scale_group_constants."""
        from raschpy.rsm import RSM

        constant, threshold_constant = getattr(
            self, "_scale_group_constant_request", (None, None)
        )
        I = len(names)
        Ci, Ct = np.zeros((I, I)), np.zeros((I, I))
        off = np.concatenate([[0], np.cumsum(Ks)]).astype(int)
        Pw = np.zeros((off[-1], off[-1]))
        pos = {n: i for i, n in enumerate(names)}
        rows, thin = {}, []
        for g, items in self.scale_groups.items():
            ii = [pos[n] for n in items]
            K = int(Ks[ii[0]])
            counts = _rcl.pattern_counts(X[None][:, :, ii], K)
            rho = _rcl.width_ridges(counts[1], counts[2], K)
            if np.any(rho):
                # RSM's penalty sum_k rho_k (D_k - mean of the other widths)^2 = D' Q D on the group's widths
                # D_k = b[i, k + 1] - b[i, k], the same for each of its items (taken at the first); Pb holds twice Q
                R = np.zeros((K - 1, off[-1]))
                for k in range(K - 1):
                    R[k, off[ii[0]] + k + 1], R[k, off[ii[0]] + k] = 1.0, -1.0
                Pw += 2.0 * R.T @ _rcl.width_penalty_matrix(rho) @ R
                # a distance next to an empty category is described by the empty-category warning instead, as in RSM
                emp = {
                    j
                    for j in (getattr(self, "_group_empty", None) or {}).get(g, ())
                    if 0 < j < K
                }
                thin += [
                    f"group {g!r}: thresholds {k + 1} and {k + 2}"
                    for k in np.flatnonzero(rho)
                    if not emp & {k, k + 1, k + 2}
                ]
            if constant is None:
                n_g = int(self.responses[list(items)].notna().any(axis=1).sum())
                c_item = RSM._default_constant(n_g, len(ii), K)
            else:
                c_item = float(constant)
            if threshold_constant is not None:
                c_thr = float(threshold_constant)
            else:
                c_thr = 0.03 if constant is None else float(constant)
            Ci[np.ix_(ii, ii)], Ct[np.ix_(ii, ii)] = c_item / K, c_thr
            rows[g] = {"Item constant": c_item, "Threshold constant": c_thr}
        self.scale_group_constants = pd.DataFrame.from_dict(rows, orient="index")
        self.scale_group_constants.index.name = "Scale group"
        if thin:
            warnings.warn(
                f"scale_groups: the distance{'s' if len(thin) > 1 else ''} between "
                f"{'; '.join(thin)} {'are' if len(thin) > 1 else 'is'} poorly informed: "
                f"{'their' if len(thin) > 1 else 'its'} comparison patterns (k on two different items of the group, "
                f"or k-1 on one and k+1 on another) are observed fewer than {_rcl.THIN_COUNT} times in total, so, as "
                f"in RSM, {'they are' if len(thin) > 1 else 'it is'} pulled towards the mean of the group's other "
                f"distances. Treat these thresholds with caution. Options: collapse sparsely used categories, or "
                f"collect a larger or better-targeted sample.",
                UserWarning,
                stacklevel=4,
            )
        return (Ci, Ct), (Pw if np.any(Pw) else None)

    def _rcl_fit(self, X, Ks, b0, setting, cpat=False, A=None, smooth=None, Pw=None):
        """_rcl.fit_pcm with the 'cp-full-rcl' ridge for these data (CPAT's patterns with cpat=True, 'cpat-rcl');
        A: the design of grouped rating scales (_scale_group_design), None for free thresholds; smooth, Pw: the
        groups' smoothing constants and thin-width penalty (_scale_group_smoothing); sets self.ridge.
        """
        self.ridge, Pb = self._block_ridge(
            list(self.item_names), Ks, b0, setting, rcl=True
        )
        if Pw is not None:
            Pb = Pw if Pb is None else Pb + Pw
        return _rcl.fit_pcm(X, Ks, b0, Pb, cpat=cpat, A=A, smooth=smooth)

    def _rcl_covariance(self, small_sample=False):
        """(covariance, owner) of the 'cp-full-rcl' (or 'cpat-rcl') uncentred thresholds: the sandwich of the composite
        likelihood (_rcl.pcm_sandwich), with the ridge in its information. small_sample=True applies the
        Kauermann-Carroll correction to the scores (see _kc_scores())."""
        names = list(self.item_names)
        Ks = [int(k) for k in self.max_score_vector.reindex(names).to_numpy()]
        X = np.array(self.responses.loc[:, names], dtype=np.float64)
        st = self._rcl_state
        V = _rcl.pcm_sandwich(
            X,
            Ks,
            st["b"],
            st["info"],
            st["A"],
            st.get("cpat", False),
            small_sample=small_sample,
            kc_scores=self._kc_scores,
        )
        return V, np.repeat(np.arange(len(names)), Ks)

    def _calibrate_cml(self):
        """CML thresholds from the PAIR estimates (all uncentred thresholds centred to mean 0, as PAIR's), with
        self.convergence; the Hessian at the estimates is kept for std_errors() when Newton-Raphson computed
        it. Items whose CML estimates do not exist are removed first, with a UserWarning.
        """
        mode = getattr(self, "_cml_unused", "drop")
        groups = getattr(self, "_scale_groups_request", None)
        keep_unused = mode in ("null", "ridge")
        self._group_empty = {}
        dropped = self._cml_drop_items(
            self.max_score_vector.reindex(self.item_names).to_numpy(),
            keep_unused=keep_unused,
            screen=self._scale_group_screen(groups, mode == "drop") if groups else None,
        )
        names = list(self.item_names)
        if dropped:
            self.max_score_vector = self.max_score_vector.reindex(names)
        Ks = self.max_score_vector.to_numpy().astype(int)
        X = np.array(self.responses.loc[:, names], dtype=np.float64)
        b0 = np.concatenate(
            [
                self.thresholds_uncentred.loc[n].dropna().values.astype(float)
                for n in names
            ]
        )
        marks = None
        if mode == "null":
            marks = np.concatenate(
                [
                    _esf.unused_category_offset(K, self._cml_used[n])
                    for n, K in zip(names, Ks)
                ]
            )
        self._scale_group_A = None
        if groups:
            A = self._scale_group_design(
                names, list(Ks), self._apply_scale_groups(groups, dropped)
            )
            self._scale_group_A = A
            offset, start = None, b0 - b0.mean()
        elif marks is None or np.all(marks == 0):
            marks = None
            A = _rcl.zero_sum_basis(len(b0))
            offset, start = None, b0 - b0.mean()
        else:
            free = marks == 0
            A = np.zeros((len(b0), int(free.sum()) - 1))
            A[free] = _rcl.zero_sum_basis(int(free.sum()))
            offset = np.where(free, 0.0, marks)
            start = np.where(free, b0 - b0[free].mean(), marks)
        setting = getattr(self, "_ridge_setting", 0.0)
        if marks is None:
            self.ridge, self._cml_Pb = self._block_ridge(
                names, list(Ks), b0, setting, rcl=False
            )
        else:
            self.ridge = self._resolve_ridge(setting, b0, Ks)
            self._cml_Pb = (
                self._ridge_penalty(
                    Ks, self.ridge, marks, two_used=self._two_categories_used(names)
                )
                if self.ridge > 0
                else None
            )
        Pu = self._group_unused_ridge(names, list(Ks)) if groups else None
        if Pu is not None:
            self._cml_Pb = Pu if self._cml_Pb is None else self._cml_Pb + Pu
        if (self.ridge > 0 or Pu is not None) and marks is None:
            # start from the ridge 'cp-full-rcl' estimates: the same maximum, reached faster
            rcl_start = self._rcl_fit(
                X, list(Ks), b0, setting, A=self._scale_group_A, Pw=Pu
            )
            self.ridge = self._block_ridge(names, list(Ks), b0, setting, rcl=False)[0]
            if rcl_start["converged"]:
                start = rcl_start["b"] - rcl_start["b"].mean()
        self.no_data_parameters = self._ungrouped_no_data_parameters(
            names, list(Ks), mode
        )
        self._cml_penalty = None if self._cml_Pb is None else A.T @ self._cml_Pb @ A
        fit = _esf.fit_cml(
            X,
            A,
            start,
            list(Ks),
            fixed_hessian=getattr(self, "_cml_fixed_hessian", None),
            solver=getattr(self, "_cml_solver", None),
            offset=offset,
            penalty=self._cml_penalty,
        )
        self.threshold_list = pd.Series(
            fit["b"],
            index=[f"{n}_{k}" for n, K in zip(names, Ks) for k in range(1, K + 1)],
        )
        self._cml_marked = None
        self.cml_unused_categories = {}
        if marks is None:
            self._store_thresholds(fit["b"])
            self._store_scale_group_thresholds()
        else:
            self._store_marked_thresholds(fit["b"], names, Ks, A)
            self.threshold_list[:] = self._cml_marked
        self._cml_hessian = fit["hessian"]
        self.convergence = dict(
            iterations=fit["iterations"],
            converged=fit["converged"],
            solver=fit["solver"],
            log_likelihood=fit["ll"],
            dropped_items=dropped,
            hessians=fit["hessians"],
            ridge=self.ridge,
            ridge_group_widths=self.RIDGE_GROUP_WIDTHS if self.ridge > 0 else 0.0,
            penalised_log_likelihood=fit["objective"],
        )
        if (
            not fit["converged"]
            and marks is not None
            and self._null_steps_flat(X, fit["b"], names, Ks)
        ):
            warnings.warn(
                "calibrate(estimation='cml', unused_categories='null'): the CML estimates of the steps between the "
                "used score categories do not exist for these data. Where the fit stopped, the conditional "
                "likelihood no longer changes along some combination of the items' steps, so the thresholds next to "
                "the unused categories, and the item locations (the means of each item's thresholds), are not "
                "estimates. unused_categories='ridge' (the default) keeps them finite.",
                UserWarning,
                stacklevel=3,
            )
        elif not fit["converged"]:
            warnings.warn(
                f"CML calibration did not converge in {fit['iterations']} iterations "
                f"(solver {fit['solver']!r}, largest gradient {fit['max_gradient']:.2g}); the estimates may be "
                f"unreliable.",
                UserWarning,
                stacklevel=3,
            )

    def _null_steps_flat(self, X, b, names, Ks):
        """unused_categories='null': _esf.null_steps_flat for PCM, each item's finite thresholds its steps; the
        persons' origin moves every one of them by the number of categories it spans."""
        b = np.asarray(b, float)
        fin = np.flatnonzero(np.isfinite(b))
        J = np.zeros((len(b), len(fin)))
        J[fin, np.arange(len(fin))] = 1.0
        off = np.concatenate([[0], np.cumsum(Ks)]).astype(int)
        mult = np.concatenate(
            [
                self._location_multiplicity(b[off[i] : off[i + 1]])
                for i in range(len(Ks))
            ]
        )
        return _esf.null_steps_flat(X, b, list(Ks), J, mult[fin])

    # ridge='minimise_bias': log ridge = c0 + c1 log S + c2 log K (S the mean PAIR threshold range, K the
    # mean maximum score), clipped to RIDGE_RANGE; the weak group-width penalty's weight
    RIDGE_RULE = (0.8828262743192832, -0.6070506707789616, -0.38519426149693436)
    RIDGE_RANGE = (0.003, 4.0)
    RIDGE_GROUP_WIDTHS = 0.3
    # estimation='cp-full-rcl' (composite likelihood: weights on a larger scale)
    RCL_RIDGE_RULE = (2.841590172909094, -0.8081532175511899, -0.05115585604246829)
    RCL_RIDGE_RANGE = (0.03, 40.0)
    RCL_RIDGE_GROUP_WIDTHS = 3.0

    def _fixed_ridge(self):
        """For the group and subset refits of tests (global_fit(), dif_test()): the ridge weight of these
        CML estimates, fixed (the rule is not re-applied to each group); None otherwise.
        """
        if (
            getattr(self, "estimation", None) in ("cml", "cp-full-rcl", "cpat-rcl")
            and getattr(self, "ridge", None) is not None
        ):
            return float(self.ridge)
        return None

    @staticmethod
    def _check_ridge(ridge, estimation):
        """calibrate(ridge=): 'minimise_bias' (or 'minimize_bias') or a float >= 0; applies to
        estimation='cml' only (an explicit value is ignored otherwise, with a warning).
        """
        if isinstance(ridge, str):
            if ridge not in ("minimise_bias", "minimize_bias"):
                raise ValueError(
                    f"ridge must be 'minimise_bias' or a number >= 0, got {ridge!r}."
                )
            ridge = "minimise_bias"
        elif (
            isinstance(ridge, bool)
            or not isinstance(ridge, (int, float, np.number))
            or not ridge >= 0
        ):
            raise ValueError(
                f"ridge must be 'minimise_bias' or a number >= 0, got {ridge!r}."
            )
        else:
            ridge = float(ridge)
        if estimation == "pair" and ridge != "minimise_bias":
            warnings.warn(
                f"ridge={ridge!r} applies to estimation='cml', 'cp-full-rcl' and 'cpat-rcl' only and is ignored with "
                f"estimation={estimation!r}.",
                UserWarning,
                stacklevel=3,
            )
        return ridge

    def _resolve_ridge(self, setting, b0, Ks, rcl=False):
        """The ridge weight for this fit: setting as a number, or the 'minimise_bias' rule (RIDGE_RULE, or
        RCL_RIDGE_RULE for 'cp-full-rcl') from the PAIR thresholds b0 (stacked) and the maximum scores Ks.
        """
        if setting != "minimise_bias":
            return float(setting)
        off = np.concatenate([[0], np.cumsum(Ks)]).astype(int)
        S = float(np.mean([np.ptp(b0[off[i] : off[i + 1]]) for i in range(len(Ks))]))
        (c0, c1, c2), rng = (
            (self.RCL_RIDGE_RULE, self.RCL_RIDGE_RANGE)
            if rcl
            else (self.RIDGE_RULE, self.RIDGE_RANGE)
        )
        log_k = c0 + c1 * np.log(max(S, 1e-3)) + c2 * np.log(float(np.mean(Ks)))
        return float(np.exp(np.clip(log_k, *np.log(rng))))

    @classmethod
    def _ridge_penalty(cls, Ks, ridge, marks=None, group_widths=None, two_used=None):
        """
        Penalty matrix Pb (p, p) on the stacked uncentred thresholds b, penalty = b' Pb b / 2: ridge times
        the sum of squares of each item's centred thresholds minus the mean centred thresholds of the items
        with the same maximum score, plus RIDGE_GROUP_WIDTHS times the sum of squares of each such group's
        mean category widths minus the mean of those widths over all groups (group_widths, if given,
        replaces RIDGE_GROUP_WIDTHS). Both are unchanged by adding a constant to an item's thresholds. With unused-category markers (marks, unused_categories='null'),
        the items with a marker are left out of both. two_used (bool per item): for a group whose items all use
        only two score categories, its mean widths are pulled towards 0 instead (the likelihood pushes them all
        down, making the unused categories ever less likely, and pulling them towards the other widths would
        leave their common size free).
        """
        p = int(sum(Ks))
        off = np.concatenate([[0], np.cumsum(Ks)]).astype(int)
        clean = [
            marks is None or np.all(marks[off[i] : off[i + 1]] == 0)
            for i in range(len(Ks))
        ]
        rows, W, W0 = [], [], []
        for K in sorted(set(int(k) for k in Ks)):
            idx = [i for i, k in enumerate(Ks) if int(k) == K and clean[i]]
            if not idx:
                continue
            M = np.zeros((K, p))
            for i in idx:
                M[:, off[i] : off[i + 1]] += np.eye(K) / len(idx)
            if K > 1:
                (
                    W0 if two_used is not None and all(two_used[i] for i in idx) else W
                ).append(np.diff(M, axis=0))
            if len(idx) < 2:
                continue
            Ci = np.eye(K) - 1.0 / K
            for i in idx:
                R = -(Ci @ M)
                R[:, off[i] : off[i + 1]] += Ci
                rows.append(R)
        Pb = np.zeros((p, p))
        if rows:
            G = np.vstack(rows)
            Pb += ridge * G.T @ G
        gw = cls.RIDGE_GROUP_WIDTHS if group_widths is None else group_widths
        if W:
            Wm = np.vstack(W)
            Wm = Wm - Wm.mean(axis=0)
            Pb += gw * Wm.T @ Wm
        if W0:
            Wz = np.vstack(W0)
            Pb += gw * Wz.T @ Wz
        return Pb

    def _two_categories_used(self, names):
        """For the ridge: per item (names), True if the persons with a non-extreme total used only two of its score
        categories (self._cml_used, from the CML data check); None when that check has not run.
        """
        used = getattr(self, "_cml_used", None)
        if not used:
            return None
        return [bool(n in used and int(np.sum(used[n])) <= 2) for n in names]

    @classmethod
    def _category_widths(cls, thr):
        """Consecutive differences of an item's thresholds (array); after unused_categories='null', NaN for
        a width touching an unused category's threshold or one that holds a sum (not identified).
        """
        thr = np.asarray(thr, float)
        single = cls._location_multiplicity(thr) == 1
        with np.errstate(invalid="ignore"):
            w = np.diff(thr)
        return np.where(single[1:] & single[:-1], w, np.nan)

    @staticmethod
    def _location_multiplicity(b):
        """For an item's marked thresholds b (unused_categories='null'): how many thresholds each finite one
        stands for (1, or 1 + the run of unused categories just below it, whose thresholds it sums), 0 for
        the markers."""
        mult = np.zeros(len(b))
        run = 0
        for h, v in enumerate(b):
            if v == np.inf:
                run += 1
            elif np.isfinite(v):
                mult[h], run = 1 + run, 0
        return mult

    def _store_marked_thresholds(self, b, names, Ks, A):
        """
        unused_categories='null': store the CML thresholds b with the unused-category markers that
        _esf.log_category_weights reads: an unused category's threshold is inf and the next finite threshold
        holds the sum of the thresholds either side of it (the only combination the data identify); the
        thresholds below the lowest used category are -inf, and those above the highest used one inf. Each
        item's location is the mean of its thresholds between its lowest and highest used categories (a sum
        counting as the thresholds it stands for); thresholds are the uncentred thresholds minus the item's
        location (the same multiple of it for a sum), and the locations are centred to mean 0, as for the
        other estimates. self.cml_unused_categories lists each item's unused categories.
        """
        off = np.concatenate([[0], np.cumsum(Ks)])
        rows = [
            np.asarray(b[off[i] : off[i + 1]], float).copy() for i in range(len(names))
        ]
        mults = [self._location_multiplicity(r) for r in rows]
        loc = np.array([r[np.isfinite(r)].sum() / m.sum() for r, m in zip(rows, mults)])
        shift = (
            -loc.mean()
        )  # every threshold + shift: the locations centred, the likelihood unchanged
        rows = [np.where(np.isfinite(r), r + shift * m, r) for r, m in zip(rows, mults)]
        loc = loc + shift
        for n, used in ((n, self._cml_used[n]) for n in names):
            unused = [int(k) for k in np.flatnonzero(~used)]
            if unused:
                self.cml_unused_categories[n] = unused
        self._cml_marked, self._cml_A = np.concatenate(rows), A
        self._store_thresholds(self._cml_marked)
        self.items = pd.Series(loc, index=names)
        width = int(max(Ks))
        cen = {}
        for n, r, m, l in zip(names, rows, mults, loc):
            row = np.full(width, np.nan)
            row[: len(r)] = np.where(np.isfinite(r), r - m * l, r)
            cen[n] = row
        self.thresholds = pd.DataFrame(cen).T
        self.thresholds.columns = range(1, width + 1)

    def _cml_location_se(self):
        """unused_categories='null': standard errors of the item locations (as _store_marked_thresholds
        defines them) from the CML covariance (se_method)."""
        names = list(self.item_names)
        V, owner = self._cml_covariance()
        se = {}
        for i, n in enumerate(names):
            idx = np.flatnonzero(owner == i)
            mult = self._location_multiplicity(self._cml_marked[idx])
            a = np.where(mult > 0, 1.0 / mult.sum(), 0.0)
            se[n] = float(np.sqrt(max(a @ V[np.ix_(idx, idx)] @ a, 0.0)))
        return pd.Series(se)

    def _cml_covariance(self, sandwich=None, small_sample=False):
        """(covariance, owner) of the CML uncentred thresholds, stacked item by item, from the Hessian of the
        conditional log-likelihood, or the sandwich (sandwich=True; None follows se_method; small_sample=True:
        with the Kauermann-Carroll correction); owner[j] is the item index of threshold j (as
        _sandwich_covariance).
        """
        if sandwich is None:
            sandwich = getattr(self, "se_method", None) != "hessian"
        names = list(self.item_names)
        Ks = self.max_score_vector.reindex(names).to_numpy().astype(int)
        X = np.array(self.responses.loc[:, names], dtype=np.float64)
        if getattr(self, "_cml_marked", None) is not None:
            b, A = self._cml_marked, self._cml_A
        else:
            b = np.concatenate(
                [
                    self.thresholds_uncentred.loc[n].dropna().values.astype(float)
                    for n in names
                ]
            )
            A = self._cml_design(len(b))
        V = _esf.cml_covariance(
            X,
            A,
            b,
            list(Ks),
            hessian=getattr(self, "_cml_hessian", None),
            sandwich=sandwich,
            penalty=getattr(self, "_cml_penalty", None),
            small_sample=small_sample,
            kc_scores=self._kc_scores,
        )
        return V, np.repeat(np.arange(len(names)), Ks)

    def _threshold_covariance(self, small_sample=False):
        """(covariance, owner) of the uncentred thresholds for the analytic standard errors: CML's (Hessian or
        sandwich, per se_method), else the sandwich; small_sample=True applies the Kauermann-Carroll correction to
        a sandwich.
        """
        if getattr(self, "estimation", "pair") == "cml":
            return self._cml_covariance(small_sample=small_sample)
        if getattr(self, "estimation", "pair") in ("cp-full-rcl", "cpat-rcl"):
            return self._rcl_covariance(small_sample=small_sample)
        return self._sandwich_covariance(small_sample=small_sample)

    def _store_thresholds(self, threshold_vector):
        """Set items, thresholds_uncentred and thresholds from the stacked uncentred thresholds."""
        cum_scores = np.concatenate(([0], np.cumsum(self.max_score_vector.to_numpy())))
        threshold_vector_np = (
            threshold_vector.to_numpy()
            if hasattr(threshold_vector, "to_numpy")
            else np.array(threshold_vector)
        )
        item_threshold_arrays = np.split(threshold_vector_np, cum_scores[1:-1])

        items_dict = {}
        thresholds_uncentred_dict = {}
        thresholds_dict = {}

        for i, item in enumerate(self.responses.columns):
            uncentred = item_threshold_arrays[i]
            item_mean = np.mean(uncentred)
            thresholds_uncentred_dict[item] = pd.Series(uncentred)
            items_dict[item] = item_mean
            centered = uncentred - item_mean
            thresholds_dict[item] = centered

        self.items = pd.Series(items_dict)

        # Store as NaN-padded DataFrames (items × thresholds)
        self.thresholds_uncentred = pd.DataFrame(
            {
                item: pd.Series(thresholds_uncentred_dict[item])
                for item in self.responses.columns
            }
        ).T
        self.thresholds_uncentred.columns = range(
            1, self.thresholds_uncentred.shape[1] + 1
        )

        max_len = max(len(thresholds_dict[item]) for item in self.responses.columns)
        thr_rows = {}
        for item in self.responses.columns:
            arr = thresholds_dict[item]
            row = np.full(max_len, np.nan)
            row[: len(arr)] = arr
            thr_rows[item] = row
        self.thresholds = pd.DataFrame(thr_rows).T
        self.thresholds.columns = range(1, self.thresholds.shape[1] + 1)

    # ------------------------------------------------------------------
    # Anchor calibration
    # ------------------------------------------------------------------

    def _cml_anchor_design(self, fixed):
        """calibrate_anchor(fix_anchors=True): (X, A, offset, b0, Ks, decode) for the CML fit with the
        locations (means of the uncentred thresholds) of the items in fixed (name -> value) held at those
        values, their threshold shapes and every other item's thresholds estimated; decode(b) gives (item
        locations, uncentred thresholds as items x thresholds, the map from b to the item locations).
        """
        names = list(self.item_names)
        Ks = self.max_score_vector.reindex(names).to_numpy().astype(int)
        X = np.array(self.responses.loc[:, names], dtype=np.float64)
        p, I = int(Ks.sum()), len(names)
        off = np.concatenate([[0], np.cumsum(Ks)])
        if getattr(self, "scale_groups", None):
            return self._cml_anchor_design_grouped(fixed, names, Ks, X, off)
        c, cols, L = np.zeros(p), [], np.zeros((I, p))
        mults = []
        for i, (n, K) in enumerate(zip(names, Ks)):
            thr = self.thresholds_uncentred.loc[n].dropna().values.astype(float)
            mult = self._location_multiplicity(
                thr
            )  # all 1 unless unused_categories='null'
            mults.append(mult)
            free = np.flatnonzero(mult > 0)
            rows = off[i] + free
            c[off[i] : off[i + 1]] = np.where(
                mult > 0, 0.0, thr
            )  # unused-category markers
            block = np.zeros((p, len(free)))
            block[rows, np.arange(len(free))] = 1.0
            if n in fixed.index:
                c[rows] = fixed[n] * mult[free]
                block = (
                    block @ _rcl.zero_sum_basis(len(free))
                    if len(free) > 1
                    else block[:, :0]
                )
            cols.append(block)
            L[i, rows] = 1.0 / mult.sum()
        A = np.hstack(cols)
        b0 = np.concatenate(
            [
                np.where(
                    m > 0,
                    self.thresholds.loc[n].dropna().values.astype(float)
                    + m * float(self.anchor_items[n]),
                    self.thresholds_uncentred.loc[n].dropna().values.astype(float),
                )
                for n, m in zip(names, mults)
            ]
        )

        def decode(b):
            rows = {
                n: pd.Series(b[off[i] : off[i + 1]], index=range(1, K + 1))
                for i, (n, K) in enumerate(zip(names, Ks))
            }
            fin = np.where(np.isfinite(b), b, 0.0)  # markers have weight 0 in L
            return pd.Series(L @ fin, index=names), pd.DataFrame(rows).T, L

        return X, A, c, b0, list(Ks), decode

    def _rcl_anchor_ok(self):
        """fix_anchors=True with 'cp-full-rcl' or 'cpat-rcl' estimates (see Rasch._fit_fixed_anchor_rcl)."""
        return getattr(self, "estimation", None) in ("cp-full-rcl", "cpat-rcl")

    def _rcl_anchor_regularisation(self, names, Ks, X):
        """The penalty matrix, smoothing constants and pattern set of the object's 'cp-full-rcl' / 'cpat-rcl' fit,
        for the fit with the anchors fixed: PCM's ridge at the object's weight (with scale_groups on the items in no
        group), and with scale_groups each group's smoothing and thin-width penalty."""
        cpat = self.estimation == "cpat-rcl"
        smooth = Pw = None
        if getattr(self, "scale_groups", None):
            with warnings.catch_warnings():
                warnings.simplefilter(
                    "ignore"
                )  # the object's own fit has already reported on the data
                smooth, Pw = self._scale_group_smoothing(list(names), list(Ks), X)
        Pb = None
        if self.ridge:
            Pb = self._block_ridge(
                list(names),
                list(Ks),
                np.zeros(int(sum(Ks))),
                float(self.ridge),
                rcl=True,
            )[1]
        if Pw is not None:
            Pb = Pw if Pb is None else Pb + Pw
        return Pb, smooth, cpat

    def _cml_anchor_design_grouped(self, fixed, names, Ks, X, off):
        """_cml_anchor_design with scale_groups: b = A theta + c, the locations of the items in fixed held at
        their values (in c); free columns: a location for every other item, each group's shared threshold
        pattern and each ungrouped item's own pattern (orthonormalised; the anchors fix the origin).
        """
        p, I = int(off[-1]), len(names)
        member = {n: g for g, items in self.scale_groups.items() for n in items}
        c, L, cols = np.zeros(p), np.zeros((I, p)), []
        for i, n in enumerate(names):
            L[i, off[i] : off[i + 1]] = 1.0 / Ks[i]
            if n in fixed.index:
                c[off[i] : off[i + 1]] = fixed[n]
            else:
                v = np.zeros(p)
                v[off[i] : off[i + 1]] = 1.0
                cols.append(v)
        blocks = [
            [names.index(n) for n in items] for items in self.scale_groups.values()
        ]
        blocks += [[i] for i, n in enumerate(names) if n not in member]
        for ii in blocks:
            K = int(Ks[ii[0]])
            for k in range(K - 1):
                v = np.zeros(p)
                for i in ii:
                    v[off[i] + k], v[off[i] + K - 1] = 1.0, -1.0
                cols.append(v)
        A = np.array(cols).T
        U, sv, _ = np.linalg.svd(A, full_matrices=False)
        A = U[:, sv > 1e-9 * sv[0]]
        b0 = np.concatenate(
            [
                self.thresholds.loc[n].dropna().values.astype(float)
                + float(self.anchor_items[n])
                for n in names
            ]
        )

        def decode(b):
            rows = {
                n: pd.Series(b[off[i] : off[i + 1]], index=range(1, int(K) + 1))
                for i, (n, K) in enumerate(zip(names, Ks))
            }
            return pd.Series(L @ b, index=names), pd.DataFrame(rows).T, L

        return X, A, c, b0, [int(k) for k in Ks], decode

    def _anchor_width_wald(self, offsets_by_item):
        """
        Wald statistic W = d' V^+ d and its df q (the rank of V) for calibrate_anchor's threshold-structure tests:
        d the differences between this dataset's category widths of the items in offsets_by_item ({item: given
        offsets}) and the given offsets' widths, V their covariance matrix: for analytic standard errors,
        std_errors()' covariance (se_covariance), else from the bootstrap resamples, else the squared cat_width_se
        on the diagonal. Widths that are not identified
        (unused_categories='null') are left out.
        """
        items = list(offsets_by_item)
        Ks = [int(self.max_score_vector[it]) for it in items]
        est, giv = [], []
        for it, K in zip(items, Ks):
            thr = self.thresholds_uncentred.loc[it].values[:K].astype(float)
            est.append(self._category_widths(thr))
            giv.append(np.diff(np.asarray(offsets_by_item[it], float)))
        est, giv = np.concatenate(est), np.concatenate(giv)
        # widths = consecutive differences within each item's thresholds
        D = np.zeros((sum(K - 1 for K in Ks), sum(Ks)))
        r = c = 0
        for K in Ks:
            D[r : r + K - 1, c : c + K] = np.diff(np.eye(K), axis=0)
            r, c = r + K - 1, c + K
        V = None
        if (
            getattr(self, "se_method", None) in ("sandwich", "hessian")
            and getattr(self, "se_covariance", None) is not None
        ):
            Vt = self.se_covariance
            labels = [(it, k) for it, K in zip(items, Ks) for k in range(1, K + 1)]
            V = D @ Vt.loc[labels, labels].to_numpy(float) @ D.T
        elif getattr(self, "bootstrap_sample_thresholds", None):
            X = np.array(
                [
                    np.concatenate(
                        [
                            np.diff(S.loc[it].values[:K].astype(float))
                            for it, K in zip(items, Ks)
                        ]
                    )
                    for S in self.bootstrap_sample_thresholds.values()
                ]
            )
            X = X[:, np.isfinite(est)]
            X = X[np.isfinite(X).all(1)]
            if len(X) >= 3:
                V = np.full((len(est), len(est)), np.nan)
                ok = np.isfinite(est)
                V[np.ix_(ok, ok)] = np.atleast_2d(np.cov(X.T))
        if V is None:
            se = np.concatenate(
                [
                    self.cat_width_se[it].to_numpy(float)[: K - 1]
                    for it, K in zip(items, Ks)
                ]
            )
            V = np.diag(se**2)
        ok = np.isfinite(est) & np.isfinite(np.diag(V))
        d, V = (est - giv)[ok], V[np.ix_(ok, ok)]
        if not len(d):
            return 0.0, 0
        ev, Q = np.linalg.eigh((V + V.T) / 2)
        keep = ev > 1e-10 * max(ev.max(), 1e-300)
        return float(((Q[:, keep].T @ d) ** 2 / ev[keep]).sum()), int(keep.sum())

    @_progress.with_progress
    def calibrate_anchor(
        self,
        anchors,
        calibrate=False,
        selection_method="robust_z",
        corr_tol=0.95,
        sd_ratio_tol=1.1,
        min_anchors=6,
        wald_alpha=0.05,
        no_of_samples=500,
        adj=None,
        overwrite_anchors="none",
        plot=True,
        plot_kwargs=None,
        anchor_thresholds=None,
        threshold_check="both",
        alpha=0.05,
        correction="bh",
        warm_corr=None,
        tolerance=None,
        max_iters=None,
        ext_score_adjustment=None,
        constant=None,
        method="log-lik",
        matrix_power=None,
        log_lik_tol=0.000001,
        seed=None,
        fix_anchors=None,
    ):
        """
        Anchor item location estimates onto externally-supplied values.

        Supports item banking: calibrates this dataset's item
        locations as usual, then shifts the item-location scale by a
        translation constant so that a subset of common ("anchor") items
        line up with externally-supplied reference locations (e.g. from
        a bank of previously-calibrated items). This is a translation only
        (PCM item discrimination is fixed at 1 across items), exactly as
        in SLM/RSM.

        Each item's centred threshold offsets (self.thresholds) are
        left untouched by anchoring itself — unlike RSM, PCM has no single
        shared threshold vector to speak of in the first place: every item
        already has its own category structure. Translating item
        location doesn't need to touch it either way.

        Optionally (anchor_thresholds=, threshold_check='both' by default),
        if you also have externally-supplied reference threshold structures
        for some of the anchor items (e.g. the bank's per-item category
        structure — not every bank publishes this, so anchor_thresholds
        need not cover every anchor item), this checks whether they're
        actually compatible with this dataset via Wald tests of the
        category widths (consecutive threshold differences, so the
        centring of the given offsets does not matter): W = d' V^+ d, d the
        differences between this dataset's widths and the given ones, V
        their covariance matrix (std_errors()' analytic covariance: the
        sandwich with its se_correction, Kauermann-Carroll by default, or
        CML's; else from the bootstrap resamples; std_errors() is
        auto-triggered if not already computed), referred
        to the F reference of Hotelling's T^2 on
        persons - 1 (F = W (n - q) / (q (n - 1)) on (q, n - q), q the
        number of widths tested, n the persons). The given offsets are
        fixed. Because PCM thresholds are inherently per-item, this can be
        run per item (threshold_check='per_item', one test per supplied
        item, BH/Bonferroni-corrected for multiple comparisons), as a
        single combined test across every supplied item at once
        (threshold_check='aggregate'), both (default), or skipped entirely
        (threshold_check='none').

        By default (selection_method='robust_z'), the translation constant
        is computed via _robust_anchor_selection() (Iglewicz & Hoaglin
        modified z-score against the anchor set's median/MAD), which
        iteratively excludes anchor items whose calibrated value has
        drifted too far from its supplied reference value, so a handful of
        stale or misbehaving anchor items cannot distort the shift applied
        to the rest of the scale. selection_method='wald' is an
        alternative using a formal significance test instead of a
        descriptive-statistics trim (see _wald_anchor_selection). Set
        selection_method='none' for a plain mean shift over all supplied
        anchors, no trimming.

        Parameters
        ----------
        anchors : dict or pandas.Series
            Externally-supplied reference locations, keyed/indexed by
            item name. Only items also present in this dataset are used.
        calibrate : bool, default False
            If True, (re-)runs calibrate() before anchoring, with the
            estimation method and solver of the latest calibration. If
            False, calibrate() is still auto-triggered if self.items does
            not yet exist.
        selection_method : {'robust_z', 'wald', 'none'}, default 'robust_z'
            'robust_z': _robust_anchor_selection() — Iglewicz & Hoaglin
            modified z-score / MAD-based iterative trim (corr_tol,
            sd_ratio_tol, min_anchors).
            'wald': _wald_anchor_selection() — a genuine significance test
            per anchor item (t = (anchor - (observed + tc)) / SE, tc
            precision-weighted, sequential exclusion) rather than a
            descriptive-statistics trim. The anchor values are fixed, so
            SE is that of the item's deviation from tc in this
            calibration (its covariance matrix, the item's own share of
            tc removed), and t is referred to a t-distribution on
            persons - 1 degrees of freedom. Needs item SEs — auto-
            triggers std_errors() if not already computed. Uses wald_alpha
            and min_anchors, not corr_tol/sd_ratio_tol.
            'none': plain mean shift over every supplied anchor, no
            trimming at all.
        corr_tol : float, default 0.95
            Passed to _robust_anchor_selection() (selection_method=
            'robust_z' only).
        sd_ratio_tol : float, default 1.1
            Passed to _robust_anchor_selection() (selection_method=
            'robust_z' only).
        min_anchors : int, default 6
            Floor on surviving anchor items — passed to whichever
            selection method is active ('robust_z' or 'wald').
        wald_alpha : float, default 0.05
            Significance level for each anchor item's Wald test
            (selection_method='wald' only).
        no_of_samples : int, default 500
            Bootstrap samples for std_errors() if it bootstraps; only if item SEs
            aren't already computed (selection_method='wald' only).
        seed : int or None, default None
            Seed passed through to the internal std_errors() call (only
            used if item SEs aren't already computed). None draws fresh
            entropy each call.
        adj : float or None, default None
            If provided, this translation constant is applied directly and
            the selection step is skipped entirely. Intended for reuse
            across bootstrap resamples, where recomputing anchor selection
            on every resample would otherwise inflate standard errors with
            anchor-item sampling variance.
        overwrite_anchors : 'none', 'rejected', or 'all', default 'none'
            Controls what anchor_items holds for the anchor items
            themselves (any item present in both anchors and this
            dataset), as opposed to non-anchor items, which always get
            the shifted (calibrated + translation constant) value.
            'none' (default): every anchor item keeps exactly its
            externally-supplied value from anchors, unchanged.
            'rejected': anchors kept by selection still keep their exact
            supplied value, but anchors rejected as outliers instead
            receive their shifted, freshly-calibrated value. Requires
            selection_method in ('robust_z', 'wald') and no adj override;
            otherwise falls back to 'none' with a warning.
            'all': every anchor item receives its shifted value like
            any other item, overwriting the supplied anchor value with
            what this dataset actually observed.
        plot : bool, default True
            If True and selection_method in ('robust_z', 'wald') (so a
            selection table exists), calls plot_anchor_selection()
            automatically at the end. Has no effect when
            selection_method='none' or adj is supplied directly.
        plot_kwargs : dict or None, default None
            Extra keyword arguments forwarded to plot_anchor_selection()
            when plot=True (e.g. filename, xmin/xmax, title).
        anchor_thresholds : dict or None, default None
            {item_name: array-like} of externally-supplied reference
            threshold offsets (same length/shape as self.thresholds.loc
            [item].dropna() — i.e. that item's centred category-
            structure shape, not an absolute/uncentred value). Only items
            present in this dict are checked; need not cover every anchor
            item. If None, the threshold-structure check is skipped
            entirely regardless of threshold_check. With scale_groups, an
            item in a group is tested against the group's shared widths, so
            items of one group supplied together are tested on those widths
            once (the aggregate test counts them once in its df), and a
            difference between the offsets supplied for two items of one
            group cannot be detected: the fit makes their widths equal.
            Supply one item per group, or check that the reference
            structures of a group's items agree.
        threshold_check : {'per_item', 'aggregate', 'both', 'none'}, default 'both'
            'per_item': one Wald test per item in anchor_thresholds (df =
            that item's number of widths, max_score - 1), correction-
            adjusted.
            'aggregate': one Wald test of every supplied item's widths at
            once (df = the number of distinct widths tested: the total, or
            with scale_groups each group's shared widths once), no multiple-comparison
            correction needed since it's a single test.
            'both': runs both (default) — the per-item table for
            localisation, the aggregate test for an overall answer.
            'none': skips the threshold-structure check entirely, even if
            anchor_thresholds is supplied.
        alpha : float, default 0.05
            Significance level for the threshold-structure tests (compared
            against the corrected p-value for per-item tests, raw p for
            the aggregate test).
        correction : {'bh', 'bonferroni', None}, default 'bh'
            Multiple-comparison correction across the per-item tests only
            (mirrors dif_test's convention elsewhere in the package). None
            uses raw p-values, uncorrected. Ignored for the aggregate test.
        warm_corr, tolerance, max_iters, ext_score_adjustment : None
            Deprecated and unused (FutureWarning if given; to be removed
            in a future version): person-estimation settings of the
            previous likelihood-ratio tests, which the Wald tests above
            replace.
        constant, method, matrix_power, log_lik_tol : floats
            Calibration kwargs, used only if calibrate is triggered, or if
            standard errors need to be computed for the anchor selection
            or the threshold-structure tests.

        fix_anchors : bool or None, default None
            If True, fits CML with the anchor items' locations (the means of
            their uncentred thresholds) held at their supplied values, their
            threshold shapes estimated, and every other item estimated given
            them; anchor_items then holds those estimates, so the other
            items take up the spacing of the supplied anchors, not only
            their mean. The anchors held fixed are those that keep their
            supplied values under overwrite_anchors (with 'all', none are,
            and anchor_items is the translation). Anchor selection
            (selection_method) runs first, on the CML estimates without
            anchors. If False, anchor_items is the translation (calibrated +
            translation constant). None (default): True for CML
            estimates and for the composite fits below where available, else
            False; True with other
            estimation methods raises a ValueError.
            With 'cp-full-rcl' or 'cpat-rcl' estimates, fix_anchors=True instead holds the anchors fixed
            in the object's pairwise conditional (composite) likelihood fit,
            with its own smoothing and penalties (anchor_rcl). With scale_groups, the
            items in a group keep their shared threshold pattern (one group
            of all items gives RSM's fit), and calibrate=True recalibrates
            with the object's own settings, scale groups included.

        Attributes set
        --------------
        anchor_items : pandas.Series
            Item locations on the anchor scale: shifted by the translation constant, or
            from the CML fit with the anchors fixed (fix_anchors=True).
        anchor_cml : types.SimpleNamespace or None
            fix_anchors=True only (else None): the CML fit with the anchors
            fixed -- fixed_items, items, item_se (from the Hessian; 0 for
            the fixed items), thresholds (the uncentred thresholds, items x
            thresholds), log_likelihood and convergence. anchor_summary then
            also reports 'Anchors fixed (CML)'.
        anchor_rcl : types.SimpleNamespace or None
            fix_anchors=True with pairwise conditional likelihood estimates
            (else None): the composite fit with the anchors fixed --
            fixed_items, items, item_se (sandwich; 0 for the fixed items),
            thresholds, composite_log_likelihood and convergence. anchor_summary
            then also reports 'Anchors fixed (RCL)'.
        anchor_item_names : pandas.Index
            Names of the items supplied as anchors.
        anchor_adj : float
            The translation constant actually applied.
        anchor_selection : pandas.DataFrame or None
            Per-item diagnostics from whichever selection method was used
            — Anchor, Observed, Deviation, Robust z, Selected
            ('robust_z'), or Anchor, Observed, SE, Deviation,
            SE (deviation), t, df, p, Selected ('wald'); a dropped item's
            Deviation to p are from the step at which it was dropped. None
            if selection_method='none' or adj was supplied directly.
        anchor_selected_items, anchor_dropped_items : pandas.Index or None
            Items retained / excluded as outliers. None if
            selection_method='none' or adj was supplied directly.
        anchor_original_corr, anchor_original_sd_ratio : float or None
            Correlation / SD ratio before trimming. None if
            selection_method='none' or adj was supplied directly.
        anchor_corr, anchor_sd_ratio : float or None
            Correlation / SD ratio after trimming. None if
            selection_method='none' or adj was supplied directly.
        anchor_summary : pandas.Series
            One-line summary: anchors supplied/common/selected/dropped,
            correlation and SD ratio before/after trimming, and the
            translation constant applied.
        anchor_plot : matplotlib.figure.Figure or None
            The figure from the auto-triggered plot_anchor_selection()
            call. None if plot=False, selection_method='none', or adj was
            supplied directly.
        anchor_threshold_test : pandas.DataFrame or None
            Per-item Wald test table (W, df, F, denominator df, p,
            p_corrected, Flagged), indexed by item. None if
            anchor_thresholds not supplied, threshold_check='none', or
            threshold_check='aggregate' only.
        anchor_threshold_test_aggregate : pandas.Series or None
            Combined Wald test across every item in anchor_thresholds at
            once (W, df, F, denominator df, p, Flagged). None if
            anchor_thresholds not supplied, threshold_check='none', or
            threshold_check='per_item' only.
        calibrate_anchor_runs : dict
            Every call's results above, keyed by tuple(sorted(anchors.
            items())), so results from an earlier anchors call survive a
            later call with a different anchor set instead of being
            overwritten.
        """
        if overwrite_anchors not in ("none", "rejected", "all"):
            raise ValueError("overwrite_anchors must be 'none', 'rejected', or 'all'")
        if threshold_check not in ("per_item", "aggregate", "both", "none"):
            raise ValueError(
                "threshold_check must be 'per_item', 'aggregate', 'both', or 'none'"
            )
        if correction not in ("bh", "bonferroni", None):
            raise ValueError("correction must be 'bh', 'bonferroni', or None")
        if selection_method not in ("robust_z", "wald", "none"):
            raise ValueError("selection_method must be 'robust_z', 'wald', or 'none'")

        if not isinstance(anchors, pd.Series):
            anchors = pd.Series(anchors)

        if calibrate and getattr(self, "scale_groups", None):
            # a grouped fit: recalibrate with its own settings (scale groups, constants, ridge)
            self.calibrate(**self._calibration_kw(constant=constant))
        elif calibrate or not hasattr(self, "items"):
            self.calibrate(
                constant=constant,
                method=method,
                matrix_power=matrix_power,
                log_lik_tol=log_lik_tol,
                estimation=getattr(self, "estimation", "pair"),
                solver=getattr(self, "_cml_solver", None),
            )

        fix = self._resolve_fix_anchors(fix_anchors)

        self._calibrate_anchor_core(
            anchors,
            selection_method,
            corr_tol,
            sd_ratio_tol,
            min_anchors,
            wald_alpha,
            no_of_samples,
            adj,
            overwrite_anchors,
            plot,
            plot_kwargs,
            seed,
            std_errors_kwargs=dict(
                constant=constant,
                method=method,
                matrix_power=matrix_power,
                log_lik_tol=log_lik_tol,
            ),
        )
        if fix:
            self._fit_fixed_anchor(anchors)
        else:
            self.anchor_cml = None
            self.anchor_rcl = None

        if threshold_check != "none" and anchor_thresholds:
            for item, offsets in anchor_thresholds.items():
                expected_len = int(self.max_score_vector[item])
                if len(offsets) != expected_len:
                    raise ValueError(
                        f"anchor_thresholds[{item!r}] has length "
                        f"{len(offsets)}, expected {expected_len} "
                        f"(this item's max_score)."
                    )

            unused = [
                k
                for k, v in dict(
                    warm_corr=warm_corr,
                    tolerance=tolerance,
                    max_iters=max_iters,
                    ext_score_adjustment=ext_score_adjustment,
                ).items()
                if v is not None
            ]
            if unused:
                warnings.warn(
                    f"calibrate_anchor({', '.join(unused)}=...) is deprecated and has no effect: these set the "
                    "person estimation of the previous likelihood-ratio tests of anchor_thresholds, which Wald tests "
                    "of the category widths replace (the likelihood-ratio tests' rejection rates rose with the "
                    "sample size). The argument(s) will be removed in a future version.",
                    FutureWarning,
                    stacklevel=2,
                )
            if not hasattr(self, "cat_width_se"):
                self.std_errors(
                    no_of_samples=no_of_samples,
                    constant=constant,
                    method=method,
                    matrix_power=matrix_power,
                    log_lik_tol=log_lik_tol,
                    seed=seed,
                )
            n_persons = int(self.no_of_persons)

            def _width_test(items):
                W, q = self._anchor_width_wald(
                    {it: anchor_thresholds[it] for it in items}
                )
                F = (
                    W * (n_persons - q) / (q * (n_persons - 1))
                    if q and n_persons > q
                    else np.nan
                )
                p = _f_reference(W, q, n_persons) if q else 1.0
                return {
                    "W": W,
                    "df": q,
                    "F": F,
                    "denominator df": n_persons - q,
                    "p": p,
                }

            if threshold_check in ("per_item", "both"):
                table = pd.DataFrame(
                    {item: _width_test([item]) for item in anchor_thresholds}
                ).T
                table["df"] = table["df"].astype(int)
                if correction == "bh":
                    table["p_corrected"] = self._bh_correction(table["p"])
                elif correction == "bonferroni":
                    table["p_corrected"] = (table["p"] * len(table)).clip(upper=1)
                p_col = "p_corrected" if correction else "p"
                table["Flagged"] = table[p_col] <= alpha
                self.anchor_threshold_test = table

                if table["Flagged"].any():
                    warnings.warn(
                        "anchor_thresholds differs substantially from this "
                        "dataset's estimated category widths for "
                        f"{list(table.index[table['Flagged']])} (per-item Wald "
                        "test; see anchor_threshold_test). The rating-scale "
                        "category structure may not actually be shared with "
                        "the anchor source for these items — translation-"
                        "only equating via anchor_items assumes it is.",
                        UserWarning,
                        stacklevel=2,
                    )
            else:
                self.anchor_threshold_test = None

            if threshold_check in ("aggregate", "both"):
                agg = _width_test(list(anchor_thresholds))
                flagged_agg = agg["p"] <= alpha
                self.anchor_threshold_test_aggregate = pd.Series(
                    dict(agg, Flagged=flagged_agg),
                    name="Anchor threshold structure test (aggregate)",
                )
                if flagged_agg:
                    warnings.warn(
                        "anchor_thresholds differs substantially from this "
                        "dataset's estimated category widths, "
                        "combined across all supplied items (aggregate Wald "
                        "test; see anchor_threshold_test_aggregate). The "
                        "rating-scale category structure may not actually "
                        "be shared with the anchor source — translation-"
                        "only equating via anchor_items assumes it is.",
                        UserWarning,
                        stacklevel=2,
                    )
            else:
                self.anchor_threshold_test_aggregate = None
        else:
            self.anchor_threshold_test = None
            self.anchor_threshold_test_aggregate = None

        self._snapshot_calibrate_anchor_run(
            anchors,
            extra=dict(
                anchor_threshold_test=self.anchor_threshold_test,
                anchor_threshold_test_aggregate=self.anchor_threshold_test_aggregate,
            ),
        )

    def _threshold_structure_ll(
        self,
        thresholds_uncentred,
        warm_corr=True,
        tolerance=0.00001,
        max_iters=100,
        ext_score_adjustment=0.5,
    ):
        """
        Log-likelihood of this dataset's responses using a candidate
        uncentred (absolute) threshold table, with person locations re-estimated
        under that specific parameter set.

        Used by calibrate_anchor's threshold_check diagnostic to compare
        candidate threshold structures on a fair footing — person locations can't
        be reused across candidates since they depend on the threshold
        table too. Uses a scratch PCM instance (same convention as
        std_errors' bootstrap and andersen_lr_test's group refits) so
        self's calibration state is never touched.
        """
        probe = PCM(self.responses, self.max_score_vector)
        probe.thresholds_uncentred = thresholds_uncentred
        probe.person_estimates(
            warm_corr=warm_corr,
            tolerance=tolerance,
            max_iters=max_iters,
            ext_score_adjustment=ext_score_adjustment,
        )
        return probe._log_likelihood()

    # ------------------------------------------------------------------
    # Standard errors (bootstrap)
    # ------------------------------------------------------------------

    def _sandwich_covariance(self, small_sample=False):
        """
        Sandwich covariance of the uncentred thresholds (cells in
        _build_pairwise_matrix() order) for the Bradley-Terry estimating
        equations of PAIR: person n contributes a 'win' for cell (i, k) over
        cell (j, m) when scoring k on item i and m - 1 on item j (i != j),
        and the strength of cell (i, k) is minus its uncentred threshold.
        Persons are the independent units; the bread's one-dimensional null
        space (location origin) is handled with a pseudo-inverse.
        small_sample=True applies the Kauermann-Carroll correction to the
        scores (see _kc_scores()).
        """
        x = self.responses.to_numpy(dtype=float)
        rows, cols, deltas = [], [], []
        for i, item in enumerate(self.item_names):
            max_k = int(self.max_score_vector[item])
            onehot = np.zeros((x.shape[0], max_k + 1))
            valid = ~np.isnan(x[:, i])
            onehot[valid, x[valid, i].astype(int)] = 1.0
            rows.append(onehot[:, 1:])
            cols.append(onehot[:, :max_k])
            deltas.append(
                self.thresholds_uncentred.loc[item].dropna().values.astype(float)
            )
        R, C = np.hstack(rows), np.hstack(cols)
        b = -np.concatenate(deltas)
        owner = np.repeat(
            np.arange(len(self.item_names)),
            [int(self.max_score_vector[it]) for it in self.item_names],
        )
        mask = (owner[:, None] != owner[None, :]).astype(float)
        with np.errstate(over="ignore"):
            pi = 1.0 / (1.0 + np.exp(-(b[:, None] - b[None, :])))
        Pm = pi * mask
        psi = R * (C @ mask.T) - R * (C @ Pm.T) - C * (R @ Pm.T)
        wins = R.T @ C
        w = (wins + wins.T) * mask * pi * (1 - pi)
        L = np.diag(w.sum(axis=1)) - w
        Lp = self._origin_pinv(L)
        if small_sample:
            v = mask * pi * (1 - pi)
            psi = self._kc_scores(
                psi, lambda sl: self._bt_person_curvature([(R[sl], C[sl])], v), Lp
            )
        return Lp @ (psi.T @ psi) @ Lp, owner

    def _central_covariance(self):
        """Sandwich covariance of the central item locations (each the mean of
        its item's uncentred thresholds), from self.se_covariance."""
        V = self.se_covariance.values
        names = list(self.item_names)
        owner = np.repeat(
            np.arange(len(names)), [int(self.max_score_vector[it]) for it in names]
        )
        A = np.zeros((len(names), V.shape[0]))
        for i in range(len(names)):
            idx = np.flatnonzero(owner == i)
            A[i, idx] = 1.0 / len(idx)
        return pd.DataFrame(A @ V @ A.T, index=names, columns=names)

    def _analytic_ses(self, V, owner):
        """Threshold, category-width and central-location standard errors from the uncentred thresholds' covariance V
        (owner: each row's item): ({item: threshold SEs}, {item: width SEs (Series from 1)}, {item: central SE}).
        """
        thr_ses, cw_ses, c_ses = {}, {}, {}
        for i, item in enumerate(self.item_names):
            idx = np.flatnonzero(owner == i)
            Vi = V[np.ix_(idx, idx)]
            K = len(idx)
            thr = self.thresholds_uncentred.loc[item].dropna().values.astype(float)
            thr_se = np.sqrt(np.clip(np.diag(Vi), 0, None))
            mult = self._location_multiplicity(
                thr
            )  # all 1 unless unused_categories='null'
            a = np.where(
                mult > 0, 1.0 / mult.sum(), 0.0
            )  # central location = mean threshold
            c_ses[item] = float(np.sqrt(max(a @ Vi @ a, 0.0)))
            if K > 1:
                Dm = np.diff(np.eye(K), axis=0)  # widths = consecutive differences
                cw_se = np.sqrt(np.clip(np.diag(Dm @ Vi @ Dm.T), 0, None))
                cw_se = np.where(np.isfinite(self._category_widths(thr)), cw_se, np.nan)
            else:
                cw_se = np.zeros(1)
            thr_ses[item] = np.where(mult == 1, thr_se, np.nan)
            cw_ses[item] = pd.Series(cw_se, index=range(1, len(cw_se) + 1))
        return thr_ses, cw_ses, c_ses

    def _sandwich_std_errors(self, interval):
        """Set the std_errors() attributes from the analytic covariance (sandwich, with self.se_correction, or
        CML's)."""
        V, owner = self._threshold_covariance(
            small_sample=getattr(self, "se_correction", None) is not None
        )
        names = list(self.item_names)
        labels = [
            (it, k)
            for it in names
            for k in range(1, int(self.max_score_vector[it]) + 1)
        ]
        self.se_covariance = pd.DataFrame(
            V,
            index=pd.MultiIndex.from_tuples(labels),
            columns=pd.MultiIndex.from_tuples(labels),
        )
        z = self._se_quantile(interval)
        self.threshold_se, self.cat_width_se, central_se = self._analytic_ses(V, owner)
        lows = {"thr": {}, "cw": {}, "c": {}}
        highs = {"thr": {}, "cw": {}, "c": {}}
        for item in names:
            if z is None:
                break
            thr = self.thresholds_uncentred.loc[item].dropna().values.astype(float)
            thr_se, c_se = self.threshold_se[item], central_se[item]
            cw_se = self.cat_width_se[item].to_numpy(float)
            widths = self._category_widths(thr) if len(thr) > 1 else np.zeros(1)
            lows["thr"][item], highs["thr"][item] = (
                thr - z * thr_se,
                thr + z * thr_se,
            )
            lows["cw"][item], highs["cw"][item] = (
                widths - z * cw_se,
                widths + z * cw_se,
            )
            lows["c"][item] = self.items[item] - z * c_se
            highs["c"][item] = self.items[item] + z * c_se
        self.item_se = pd.Series(central_se)
        self.central_bootstrap = self.threshold_bootstrap = self.cat_width_bootstrap = (
            None
        )
        self.bootstrap_sample_thresholds = None
        if z is not None:
            self.threshold_low, self.threshold_high = lows["thr"], highs["thr"]
            self.cat_width_low, self.cat_width_high = lows["cw"], highs["cw"]
            self.central_low, self.central_high = pd.Series(lows["c"]), pd.Series(
                highs["c"]
            )
        else:
            self.threshold_low = self.threshold_high = None
            self.cat_width_low = self.cat_width_high = None
            self.central_low = self.central_high = None
        self._se_interval = interval

    @_progress.with_progress
    def std_errors(
        self,
        interval=None,
        constant=None,
        method=None,
        matrix_power=None,
        log_lik_tol=None,
        no_of_samples=500,
        seed=None,
        se_method=None,
        no_data_se="posterior",
        se_correction="kauermann-carroll",
    ):
        """
        Estimate standard errors for thresholds, category widths and central
        item locations.

        se_method='sandwich' computes analytic standard errors: a sandwich
        (robust) covariance for the Bradley-Terry estimating equations of
        PAIR on the item-category pairwise matrix (each cell's strength is
        minus its uncentred threshold), with persons as the independent
        units. Central locations, centred thresholds and category widths
        are linear functions of the uncentred thresholds, so their
        covariances follow exactly. It costs about one calibration.

        se_method='bootstrap' draws no_of_samples bootstrap resamples of
        person-level response data, calibrates each resample, and computes
        the standard deviation of the estimates across samples.

        se_method=None (default) uses the sandwich of the conditional
        likelihood for estimates from estimation='cml'. Otherwise it uses the sandwich unless the estimates are
        from method='cos', 'ls' or 'evm' (the sandwich is the covariance of
        the Bradley-Terry estimating equations, which only 'log-lik' solves;
        an explicit se_method='sandwich' with those raises a ValueError) or
        some item has a score category that nobody used (its adjacent
        thresholds are then set by the smoothing constant, which the
        sandwich does not model, and a UserWarning says so), in which case
        it uses the bootstrap. self.se_method records the method used.

        Parameters
        ----------
        interval : float or None, default None
            Confidence interval width (e.g. 0.95). If None, only SEs computed.
        constant, method, matrix_power, log_lik_tol : default None
            Passed to calibrate() for each bootstrap resample (and for the
            point estimates if not yet calibrated). None uses the value of
            the object's last calibrate() call, or calibrate()'s default.
        no_of_samples : int, default 500
            Number of bootstrap resamples.
        seed : int or None, default None
            Seed for the bootstrap resampling RNG. Pass an int for fully
            reproducible standard errors; None (default) draws fresh entropy.
        se_method : {None, 'sandwich', 'bootstrap', 'hessian'}, default None
            Standard error method; see above. 'hessian' (estimates from
            estimation='cml' only) is the inverse
            information matrix of the conditional likelihood; for 'cml',
            'sandwich' is the sandwich of the conditional likelihood (that
            inverse, times the sum over persons of the outer products of
            their conditional scores, times that inverse), which stays valid
            when the model does not hold. With the CML ridge, the information
            is that of the conditional likelihood plus the penalty in both:
            'sandwich' is then the sampling variability of the ridge
            estimates, and 'hessian' is larger where the data say little (it
            is the spread the penalty allows, as for a prior). With 'sandwich'
            or 'hessian', confidence intervals are estimate +/- t * SE (t the
            (1 + interval) / 2 quantile of the t-distribution on persons - 1
            degrees of freedom), and
            the bootstrap attributes are None.
        no_data_se : {'posterior', 'nan'}, default 'posterior'
            CML and 'cp-full-rcl' with the ridge, for the parameters the data
            do not inform, which the ridge alone sets (no_data_parameters): the
            thresholds either side of a score category that no person with a
            non-extreme total used, and the category widths touching them,
            and with an unused lowest or highest category also the item
            location (with only interior ones unused, the location is
            identified). Their sandwich (or bootstrap) SE would show almost no
            uncertainty, as the ridge fixes them. 'posterior': the SE from the
            information including the ridge (as se_method='hessian'), the
            spread the ridge allows; tests on them are conservative and their
            estimates lean towards the common threshold pattern, so DIF or
            disorder in them may be missed. 'nan': NaN, so they are left out
            of confidence intervals and tests (DIF in them cannot be found).
            A UserWarning names them.
        se_correction : {'kauermann-carroll', None}, default 'kauermann-carroll'
            Small-sample correction of the sandwich standard errors (CML
            included). The sandwich builds the variance from each
            person's contribution to the estimating equations at the
            estimates, and the estimates are chosen to make those
            contributions sum to zero, so in small samples it understates the
            variance, just as a standard deviation computed with divisor N
            understates the population SD. 'kauermann-carroll' (Kauermann and
            Carroll, 2001) scales each person's contribution up by their
            leverage, the pull they have on the estimates; for a mean it is
            exactly the N - 1 divisor. Like N / (N - 1), it makes little
            difference in large samples; it matters most for parameters that
            few persons inform (a sparse score category). None gives the
            uncorrected sandwich. Hessian and bootstrap standard errors take no
            correction.

        Attributes set
        --------------
        se_method : str
            'sandwich' or 'bootstrap', the method used.
        se_correction : str or None
            The small-sample correction applied (None for CML, the
            bootstrap or se_correction=None).
        se_covariance : pandas.DataFrame or None
            Covariance of the uncentred thresholds ('sandwich' and 'hessian' only).
        threshold_se : dict
            {item: numpy.ndarray} bootstrap SEs for each item's uncentred thresholds.
        item_se : pandas.Series
            Bootstrap SE for each item's central location.
        cat_width_se : dict
            {item: numpy.ndarray} bootstrap SEs for category widths.
        threshold_low / threshold_high : dict or None
            Bootstrap CI bounds for thresholds, or None.
        central_bootstrap : pandas.DataFrame
            Bootstrap central item location estimates, shape (no_of_samples, items).
        threshold_bootstrap : dict
            {item: DataFrame} of bootstrap threshold estimates (None with
            the sandwich).
        """
        if se_method not in (None, "sandwich", "bootstrap", "hessian"):
            raise ValueError(
                f"se_method must be None, 'sandwich', 'bootstrap' or 'hessian', got {se_method!r}."
            )
        cal_kw = self._calibration_kw(
            constant=constant,
            method=method,
            matrix_power=matrix_power,
            log_lik_tol=log_lik_tol,
        )
        if not hasattr(self, "thresholds_uncentred"):
            self.calibrate(**cal_kw)
        group_empty = (
            getattr(self, "_group_empty", None)
            if self.estimation in ("cp-full-rcl", "cpat-rcl")
            else None
        )
        if se_method is None and group_empty:
            # as RSM: the widths next to an empty category are set by the thin-width ridge, not by the data
            se_method = "bootstrap"
            warnings.warn(
                "Standard errors computed by bootstrap rather than analytically (sandwich), because "
                + "; ".join(
                    f"category {c} of scale group {g!r} has 0 responses across its items"
                    for g, cats in group_empty.items()
                    for c in cats
                )
                + ": the threshold estimates then rely on smoothing that the analytic standard errors do not "
                "account for. Consider collapsing the category or collecting more data. Pass se_method= to choose "
                "the method explicitly.",
                UserWarning,
                stacklevel=2,
            )
        if (
            se_method is not None
            or (self._calibrate_args.get("method") or "log-lik") != "log-lik"
            or self._calibrate_args.get("estimation")
            in ("cml", "cp-full-rcl", "cpat-rcl")
        ):
            se_method = self._resolve_se_method(se_method)
        if se_method is None:
            x = self.responses.to_numpy(dtype=float)
            unobserved = [
                f"item {item}, category {k}: 0 responses"
                for i, item in enumerate(self.item_names)
                for k in range(int(self.max_score_vector[item]) + 1)
                if (x[:, i] == k).sum() == 0
            ]
            se_method = "bootstrap" if unobserved else "sandwich"
            if unobserved:
                shown = "; ".join(unobserved[:20])
                if len(unobserved) > 20:
                    shown += f"; and {len(unobserved) - 20} more"
                warnings.warn(
                    f"Standard errors computed by bootstrap rather than analytically "
                    f"(sandwich), because of unused score categories "
                    f"({shown}): the thresholds next to them are "
                    f"set by the smoothing constant, which the analytic standard "
                    f"errors do not account for. Consider collapsing unused "
                    f"categories or collecting more data. Pass se_method= to choose "
                    f"the method explicitly.",
                    UserWarning,
                    stacklevel=2,
                )
        self.se_method = se_method
        self._set_se_correction(se_correction, se_method)
        if no_data_se not in ("posterior", "nan"):
            raise ValueError(
                f"no_data_se must be 'posterior' or 'nan', got {no_data_se!r}."
            )
        if se_method in ("sandwich", "hessian"):
            self._sandwich_std_errors(interval)
            self._apply_no_data_se(no_data_se, interval)
            return
        self.se_covariance = None

        rng = np.random.default_rng(seed)
        samples = []
        collector = _BootstrapWarnings()
        no_cml = 0
        # CML resamples share the design: reuse the observed Hessian as a fixed Newton matrix
        H_fix = (
            self._cml_observed_hessian() if cal_kw.get("estimation") == "cml" else None
        )
        for _ in _progress.track(
            range(no_of_samples),
            "Bootstrap standard errors",
            unit="resamples",
            alternative="se_method='sandwich' (where available) takes seconds; or use fewer no_of_samples.",
        ):
            with collector.resample():
                sample = PCM(
                    self.responses.sample(frac=1, replace=True, random_state=rng),
                    self.max_score_vector,
                )
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore", message="CML estimates do not exist"
                    )
                    sample._cml_fixed_hessian = (
                        H_fix  # chord: reuse the observed Hessian
                    )
                    sample.calibrate(**cal_kw)
                if len(sample.item_names) < len(self.item_names):
                    no_cml += (
                        1  # CML estimates do not exist for some items in this resample
                    )
                    continue
            samples.append(sample)
        collector.emit()
        if no_cml:
            warnings.warn(
                f"{no_cml} of {no_of_samples} bootstrap resamples had no CML estimates for some items "
                f"(an unused category among the persons with a non-extreme total, or an item not "
                f"compared with the others in both directions) and were left out; the bootstrap "
                f"standard errors may be too small. se_method='hessian' does not resample.",
                UserWarning,
                stacklevel=2,
            )
        no_of_samples = len(samples)

        self.bootstrap_sample_thresholds = {
            f"Sample_{i + 1}": sample.thresholds_uncentred
            for i, sample in enumerate(samples)
        }

        calibrations_thresholds = {
            item: np.stack(
                [
                    samples[s].thresholds_uncentred.loc[item].dropna().values
                    for s in range(no_of_samples)
                ]
            )
            for item in self.item_names
        }
        calibrations_central = {
            item: np.array([samples[s].items[item] for s in range(no_of_samples)])
            for item in self.item_names
        }

        sample_index = [f"Sample {i + 1}" for i in range(no_of_samples)]

        self.central_bootstrap = pd.DataFrame(calibrations_central, index=sample_index)

        self.threshold_bootstrap = {}
        for item in self.item_names:
            df_b = pd.DataFrame(calibrations_thresholds[item], index=sample_index)
            df_b.columns = np.arange(1, df_b.shape[1] + 1)
            self.threshold_bootstrap[item] = df_b

        self.cat_width_bootstrap = {}
        for item in self.item_names:
            if self.max_score_vector[item] == 1:
                self.cat_width_bootstrap[item] = pd.DataFrame(
                    {1: pd.Series({f"Sample {i + 1}": 0 for i in range(no_of_samples)})}
                )
            else:
                tb = self.threshold_bootstrap[item]
                cwb = pd.DataFrame(index=sample_index)
                for score in range(self.max_score_vector[item] - 1):
                    cwb[score + 1] = tb[score + 2] - tb[score + 1]
                self.cat_width_bootstrap[item] = cwb

        self.threshold_se = {
            item: np.std(calibrations_thresholds[item], axis=0)
            for item in self.responses.columns
        }
        self.cat_width_se = {
            item: np.std(self.cat_width_bootstrap[item], axis=0)
            for item in self.item_names
        }
        self.item_se = pd.Series(
            {
                item: np.std(calibrations_central[item])
                for item in self.responses.columns
            }
        )

        if interval is not None:
            lo = (1 - interval) * 50
            hi = (1 + interval) * 50
            self.threshold_low = {
                item: np.percentile(calibrations_thresholds[item], lo, axis=0)
                for item in self.responses.columns
            }
            self.threshold_high = {
                item: np.percentile(calibrations_thresholds[item], hi, axis=0)
                for item in self.responses.columns
            }
            self.cat_width_low = {
                item: np.percentile(self.cat_width_bootstrap[item], lo, axis=0)
                for item in self.responses.columns
            }
            self.cat_width_high = {
                item: np.percentile(self.cat_width_bootstrap[item], hi, axis=0)
                for item in self.responses.columns
            }
            self.central_low = pd.Series(
                {
                    item: np.percentile(calibrations_central[item], lo)
                    for item in self.responses.columns
                }
            )
            self.central_high = pd.Series(
                {
                    item: np.percentile(calibrations_central[item], hi)
                    for item in self.responses.columns
                }
            )
        else:
            # BUG FIX: original shadowed threshold_low/high unconditionally,
            # wiping values set in the interval branch above.
            self.threshold_low = None
            self.threshold_high = None
            self.cat_width_low = None
            self.cat_width_high = None
            self.central_low = None
            self.central_high = None
        self._se_interval = interval
        self._apply_no_data_se(no_data_se, interval)

    def _ungrouped_no_data_parameters(self, names, Ks, mode):
        """no_data_parameters after a ridge fit with unused_categories='ridge': _no_data_parameters() for the items
        the ridge acts on (with scale_groups, those in no group); empty otherwise."""
        if mode != "ridge" or not self.ridge > 0:
            return {}
        free = self._ungrouped_positions(names)
        return self._no_data_parameters([names[i] for i in free], [Ks[i] for i in free])

    def _no_data_parameters(self, names, Ks):
        """{item: dict(thresholds, widths, location)} for the parameters no data inform after a ridge fit with
        unused_categories='ridge' (from self._cml_used, the categories used by persons with a non-extreme
        total): the thresholds next to an unused category (all below the lowest used category and above the
        highest), the widths touching them, and the location when the lowest or highest category is unused.
        """
        used = getattr(self, "_cml_used", None) or {}
        out = {}
        for n, K in zip(names, Ks):
            u = used.get(n)
            if u is None or u.all():
                continue
            lo, hi = int(np.argmax(u)), int(len(u) - 1 - np.argmax(u[::-1]))
            thr = set(range(1, lo + 1)) | set(range(hi + 1, K + 1))
            for c in range(lo + 1, hi):
                if not u[c]:
                    thr |= {c, c + 1}
            widths = [k for k in range(1, K) if k in thr or k + 1 in thr]
            out[n] = dict(
                thresholds=sorted(thr), widths=widths, location=bool(lo > 0 or hi < K)
            )
        return out

    def _apply_no_data_se(self, no_data_se, interval):
        """std_errors(no_data_se=): replace the SEs (and normal confidence bounds) of the no_data_parameters
        parameters with the SEs from the information including the ridge ('posterior') or NaN ('nan'), with one
        UserWarning naming them."""
        rd = getattr(self, "no_data_parameters", None) or {}
        if not rd:
            return
        names = list(self.item_names)
        if no_data_se == "posterior":
            if self.estimation == "cml":
                Vp, owner = self._cml_covariance(sandwich=False)
            else:
                st = self._rcl_state
                Vp, owner = st["A"] @ np.linalg.solve(st["info"], st["A"].T), np.repeat(
                    np.arange(len(names)),
                    [int(k) for k in self.max_score_vector.reindex(names)],
                )
        z = self._se_quantile(interval)
        for item, spec in rd.items():
            i = names.index(item)
            thr = self.thresholds_uncentred.loc[item].dropna().values.astype(float)
            K = len(thr)
            if no_data_se == "posterior":
                idx = np.flatnonzero(owner == i)
                Vi = Vp[np.ix_(idx, idx)]
                t_se = np.sqrt(np.clip(np.diag(Vi), 0, None))
                Dm = np.diff(np.eye(K), axis=0)
                w_se = (
                    np.sqrt(np.clip(np.diag(Dm @ Vi @ Dm.T), 0, None))
                    if K > 1
                    else np.zeros(0)
                )
                a = np.full(K, 1.0 / K)
                c_se = float(np.sqrt(max(a @ Vi @ a, 0.0)))
            else:
                t_se, w_se, c_se = (
                    np.full(K, np.nan),
                    np.full(max(K - 1, 0), np.nan),
                    np.nan,
                )
            ts = np.array(self.threshold_se[item], float)
            for k in spec["thresholds"]:
                ts[k - 1] = t_se[k - 1]
            self.threshold_se[item] = ts
            ws = self.cat_width_se[item].copy()
            for k in spec["widths"]:
                ws.loc[k] = w_se[k - 1]
            self.cat_width_se[item] = ws
            if spec["location"]:
                self.item_se.loc[item] = c_se
            if z is not None:
                if getattr(self, "threshold_low", None) is not None:
                    lo_, hi_ = np.array(self.threshold_low[item], float), np.array(
                        self.threshold_high[item], float
                    )
                    for k in spec["thresholds"]:
                        lo_[k - 1], hi_[k - 1] = (
                            thr[k - 1] - z * ts[k - 1],
                            thr[k - 1] + z * ts[k - 1],
                        )
                    self.threshold_low[item], self.threshold_high[item] = lo_, hi_
                if getattr(self, "cat_width_low", None) is not None and K > 1:
                    widths = np.diff(thr)
                    lo_, hi_ = np.array(self.cat_width_low[item], float), np.array(
                        self.cat_width_high[item], float
                    )
                    for k in spec["widths"]:
                        lo_[k - 1], hi_[k - 1] = (
                            widths[k - 1] - z * ws.loc[k],
                            widths[k - 1] + z * ws.loc[k],
                        )
                    self.cat_width_low[item], self.cat_width_high[item] = lo_, hi_
                if spec["location"] and getattr(self, "central_low", None) is not None:
                    self.central_low.loc[item] = self.items[item] - z * c_se
                    self.central_high.loc[item] = self.items[item] + z * c_se
        shown = "; ".join(
            f"{it} (thresholds {', '.join(map(str, sp['thresholds']))}"
            + (", location" if sp["location"] else "")
            + ")"
            for it, sp in list(rd.items())[:10]
        )
        if len(rd) > 10:
            shown += f"; and {len(rd) - 10} more"
        if no_data_se == "posterior":
            what = (
                "Their SEs are those the ridge allows (no_data_se='posterior'), not sampling error: tests "
                "on them are conservative and their estimates lean towards the common threshold pattern, "
                "so DIF or disorder in them may be missed. no_data_se='nan' leaves them out instead."
            )
        else:
            what = (
                "Their SEs are NaN (no_data_se='nan'), so they are left out of confidence intervals and "
                "tests, and DIF in them cannot be found. no_data_se='posterior' keeps them, with the SEs "
                "the ridge allows."
            )
        warnings.warn(
            f"The data do not inform some parameters, set by the ridge alone (score categories no person with "
            f"a non-extreme total used; see no_data_parameters): {shown}. {what}",
            UserWarning,
            stacklevel=3,
        )

    # ------------------------------------------------------------------
    # Person location estimation
    # ------------------------------------------------------------------

    def person(
        self,
        persons,
        items=None,
        warm_corr=True,
        tolerance=0.00001,
        max_iters=100,
        ext_score_adjustment=0.5,
        missing_as_incorrect=False,
    ):
        """
        Estimate person locations using Newton-Raphson maximum likelihood.

        For each person, iteratively solves the likelihood equation using
        uncentred threshold parameterisation and vectorised category probability
        computation. Extreme scores are adjusted. Optionally applies Warm (1989)
        bias correction.

        Parameters
        ----------
        persons : str or list
            Person identifier(s). Pass 'all' for all persons.
        items : str, list, or None, default None
            Item subset. None uses all items.
        warm_corr : bool, default True
            If True, returns Warm's (1989) weighted likelihood estimate, found by
            solving the weighted likelihood equation directly (bracketed
            Newton). If False, returns the plain ML estimate.
        tolerance : float, default 0.00001
            Newton-Raphson convergence criterion.
        max_iters : int, default 100
            Maximum Newton-Raphson iterations.
        ext_score_adjustment : float, default 0.5
            Amount added to a score of 0 (or subtracted from a maximum score)
            for plain ML (warm_corr=False), which has no finite estimate for
            extreme scores; also sets the starting value. Has no effect on
            Warm estimates, which are finite for extreme scores.

        Returns
        -------
        pandas.Series
            Person location estimates in logits. Returns numpy.nan on failure.
        """
        if isinstance(persons, str):
            persons = self.person_names if persons == "all" else [persons]

        if items is None:
            items = list(self.item_names)
        elif isinstance(items, str):
            items = list(self.item_names) if items in ("all",) else [items]

        thresholds = self.thresholds_uncentred
        person_data = self.responses.loc[persons, items]

        if missing_as_incorrect:
            person_data = person_data.fillna(0)

        person_filter = person_data.notna().astype(float)

        scores = person_data.sum(axis=1).astype(float)
        low_scores, ext_scores = self._person_score_bounds(person_data)

        scores = scores.clip(lower=low_scores + ext_score_adjustment)
        # Avoid modifying original if ext_scores match before clip adjustment
        scores = scores.where(scores < ext_scores, ext_scores - ext_score_adjustment)

        lo_i, hi_i = self._score_bounds(items)
        thresh_sums = pd.Series(
            {
                item: thresholds.loc[item]
                .dropna()
                .pipe(lambda t: t[np.isfinite(t)])
                .sum()
                for item in items
            }
        )
        # Weighted mean threshold per person (accounting for missing items)
        thresh_sum_df = person_filter.mul(thresh_sums, axis=1)
        max_score_df = person_filter.mul(hi_i - lo_i, axis=1)
        mean_item_locations = thresh_sum_df.sum(axis=1) / max_score_df.sum(axis=1)

        try:
            estimates = (
                np.log(scores - low_scores)
                - np.log(ext_scores - scores)
                + mean_item_locations
            )
            items_list = list(items)

            # Per-person convergence mask. The original code accidentally used
            # nan propagation from exp() overflow to freeze converged persons
            # (abs(nan) > tol = False). Our log-sum-exp implementation gives
            # valid probabilities for all person location values, so we must track
            # convergence explicitly: once a person's change drops below
            # tolerance, exclude them from further updates. Without this,
            # slowly-converging persons keep updating everyone, and persons
            # near extreme scores accumulate drift of +/-1 logit per iteration
            # over max_iters steps, producing e.g. person_location=117 logits.
            active = pd.Series(True, index=persons)
            iters = 0

            while active.any() and iters <= max_iters:
                active_idx = active[active].index

                probs, cats_arr = self._cat_probs_matrix(
                    estimates.loc[active_idx].values, items_list, thresholds
                )
                # probs: (C, N_active, I)
                exp_score = (cats_arr[:, None, None] * probs).sum(
                    axis=0
                )  # (N_active, I)
                exp_score_df = pd.DataFrame(
                    exp_score, index=active_idx, columns=items_list
                )
                exp_score_df *= person_filter.loc[active_idx]

                dev = (
                    cats_arr[:, None, None] - exp_score[None, :, :]
                )  # (C, N_active, I)
                info = (dev**2 * probs).sum(axis=0)  # (N_active, I)
                info_df = pd.DataFrame(info, index=active_idx, columns=items_list)
                info_df *= person_filter.loc[active_idx]

                result_list = exp_score_df.sum(axis=1)
                info_list = info_df.sum(axis=1)

                changes = ((result_list - scores.loc[active_idx]) / info_list).clip(
                    -1, 1
                )
                estimates.loc[active_idx] -= changes

                # Freeze persons whose change is now within tolerance
                active.loc[active_idx] = abs(changes) > tolerance
                iters += 1

            if iters >= max_iters and active.any():
                n_nc = int(active.sum())
                warnings.warn(
                    f"{n_nc} person(s) did not converge in person() and will be set to NaN. "
                    f"Consider increasing max_iters or checking for degenerate response patterns.",
                    UserWarning,
                    stacklevel=2,
                )
                estimates[active] = np.nan

            if warm_corr:
                pf_arr = person_filter.loc[estimates.index].values
                estimates = pd.Series(
                    self._solve_wle(
                        person_data.loc[estimates.index].sum(axis=1).values,
                        estimates.values,
                        lambda t, rows: self._wle_moments(t, items_list, pf_arr[rows]),
                        tolerance,
                        max_iters,
                    ),
                    index=estimates.index,
                )

        except Exception as e:
            warnings.warn(
                f"person() failed with exception: {e}. "
                "Returning NaN for all persons.",
                UserWarning,
                stacklevel=2,
            )
            estimates = pd.Series(np.nan, index=persons)

        return estimates

    def person_estimates(
        self,
        items=None,
        warm_corr=True,
        tolerance=0.00001,
        max_iters=100,
        ext_score_adjustment=0.5,
        missing_as_incorrect=False,
    ):
        """
        Estimate person locations for all persons and store as an attribute.

        Wrapper around person() that estimates person locations for all persons
        and stores the result as self.persons.

        Parameters
        ----------
        items : str, list, or None, default None
            Item subset. None uses all items.
        warm_corr : bool, default True
            Warm bias correction.
        tolerance : float, default 0.00001
            Newton-Raphson convergence tolerance.
        max_iters : int, default 100
            Maximum iterations.
        ext_score_adjustment : float, default 0.5
            Extreme score adjustment.
        missing_as_incorrect : bool, default False
            If True, treats missing responses as score 0 rather than
            excluding them from the likelihood. Relevant for educational
            testing contexts where non-response implies incorrect.

        Attributes set
        --------------
        persons : pandas.Series
            Person location estimates for all persons, in logits.
        """
        self.persons = self.person(
            self.person_names,
            items=items,
            warm_corr=warm_corr,
            tolerance=tolerance,
            max_iters=max_iters,
            ext_score_adjustment=ext_score_adjustment,
            missing_as_incorrect=missing_as_incorrect,
        )

    def score_lookup(
        self,
        score,
        items=None,
        warm_corr=True,
        tolerance=0.00001,
        max_iters=100,
        ext_score_adjustment=0.5,
    ):
        """
        Convert a raw total score to a person location estimate via Newton-Raphson ML.

        Used internally to draw score lines on TCC plots.

        Parameters
        ----------
        score : int or float
            Raw total score. Extreme scores adjusted by ext_score_adjustment.
        items : list or None, default None
            Item subset. None uses all items.
        warm_corr : bool, default True
            Warm bias correction.
        tolerance : float, default 0.00001
            Convergence tolerance.
        max_iters : int, default 100
            Maximum iterations.
        ext_score_adjustment : float, default 0.5
            Adjustment for extreme scores.

        Returns
        -------
        float
            Person location estimate in logits.
        """
        # BUG FIX: original had a string-iteration bug when items was a single string item name.
        if items is None or (isinstance(items, str) and items in ("all", "none")):
            items = list(self.item_names)
        elif isinstance(items, str):
            items = [items]

        thresholds = self.thresholds_uncentred
        lo_i, hi_i = self._score_bounds(items)
        low_score, ext_score = lo_i.sum(), hi_i.sum()
        mean_item_location = float(self.items.reindex(items).mean())
        if getattr(self, "_cml_marked", None) is None:
            mean_item_location = thresholds.stack().mean()

        used_score = float(score)
        if not low_score <= used_score <= ext_score:
            raise ValueError(
                f"score must be between {low_score:g} and {ext_score:g} for these items, got {score!r}."
            )
        if used_score == low_score:
            used_score += ext_score_adjustment
        elif used_score == ext_score:
            used_score -= ext_score_adjustment

        estimate = (
            log(used_score - low_score)
            - log(ext_score - used_score)
            + mean_item_location
        )
        change = 1.0
        iters = 0

        while abs(change) > tolerance and iters <= max_iters:
            result = sum(
                self.exp_score_uncentred(estimate, thresholds.loc[item].dropna())
                for item in items
            )
            info = sum(
                self.variance_uncentred(estimate, thresholds.loc[item].dropna())
                for item in items
            )
            change = max(-1.0, min(1.0, (result - used_score) / info))
            estimate -= change
            iters += 1

        if warm_corr:
            pf_arr = np.ones((1, len(items)))
            estimate = float(
                self._solve_wle(
                    [float(score)],
                    [estimate],
                    lambda t, rows: self._wle_moments(t, list(items), pf_arr[rows]),
                    tolerance,
                    max_iters,
                )[0]
            )

        if iters >= max_iters:
            warnings.warn(
                "Maximum iterations reached before convergence in score_lookup(). "
                "Returned estimate may be inaccurate.",
                UserWarning,
                stacklevel=2,
            )

        return estimate

    def score_lookup_table(
        self,
        items=None,
        ext_scores=True,
        warm_corr=True,
        tolerance=0.00001,
        max_iters=100,
        ext_score_adjustment=0.5,
        filename=None,
        file_format="csv",
    ):
        """
        Build a score-to-location lookup table for all possible raw scores.

        Estimates the person location corresponding to every possible raw score on
        a given item set using vectorised Newton-Raphson, and stores the
        result as self.score_table.

        Parameters
        ----------
        items : str, list, or None, default None
            Item subset to use. None or 'all' uses all items.
        ext_scores : bool, default True
            If True, includes extreme scores (0 and maximum) in the table,
            adjusted by ext_score_adjustment.
        warm_corr : bool, default True
            If True, applies Warm's (1989) bias correction.
        tolerance : float, default 0.00001
            Newton-Raphson convergence tolerance.
        max_iters : int, default 100
            Maximum Newton-Raphson iterations.
        ext_score_adjustment : float, default 0.5
            Adjustment applied to extreme scores when ext_scores=True.
        filename : str or None, default None
            If given, also saves the returned table to
            ``{filename}.{file_format}`` (path without extension, as for
            the plotting methods).
        file_format : {'csv', 'xlsx'}, default 'csv'
            File format used when filename is given.

        Attributes set
        --------------
        score_table : pandas.Series
            Person location estimate for each possible raw score, indexed by score.

        Returns
        -------
        pandas.Series
            The table, also stored as the attribute listed above.
        """

        if isinstance(items, str) and items in ("all", "none"):
            items = None
        elif isinstance(items, str):
            items = [items]
        if items is None:
            items = list(self.item_names)

        thresholds = self.thresholds_uncentred
        lo_i, hi_i = self._score_bounds(items)
        total_min, total_max = int(lo_i.sum()), int(hi_i.sum())

        if ext_scores:
            scores = np.arange(total_min, total_max + 1)
            used_scores = scores.astype(float)
            used_scores[0] += ext_score_adjustment
            used_scores[-1] -= ext_score_adjustment
        else:
            scores = np.arange(total_min + 1, total_max)
            used_scores = scores.astype(float)

        if getattr(self, "_cml_marked", None) is None:
            mean_item_location = thresholds.stack().mean()
        else:
            mean_item_location = float(self.items.reindex(items).mean())
        estimates = pd.Series(
            np.log(used_scores - total_min)
            - np.log(total_max - used_scores)
            + mean_item_location,
            index=scores,
        )

        changes = pd.Series(1.0, index=scores)
        iters = 0

        while abs(changes).max() > tolerance and iters <= max_iters:
            probs, cats_arr = self._cat_probs_matrix(
                estimates.values, items, thresholds
            )
            exp_score = (cats_arr[:, None, None] * probs).sum(axis=0)  # (N, I)
            exp_score_df = pd.DataFrame(exp_score, index=scores, columns=items)

            dev = cats_arr[:, None, None] - exp_score[None, :, :]
            info = (dev**2 * probs).sum(axis=0)
            info_df = pd.DataFrame(info, index=scores, columns=items)

            result_list = exp_score_df.sum(axis=1)
            info_list = info_df.sum(axis=1)

            changes = ((result_list - used_scores) / info_list).clip(-1, 1)
            estimates -= changes
            iters += 1

        if warm_corr:
            pf_arr = np.ones((len(scores), len(items)))
            estimates = pd.Series(
                self._solve_wle(
                    scores,
                    estimates.values,
                    lambda t, rows: self._wle_moments(t, list(items), pf_arr[rows]),
                    tolerance,
                    max_iters,
                ),
                index=scores,
            )

        self.score_table = estimates
        _save_table(self.score_table, filename, file_format)
        return self.score_table

    def _wle_moments(self, person_locations, items, person_filter):
        """
        Expected score, information, and third and fourth cumulants of the
        total score at the given person locations, for _solve_wle().

        person_locations : array (N,); items : list of item names;
        person_filter : array (N, I), 1 = observed, 0 or NaN = missing.
        """
        probs, cats_arr = self._cat_probs_matrix(
            np.asarray(person_locations, dtype=float),
            list(items),
            self.thresholds_uncentred,
        )
        return self._polytomous_moments(probs, cats_arr, person_filter)

    def warm(self, person_locations, items, person_filter):
        """
        Apply Warm's (1989) weighted maximum likelihood bias correction.

        Uses the vectorised _cat_probs_matrix engine. Computes
        (J1 - J2 + J3) / (2 * I^2) simultaneously for all persons.

        Parameters
        ----------
        person_locations : pandas.Series
            Current person location estimates.
        items : list or pandas.Index
            Item subset.
        person_filter : pandas.DataFrame
            Binary mask (1 = responded, NaN = missing).

        Returns
        -------
        pandas.Series
            Warm bias correction terms to add to ML estimates.
        """
        if isinstance(items, str):
            items = [items]
        items = list(items)
        thresholds = self.thresholds_uncentred

        probs, cats_arr = self._cat_probs_matrix(
            person_locations.values, items, thresholds
        )
        # probs: (C, N, I)

        pf = person_filter.values if isinstance(person_filter, pd.DataFrame) else None

        exp_score = (cats_arr[:, None, None] * probs).sum(axis=0)  # (N, I)
        if pf is not None:
            exp_score *= pf

        dev = cats_arr[:, None, None] - exp_score[None, :, :]  # (C, N, I)
        info = (dev**2 * probs).sum(axis=0)  # (N, I)
        if pf is not None:
            info *= pf

        # Warm correction numerator components.
        # BUG FIX: part_1 must use person-filter-masked probabilities.
        # probs is computed for ALL items; for persons with missing responses,
        # unobserved items have pf=0. part_2 and part_3 correctly use exp_score
        # and info (both already masked), but part_1 was summing k^3*P(k) over
        # ALL items including unobserved ones. With 6 unobserved items out of 12,
        # this inflated part_1 by ~289 units while part_2/part_3 reflected only
        # the 6 observed items, producing Warm corrections of +207 logits instead
        # of the correct -0.63 -- the source of person location estimates of +269 logits.
        cats3 = (cats_arr**3)[:, None, None]
        masked_probs = probs * pf[None, :, :] if pf is not None else probs  # (C, N, I)
        part_1 = (cats3 * masked_probs).sum(axis=0).sum(axis=1)  # (N,)

        exp_sq = exp_score**2
        part_2 = 3 * ((info + exp_sq) * exp_score).sum(axis=1)  # (N,)
        part_3 = 2 * (exp_score**3).sum(axis=1)  # (N,)

        info_sum = info.sum(axis=1)  # (N,)
        den = 2 * info_sum**2

        warm_correction = (part_1 - part_2 + part_3) / den
        return pd.Series(warm_correction, index=person_locations.index)

    def csem(self, persons=None, person_locations=None, items=None):
        """
        Compute the conditional standard error of measurement.

        CSEM = 1 / sqrt(I) where I is total Fisher information.

        Parameters
        ----------
        persons : list, str, or None, default None
            Person identifiers. Overrides person_locations if provided.
        person_locations : pandas.Series, float, list, numpy.ndarray, or None, default None
            Person location estimates. If None, uses self.persons, calling
            self.person_estimates() automatically to generate it if not
            already present. A raw float/list/array of locations (or any
            locations not indexed by a real person) is treated as
            hypothetical: since there is no observed response row to
            consult, all items in items are treated as answered.
        items : str, list, or None, default None
            Item subset. None uses all items.

        Returns
        -------
        pandas.Series
            CSEM values in logits.
        """
        # BUG FIX (original): when both persons and a custom person_locations
        # were supplied, persons always overrode person_locations by looking
        # itself up in self.persons, silently discarding the caller's table
        # (e.g. a raw-score lookup via score_table). persons now keys into
        # whichever table is in play: the supplied person_locations if one
        # was given, else self.persons — matching SLM's single-argument
        # person/person_locations behaviour.
        person_locations_supplied = person_locations is not None

        if person_locations is None:
            if not hasattr(self, "persons"):
                self.person_estimates()

            person_locations = self.persons
        if isinstance(person_locations, (int, float)):
            person_locations = pd.Series({"Location": float(person_locations)})
        if isinstance(person_locations, (list, np.ndarray)):
            person_locations = pd.Series({f"Location {a}": a for a in person_locations})
        if persons is not None:
            if not isinstance(persons, (list, pd.Index, np.ndarray)):
                persons = [persons]
            if person_locations_supplied:
                person_locations = person_locations.loc[persons]
            else:
                person_locations = self.persons.loc[persons]

        persons = person_locations.index

        # BUG FIX: original `else` branch set thresholds = self.thresholds_uncentred.loc[items].dropna()
        # which returns a column slice (wrong type) for a list of items.
        if items is None or (isinstance(items, str) and items == "all"):
            items = list(self.item_names)
        elif isinstance(items, str):
            items = [items]

        thresholds = self.thresholds_uncentred

        # BUG FIX (original): unconditionally indexed self.responses by persons,
        # which failed for hypothetical locations (raw floats/lists, or any
        # person_locations index not matching self.responses) with no matching
        # row. Real persons are still filtered by their actual missing-response
        # pattern; hypothetical locations are treated as fully answered.
        is_real_person = persons.isin(self.responses.index)
        person_filter = self.responses.reindex(persons)[items].notna().astype(float)
        person_filter.loc[~is_real_person] = 1.0

        probs, cats_arr = self._cat_probs_matrix(
            person_locations.values, items, thresholds
        )
        exp_score = (cats_arr[:, None, None] * probs).sum(axis=0)
        exp_score_df = pd.DataFrame(exp_score, index=persons, columns=items)
        exp_score_df *= person_filter

        dev = cats_arr[:, None, None] - exp_score[None, :, :]
        info = (dev**2 * probs).sum(axis=0)
        info_df = pd.DataFrame(info, index=persons, columns=items)
        info_df *= person_filter

        return 1.0 / (info_df.sum(axis=1) ** 0.5)

    # ------------------------------------------------------------------
    # Descriptive / count methods
    # ------------------------------------------------------------------

    def category_counts_df(
        self,
        persons=None,
        items=None,
        counts_name=None,
        filename=None,
        file_format="csv",
    ):
        """
        Build a response frequency table for one or more persons, across
        one or more items.

        Computes per-item response counts for each valid category, total
        valid responses, and missing responses, over the requested
        persons. Items with different maximum scores show blank cells
        (not 0) for categories above their maximum, to avoid implying
        those categories exist. Appends a 'Total' row.

        Parameters
        ----------
        persons : str, list, or None, default None
            Person(s) to include (a single person name or a list of
            names) -- e.g. to compare a score-split or exogenous-variable
            group against the rest. None uses all persons.
        items : str, list, or None, default None
            Item(s) to include (as elsewhere in the package, a single item
            name or a list of item names). None uses all items.
        counts_name : str, int, or None, default None
            If None, stores the result as self.category_counts_table
            (overwriting any previous call). If given, stores it instead
            under that key in self.counts (created if it doesn't already
            exist) -- e.g. self.counts['group_a'] and
            self.counts.group_a (dot access works when counts_name is a
            valid Python identifier) -- so a succession of tables (e.g.
            one per exogenous-variable group) can be kept side by side
            for comparison rather than overwriting each other.
        filename : str or None, default None
            If given, also saves the returned table to
            ``{filename}.{file_format}`` (path without extension, as for
            the plotting methods).
        file_format : {'csv', 'xlsx'}, default 'csv'
            File format used when filename is given.

        Returns
        -------
        pandas.DataFrame
            DataFrame with items as rows and response categories (0 to
            max max_score), 'Total', and 'Missing' as columns. Cells
            above an item's max_score are blank. A 'Total' row is
            appended.
        """
        if items is None:
            items = list(self.responses.columns)
        elif isinstance(items, str):
            items = [items]

        if persons is None:
            persons = list(self.responses.index)
        elif isinstance(persons, str):
            persons = [persons]

        subset = self.responses.loc[persons, items]

        # Build per-item counts reindexed to that item's valid score range only.
        # Items with different max scores will have NaN for categories above their
        # maximum when combined into a single DataFrame -- these should display as
        # blank cells, not 0, to avoid implying those categories exist for that item.
        cat_counts_dict = {
            item: subset[item]
            .value_counts()
            .reindex(range(self.max_score_vector[item] + 1), fill_value=0)
            .astype(int)
            for item in items
        }
        category_counts_df = pd.DataFrame(cat_counts_dict).T
        category_counts_df.sort_index(axis=1, inplace=True)

        category_counts_df["Total"] = subset.count()
        category_counts_df["Missing"] = len(persons) - category_counts_df["Total"]
        category_counts_df.loc["Total"] = category_counts_df.sum()

        # Convert valid counts to int, then replace NaN (categories above item
        # max score) with '' so the output table shows a blank rather than 0.
        category_counts_df = category_counts_df.fillna(-1).astype(int).replace(-1, "")

        if counts_name is None:
            self.category_counts_table = category_counts_df
        else:
            if not hasattr(self, "counts"):
                from raschpy.base import _Namespace

                self.counts = _Namespace()
            self.counts[counts_name] = category_counts_df

        _save_table(category_counts_df, filename, file_format)
        return category_counts_df

    # ------------------------------------------------------------------
    # Fit statistics
    # ------------------------------------------------------------------

    def _with_pooled_items(self, pooled, items, shift):
        """Copy of this model with the uncentred thresholds of `items` set
        to the pooled model's, less `shift` (dif_test()'s omnibus test)."""
        m = PCM(self.responses, self.max_score_vector.tolist(), validate=False)
        m.thresholds_uncentred = self.thresholds_uncentred.copy()
        m.thresholds_uncentred.loc[items] = (
            pooled.thresholds_uncentred.loc[items] - shift
        )
        return m

    def _mean_location(self, items):
        """Mean uncentred threshold over `items` (see _omnibus_h1_log_likelihood)."""
        return float(np.nanmean(self.thresholds_uncentred.loc[items].values))

    def _log_likelihood(self, responses=None, persons=None):
        if responses is None:
            responses = self.responses
        if persons is None:
            persons = self.persons
        scores = responses.sum(axis=1)
        min_scores, max_scores = self._person_score_bounds(responses)
        non_extreme = responses.index[(scores > min_scores) & (scores < max_scores)]
        persons = persons.reindex(non_extreme).dropna()
        persons = persons[persons.abs() <= 20]
        obs_arr = responses.loc[persons.index].values
        valid = ~np.isnan(obs_arr)
        probs, _ = self._cat_probs_matrix(
            persons.values, list(self.item_names), self.thresholds_uncentred
        )
        obs_int = np.where(valid, obs_arr, 0).astype(int)
        n_idx, i_idx = np.meshgrid(
            np.arange(obs_arr.shape[0]), np.arange(obs_arr.shape[1]), indexing="ij"
        )
        prob_obs = probs[obs_int, n_idx, i_idx]
        prob_obs[~valid] = np.nan
        return float(np.nansum(np.log(prob_obs)))

    def _item_location_log_likelihood(
        self,
        responses,
        theta,
        step_shape,
        item_names,
        tolerance=0.00001,
        max_iters=100,
        fixed_items=None,
    ):
        """
        Log-likelihood maximised over a per-item location shift only, holding
        person location (theta) and the per-item category step-shape both fixed.

        Used by dif_test(omnibus_scope='item') to isolate item-location DIF
        from threshold/category-structure DIF: PCM has a separate threshold
        vector per item (unlike SLM, which has none, or RSM, which shares one
        vector across all items), so simply reusing each group's
        independently-calibrated thresholds_uncentred for the omnibus H1 side
        leaves items*(max_score-1) threshold parameters free to differ
        between groups without being charged to df=items-1 — this is the
        dominant source of the false-positive inflation flagged by the user
        (a much smaller residual than the same issue for SLM/RSM, which have
        far fewer or no per-item threshold parameters). Fixing step_shape
        (the pooled model's zero-centred per-item category structure)
        and theta (pooled person locations), then only re-optimising a single
        location shift per item via Newton-Raphson, correctly restricts H1
        vs H0's free-parameter difference to exactly items-1, mirroring how
        pooled person locations alone were sufficient for SLM/RSM/MFRM.

        Newton-Raphson update mirrors person()'s location-estimation loop
        (same expected-score/information-based step), but the sign is
        flipped and the sum is over persons per item rather than over items
        per person, since increasing an item's location shift decreases
        expected score (the opposite direction to increasing person location).

        Parameters
        ----------
        responses : pandas.DataFrame
            This group's response data (already restricted to its
            persons).
        theta : pandas.Series
            Fixed person location estimates (e.g. from the pooled model), indexed by
            person.
        step_shape : pandas.DataFrame
            Fixed per-item category step-shape (pooled model's
            thresholds_uncentred minus its item locations), indexed
            by item, zero-centred per item.
        item_names : list of str
            Items to include.
        fixed_items : pandas.Series or None, default None
            Items in item_names held at the given location instead of
            optimised (dif_test(): the items only this group responded to, at their
            pooled locations).

        Returns
        -------
        float
            Log-likelihood at the per-item-optimised location shifts.
        """
        scores = responses.sum(axis=1)
        min_scores, max_scores = self._person_score_bounds(responses)
        non_extreme = responses.index[(scores > min_scores) & (scores < max_scores)]
        theta = theta.reindex(non_extreme).dropna()
        theta = theta[theta.abs() <= 20]
        resp = responses.loc[theta.index, item_names]
        person_filter = resp.notna().astype(float)
        obs_scores = resp.fillna(0).sum(axis=0)

        delta = pd.Series(0.0, index=item_names)
        active = pd.Series(True, index=item_names)
        if fixed_items is not None and len(fixed_items):
            delta.loc[fixed_items.index] = fixed_items.values
            active.loc[fixed_items.index] = False
        iters = 0
        while active.any() and iters <= max_iters:
            active_items = active[active].index.tolist()
            thresholds_now = step_shape.add(delta, axis=0)
            probs, cats_arr = self._cat_probs_matrix(
                theta.values, active_items, thresholds_now.loc[active_items]
            )
            exp_score = (cats_arr[:, None, None] * probs).sum(axis=0)  # (N, I_active)
            exp_score_df = pd.DataFrame(
                exp_score, index=theta.index, columns=active_items
            )
            exp_score_df *= person_filter[active_items]
            dev = cats_arr[:, None, None] - exp_score[None, :, :]
            info = (dev**2 * probs).sum(axis=0)
            info_df = pd.DataFrame(info, index=theta.index, columns=active_items)
            info_df *= person_filter[active_items]

            exp_sum = exp_score_df.sum(axis=0)
            info_sum = info_df.sum(axis=0)

            changes = ((exp_sum - obs_scores[active_items]) / info_sum).clip(-1, 1)
            delta.loc[active_items] += changes
            active.loc[active_items] = changes.abs() > tolerance
            iters += 1

        thresholds_final = step_shape.add(delta, axis=0)
        probs, cats_arr = self._cat_probs_matrix(
            theta.values, item_names, thresholds_final
        )
        obs_arr = resp.values
        valid = ~np.isnan(obs_arr)
        obs_int = np.where(valid, obs_arr, 0).astype(int)
        n_idx, i_idx = np.meshgrid(
            np.arange(obs_arr.shape[0]), np.arange(obs_arr.shape[1]), indexing="ij"
        )
        prob_obs = probs[obs_int, n_idx, i_idx]
        prob_obs[~valid] = np.nan
        return float(np.nansum(np.log(prob_obs)))

    @_progress.with_progress
    def fit_statistics(
        self,
        warm_corr=True,
        se=True,
        test_stats=True,
        trim_cat_prob_dict=False,
        tolerance=0.00001,
        max_iters=100,
        ext_score_adjustment=0.5,
        constant=None,
        method="log-lik",
        matrix_power=None,
        log_lik_tol=0.000001,
        no_of_samples=500,
        interval=None,
        seed=None,
        conditional=False,
        conditional_samples=1000,
        restscore_p_method="studentised",
        bootstrap_samples=None,
        q1_groups=None,
        q1_overall_samples=99,
        q1_overall_exceedances=10,
    ):
        """
        Compute all item, threshold, person, and test-level fit statistics.

        The central computation method. Auto-triggers calibrate(), std_errors(),
        and person_estimates() if not yet run. Computes expected scores,
        information, kurtosis, residuals, and standardised residuals for all
        person-item combinations, then derives Infit and Outfit mean-square
        and Z statistics (Wilson-Hilferty approximation) at both item and
        threshold level. Optionally computes test-level separation statistics.

        Parameters
        ----------
        warm_corr : bool, default True
            If True, applies Warm's (1989) bias correction to person location
            estimates used in fit computation.
        se : bool, default True
            If True, computes standard errors (std_errors()). If False,
            test_stats is forced False.
        test_stats : bool, default True
            If True, computes test-level statistics (ISI, PSI, strata,
            reliability). Requires se=True.
        trim_cat_prob_dict : bool, default False
            If True, restricts cat_prob_dict to non-extreme persons.
            Reduces memory usage on large datasets.
        tolerance : float, default 0.00001
            Newton-Raphson convergence tolerance for person location estimation.
        max_iters : int, default 100
            Maximum Newton-Raphson iterations.
        ext_score_adjustment : float, default 0.5
            Extreme score adjustment for person location estimation.
        constant : float, default 0.1
            Additive smoothing constant for calibration.
        method : str, default 'log-lik'
            Priority vector extraction method for calibration.
        matrix_power : int or None, default None
            Matrix power for calibration. None resolves to 0 for
            method='log-lik' (no powering), else 5.
        log_lik_tol : float, default 0.000001
            Log-likelihood tolerance for calibration.
        no_of_samples : int, default 500
            Bootstrap samples for standard error estimation.
        interval : float or None, default None
            Confidence interval width for bootstrap CIs.
        seed : int or None, default None
            Seed passed through to the internal std_errors() call (only
            used if item SEs aren't already computed). None draws fresh
            entropy each call.

        conditional : bool, default False
            If True, the expected scores, variances and fourth central moments
            behind the residuals and the item and person infit/outfit
            statistics are their conditional values given each person's total
            over the items they responded to (Christensen & Kreiner), which do
            not involve the person locations; the output is otherwise the
            same. Persons with an extreme total are left out, as before, and
            so is a person with a single response. Outputs that need person
            locations (point-measure correlations, discrimination, CSEM/RSEM,
            separation and reliability) are unchanged. Works with any
            estimation method; the theory assumes CML item estimates
            (calibrate(estimation='cml')).
            A UserWarning names any score category that no person with a
            non-extreme total used and that the fit gives a probability
            above zero: the thresholds next to it are set by the smoothing or
            the ridge, not the data, so the conditional statistics of the
            items concerned are not reliable (categories with no responses at all are
            named once, by the constructor's unused-category warning).

        conditional_samples : int, default 1000
            conditional=True only: Monte Carlo samples for each person's
            conditional p-value (person_conditional_p) and for the
            item-restscore test (item_restscore_table).

        restscore_p_method : {'studentised', 'monte-carlo'}, default 'studentised'
            conditional=True only: the item-restscore test refers each item's
            observed gamma to its distribution in conditional_samples
            datasets drawn from the model given each person's total over the
            items they responded to (exact and free of the person locations,
            at the fitted thresholds; no refit). 'studentised': z = (observed
            - mean of the draws) / their SD, normal p-value (not limited by
            the number of draws, which matters for the BH adjustment over
            many items); 'monte-carlo': the share of draws at least as far
            from their mean as the observed gamma, (1 + count) / (1 +
            draws). In null simulations (SLM, PCM, RSM; 12 items; N = 50 to
            1,000; 300 datasets each; 500 draws) both rejected 3.6-5.7% at
            0.05 ('studentised' 3.8-5.5%, SD of z 0.97-1.03); the earlier
            test (observed minus expected-table gamma over the observed
            gamma's asymptotic SE, normal p) rejected 6.6-7.4% at N = 50 and
            2.4-3.1% at N = 300 and above. The thresholds are not
            re-estimated in each draw, which leaves the test slightly
            conservative (3.6-4.9% at N = 300); bootstrap_samples adds p-values
            from draws that are refitted.

        bootstrap_samples : int or None, default None
            conditional=True only: if set (e.g. 1000; at least 400
            recommended), parametric bootstrap reference distributions for the
            conditional item infit and outfit (Johansson): this many datasets
            simulated given each person's total over the items they responded
            to, from the model fitted with estimation='cp-full-rcl' (the most
            accurate estimate of the null distribution; the object's fit if
            it is 'cp-full-rcl' or 'cml'; null_fit in item_fit_bootstrap_info),
            each recalibrated with the object's
            calibrate() settings, give each item's observed mean square a
            studentised marginal p-value, a Westfall-Young step-down p-value
            (familywise error control across items; the recommended decision
            rule, on infit) and a 95% highest-density band
            (item_fit_bootstrap; the samples used and seed= in
            item_fit_bootstrap_info). The same simulated datasets give
            bootstrap p-values for item-restscore (columns added to
            item_restscore_table), Q3 for every item pair (q3_bootstrap) and
            the first residual contrast (residual_contrast_bootstrap).
        q1_groups : int, array-like, pandas.Series or None, default None
            conditional=True only: groups for the conditional item
            chi-square (van den Wollenberg's Q1), item_q1_table (Q1, df,
            p, p (BH); with bootstrap_samples, bootstrap p-values) and
            item_q1_groups (per item and group: persons, observed and
            expected mean item score, and z, the standardised difference,
            its variance allowing for the estimation of the item parameters
            by the calibrate() method used, to first order; the squared z
            do not sum to Q1). Within each
            group, an item's observed score total is compared with its
            conditional expectation given each person's total and items,
            Q1 = sum over groups of (O - E)^2 / V, df = groups - 1. None:
            groups of about equal size ordered by person location (tied
            locations kept together, so with complete data these are
            groups of adjacent total scores): the number of persons
            divided by 60, rounded down, but at least 2 and at most 10
            groups, a group of fewer than 30 persons merged into its
            neighbour while more than 2 remain (so groups hold about 60
            persons with 120 to 600 persons, about a tenth of them above
            600, and fewer than 30 below 60); an int sets the number of
            groups (merged likewise); labels per person (a Series indexed
            by person, or an array in responses order) supply the groups.
            With fewer than 2 groups (supplied, or every location tied),
            Q1 and its p-values are NaN, with a UserWarning. The same
            groups give item_q1_overall (see q1_overall_samples).
        q1_overall_samples : int or None, default 99
            conditional=True only: Monte Carlo samples for item_q1_overall,
            one global test over all items of the deviations in the Q1
            groups: row 'item scores' is van den Wollenberg's overall Q1,
            (I - 1) / I x the sum of the items' Q1, and, for polytomous
            items, row 'thresholds' is the same sum over each item's
            thresholds of the group's count of responses at or above the
            category against its conditional expectation, (O - E)^2 / V,
            unscaled. Both are computed at the fitted estimates. Their
            p-values come from datasets simulated as for bootstrap_samples
            (from the 'cp-full-rcl' fit) given each person's total over the
            items they responded to, each
            recalibrated with the object's calibrate() settings and the
            statistics recomputed for the same groups; there is no
            chi-square p-value, as estimating the item parameters shrinks the
            deviations. None leaves the test out.
        q1_overall_exceedances : int or None, default 10
            conditional=True only: each row of item_q1_overall stops
            sampling once this many simulated statistics reach the observed
            one (Besag and Clifford's sequential p-value), so a clearly
            non-significant result takes few samples. None always uses
            q1_overall_samples.
            For PCM the chi-square p-values are conservative (each item's
            thresholds absorb part of the deviations across groups);
            the bootstrap p-values (bootstrap_samples=) are not.

        Attributes set
        --------------
        fit_conditional : bool
            Whether the fit statistics were computed conditionally
            (conditional=True).
        item_restscore_table : pandas.DataFrame
            conditional=True only: item-restscore association (Kreiner):
            Goodman-Kruskal gamma of each item's score against its restscore
            (the total over the person's other items): Observed gamma,
            Expected gamma (of the expected table, from P(X_i = k | total);
            descriptive), SE (the observed gamma's asymptotic SE; descriptive),
            Simulated mean and Simulated SD (of the gamma in the conditional
            Monte Carlo draws), z ((observed - simulated mean) / simulated
            SD), p (two-sided, per restscore_p_method) and p (BH)
            (Benjamini-Hochberg adjusted). Every person who responded to the
            item is included.
        item_fit_bootstrap : pandas.DataFrame or None
            bootstrap_samples only: for infit and outfit, the observed mean
            square, the 95% band of its bootstrap distribution, the marginal
            p-value and the Westfall-Young p-value.
        q3_bootstrap : pandas.DataFrame or None
            bootstrap_samples only: Yen's Q3 (correlation of the conditional
            residuals) for every item pair, sorted from largest, with its
            mean and 95th percentile under the bootstrap and upper one-sided
            marginal and Westfall-Young p-values (local dependence shows as
            excess positive correlation).
        residual_contrast_bootstrap : dict or None
            bootstrap_samples only: the first residual contrast (largest
            eigenvalue of the correlations of the standardised conditional
            residuals), its bootstrap mean and 95th percentile (the
            simulation-based cutoff, Chou & Wang) and the one-sided p-value.
        person_conditional_p : pandas.Series
            conditional=True only: for each non-extreme person, the
            probability, given their total over the items they responded to,
            of a response pattern no more likely than theirs (estimated from
            conditional_samples patterns drawn exactly from the conditional
            distribution; NaN for a person with a single response).
        cat_prob_dict : dict
            {cat: DataFrame} of category probabilities for all persons and items.
        exp_score_df : pandas.DataFrame
            Expected scores (non-extreme persons only), shape (persons, items).
        info_df : pandas.DataFrame
            Fisher information values, shape (persons, items).
        kurtosis_df : pandas.DataFrame
            Fourth central moments, shape (persons, items).
        residual_df : pandas.DataFrame
            Raw residuals (observed - expected), shape (persons, items).
        std_residual_df : pandas.DataFrame
            Standardised residuals, shape (persons, items).
        item_infit_ms : pandas.Series
            Item infit mean-square statistics.
        item_outfit_ms : pandas.Series
            Item outfit mean-square statistics.
        item_infit_zstd : pandas.Series
            Item infit Z statistics (Wilson-Hilferty approximation).
        item_outfit_zstd : pandas.Series
            Item outfit Z statistics.
        threshold_infit_ms : pandas.Series
            Threshold-level infit MS (MultiIndex: item, threshold).
        threshold_outfit_ms : pandas.Series
            Threshold-level outfit MS.
        threshold_infit_zstd : pandas.Series
            Threshold-level infit Z.
        threshold_outfit_zstd : pandas.Series
            Threshold-level outfit Z.
        response_counts : pandas.Series
            Number of valid responses per item.
        item_facilities : pandas.Series
            Mean response / max_score per item.
        point_measure : pandas.Series
            Observed point-measure correlations per item.
        exp_point_measure : pandas.Series
            Expected point-measure correlations per item.
        csem_vector : pandas.Series
            Conditional SEM for each person.
        rsem_vector : pandas.Series
            Realistic SEM for each person.
        person_infit_ms : pandas.Series
            Person infit mean-square statistics.
        person_outfit_ms : pandas.Series
            Person outfit mean-square statistics.
        person_infit_zstd : pandas.Series
            Person infit Z statistics.
        person_outfit_zstd : pandas.Series
            Person outfit Z statistics.
        isi_central : float
            Item separation index based on central item locations (if test_stats).
        isi_thresholds : float or None
            Item separation index based on thresholds (if test_stats); with
            scale_groups, on the thresholds of the items in no group only
            (a group's thresholds are shared, as in RSM, which reports no
            threshold separation), None if every item is in a group; the
            same for threshold_strata and threshold_reliability.
        item_strata : float
            Number of statistically distinct item strata (if test_stats).
        item_reliability : float
            Item reliability coefficient (if test_stats).
        psi : float
            Person separation index (if test_stats).
        person_strata : float
            Number of statistically distinct person strata (if test_stats).
        person_reliability : float
            Person reliability coefficient (if test_stats).

        Returns
        -------
        None
        """

        if not hasattr(self, "thresholds_uncentred"):
            self.calibrate(constant=constant, method=method)
        if se and not hasattr(self, "threshold_se"):
            self.std_errors(
                interval=interval,
                no_of_samples=no_of_samples,
                constant=constant,
                method=method,
                seed=seed,
            )
        if not hasattr(self, "persons"):
            self.person_estimates(
                warm_corr=warm_corr,
                tolerance=tolerance,
                max_iters=max_iters,
                ext_score_adjustment=ext_score_adjustment,
            )
        if not se:
            test_stats = False

        df = self.responses.copy()
        scores = df.sum(axis=1)
        min_scores, max_scores = self._person_score_bounds(df)
        df = df[(scores > min_scores) & (scores < max_scores)]
        missing_mask = df.notna().astype(float)
        person_locations = self.persons.loc[df.index]

        # Safety net: exclude persons with extreme person location estimates.
        # Diverged NR iterations (e.g. near-perfect scorers on sparse response
        # patterns) can produce finite but astronomically large estimates such as
        # +117 logits. These are set to NaN in person() when non-convergence is
        # detected, but guard here as well against any that slip through.
        # |person location| > 20 logits is well beyond any plausible true parameter value
        # and would produce kurtosis/info^2 ~ 1e+60 in the outfit q-factor.
        person_locations = person_locations[person_locations.abs() <= 20]
        df = df.loc[person_locations.index]
        missing_mask = missing_mask.loc[person_locations.index]

        item_count = df.notna().sum(axis=0)
        person_count = df.notna().sum(axis=1)

        items_list = list(self.item_names)
        probs, cats_arr = self._cat_probs_matrix(
            person_locations.values, items_list, self.thresholds_uncentred
        )
        # probs: (C, N, I)

        # Store cat_prob_dict for downstream use (e.g. trim_cat_prob_dict)
        self.cat_prob_dict = {
            cat: pd.DataFrame(
                probs[cat], index=person_locations.index, columns=self.item_names
            )
            for cat in range(probs.shape[0])
        }
        if trim_cat_prob_dict:
            for cat in self.cat_prob_dict:
                self.cat_prob_dict[cat] = self.cat_prob_dict[cat].loc[df.index]

        self.log_likelihood = self._log_likelihood()

        n_persons = int(((scores > min_scores) & (scores < max_scores)).sum())
        k = int(self.thresholds_uncentred.notna().sum().sum()) - 1
        self.aic = 2 * k - 2 * self.log_likelihood
        self.bic = k * np.log(n_persons) - 2 * self.log_likelihood

        exp_score = (cats_arr[:, None, None] * probs).sum(axis=0)  # (N, I)
        self.exp_score_df = pd.DataFrame(
            exp_score, index=person_locations.index, columns=self.item_names
        )
        self.exp_score_df *= missing_mask

        dev = cats_arr[:, None, None] - exp_score[None, :, :]  # (C, N, I)
        info = (dev**2 * probs).sum(axis=0)  # (N, I)
        self.info_df = pd.DataFrame(
            info, index=person_locations.index, columns=self.item_names
        )
        self.info_df *= missing_mask

        kurtosis = ((dev**4) * probs).sum(axis=0)  # (N, I)
        self.kurtosis_df = pd.DataFrame(
            kurtosis, index=person_locations.index, columns=self.item_names
        )
        self.kurtosis_df *= missing_mask

        # Cell-level guard: exclude person-item cells where one category has
        # near-certain probability. This follows WINSTEPS convention (p > 0.9999).
        #
        # Why this is needed: _cat_probs_matrix() uses the log-sum-exp trick,
        # which correctly produces a very small positive info (rather than NaN
        # from exp-overflow as in the original). But kurtosis / info^2 in the
        # outfit q-factor then explodes. The person-level extreme-score filter
        # above (scores > 0 & scores < max_scores) removes persons with no
        # information at all, but does not catch the case where a non-extreme
        # person has an extreme response on a single easy or hard item.
        #
        # The p-based threshold is preferable to an info-based one because:
        #   (a) it has a direct probabilistic interpretation independent of
        #       item max score (unlike info, which scales with max_score^2)
        #   (b) it matches documented WINSTEPS exclusion criterion
        #   (c) 0.9999 corresponds to ~9.5 logits above/below the item threshold,
        #       well outside the range where the cell carries useful information
        P_THRESHOLD = 0.9999
        max_cat_prob = pd.DataFrame(
            probs.max(axis=0),  # (N, I): max prob across categories
            index=person_locations.index,
            columns=self.item_names,
        )
        degenerate_mask = max_cat_prob > P_THRESHOLD
        self.info_df[degenerate_mask] = np.nan
        self.kurtosis_df[degenerate_mask] = np.nan
        self.exp_score_df[degenerate_mask] = np.nan

        self.residual_df = self.responses.reindex(df.index) - self.exp_score_df
        self.std_residual_df = self.residual_df / (self.info_df**0.5)

        # --- Item fit ---
        self.item_outfit_ms = (self.std_residual_df**2).mean()
        self.item_infit_ms = (self.residual_df**2).sum() / self.info_df.sum()

        item_outfit_q = (
            ((self.kurtosis_df / (self.info_df**2)) / (item_count**2)).sum()
            - (1 / item_count)
        ) ** 0.5
        self.item_outfit_zstd = ((self.item_outfit_ms ** (1 / 3)) - 1) * (
            3 / item_outfit_q
        ) + (item_outfit_q / 3)

        item_infit_q = (
            (self.kurtosis_df - self.info_df**2).sum() / (self.info_df.sum() ** 2)
        ) ** 0.5
        self.item_infit_zstd = ((self.item_infit_ms ** (1 / 3)) - 1) * (
            3 / item_infit_q
        ) + (item_infit_q / 3)

        self.response_counts = self.responses.count(axis=0)
        self.item_facilities = self.responses.mean(axis=0) / self.max_score_vector

        (self.point_measure, self.exp_point_measure) = self.pt_meas(
            self.persons, self.exp_score_df, self.info_df
        )

        # --- Threshold fit (dichotomised) ---
        dich_thresh = {}
        for item in self.responses.columns:
            dich_thresh[item] = {}
            for t in range(self.max_score_vector[item]):
                col = (
                    self.responses[item].where(
                        self.responses[item].isin([t, t + 1]), np.nan
                    )
                    - t
                )
                dich_thresh[item][t + 1] = col

        dich_thresh_exp = {item: {} for item in self.responses.columns}
        dich_thresh_var = {item: {} for item in self.responses.columns}
        dich_thresh_kur = {item: {} for item in self.responses.columns}
        dich_residuals = {item: {} for item in self.responses.columns}
        dich_std_residuals = {item: {} for item in self.responses.columns}

        dich_thresh_count = {
            item: {
                t + 1: dich_thresh[item][t + 1].count()
                for t in range(self.max_score_vector[item])
            }
            for item in self.responses.columns
        }

        for item in self.responses.columns:
            thresh_val = self.thresholds_uncentred.loc[item].dropna()
            for t in range(self.max_score_vector[item]):
                diff = thresh_val.iloc[t]
                mm = dich_thresh[item][t + 1].notna().astype(float).replace(0, np.nan)

                p = 1.0 / (1.0 + np.exp(diff - self.persons))
                p_masked = p * mm

                dich_thresh_exp[item][t + 1] = p_masked
                var = p_masked * (1 - p_masked)
                dich_thresh_var[item][t + 1] = var

                # Kurtosis for binary item
                dich_thresh_kur[item][t + 1] = (
                    ((-p_masked) ** 4) * (1 - p_masked)
                    + ((1 - p_masked) ** 4) * p_masked
                ) * mm

                dich_residuals[item][t + 1] = dich_thresh[item][t + 1] - p_masked
                dich_std_residuals[item][t + 1] = dich_residuals[item][t + 1] / (
                    var**0.5
                )

        def _concat_series(nested_dict):
            """Helper: flatten {item: {t: Series}} -> MultiIndex Series."""
            return pd.concat(
                {item: pd.Series(nested_dict[item]) for item in self.responses.columns},
                keys=self.responses.columns,
            )

        self.threshold_outfit_ms = _concat_series(
            {
                item: {
                    t
                    + 1: (
                        (dich_std_residuals[item][t + 1] ** 2).sum()
                        / dich_thresh_count[item][t + 1]
                        if dich_thresh_count[item][t + 1] > 0
                        else np.nan
                    )
                    for t in range(self.max_score_vector[item])
                }
                for item in self.responses.columns
            }
        )

        self.threshold_infit_ms = _concat_series(
            {
                item: {
                    t
                    + 1: (
                        (dich_residuals[item][t + 1] ** 2).sum()
                        / dich_thresh_var[item][t + 1].sum()
                        if dich_thresh_var[item][t + 1].sum() > 0
                        else np.nan
                    )
                    for t in range(self.max_score_vector[item])
                }
                for item in self.responses.columns
            }
        )

        threshold_outfit_q_raw = _concat_series(
            {
                item: {
                    t
                    + 1: (
                        (
                            (
                                dich_thresh_kur[item][t + 1]
                                / (dich_thresh_var[item][t + 1] ** 2)
                            )
                            / (dich_thresh_count[item][t + 1] ** 2)
                        ).sum()
                        - (1 / dich_thresh_count[item][t + 1])
                        if dich_thresh_count[item][t + 1] > 0
                        else np.nan
                    )
                    for t in range(self.max_score_vector[item])
                }
                for item in self.responses.columns
            }
        )
        threshold_outfit_q = threshold_outfit_q_raw**0.5
        self.threshold_outfit_zstd = ((self.threshold_outfit_ms ** (1 / 3)) - 1) * (
            3 / threshold_outfit_q
        ) + (threshold_outfit_q / 3)

        threshold_infit_q = (
            _concat_series(
                {
                    item: {
                        t
                        + 1: (
                            (
                                dich_thresh_kur[item][t + 1]
                                - dich_thresh_var[item][t + 1] ** 2
                            ).sum()
                            / (dich_thresh_var[item][t + 1].sum() ** 2)
                            if dich_thresh_var[item][t + 1].sum() > 0
                            else np.nan
                        )
                        for t in range(self.max_score_vector[item])
                    }
                    for item in self.responses.columns
                }
            )
            ** 0.5
        )
        self.threshold_infit_zstd = ((self.threshold_infit_ms ** (1 / 3)) - 1) * (
            3 / threshold_infit_q
        ) + (threshold_infit_q / 3)

        person_location_deviation = self.persons - self.persons.mean()

        # Threshold point-measure correlations
        pm_num = _concat_series(
            {
                item: {
                    t
                    + 1: (
                        (dich_thresh[item][t + 1] - dich_thresh[item][t + 1].mean())
                        * person_location_deviation
                    ).sum()
                    for t in range(self.max_score_vector[item])
                }
                for item in self.responses.columns
            }
        )
        pm_den = _concat_series(
            {
                item: {
                    t
                    + 1: (
                        (
                            (dich_thresh[item][t + 1] - dich_thresh[item][t + 1].mean())
                            ** 2
                        ).sum()
                        * (person_location_deviation**2).sum()
                    )
                    ** 0.5
                    for t in range(self.max_score_vector[item])
                }
                for item in self.responses.columns
            }
        )
        self.threshold_point_measure = pm_num / pm_den

        exp_pm_dict = {
            item: {
                t
                + 1: (
                    dich_thresh_exp[item][t + 1] - dich_thresh_exp[item][t + 1].mean()
                    if dich_thresh_exp[item][t + 1].count() > 0
                    else np.nan
                )
                for t in range(self.max_score_vector[item])
            }
            for item in self.responses.columns
        }
        exp_pm_num = _concat_series(
            {
                item: {
                    t + 1: (exp_pm_dict[item][t + 1] * person_location_deviation).sum()
                    for t in range(self.max_score_vector[item])
                }
                for item in self.responses.columns
            }
        )
        exp_pm_den_raw = _concat_series(
            {
                item: {
                    t
                    + 1: (
                        (exp_pm_dict[item][t + 1] ** 2) + dich_thresh_var[item][t + 1]
                    ).sum()
                    for t in range(self.max_score_vector[item])
                }
                for item in self.responses.columns
            }
        )
        exp_pm_den = (exp_pm_den_raw * (person_location_deviation**2).sum()) ** 0.5
        self.threshold_exp_point_measure = exp_pm_num / exp_pm_den

        self.threshold_rmsr = (
            _concat_series(
                {
                    item: {
                        t
                        + 1: (
                            (dich_residuals[item][t + 1] ** 2).sum()
                            / dich_residuals[item][t + 1].count()
                            if dich_residuals[item][t + 1].count() > 0
                            else np.nan
                        )
                        for t in range(self.max_score_vector[item])
                    }
                    for item in self.responses.columns
                }
            )
            ** 0.5
        )

        diff_num = _concat_series(
            {
                item: {
                    t
                    + 1: (
                        (
                            self.persons
                            - self.thresholds_uncentred.loc[item].dropna().iloc[t]
                        )
                        * dich_residuals[item][t + 1]
                    ).sum()
                    for t in range(self.max_score_vector[item])
                }
                for item in self.responses.columns
            }
        )
        diff_den = _concat_series(
            {
                item: {
                    t
                    + 1: (
                        dich_thresh_var[item][t + 1]
                        * (
                            self.persons
                            - self.thresholds_uncentred.loc[item].dropna().iloc[t]
                        )
                        ** 2
                    ).sum()
                    for t in range(self.max_score_vector[item])
                }
                for item in self.responses.columns
            }
        )
        self.threshold_discrimination = 1 + diff_num / diff_den
        self._scale_group_threshold_fit(
            dich_thresh,
            dich_thresh_exp,
            dich_thresh_var,
            dich_thresh_kur,
            dich_residuals,
            dich_std_residuals,
            dich_thresh_count,
            person_location_deviation,
        )

        # --- Person fit ---
        self.csem_vector = 1.0 / (self.info_df.sum(axis=1) ** 0.5)
        # Wright's (1996) realistic SE, model SE x sqrt(person infit), with the infit conditional on the total
        self.rsem_vector = self._realistic_sem(self.csem_vector)

        self.person_outfit_ms = (self.std_residual_df**2).mean(axis=1)
        self.person_outfit_ms.name = "Outfit MS"
        self.person_infit_ms = (self.residual_df**2).sum(axis=1) / self.info_df.sum(
            axis=1
        )
        self.person_infit_ms.name = "Infit MS"

        base_df = self.kurtosis_df / (self.info_df**2)
        base_df = base_df.div(person_count**2, axis=0)
        person_outfit_q = (base_df.sum(axis=1) - 1 / person_count) ** 0.5
        self.person_outfit_zstd = ((self.person_outfit_ms ** (1 / 3)) - 1) * (
            3 / person_outfit_q
        ) + (person_outfit_q / 3)
        self.person_outfit_zstd.name = "Outfit Z"

        person_infit_q = (
            (self.kurtosis_df - self.info_df**2).sum(axis=1)
            / (self.info_df.sum(axis=1) ** 2)
        ) ** 0.5
        self.person_infit_zstd = ((self.person_infit_ms ** (1 / 3)) - 1) * (
            3 / person_infit_q
        ) + (person_infit_q / 3)
        self.person_infit_zstd.name = "Infit Z"

        # --- Test-level fit ---
        if test_stats:
            thresh_flat = np.concatenate(
                [
                    self.thresholds_uncentred.loc[item].dropna().values
                    for item in self.responses.columns
                ]
            )
            se_flat = np.concatenate(
                [self.threshold_se[item] for item in self.responses.columns]
            )
            self.threshold_list = thresh_flat
            self.threshold_se_list = se_flat

            self.isi_central = (self.items.var() / (self.item_se**2).mean() - 1) ** 0.5
            self.item_strata = (4 * self.isi_central + 1) / 3
            self.item_reliability = self.isi_central**2 / (1 + self.isi_central**2)

            # threshold separation: item-specific thresholds only (with scale_groups, the items in no group)
            free = [
                self.responses.columns[i]
                for i in self._ungrouped_positions(list(self.responses.columns))
            ]
            if len(free) < len(self.responses.columns):
                thresh_flat = (
                    np.concatenate(
                        [self.thresholds_uncentred.loc[n].dropna().values for n in free]
                    )
                    if free
                    else np.zeros(0)
                )
                se_flat = (
                    np.concatenate([self.threshold_se[n] for n in free])
                    if free
                    else np.zeros(0)
                )
            self._test_thresholds = thresh_flat
            if len(thresh_flat):
                self.isi_thresholds = (
                    thresh_flat.var() / (se_flat**2).mean() - 1
                ) ** 0.5
                self.threshold_strata = (4 * self.isi_thresholds + 1) / 3
                self.threshold_reliability = self.isi_thresholds**2 / (
                    1 + self.isi_thresholds**2
                )
            else:
                self.isi_thresholds = self.threshold_strata = (
                    self.threshold_reliability
                ) = None

            self._set_person_separation(self.rsem_vector, self.csem_vector)

        self.fit_conditional = False
        if conditional:
            self._apply_conditional_fit(
                samples=conditional_samples,
                restscore_p_method=restscore_p_method,
                seed=seed,
                bootstrap_samples=bootstrap_samples,
                q1_groups=q1_groups,
                q1_overall_samples=q1_overall_samples,
                q1_overall_exceedances=q1_overall_exceedances,
            )
        elif bootstrap_samples:
            raise ValueError("bootstrap_samples= needs conditional=True.")

        # ------------------------------------------------------------------
        # Residual correlation / PCA
        # ------------------------------------------------------------------

    def _item_locations_for_split(self):
        """Central item locations (global_fit(method='martin-lof', split='median'))."""
        return self.items

    def _cml_max_scores(self, items):
        """Maximum score of each item (Martin-Lof score tables)."""
        return self.max_score_vector.reindex(items).to_numpy(dtype=float)

    def _pair_terms(self, X):
        """Each person's part of the raw pairwise matrix (_build_pairwise_matrix) for responses X, as terms
        (U, V) whose rows' outer products u v' sum to it, and the mask of comparisons between different
        items."""
        Ks = [int(k) for k in self.max_score_vector.reindex(self.item_names)]
        rows, cols = [], []
        for i, K in enumerate(Ks):
            onehot = np.zeros((X.shape[0], K + 1))
            valid = ~np.isnan(X[:, i])
            onehot[valid, X[valid, i].astype(int)] = 1.0
            rows.append(onehot[:, 1:])
            cols.append(onehot[:, :K])
        owner = np.repeat(np.arange(len(Ks)), Ks)
        return [(np.hstack(rows), np.hstack(cols))], (
            owner[:, None] != owner[None, :]
        ).astype(float)

    def _estimator_influence(self, X):
        """_threshold_influence() for estimation='pair' (PAIR's estimating equations) and 'cp-full-rcl' or
        'cpat-rcl' (the persons' composite-likelihood scores times the inverse of its penalised information).
        """
        if self.estimation in ("cp-full-rcl", "cpat-rcl"):
            st = self._rcl_state
            Ks = [int(k) for k in self.max_score_vector.reindex(self.item_names)]
            S = _rcl.pcm_person_scores(X, Ks, st["b"], st.get("cpat", False))
            A = st["A"]
            return S @ A @ np.linalg.solve(st["info"], A.T)
        return self._pair_influence(X)

    def _cml_threshold_list(self, items):
        """Fitted uncentred thresholds per item, as cond_loglik takes them (with the unused-category
        markers after unused_categories='null')."""
        if getattr(self, "_cml_marked", None) is not None:
            names = list(self.item_names)
            off = np.concatenate(
                [[0], np.cumsum(self.max_score_vector.reindex(names))]
            ).astype(int)
            per = {
                n: self._cml_marked[off[i] : off[i + 1]] for i, n in enumerate(names)
            }
            return [per[n] for n in items]
        return [
            self.thresholds_uncentred.loc[n].dropna().values.astype(float)
            for n in items
        ]

    def _cml_free_parameters(self):
        """Free parameters of the CML fit (uncentred thresholds, centred; after unused_categories='null',
        one fewer for each unused category)."""
        if getattr(self, "_cml_marked", None) is not None:
            return int(self._cml_A.shape[1])
        if getattr(self, "_scale_group_A", None) is not None:
            return int(self._scale_group_A.shape[1])
        return int(self.max_score_vector.reindex(self.item_names).sum()) - 1

    def _cml_design(self, n_thresholds):
        """The design A of the CML thresholds b = A @ theta: grouped rating scales' (scale_groups), else as
        Rasch._cml_design."""
        if getattr(self, "_scale_group_A", None) is not None:
            return self._scale_group_A
        return super()._cml_design(n_thresholds)

    def _global_fit_subset(self, idx, items=None, cml_hessian=None):
        """Calibrated PCM on a subset of persons (global_fit()); items restricts
        the items (all by default)."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            resp = self._answered_items(
                self.responses.loc[idx, items if items is not None else slice(None)]
            )
            m = PCM(
                resp,
                max_score_vector=self.max_score_vector.loc[resp.columns].tolist(),
                validate=False,
            )
            m._cml_fixed_hessian = (
                cml_hessian  # chord method for CML (Monte Carlo replicates)
            )
            m.calibrate(
                **self._calibration_kw(
                    unused_categories=getattr(self, "_cml_unused_fit", None),
                    ridge=self._fixed_ridge(),
                )
            )
        m.se_method = getattr(
            self, "se_method", None
        )  # CML: Hessian or sandwich, as the object
        return m

    @staticmethod
    def _global_fit_params(m, small_sample=False, covariance=True):
        """(labels, estimates, covariance, comparable mask, location blocks) for
        global_fit(): all uncentred thresholds; those next to a category
        unused in this group are marked not comparable."""
        x = m.responses.to_numpy(dtype=float)
        labels, est, ok = [], [], []
        for i, item in enumerate(m.item_names):
            thr = m.thresholds_uncentred.loc[item].dropna().values.astype(float)
            for k in range(1, int(m.max_score_vector[item]) + 1):
                labels.append(f"{item}, threshold {k}")
                est.append(thr[k - 1])
                ok.append((x[:, i] == k).sum() > 0 and (x[:, i] == k - 1).sum() > 0)
        est = np.array(est)
        V = (
            m._threshold_covariance(small_sample=small_sample)[0]
            if covariance
            else None
        )
        return labels, est - est.mean(), V, np.array(ok), [np.arange(len(est))]

    def andersen_lr_test(
        self,
        split_by="person_location",
        covariate=None,
        warm_corr=True,
        tolerance=0.00001,
        max_iters=100,
        ext_score_adjustment=0.5,
        constant=None,
        method="log-lik",
        log_lik_tol=0.000001,
    ):
        """
        Andersen (1973) likelihood ratio test of parameter invariance.

        Deprecated (a FutureWarning): use global_fit(). With scale_groups it
        calls global_fit(method='andersen', split=split_by,
        covariate=covariate) (Andersen's conditional likelihood ratio under
        estimation='cml', its composite version under 'cp-full-rcl'), the
        groups calibrated with the object's last calibrate() settings; the
        other arguments are then ignored, and the results are in
        global_fit_summary.

        split_by='person_location'/'score' (general model-fit / invariance testing)
        is disabled (raises NotImplementedError).
        split_by='exogenous' (DIF testing) is unaffected and remains fully
        supported.

        Splits persons into two groups, fits the model separately in each
        group, and tests whether item parameters are invariant across
        groups. Groups are formed either by a median split on person location or
        raw score, or by an exogenous person covariate (e.g. Gender) for
        differential item functioning.

        Parameters
        ----------
        split_by : str, default 'person_location'
            Split criterion: 'person_location' (ML person estimates, median split),
            'score' (raw scores, median split), or 'exogenous' (an
            external person covariate — requires `covariate` and
            self.exogenous to be set). 'exogenous' requires the covariate
            to have exactly two distinct non-null values; covariates with
            more than two levels are not supported here — use dif_test()
            instead, which supports multi-level covariates directly.
        covariate : str or None, default None
            Column name in self.exogenous to split by. Required (and
            only used) when split_by='exogenous'. Persons with a missing
            value for this covariate are excluded from both groups and
            from the full-sample comparison fit, so the LR decomposition
            stays valid.
        warm_corr : bool, default True
            Warm bias correction for person location estimates.
        tolerance, max_iters, ext_score_adjustment : floats
            Person estimation kwargs passed to group models.
        constant, method, log_lik_tol : floats
            Calibration kwargs passed to group models.

        Attributes set
        --------------
        andersen_lr : float
            Likelihood ratio statistic. Each group's log-likelihood
            (the H1 side) is computed by plugging in person location estimates
            from the pooled (combined-group) model rather than the
            group's separately-fit person locations, so the comparison
            differs from the pooled model only in item parameters —
            otherwise nuisance person location parameters are re-optimised
            independently on each side, inflating the statistic beyond
            what df accounts for.
        andersen_df : int
            Degrees of freedom (total thresholds across all items - 1).
        andersen_p : float
            p-value from chi-squared distribution.
        andersen_groups : dict
            {group_name: PCM} — fitted group models for inspection. Group
            names are 'low'/'high' for split_by='person_location'/'score', or the
            two observed covariate values for split_by='exogenous'.
        andersen_summary : pandas.Series
            LR statistic, df, and p-value.
        """
        if getattr(self, "scale_groups", None):
            warnings.warn(
                "andersen_lr_test() is deprecated and will be removed in a future release; use "
                "global_fit(method='andersen', split=...).",
                FutureWarning,
                stacklevel=2,
            )
            return self.global_fit(
                method="andersen", split=split_by, covariate=covariate
            )
        warnings.warn(
            "andersen_lr_test() is deprecated; use global_fit() (Wald), which is "
            "calibrated for any split, including split='exogenous' with "
            "covariate=. global_fit(method='andersen') is reserved for "
            "conditional maximum likelihood estimates (planned).",
            FutureWarning,
            stacklevel=2,
        )
        from raschpy.pcm import PCM

        if split_by not in ("person_location", "score", "exogenous"):
            raise ValueError(
                "split_by must be 'person_location', 'score', or 'exogenous'"
            )

        if split_by in ("person_location", "score"):
            raise NotImplementedError(
                "andersen_lr_test(split_by='person_location'/'score') is disabled as a "
                "general Rasch model-fit / parameter-invariance test. A 2026-07 "
                "simulation study (varying N from 100 to 4000) found the LR "
                "statistic floors to 0 (p=1.0, 'no misfit') in 30-90% of "
                "replications depending on model and N, and the floor rate does "
                "NOT improve with more data. A follow-up power study injecting "
                "genuine item-location differences of up to 3 logits between "
                "the compared groups found the rejection rate and mean LR do not "
                "respond to the true effect size at all — the test has no "
                "demonstrated power in either direction. Root cause: PAIR/CPAT "
                "are matrix-algebraic pairwise-comparison estimators, not "
                "likelihood methods of any kind (not even pseudo-likelihood) — "
                "they do not maximise the Rasch response likelihood that "
                "_log_likelihood() evaluates afterward. A valid LR test requires "
                "both the restricted and unrestricted models to be fit by "
                "maximising the same likelihood surface, so that the "
                "unrestricted model's log-likelihood is guaranteed >= the "
                "restricted model's; PAIR/CPAT gives no such guarantee, and "
                "there is no reason to expect the gap to close with more data, "
                "since neither was ever targeting the likelihood surface. This "
                "will be re-enabled once a genuine (C)ML calibration path is "
                "available for this test. NOTE: this does NOT extend to "
                "split_by='exogenous' or to dif_test() (Wald test, per-item LR "
                "test, and omnibus LR test) — those were separately verified via "
                "simulation to have correct null calibration and power that "
                "scales cleanly with true DIF magnitude, and remain fully "
                "supported."
            )

        if not hasattr(self, "thresholds_uncentred"):
            self.calibrate(constant=constant, method=method, log_lik_tol=log_lik_tol)
        if not hasattr(self, "persons"):
            self.person_estimates(
                warm_corr=warm_corr,
                tolerance=tolerance,
                max_iters=max_iters,
                ext_score_adjustment=ext_score_adjustment,
            )

        scores = self.responses.sum(axis=1)
        min_scores, max_scores = self._person_score_bounds(self.responses)
        non_extreme = self.responses.index[
            (scores > min_scores) & (scores < max_scores)
        ]

        group_idx = self._resolve_andersen_groups(
            split_by, covariate, non_extreme, self.persons, scores
        )

        # Full-model LL restricted to persons in either group
        combined_idx = group_idx[list(group_idx)[0]].append(
            group_idx[list(group_idx)[1]]
        )

        # Re-estimate full model on combined subset so the LR comparison is fair
        m_full = PCM(self.responses.loc[combined_idx], self.max_score_vector)
        m_full.calibrate(constant=constant, method=method, log_lik_tol=log_lik_tol)
        m_full.person_estimates(
            warm_corr=warm_corr,
            tolerance=tolerance,
            max_iters=max_iters,
            ext_score_adjustment=ext_score_adjustment,
        )
        ll_full = m_full._log_likelihood()

        group_lls = {}
        group_models = {}
        for name, idx in group_idx.items():
            m = PCM(self.responses.loc[idx], self.max_score_vector)
            m.calibrate(constant=constant, method=method, log_lik_tol=log_lik_tol)
            m.person_estimates(
                warm_corr=warm_corr,
                tolerance=tolerance,
                max_iters=max_iters,
                ext_score_adjustment=ext_score_adjustment,
            )
            pooled_persons = m_full.persons.reindex(m.responses.index)
            group_lls[name] = m._log_likelihood(persons=pooled_persons)
            group_models[name] = m

        lr = -2 * (ll_full - sum(group_lls.values()))
        if lr < 0:
            warnings.warn(
                "Andersen LR statistic is negative due to PAIR estimation approximation "
                "and has been floored at 0. This indicates no evidence of misfit.",
                UserWarning,
            )
            lr = 0.0
        df = int(self.thresholds_uncentred.notna().sum().sum()) - 1

        self.andersen_lr = lr
        self.andersen_df = df
        self.andersen_p = float(chi2.sf(lr, df))
        self.andersen_groups = group_models
        self.andersen_summary = pd.Series(
            {"LR statistic": lr, "df": df, "p-value": self.andersen_p},
            name="Andersen LR test",
        )

    def _with_scale_group_level(self, table):
        """With scale_groups: table (indexed by item) with a Scale group level added, rows (Scale group, Item), an
        item in no group labelled by its name (as threshold_stats_uncentred); unchanged otherwise.
        """
        if not getattr(self, "scale_groups", None):
            return table
        label = {n: g for g, items in self._scale_group_blocks() for n in items}
        items = list(table.index)
        table = table.copy()
        table.index = pd.MultiIndex.from_arrays(
            [[label.get(n, n) for n in items], items], names=["Scale group", "Item"]
        )
        return table

    def _composite_dif_free_design(self, names, Ks):
        """dif_test()'s composite tests: the free directions of these items' thresholds, those of their scale
        groups' design with scale_groups (a group's shared pattern once), else every threshold free less the
        common shift."""
        groups = getattr(self, "scale_groups", None)
        if groups:
            kept = {g: [n for n in v if n in set(names)] for g, v in groups.items()}
            return PCM._scale_group_design(
                list(names), list(Ks), {g: v for g, v in kept.items() if v}
            )
        return _rcl.zero_sum_basis(int(sum(Ks)))

    def _composite_dif_penalty(self, names, Ks):
        """dif_test()'s composite fits: PCM's ridge at the object's weight (on the items in no scale group), or
        None."""
        ridge = self._fixed_ridge()
        if not ridge:
            return None
        return self._block_ridge(
            list(names), list(Ks), np.zeros(int(sum(Ks))), ridge, rcl=True
        )[1]

    def _dif_threshold_blocks(self, common_items):
        """dif_test()'s threshold-structure DIF: [(label, item)] in item order, an item in no scale group by
        itself, each scale group once (labelled by its name, its widths those of its first common item: the
        group's shared widths)."""
        common = [n for n in self.item_names if n in set(common_items)]
        if not getattr(self, "scale_groups", None):
            return [(n, n) for n in common]
        out = []
        for label, items in self._scale_group_blocks():
            first = next((n for n in items if n in set(common)), None)
            if first is not None:
                out.append((label, first))
        return out

    def _dif_shape_df(self, common_items):
        """Threshold-shape parameters of the common items (dif_test's omnibus_scope='full'): K - 1 per item in no
        scale group, K - 1 once per scale group with a common item."""
        common = set(common_items)
        groups = getattr(self, "scale_groups", None) or {}
        member = {n for items in groups.values() for n in items}
        df = sum(
            int(self.max_score_vector[n]) - 1
            for n in self.item_names
            if n in common and n not in member
        )
        df += sum(
            int(self.max_score_vector[items[0]]) - 1
            for items in groups.values()
            if any(n in common for n in items)
        )
        return df

    def _dif_block_weights(self, hweights, row_index, common_items):
        """dif_test(size_adjust=True): the harmonic-mean information weight of each dcf_table row: an
        item's own, or, for a scale group, the sum over its common items."""
        groups = getattr(self, "scale_groups", None) or {}
        out = []
        for label, k in row_index:
            items = (
                [n for n in groups[label] if n in set(common_items)]
                if label in groups
                else [label]
            )
            out.append(sum(float(hweights.get((n, k), np.nan)) for n in items))
        return np.array(out)

    @_progress.with_progress
    def dif_test(
        self,
        covariate=None,
        reference=None,
        selection_method="wald",
        corr_tol=0.95,
        sd_ratio_tol=1.1,
        min_anchors=2,
        wald_alpha=0.05,
        test="wald",
        omnibus=True,
        omnibus_scope="item",
        welch=None,
        size_adjust=False,
        reference_n=100,
        dcf_cap=15000,
        correction="bh",
        alpha=0.05,
        logit_threshold=0.43,
        category=False,
        category_thresholds=(0.43, 0.64),
        category_alpha=0.05,
        no_of_samples=500,
        plot=False,
        plot_kwargs=None,
        warm_corr=True,
        tolerance=0.00001,
        max_iters=100,
        ext_score_adjustment=0.5,
        constant=None,
        method=None,
        matrix_power=None,
        log_lik_tol=None,
        seed=None,
        missing="exclude",
        split=None,
        split_prop=0.5,
    ):
        """
        Differential Item Functioning (DIF) test by an exogenous person
        covariate (e.g. Gender, L1).

        Splits non-extreme persons into groups by the named column in
        self.exogenous, designates one group as the reference (by default
        the largest), and compares each other ("focal") group against it
        individually — a reference-group design, not all-pairwise.

        Each group is calibrated on the items its persons responded to, and only items shared
        by both groups are compared (ValueError if there are none, possible
        with more than two groups). In the omnibus test, items only one
        group responded to are held at their pooled values, and the pooled person
        locations are shifted by the difference between the pooled and
        group models' mean locations over the shared items, since each
        model is centred over the items it was fitted to.

        Two independent components are tested:

        1. Item-location DIF: both groups are calibrated independently
           (each self-centred), then purified onto a common item scale
           before testing — so that genuine DIF items cannot contaminate
           the scale used to test for DIF in the first place — via either
           _wald_anchor_selection() (default) or _robust_anchor_selection().
           Each item's standard error includes the variability of choosing the
           anchor items from the data: the selection is repeated on draws from
           the two groups' sampling distributions (bootstrap resamples, or
           normal draws with the estimates' covariance), shifted so that the
           tested item and the anchors kept on the observed data have no group
           difference. When DIF affects a large share of few common items (for
           example 2 of 6), DIF-free items are flagged more often than alpha
           (up to about 0.13 at alpha = 0.05 in simulations), as with any
           purification; a UserWarning is given when the selection keeps fewer
           than half of the common items.
           Item-level DIF is then tested via a per-item Wald test
           (test='wald', default), a per-item likelihood-ratio test
           (test='lr'), or both (test='both'). An omnibus LR test
           (Andersen-style: reference vs focal, all items jointly) runs
           by default (omnibus=True). The Wald test uses bootstrap
           standard errors from std_errors(), computed for both groups
           regardless of selection_method (so selection_method='wald'
           costs nothing extra here). The LR test (per-item and omnibus)
           needs person locations instead, which are otherwise never
           estimated by this method — see SLM's dif_test docstring for
           the exact per-item LR mechanics (H1 = each group's
           natively-calibrated fit, computed once; H0_i = item i's
           location pooled across groups, precision-weighted, with that
           item's row in thresholds_uncentred rebuilt from the pooled
           value plus that group's centred category shape for the
           item, then that group's person locations re-estimated). Results in
           self.dif_table and self.dif_omnibus_table.

        2. Threshold-structure DIF (DCF, differential category functioning):
           tested via each item's category
           *widths* (self.thresholds[k+1] - self.thresholds[k]), not raw
           threshold locations — locations are partial sums of widths, so
           a single genuine width change cascades into every downstream
           threshold location, smearing/mis-localising the signal if
           tested directly; widths isolate it to the one category that
           actually changed. Like RSM's shared threshold vector, these are
           not translated by the item-scale purification in (1). Each
           item's widths are Wald-tested category-by-category, reference
           vs. focal, using cat_width_se (from std_errors() — differenced
           *within* each bootstrap resample before taking the std, so it
           already reflects Cov(threshold_k, threshold_{k+1}) without a
           separate covariance term). Each item's category-width tests
           form their multiple-comparison correction pool, independent
           of other items and of the item-location correction pool in (1).
           Not affected by test=/omnibus= — those only govern component
           (1). Results in self.dcf_table.

        With scale_groups (estimation='cml' or 'cp-full-rcl'), the reference
        and focal groups' models are calibrated with the scale groups:
        item-location DIF is per item as above; threshold-structure DIF is
        tested once per scale group, on its shared category widths (rows
        (Scale group, Category), an item in no group labelled by its name,
        with its own correction pool, as RSM's one threshold vector); the
        omnibus test frees each common item's location and, with
        omnibus_scope='full', each group's shared pattern once and each
        ungrouped item's own (nested conditional fits under 'cml',
        nested composite fits under 'cp-full-rcl'). So one group of all
        items gives RSM's results and no groups PCM's. size_adjust's DCF cap
        uses the sum of a group's items' information weights.

        Parameters
        ----------
        covariate : str
            Column name in self.exogenous to group persons by.
        reference : str or None, default None
            Value of `covariate` to use as the reference group. If None,
            the largest group is used.
        selection_method : {'wald', 'robust_z', 'none'}, default 'wald'
            Only affects the item-location component — threshold-structure
            DIF is never purified/shifted.
            'wald': _wald_anchor_selection() — per-item significance test
            (t = (reference - (focal + tc)) / SE, tc precision-weighted,
            sequential exclusion). SE counts both groups' errors in the
            item's deviation from tc (each group's covariance matrix, or
            its bootstrap resamples, the item's own share of tc removed),
            and t is referred to a t-distribution with Welch-Satterthwaite
            degrees of freedom from the two groups' person counts. Uses
            wald_alpha and min_anchors.
            'robust_z': _robust_anchor_selection() — Iglewicz & Hoaglin
            modified z-score / MAD-based iterative trim (corr_tol,
            sd_ratio_tol, min_anchors) — no significance test, purely
            descriptive-statistics based.
            'none': plain mean shift over every common item, no trimming.
        corr_tol, sd_ratio_tol : floats
            Passed to _robust_anchor_selection() (selection_method=
            'robust_z' only).
        min_anchors : int, default 2
            Floor on surviving shared items — passed to whichever
            selection method is active ('robust_z' or 'wald'). The
            standard errors include the variability of choosing the
            anchors from the data, so a small anchor set widens them
            rather than biasing the test (calibrate_anchor keeps a
            floor of 6, for a fixed link).
        wald_alpha : float, default 0.05
            Significance level for each item's Wald test during
            purification (selection_method='wald' only) — distinct from
            `alpha` below, which governs DIF flagging itself.
        test : {'wald', 'lr', 'both'}, default 'wald'
            Per-item item-location DIF test(s) to compute. 'wald' matches
            prior behaviour exactly (no added cost). 'lr'/'both'
            additionally compute the per-item likelihood-ratio test (extra
            cost: two person-location re-estimations per item per focal group).
            The existing 'Flagged' column in dif_table always reflects the
            Wald test; 'Flagged_LR' is added when test is 'lr' or 'both'.
            Does not affect dcf_table.
            With PAIR estimates, test='lr'/'both' is mildly liberal;
            test='wald' (the default) is preferred. With CML estimates, the
            per-item test is a conditional likelihood ratio between nested
            CML fits of the combined reference and focal persons, linked
            through the anchors as below, on chi-square(1).
            With estimation='cp-full-rcl' or 'cpat-rcl', the per-item and
            omnibus LR tests are instead composite likelihood ratios between
            nested fits of the pairwise conditional likelihood, which
            involve no person locations: the pooled fit of the reference and
            focal persons against the same fit plus a focal-group location
            shift on the item (the items the anchor selection left out
            shifted freely in both fits, so that, as for the Wald test, the
            groups are linked through the anchors) or on every shared item
            (omnibus), referred to a weighted sum of chi-square(1) variables
            (Kent, 1982). In null simulations (12 items; SLM, RSM, PCM and
            PCM with scale groups; 400 and 1,200 persons; all items or 4
            shared) they rejected 0.030-0.054 (per item) and 0.013-0.073
            (omnibus) at alpha = 0.05, and the per-item test matched the
            Wald test's power and its false flags of DIF-free items.
        omnibus : bool, default True
            If True, also runs an Andersen-style omnibus LR test
            (reference vs. focal, every item jointly) per focal group for
            the item-location component, stored in dif_omnibus_table.
            Cheap relative to the per-item LR test — one extra combined-
            group model fit per focal group, not per item. The H1 side
            (ll_ref + ll_focal) plugs in person location estimates from the pooled
            reference+focal model rather than each group's separately-
            fit person locations — otherwise the two sides of the comparison
            re-optimise nuisance person location parameters independently, which
            inflates the LR statistic beyond what df=k-1 accounts for. This
            alone is enough for SLM/RSM (confirmed by null-DIF simulation:
            ~1.3-1.7x nominal Type I error with own-group person locations, ~nominal
            with pooled person locations) but NOT for PCM — see omnibus_scope.
            With CML estimates (calibrate(estimation='cml')) the
            omnibus test is instead a conditional likelihood
            ratio between nested CML fits to the combined
            reference and focal data: the pooled fit, against
            the pooled fit plus a focal-group location shift on
            each common item, the threshold shapes kept common
            (omnibus_scope='full': all of each common item's
            thresholds free) (df = common items - 1; 'full':
            their thresholds - 1), which involves no person
            locations.
        omnibus_scope : {'item', 'full'}, default 'item'
            Unlike SLM (no thresholds) or RSM (one shared threshold vector
            for the whole test), PCM has a separate threshold/category-
            structure per item. Each group's thresholds_uncentred still differs
            freely from the pooled model's even after pooling person locations,
            adding items*(max_score-1) unaccounted-for free parameters to
            the H1 side — confirmed by null-DIF simulation to inflate the
            omnibus test massively (~0.6 rejection rate at nominal 0.05,
            essentially unrelated to the person-location-pooling fix above, which
            barely moves it). Two ways to correctly account for this,
            corresponding to the classic uniform-vs-non-uniform DIF
            distinction:
            'item' (default) — an omnibus test of uniform DIF only.
            Isolates item-location DIF specifically, matching SLM/RSM's
            df=k-1 scope. Holds both person locations AND each item's category
            step-shape fixed at the pooled model's values, then re-optimises
            only a single location shift per item via Newton-Raphson
            (mirroring person()'s location-estimation loop, see
            _item_location_log_likelihood) — this isolates exactly the
            item-location parameter difference the df already accounts for.
            A constant group difference in log-odds at every category
            transition is the textbook definition of uniform DIF. Confirmed
            by null-DIF simulation: ~nominal rejection rate. Slower than
            'full' (one Newton-Raphson pass per focal group, similar cost to
            an extra person-location re-estimation).
            'full' — a joint omnibus test of uniform DIF *and* differential
            category functioning (DCF), the Rasch/PCM-family analogue of
            non-uniform DIF (Rasch-family models fix discrimination equal
            across groups by construction, so there's no literal
            group x person-location interaction slope to test the way 2PL/logistic-
            regression DIF methods do — DCF, i.e. the category/threshold
            structure itself differing by group so the group gap varies
            across categories, is how a non-uniform-like effect manifests
            here instead). Cheaper alternative — keeps each group's own
            independently-fit thresholds_uncentred (no extra re-estimation
            needed) but widens df to (k-1) + sum(max_score_vector - 1) so
            the full threshold freedom is properly charged for. Important:
            this is a single joint p-value, not a decomposition — a
            significant 'full' result alongside a non-significant 'item'
            result suggests the DIF is predominantly category-structure-
            driven, but 'full' alone can't isolate or quantify that split.
            For that, use dif_table (item-location / uniform) and
            dcf_table (per-item category widths / the DCF
            component) directly, each independently Wald-tested and
            corrected — omnibus_scope only
            controls the scope of this one joint significance test, not
            what dif_table/dcf_table report. Confirmed by
            null-DIF simulation: ~nominal rejection rate, slightly
            conservative.
        welch : bool or None, default None
            Deprecated (FutureWarning; to be removed in a future version).
            Every Wald test here (item location and threshold structure) is
            Welch's t-test: the statistic diff / combined SE referred to a
            t-distribution with Welch-Satterthwaite degrees of freedom (from
            each group's SE and person count, in the 'df' columns of
            dif_table and dcf_table), which allows for estimating
            the SEs from the groups' persons. welch=False still gives the
            normal (z) reference, the t-test's large-sample limit and less
            accurate, until the argument is removed. Does not affect
            the LR tests or the omnibus test (likelihood ratios, not
            z/t-based) or the anchor selection (which always uses a t
            reference; see selection_method).
        size_adjust : bool, default False
            If True, rescales each group's SE (item location AND
            threshold-cell — same scope as welch, unlike category below)
            to guard against the opposite problem from welch's: at very
            large N, SE shrinks enough that trivial differences become
            "significant", swamping the logit-magnitude thresholds'
            intent. The two components use different mechanisms, because
            they were found to need them (see reference_n/dcf_cap below):
            item-location SE is rescaled by sqrt(actual_n / reference_n)
            unconditionally (Tristán, 2006, Rasch Measurement Transactions
            20:3); threshold-cell SE is rescaled by a per-cell dynamic cap
            on its own harmonic-mean information weight (dcf_cap), applied
            only above the cap. Each group's SE is rescaled
            independently, then combined as usual. Applied to the
            Wald/Welch test, the category tests, and (unless welch=False) the
            Welch-Satterthwaite df, which then also uses the adjusted n
            rather than each group's actual n, for internal consistency.
        reference_n : int, default 100
            Reference sample size for size_adjust=True's item-location
            component only (dif_table) — does not affect dcf_table,
            which uses dcf_cap instead (see below). 100 is Tristán's
            default recommendation; ~60 is suggested there for closer
            alignment with the ETS Category B boundary specifically
            (100*(0.43/0.55)**2). Unused unless size_adjust=True. Checked
            directly by simulation (500-6000/group, 0.8-logit item-location
            shift): no practical power blind spot in that range, unlike the
            fixed-reference_n approach this package used for threshold-cell
            DCF before dcf_cap replaced it (see dcf_cap).
        dcf_cap : float, default 15000
            Cap, in harmonic-mean information-weight units (NOT a person
            count, unlike reference_n), for size_adjust=True's
            threshold-cell (DCF) component only — does not affect
            dif_table. Per item-threshold cell, independently for each
            group: effective_weight = min(harmonic_weight, dcf_cap);
            se_adjusted = se_actual * max(1, sqrt(harmonic_weight/dcf_cap)),
            where harmonic_weight is that cell's row-summed harmonic
            mean of the raw pairwise comparison matrix and its transpose
            (see _pairwise_harmonic_weights — the same Bradley-Terry
            Fisher-information-weighted idea behind RSM's CPAT, expressed
            in PCM's cross-item comparison structure). Below the cap, no
            adjustment at all — unlike reference_n's unconditional rescale,
            an ordinary-sized study's SE is used as-is. This replaces
            an earlier design (a single fixed reference_n shared with
            dif_table) that was found by direct simulation to make DCF
            power collapse to ~0% by N=1500/group at real effect sizes,
            because threshold-cell information doesn't scale with raw
            person count the way item-location information does, and no
            single fixed reference_n could serve both. Calibrated by
            simulation across max_score in {3, 5, 8} (I=15, 0.8-logit
            category-width shift, N in {500,...,6000}/group): power
            saturates at cap>=~2000 and Type-I stays at/below nominal
            throughout that whole range, consistently across all three
            max_score values tested — see the raschpy_dynamic_n_calibration
            project notes for the full simulation record. Not yet
            recalibrated for designs far outside that swept range (e.g.
            much larger max_score, or badly mixed max_score_vector
            designs) — 15000 is a reasonable, validated default, not a
            provably-universal one.
        correction : 'bh', 'bonferroni', or None, default 'bh'
            Multiple-comparison correction applied across items (within
            each focal-group comparison) and, separately, across every
            item x category cell (within each focal-group comparison).
        alpha : float, default 0.05
            p-value threshold for flagging (Wald, per-item LR, and
            omnibus alike). Compared against the corrected p-value where
            correction applies.
        logit_threshold : float, default 0.43
            Absolute logit-difference threshold for flagging (ETS-style
            convention), applied to the Wald test in both components. An
            item/threshold cell is flagged (Flagged or Flagged_LR) only if
            both this and the relevant p-value threshold are met — the
            LR-based flag reuses the same purified item-location Difference
            estimate as the Wald flag as its effect-size gate.
        category : bool, default False
            If True, adds an ETS-style 'Category' column to dif_table
            (item-location component only — the 0.43/0.64 logit defaults
            are calibrated for item-location DIF specifically, not
            threshold DIF, so this doesn't extend to dcf_table):
            'A' (negligible), 'B+'/'B-' (slight to moderate), or 'C+'/'C-'
            (moderate to large), following Zwick, Thayer & Lewis (1999).
            Sign: '+' means Difference > 0 (item harder for focal, i.e.
            DIF against reference by this package's convention); '-'
            means DIF against focal. Uses two tests: 'B' requires
            |Difference| >= category_thresholds[0] AND prob(DIF=0) <
            category_alpha (the existing Wald/Welch p-value, reused); 'C'
            requires |Difference| >= category_thresholds[1] AND a
            *different*, one-sided test — prob(|DIF| <=
            category_thresholds[0]) < category_alpha, i.e. whether
            |Difference| is significantly above the B/C boundary itself,
            not just significantly nonzero. Uses the same reference
            distribution as welch (t with Satterthwaite df, or normal).
        category_thresholds : (float, float), default (0.43, 0.64)
            (B boundary, C boundary) in logits, per Zwick et al. (1999).
        category_alpha : float, default 0.05
            Significance level for both category tests — the ETS scheme's
            literature-standard .05, independent of `alpha`.
        no_of_samples : int, default 500
            Bootstrap resamples for each group's std_errors() call (bootstrap SEs only).
        missing : {'exclude', 'group'}, default 'exclude'
            Persons with no value for the covariate: 'exclude' leaves them out of the test (one
            UserWarning gives how many); 'group' tests them as a group of their own, labelled 'missing'.
        split : {None, 'score', 'person_location'}, default None
            DIF by ability group, in place of covariate: the persons in the lowest and highest split_prop of
            the mean observed score (or of the person location), as in global_fit(), form the reference group
            'low' and the focal group 'high' (differences are high minus low); the persons between are left out.
            Local dependence among items shows as such DIF (see dif_difference_plot()).
        split_prop : float, default 0.5
            Share of persons in each group with split (0.5: halves; 1/3 or 1/4: outer thirds or quarters).
        seed : int or None, default None
            Seed passed through to each group's internal std_errors() call.
            None draws fresh entropy each call.
        plot : bool, default False
            If True, calls plot_anchor_selection() for each focal group
            that has a selection table (selection_method in ('wald',
            'robust_z')) and stores the resulting figures in dif_plots.
            Defaults to False (unlike calibrate_anchor's plot=True) since
            dif_test can compare multiple focal groups against the
            reference in one call, and auto-rendering several plot windows
            at once isn't
            the right default.
        plot_kwargs : dict or None, default None
            Extra keyword arguments forwarded to plot_anchor_selection()
            for every focal group when plot=True (e.g. filename, xmin/
            xmax, title).
        warm_corr, tolerance, max_iters, ext_score_adjustment : floats
            Person estimation kwargs, passed through to group models. Only
            actually used when test in ('lr', 'both') or omnibus=True.
        constant, method, matrix_power, log_lik_tol : default None
            Calibration arguments for the group models. None uses the value
            of the object's last calibrate() call (or calibrate()'s
            default), so the groups are calibrated as the full data were.

        Attributes set
        --------------
        dif_table : pandas.DataFrame
            One row per (item, focal group) pair. Columns: 'Group'
            (focal group value), 'Reference' / 'Focal' / 'Focal (purified)'
            (central item location estimates), 'Difference' (purified focal -
            reference), 'SE', 't', 'p', 'p (corrected)', 'Selected' (used
            to define the purified scale), 'Flagged' (Wald p and logit-
            difference thresholds both met), 'df' (Welch-Satterthwaite):
            't' is Difference / SE, a Welch t-statistic on df ('z', with
            normal p and no 'df', under the deprecated welch=False). If test is 'lr' or 'both', also: 'LR', 'p_LR',
            'p_LR (corrected)', 'Flagged_LR'. If
            category=True, also 'Category' ('A', 'B+', 'B-', 'C+', or
            'C-').
        dif_omnibus_table : pandas.DataFrame or None
            One row per focal group: 'LR', 'df', 'p', 'Flagged' — Andersen-
            style joint test of every common item at once. Item-location
            component only if omnibus_scope='item' (default); item location
            and threshold/category-structure jointly if omnibus_scope='full'
            — see omnibus_scope. None if omnibus=False.
        dcf_table : pandas.DataFrame
            Differential category functioning (DCF), tested via category
            *widths* (thresholds[k+1] - thresholds[k]) rather than raw
            threshold locations — locations are partial sums of widths, so
            a single genuine width change cascades into every downstream
            threshold location; widths localise the signal to the one
            category that actually changed instead. One row per (item,
            category, focal group), indexed by ('Item', 'Category') where
            Category k is the width between threshold k and k+1 (so an
            item with max_score thresholds has max_score-1 rows). Columns:
            'Group', 'Reference' / 'Focal' (category widths), 'Difference',
            'SE' (from cat_width_se — bootstrap SE of the width itself,
            i.e. differenced *within* each resample before taking the std,
            so it already reflects Cov(threshold_k, threshold_{k+1})), 't',
            'p', 'p (corrected)', 'Flagged', 'df' (Welch-Satterthwaite;
            't' on df, as in dif_table). Corrected independently of
            dif_table, per item. Items whose max_score differs between the
            reference and a focal group, or whose max_score is
            1 (no category width to test), are excluded from this table
            for that group — the former with a UserWarning.
        dif_reference : the reference group value.
        dif_covariate : the covariate column name used.
        dif_reference_model : PCM
            Fitted model for the reference group.
        dif_focal_models : dict {focal_value: PCM}
            Fitted models for each focal group.
        dif_tc : dict {focal_value: float}
            Item-scale translation constant applied to each focal group.
        dif_anchor_selection : dict {focal_value: pandas.DataFrame or None}
            Per-item selection diagnostics for each focal group (None if
            selection_method='none').
        dif_plots : dict {focal_value: matplotlib.figure.Figure or None}
            plot_anchor_selection() figure for each focal group, if
            plot=True and a robust-selection table exists for that group;
            None otherwise.
        dif_group_sizes : dict {group_value: int}
            Non-extreme, non-missing-covariate N used for each group.
        dif_excluded_groups : dict {focal_value: str}
            Focal groups left out because they cannot be compared with the
            reference group (no items, or for MFRM no facet elements, in
            common; possible with more than two groups), with the reason.
            Their omnibus-table rows are NaN.
        """
        if split is not None:
            if covariate is not None:
                raise ValueError("dif_test(): pass covariate or split, not both.")
            args = {k: v for k, v in locals().items() if k != "self"}
            args["split"] = None
            with self._ability_split_covariate(split, split_prop, seed) as name:
                args["covariate"] = name
                if args.get("reference") is None:
                    args["reference"] = "low"
                return type(self).dif_test(self, **args)
        if covariate is None:
            raise ValueError(
                "dif_test(): give covariate (a column of the exogenous data) or split='score'."
            )

        from raschpy.pcm import PCM

        welch = self._dif_welch(welch)
        self._dif_validate(
            correction,
            selection_method,
            test,
            category_thresholds,
            reference_n,
            dcf_cap=dcf_cap,
        )

        # Non-extreme persons, matching andersen_lr_test's convention
        scores = self.responses.sum(axis=1)
        min_scores, max_scores = self._person_score_bounds(self.responses)
        non_extreme = self.responses.index[
            (scores > min_scores) & (scores < max_scores)
        ]

        cov_values, reference, focal_levels, group_sizes, n_missing = (
            self._dif_group_setup(non_extreme, covariate, reference, missing=missing)
        )
        focal_levels, excluded_groups = self._dif_linked_focal_levels(
            cov_values,
            reference,
            focal_levels,
            "dif_test",
        )

        composite = getattr(self, "estimation", None) in ("cp-full-rcl", "cpat-rcl")
        cpat = getattr(self, "estimation", None) == "cpat-rcl"
        cml = getattr(self, "estimation", None) == "cml"
        # person locations only for the joint likelihood ratio tests ('pair' estimates; CML's omnibus and per-item
        # tests are conditional, the composite ones involve none)
        needs_ll = (test in ("lr", "both") or omnibus) and not (composite or cml)
        pe_kw = dict(
            warm_corr=warm_corr,
            tolerance=tolerance,
            max_iters=max_iters,
            ext_score_adjustment=ext_score_adjustment,
        )

        # the object's calibration settings, unless passed explicitly
        cal_kw = self._calibration_kw(
            constant=constant,
            method=method,
            matrix_power=matrix_power,
            log_lik_tol=log_lik_tol,
            ridge=self._fixed_ridge(),
        )
        ref_idx = cov_values.index[cov_values == reference]
        ref_resp = self._answered_items(self.responses.loc[ref_idx])
        ref_model = PCM(ref_resp, self.max_score_vector.loc[ref_resp.columns].tolist())
        ref_model.calibrate(**cal_kw)
        ref_model.std_errors(
            no_of_samples=no_of_samples,
            seed=seed,
        )
        if needs_ll:
            ref_model.person_estimates(**pe_kw)
            ll_ref = ref_model._log_likelihood()
        ref_hweights = ref_model._pairwise_harmonic_weights() if size_adjust else None

        all_item_rows = []
        all_threshold_rows = []
        focal_models = {}
        tc_dict = {}
        anchor_selection_dict = {}
        plot_dict = {}
        omnibus_rows = {}

        for focal in focal_levels:
            focal_idx = cov_values.index[cov_values == focal]
            focal_resp = self._answered_items(self.responses.loc[focal_idx])
            focal_model = PCM(
                focal_resp, self.max_score_vector.loc[focal_resp.columns].tolist()
            )
            focal_model.calibrate(**cal_kw)
            focal_model.std_errors(
                no_of_samples=no_of_samples,
                seed=seed,
            )
            if needs_ll:
                focal_model.person_estimates(**pe_kw)
                ll_focal = focal_model._log_likelihood()

            # --- Item-location DIF ---
            wald_result = self._dif_item_wald_block(
                ref_model,
                focal_model,
                ref_model.central_bootstrap,
                focal_model.central_bootstrap,
                selection_method,
                corr_tol,
                sd_ratio_tol,
                min_anchors,
                wald_alpha,
                size_adjust,
                reference_n,
                welch,
                correction,
                alpha,
                logit_threshold,
                category,
                category_thresholds,
                category_alpha,
                ref_cov=(
                    ref_model._central_covariance()
                    if ref_model.se_method in ("sandwich", "hessian")
                    else None
                ),
                focal_cov=(
                    focal_model._central_covariance()
                    if focal_model.se_method in ("sandwich", "hessian")
                    else None
                ),
            )
            common_items = wald_result["common_items"]
            tc = wald_result["tc"]
            focal_shifted = wald_result["focal_shifted"]
            diff = wald_result["diff"]
            se = wald_result["se"]
            z = wald_result["z"]
            p = wald_result["p"]
            p_corrected = wald_result["p_corrected"]
            flagged = wald_result["flagged"]
            selected = wald_result["selected"]
            item_welch_df = wald_result["welch_df"]
            item_category_col = wald_result["category_col"]
            anchor_selection_dict[focal] = wald_result["anchor_table"]

            p_comp = None
            if omnibus and composite:
                # 'cp-full-rcl'/'cpat-rcl': nested fits of the pairwise conditional (composite) likelihood
                X_c, names_c, Ks_c, foc_c = self._composite_dif_data(ref_idx, focal_idx)
                r_c = self._composite_dif(
                    X_c,
                    names_c,
                    Ks_c,
                    foc_c,
                    list(common_items),
                    scope=omnibus_scope,
                    cpat=cpat,
                )
                lr_omni, df_omni, p_comp = r_c["lr"], r_c["df"], r_c["p"]
                if not r_c["converged"]:
                    warnings.warn(
                        "A composite likelihood fit for the omnibus test did not converge; its likelihood "
                        "ratio may be unreliable.",
                        UserWarning,
                        stacklevel=2,
                    )
            elif omnibus:
                combined_idx = ref_idx.append(focal_idx)
                full_resp = self._answered_items(self.responses.loc[combined_idx])
                m_full = PCM(
                    full_resp, self.max_score_vector.loc[full_resp.columns].tolist()
                )
                m_full.calibrate(**cal_kw)
                if getattr(m_full, "estimation", None) == "cml":
                    lr_omni, df_omni, omni_converged = self._conditional_omnibus(
                        m_full, focal_idx, common_items, scope=omnibus_scope
                    )
                    if not omni_converged:
                        warnings.warn(
                            "A CML fit for the omnibus test did not converge; its likelihood "
                            "ratio may be unreliable.",
                            UserWarning,
                            stacklevel=2,
                        )
                else:
                    m_full.person_estimates(**pe_kw)
                    ll_full = m_full._log_likelihood()
                    pooled_ref_persons = m_full.persons.reindex(
                        ref_model.responses.index
                    )
                    pooled_focal_persons = m_full.persons.reindex(
                        focal_model.responses.index
                    )
                    if omnibus_scope == "item":
                        pooled_step_shape = m_full.thresholds_uncentred.sub(
                            m_full.items, axis=0
                        )
                        # every item each group responded to; those only this group
                        # responded to are held at their pooled locations, as under H0
                        ll_ref_omni = self._item_location_log_likelihood(
                            ref_model.responses,
                            pooled_ref_persons,
                            pooled_step_shape,
                            list(ref_model.responses.columns),
                            fixed_items=m_full.items.reindex(
                                ref_model.responses.columns.difference(common_items)
                            ),
                            tolerance=tolerance,
                            max_iters=max_iters,
                        )
                        ll_focal_omni = self._item_location_log_likelihood(
                            focal_model.responses,
                            pooled_focal_persons,
                            pooled_step_shape,
                            list(focal_model.responses.columns),
                            fixed_items=m_full.items.reindex(
                                focal_model.responses.columns.difference(common_items)
                            ),
                            tolerance=tolerance,
                            max_iters=max_iters,
                        )
                        df_omni = len(common_items) - 1
                    else:
                        ll_ref_omni = self._omnibus_h1_log_likelihood(
                            ref_model, m_full, pooled_ref_persons, common_items
                        )
                        ll_focal_omni = self._omnibus_h1_log_likelihood(
                            focal_model, m_full, pooled_focal_persons, common_items
                        )
                        df_omni = (
                            len(common_items) - 1 + self._dif_shape_df(common_items)
                        )
                    lr_omni = max(0.0, -2 * (ll_full - (ll_ref_omni + ll_focal_omni)))
            if omnibus:
                p_omni = (
                    float(chi2.sf(lr_omni, df_omni))
                    if p_comp is None
                    else float(p_comp)
                )
                omnibus_rows[focal] = {
                    "LR": lr_omni,
                    "df": df_omni,
                    "p": p_omni,
                    "Flagged": p_omni <= alpha,
                }

            if test in ("lr", "both") and cml:
                # per-item conditional likelihood ratio: nested CML fits, linked through the anchors
                pooled_resp = self._answered_items(
                    self.responses.loc[ref_idx.append(focal_idx)]
                )
                pooled_c = PCM(
                    pooled_resp, self.max_score_vector.loc[pooled_resp.columns].tolist()
                )
                with warnings.catch_warnings():
                    warnings.simplefilter(
                        "ignore"
                    )  # the object's own fit has already reported on the data
                    pooled_c.calibrate(**cal_kw)
                anchors = set(selected)
                lr_rows, not_converged = {}, []
                for item in common_items:
                    free_c = [c for c in common_items if c != item and c not in anchors]
                    lr_i, p_i, ok = self._conditional_dif_item(
                        pooled_c, focal_idx, item, free_c
                    )
                    lr_rows[item] = {"LR": lr_i, "p_LR": p_i}
                    if not ok:
                        not_converged.append(item)
                if not_converged:
                    warnings.warn(
                        f"A CML fit for the per-item likelihood ratio test did not converge for "
                        f"{not_converged[:10]}; their likelihood ratios may be unreliable.",
                        UserWarning,
                        stacklevel=2,
                    )
                lr_table = self._dif_lr_table(
                    lr_rows, common_items, correction, alpha, diff, logit_threshold
                )
            elif test in ("lr", "both") and composite:
                # per-item composite likelihood ratio: the pooled fit against a focal location shift on the item
                X_c, names_c, Ks_c, foc_c = self._composite_dif_data(ref_idx, focal_idx)
                # linked through the anchors only, as the Wald test: the items the selection left out shift freely
                anchors = set(selected)
                lr_rows, h0_c = {}, None
                for item in common_items:
                    free_c = [c for c in common_items if c != item and c not in anchors]
                    r_c = self._composite_dif(
                        X_c,
                        names_c,
                        Ks_c,
                        foc_c,
                        [item],
                        scope="item",
                        cpat=cpat,
                        h0=h0_c if item in anchors else None,
                        free=free_c,
                    )
                    if item in anchors:
                        h0_c = r_c["h0"]  # the same H0 for every anchor item
                    lr_rows[item] = {"LR": r_c["lr"], "p_LR": float(r_c["p"])}
                lr_table = self._dif_lr_table(
                    lr_rows, common_items, correction, alpha, diff, logit_threshold
                )
            elif test in ("lr", "both"):
                ll_h1 = ll_ref + ll_focal
                ref_scratch = PCM(
                    ref_model.responses, ref_model.max_score_vector.tolist()
                )
                focal_scratch = PCM(
                    focal_model.responses, focal_model.max_score_vector.tolist()
                )
                lr_rows = {}
                for item in common_items:
                    w_ref = 1.0 / ref_model.item_se[item] ** 2
                    w_focal = 1.0 / focal_model.item_se[item] ** 2
                    pooled = (
                        w_ref * ref_model.items[item] + w_focal * focal_shifted[item]
                    ) / (w_ref + w_focal)
                    pooled_focal_scale = pooled - tc[item]

                    ref_scratch.thresholds_uncentred = (
                        ref_model.thresholds_uncentred.copy()
                    )
                    ref_offsets = ref_model.thresholds.loc[item].dropna()
                    row = np.full(ref_scratch.thresholds_uncentred.shape[1], np.nan)
                    row[: len(ref_offsets)] = pooled + ref_offsets.values
                    ref_scratch.thresholds_uncentred.loc[item] = row
                    ref_scratch.person_estimates(**pe_kw)
                    ll_ref_h0 = ref_scratch._log_likelihood()

                    focal_scratch.thresholds_uncentred = (
                        focal_model.thresholds_uncentred.copy()
                    )
                    focal_offsets = focal_model.thresholds.loc[item].dropna()
                    row_f = np.full(focal_scratch.thresholds_uncentred.shape[1], np.nan)
                    row_f[: len(focal_offsets)] = (
                        pooled_focal_scale + focal_offsets.values
                    )
                    focal_scratch.thresholds_uncentred.loc[item] = row_f
                    focal_scratch.person_estimates(**pe_kw)
                    ll_focal_h0 = focal_scratch._log_likelihood()

                    lr_i = max(0.0, 2 * (ll_h1 - (ll_ref_h0 + ll_focal_h0)))
                    lr_rows[item] = {"LR": lr_i, "p_LR": float(chi2.sf(lr_i, 1))}

                lr_table = self._dif_lr_table(
                    lr_rows, common_items, correction, alpha, diff, logit_threshold
                )

            item_table = self._dif_item_table(
                focal,
                ref_model,
                focal_model,
                common_items,
                focal_shifted,
                diff,
                se,
                z,
                p,
                p_corrected,
                selected,
                flagged,
                welch_df=item_welch_df if welch else None,
                category_col=item_category_col if category else None,
                lr_table=lr_table if test in ("lr", "both") else None,
            )

            # --- Threshold-structure DIF (DCF: category widths, per item, no
            # purification) ---
            # Category k's width (thresholds[k+1] - thresholds[k]) is the natural unit
            # for category-structure DIF, not raw threshold *locations* — locations are
            # partial sums of widths, so a single genuine width change cascades into
            # every downstream threshold location, smearing/mis-localising the signal
            # if tested directly. cat_width_se (from std_errors()) differences *within*
            # each bootstrap resample before taking the std, so it already correctly
            # reflects Cov(threshold_k, threshold_{k+1}) with no extra covariance term
            # needed.
            thr_rows = []
            blocks = self._dif_threshold_blocks(common_items)
            for label, item in blocks:
                ref_thr = ref_model.thresholds.loc[item].dropna()
                focal_thr = focal_model.thresholds.loc[item].dropna()
                if len(ref_thr) != len(focal_thr):
                    warnings.warn(
                        f"Item '{item}' has a different number of categories "
                        f"between the reference and '{focal}' groups "
                        f"({len(ref_thr)} vs {len(focal_thr)}); "
                        f"threshold DIF skipped for this item in this "
                        f"comparison.",
                        UserWarning,
                        stacklevel=2,
                    )
                    continue
                if len(ref_thr) < 2:
                    continue  # single-threshold (binary) item — no category width to test
                ref_widths = pd.Series(self._category_widths(ref_thr.values))
                focal_widths = pd.Series(self._category_widths(focal_thr.values))
                ref_widths.index = focal_widths.index = range(1, len(ref_widths) + 1)
                ref_se = ref_model.cat_width_se[item]
                focal_se = focal_model.cat_width_se[item]
                for k in ref_widths.index:
                    ref_val = ref_widths.loc[k]
                    focal_val = focal_widths.loc[k]
                    se_val = np.sqrt(ref_se.loc[k] ** 2 + focal_se.loc[k] ** 2)
                    thr_rows.append(
                        {
                            "Item": label,
                            "Category": k,
                            "Group": focal,
                            "Reference": ref_val,
                            "Focal": focal_val,
                            "Difference": focal_val - ref_val,
                            "SE": se_val,
                            "_ref_se": ref_se.loc[k],
                            "_focal_se": focal_se.loc[k],
                        }
                    )

            threshold_table = pd.DataFrame(thr_rows)
            if not threshold_table.empty:
                ref_n_thr = ref_model.no_of_persons
                focal_n_thr = focal_model.no_of_persons
                if size_adjust:
                    # DCF dynamic cap: per-cell harmonic-mean information
                    # weight (not raw person count) is the effective n here,
                    # capped rather than pinned -- see dcf_cap docstring for
                    # why a fixed reference_n (as used for item-location DIF
                    # above) was found to make DCF power collapse at real
                    # sample sizes instead.
                    focal_hweights = focal_model._pairwise_harmonic_weights()
                    row_index = pd.MultiIndex.from_frame(
                        threshold_table[["Item", "Category"]]
                    )
                    # a scale group's shared width: its common items' weights summed
                    ref_hw = self._dif_block_weights(
                        ref_hweights, row_index, common_items
                    )
                    focal_hw = self._dif_block_weights(
                        focal_hweights, row_index, common_items
                    )
                    ref_eff = np.minimum(ref_hw, dcf_cap)
                    focal_eff = np.minimum(focal_hw, dcf_cap)
                    threshold_table["_ref_se"] = threshold_table[
                        "_ref_se"
                    ].values * np.sqrt(ref_hw / ref_eff)
                    threshold_table["_focal_se"] = threshold_table[
                        "_focal_se"
                    ].values * np.sqrt(focal_hw / focal_eff)
                    threshold_table["SE"] = np.sqrt(
                        threshold_table["_ref_se"] ** 2
                        + threshold_table["_focal_se"] ** 2
                    )
                    ref_n_thr = ref_eff
                    focal_n_thr = focal_eff

                if welch:
                    thr_z_vals, thr_df_vals, thr_p_vals = self._welch_satterthwaite(
                        threshold_table["Difference"].values,
                        threshold_table["_ref_se"].values,
                        ref_n_thr,
                        threshold_table["_focal_se"].values,
                        focal_n_thr,
                    )
                    threshold_table["t"] = thr_z_vals
                    threshold_table["df"] = thr_df_vals
                    threshold_table["p"] = thr_p_vals
                else:
                    threshold_table["z"] = (
                        threshold_table["Difference"] / threshold_table["SE"]
                    )
                    threshold_table["p"] = 2 * norm.sf(np.abs(threshold_table["z"]))
                threshold_table = threshold_table.drop(columns=["_ref_se", "_focal_se"])

                # Correction pool is per-item (each item's max_score threshold
                # tests form their family), not global across every item x
                # threshold pair — mirrors dif_table's "all items" family for
                # item-location DIF, and keeps power to detect genuine per-item DCF
                # from collapsing as the number of items grows.
                if correction == "bonferroni":
                    group_sizes = threshold_table.groupby("Item")["p"].transform("size")
                    threshold_table["p (corrected)"] = (
                        threshold_table["p"] * group_sizes
                    ).clip(upper=1.0)
                elif correction == "bh":
                    threshold_table["p (corrected)"] = threshold_table.groupby("Item")[
                        "p"
                    ].transform(lambda s: self._bh_correction(s).values)
                else:
                    threshold_table["p (corrected)"] = threshold_table["p"]

                threshold_table["Flagged"] = (
                    threshold_table["p (corrected)"] <= alpha
                ) & (threshold_table["Difference"].abs() >= logit_threshold)

            threshold_table = threshold_table.set_index(["Item", "Category"])
            if getattr(self, "scale_groups", None):
                threshold_table.index.names = ["Scale group", "Category"]

            all_item_rows.append(item_table)
            all_threshold_rows.append(threshold_table)
            focal_models[focal] = focal_model
            tc_dict[focal] = tc

            if plot and anchor_selection_dict[focal] is not None:
                plot_dict[focal] = self.plot_anchor_selection(
                    anchor_selection_dict[focal], **(plot_kwargs or {})
                )
            else:
                plot_dict[focal] = None

        self.dif_table = self._with_scale_group_level(pd.concat(all_item_rows))
        self.dif_omnibus_table = (
            pd.DataFrame(self._nan_omnibus_rows(omnibus_rows, excluded_groups)).T
            if omnibus
            else None
        )
        self.dif_excluded_groups = excluded_groups
        self.dcf_table = pd.concat(all_threshold_rows)
        self.dif_reference = reference
        self.dif_covariate = covariate
        self.dif_reference_model = ref_model
        self.dif_focal_models = focal_models
        self.dif_tc = tc_dict
        self.dif_anchor_selection = anchor_selection_dict
        self.dif_plots = plot_dict
        self.dif_group_sizes = group_sizes

    @_progress.with_progress
    def model_selection(
        self,
        test=None,
        aic_relative_likelihood=True,
        alpha=0.05,
        min_effect=0,
        no_of_samples=199,
        sampling=None,
        likelihood=None,
        warm_corr=None,
        tolerance=None,
        max_iters=None,
        ext_score_adjustment=None,
        constant=None,
        method="log-lik",
        log_lik_tol=0.000001,
        seed=None,
        delta=None,
        delta_units="width",
        delta_measure="either",
        power_threshold=0.8,
        n_subsamples=1,
        aic_sig_test=None,
        ridge=None,
    ):
        """
        Compare PCM against RSM by a likelihood ratio test, AIC or BIC, with the estimation the object was
        calibrated with. RSM is the constrained (nested) model, fitted to the same items and responses; every item
        must have the same maximum score.

        With scale_groups (estimation='cml' or 'cp-full-rcl'), the comparison is a chain of nested models: one
        group per maximum score (RSM when every item has the same one) within the object's grouping within PCM,
        tested from the top. Step 1 compares the grouping with PCM: do the items in each group share a pattern?
        Step 2, made when the grouping is finer than one group per maximum score, compares one group per maximum
        score with the grouping: do the groups (and items in no group) with the same maximum score need different
        patterns? Each step is made as RSM within PCM below, with every argument (test, the tolerance delta and
        delta_measure, sampling, min_effect, ridge: PCM's, in step 1), the per-item close-fit test made per unit:
        per group in step 1 (its items' departures from the group's pattern) and per maximum score in step 2 (the
        departures of its groups' patterns from one shared one), and delta's widths those of the smaller model's
        patterns (their median). The chain chooses PCM if step 1 prefers it, else the grouping if step 2 prefers it
        or there is no step 2, else one group per maximum score. One group of all items gives RSM within PCM.

        The test follows the estimation:

        - 'cml': RSM is fitted by CML, and the unpenalised conditional log-likelihoods of the two fits are
          compared, PCM's at its estimates with its ridge (LR test, df = (I - 1)(K - 1), the difference in free
          parameters; AIC and BIC count the free parameters).
        - 'cp-full-rcl': RSM is fitted with 'cp-full-rcl', and the pairwise conditional (composite) likelihood of
          every item pair's response patterns, (a, b) against (a - 1, b + 1), is compared at the two fits. Each
          pair of items shares persons, so the statistic is not chi-square; its null distribution is a weighted
          sum of chi-square(1) variables (Kent, 1982), with weights from the composite likelihood's sensitivity
          and its variability over persons at the PCM fit, and the p-value is that sum's tail probability
          (computed exactly: Ruben's, 1962, series, or Imhof's, 1961, inversion when the weights are very unequal).
          AIC and BIC replace the parameter count by tr(J H^-1) (Varin and Vidoni, 2005), J the variability and H
          the sensitivity.
        - 'cpat-rcl': RSM is fitted with 'cpat-rcl', and the same composite test is made on CPAT's patterns only
          (the pattern pairs whose two thresholds have the same number or adjacent numbers).
        - 'pair' with method='log-lik': PAIR's PCM fit maximises a Bradley-Terry likelihood of the same
          comparisons (smoothed by its constants), so the same composite test is used within PAIR: RSM is that
          likelihood's maximum under the restriction b = delta_i + tau_h.
        - 'pair' with method 'cos', 'ls' or 'evm': no likelihood test fits these, so the p-value comes from a
          conditional parametric bootstrap: no_of_samples datasets simulated given each person's total under RSM's
          'cp-full-rcl' fit (the most accurate estimate of the null distribution). The statistic compares the two
          fitted models: each item's thresholds are taken relative to that item's central location in RSM's fit
          and in PCM's fit, and the squared differences are summed over items and thresholds. It is computed for
          the object's fits and recomputed on each simulated dataset, with PCM refitted with the object's
          settings and RSM with PAIR ('pair-cpat') and the same method. Only test='LR' is available.

        In null simulations (RSM data, alpha = 0.05; 10 or 20 items, maximum score 3 or 4, complete or 20%
        missing), the composite test rejected RSM in 0.052 / 0.044 / 0.059 of datasets at 200 / 500 / 1,000
        persons under 'cp-full-rcl', and 0.056 / 0.045 / 0.060 under PAIR (CML's LR test without a ridge: 0.059 /
        0.052 / 0.057), with 98% of that test's power. Under 'cpat-rcl' (the same designs, and 100 persons with 10
        items, maximum score 3 or 5, complete or 50% missing) it rejected 0.048 / 0.044 / 0.060 / 0.054 at 100 /
        200 / 500 / 1,000 persons, and its decisions agreed with 'cp-full-rcl''s on 0.979 of datasets. With 10 items, 100 or 300 persons, maximum score 3 or 5,
        and complete, 50% missing or booklet designs, it rejected 0.048 of datasets (0.010-0.075 by design). The
        CML test with PCM's default ridge rejected 0.036 / 0.041 / 0.046 at 100 / 300 / 1,000 persons, and the
        bootstrap test 0.038-0.052 by method (10 items, maximum score 3, 100 or 300 persons). When a middle
        category is rarely used or unused, no version of the test held its level in simulations (the composite
        test rejected RSM too often), and a UserWarning says so.

        Parameters
        ----------
        test : {None, 'AIC', 'LR', 'BIC'}, default None
            Decision rule. None: 'AIC', or 'LR' when only the bootstrap test exists (PAIR's 'cos', 'ls' and
            'evm') or sampling is given; model_comparison_rsm_pcm_test records the test used. 'AIC' (with
            aic_relative_likelihood) and 'BIC': PCM is preferred only if the criterion prefers it and, with a
            tolerance (delta, default 0.1 median category widths), the close-fit test rejects RSM. 'LR': PCM is preferred when the test above (the close-fit test, with a
            tolerance) rejects RSM at alpha. Without a tolerance every rule chooses PCM for departures too small
            to matter once the sample is large. In simulations ('cp-full-rcl'; 10 items with maximum score 3,
            20 with 5; 300 / 1,000 / 5,000 persons; 100 datasets each), RSM data were disturbed in a way neither
            model represents: item discriminations varying (log-SD 0.1 or 0.2), noise on each response's
            category log-odds (SD 0.1 or 0.2), or two dimensions correlated 0.9 or 0.8. Over these, the plain LR
            test chose PCM in up to 0.18 / 0.88 / 1.00 of datasets, AIC in up to 0.03 / 0.04 / 1.00 (with the
            relative-likelihood check 0.02 / 0.01 / 1.00), and AIC with the default tolerance in up to
            0.01 / 0.01 / 0.60. The 0.60 is at 5,000 persons with discrimination log-SD 0.2 and 20 items, where
            the most departing item's estimated departure from RSM had a median of 0.17 widths, beyond the
            tolerance. BIC chose RSM in every one of these datasets.
        aic_relative_likelihood : bool, default True
            With test='AIC': PCM is preferred only if its AIC is lower and the relative likelihood of RSM,
            exp(-(AIC_RSM - AIC_PCM) / 2) (1 when RSM's AIC is the lower), is at or below alpha. With a likelihood ('cml') this is a likelihood
            ratio test of RSM within PCM at level P(chi-square(d) > 2d + 2 ln(1/alpha)), d = (I - 1)(K - 1). The
            level is below alpha and falls as d grows: at alpha = 0.05 it is 0.0063 at d = 6, 0.00095 at d = 19
            and 2.2e-6 at d = 57. So the rule is a more conservative test than test='LR', and the relative
            likelihood is not a p-value. A composite likelihood has no fixed scale, so for 'cp-full-rcl',
            'cpat-rcl' and PAIR's 'log-lik' the test is made at that level on the composite LR's reference (the
            weighted chi-square above, d its tested directions), and the relative likelihood reported is the one
            a likelihood ratio with the same chi-square(d) tail probability would give
            (model_comparison_rsm_pcm_aic_gate holds the test). The summary reports the relative likelihood and
            the level ('Relative likelihood', 'Test level').
            The stricter level suits a likelihood calculated unconditionally (jointly with person estimates,
            as in v1.4.0), whose likelihood ratio is inflated; with the conditional and composite likelihoods
            used here, whose likelihood ratio tests hold their level, it gives a more conservative test that
            favours the simpler model (RSM).
        aic_sig_test : bool or None, default None
            Deprecated name of aic_relative_likelihood (FutureWarning); if given, its value is used.
        ridge : 'minimise_bias', float or None, default None
            estimation='cml', 'cp-full-rcl' or 'cpat-rcl': PCM's ridge for this comparison (PCM.calibrate's
            ridge=, a penalty pulling each item's threshold pattern towards the mean pattern). None: the object's own ridge.
            Given, PCM is fitted with it for the comparison only (the object's estimates are unchanged). A smaller ridge (0: plain CML or composite
            likelihood) pulls PCM's thresholds less towards RSM's form, most of all with few persons.
        alpha : float, default 0.05
            Significance level for the LR test and the AIC relative-likelihood test.
        min_effect : float, default 0
            Smallest estimated departure of PCM from RSM, in delta_units, needed to prefer PCM, in addition to the
            test: Delta-hat, the overall departure (delta_measure='overall') corrected for sampling error (the size at
            which the likelihood ratio statistic's expected excess over its null mean equals the observed one;
            model_comparison_rsm_pcm_delta_hat). 0 disables. It compares one estimate with the cut-off, so effects
            near it are kept or dropped by sampling error; delta does the same job with a test and is preferred.
            Needs a likelihood or composite likelihood: a ValueError with the bootstrap test.
        no_of_samples : int, default 199
            Simulated datasets for the bootstrap test (PAIR's 'cos', 'ls' and 'evm').
        delta : float or None, default None
            The tolerance, the size of departure from RSM treated as negligible (in delta_units), with every
            test. With delta > 0 the close-fit test decides (test='LR') or must also reject RSM (AIC, BIC): its
            null hypothesis is that the departure is at most delta, and PCM is preferred only if the data show it
            is larger (delta_measure says which departures are tested). None: 0.1 (0 with sampling=n or
            'dynamic', which refit the plain test, and with the bootstrap test, which has no close-fit version). Where RSM's
            category widths are unusable (maximum score 1, or disordered thresholds), the default falls back to
            0 with a warning; set delta in logits (delta_units='logits') there. 0: the plain test.
        delta_units : {'width', 'logits'}, default 'width'
            Units of delta, min_effect and Delta-hat: median category widths of RSM's shared thresholds, or logits.
        delta_measure : {'either', 'overall', 'largest'}, default 'either'
            Which close-fit tests decide when delta > 0. 'overall': the departure's root mean square over every
            item and threshold (PCM's centred thresholds minus RSM's, each weighted by 1 / its sampling
            variance). 'largest': whether any one item departs: the same root mean square for each item, its thresholds centred
            on their own mean, combined over items by Bonferroni (the smallest item p-value times the number of
            items); it finds a single deviant item that the overall measure averages away. 'either': PCM is
            preferred if either test rejects RSM. In simulations ('cp-full-rcl'; 10 or 20 items, maximum score 3
            or 5; 300, 1,000 or 5,000 persons; delta = 0.1 widths), 'either' chose PCM for at most 0.01 of RSM
            datasets, none where one item departed by exactly delta, and 0.04 / 0.14 / 0.52 at 300 / 1,000 /
            5,000 persons where every item departed by delta on average (at 5,000, the items whose own departure
            exceeds delta are found); it found one item departing by 0.5 widths in 0.74 / 1.00 / 1.00 of datasets
            ('overall': 0.20 / 0.44 / 0.62). The per-item test is not made with sampling='power' or the bootstrap test.
        sampling : None, 'power', 'dynamic' or int, default None
            test='LR'. None: the test on all the data. 'power': the decision a study just large enough to detect
            a departure of delta with probability power_threshold would most likely reach (needs delta > 0).
            An int n: the test refitted on n persons drawn at random, n_subsamples times; PCM is preferred if
            more than half the subsamples reject RSM. 'dynamic': sampling=n with v1.4.0's subsample size,
            n = min(20 (I - 1) (m - 1), 1500) (I items, maximum score m). 'auto' (v1.4.0's default) means None.
        power_threshold : float, default 0.8
            sampling='power': the power the study size is set for.
        n_subsamples : int, default 1
            sampling=n: the number of subsamples.
        likelihood, warm_corr, tolerance, max_iters, ext_score_adjustment
            Deprecated and ignored (FutureWarning): the comparison follows the object's estimation and needs no
            person estimates.
        constant, method, log_lik_tol
            Calibration settings, used only if the object has not been calibrated.
        seed : int or None, default None
            Seed for the bootstrap test's simulations.

        Attributes set
        --------------
        model_comparison_rsm_pcm_effect : the largest absolute difference (logits) between an item's centred PCM
            thresholds and RSM's (reported only; min_effect uses model_comparison_rsm_pcm_delta_hat).
        model_comparison_rsm_pcm_delta_hat : Delta-hat (see min_effect), in model_comparison_rsm_pcm_delta_units;
            NaN with the bootstrap test.
        model_comparison_rsm_pcm_info : dict: the test used ('cml', 'composite' or 'bootstrap'), the estimation,
            and, for the composite test, the range of its chi-square weights.
        model_comparison_rsm_pcm_lr, _df, _p, _lr_preferred, _lr_summary : test results (test='LR').
        model_comparison_rsm_pcm_close_fit_p, _close_fit_p_item : the overall and per-item close-fit p-values
            (delta > 0; None otherwise).
        model_comparison_rsm_pcm_item_close_fit : pandas.DataFrame: each item's departure from RSM (Departure,
            in delta_units) and its own close-fit p-value before the Bonferroni step (delta > 0 and
            delta_measure 'largest' or 'either'; None otherwise).
        model_comparison_rsm_pcm_aic, _aic_preferred, _aic_summary : AIC results.
        model_comparison_rsm_pcm_aic_relative_likelihood, _aic_level : the relative likelihood of RSM and the
            level of the test (aic_relative_likelihood=True); _aic_p is the v1.4.0 name of the relative likelihood.
        model_comparison_rsm_pcm_bic, _bic_preferred, _bic_summary : BIC results.
        model_comparison_rsm_pcm_test : the test used (test=None resolved).

        With scale_groups, the same attributes for each step, model_comparison_groups_pcm_* (step 1) and
        model_comparison_maxscore_groups_* (step 2), with unit_close_fit and close_fit_p_unit (per group, or per
        maximum score) in place of item_close_fit and close_fit_p_item, and:
        model_selection_chain : pandas.DataFrame: each step's comparison, test and preferred model.
        model_selection_preferred : the chain's choice: 'PCM', 'Groups', or 'RSM' / 'Max-score groups'.
        """
        aic_relative_likelihood = self._resolve_aic_sig_test(
            aic_relative_likelihood, aic_sig_test
        )
        if test not in (None, "LR", "AIC", "BIC"):
            raise ValueError("test must be None, 'LR', 'AIC', or 'BIC'")
        self._warn_selection_deprecated(
            [
                n
                for n, v in (
                    ("likelihood", likelihood),
                    ("warm_corr", warm_corr),
                    ("tolerance", tolerance),
                    ("max_iters", max_iters),
                    ("ext_score_adjustment", ext_score_adjustment),
                )
                if v is not None
            ]
        )
        if getattr(self, "scale_groups", None):
            return self._rsm_pcm_model_selection(
                test,
                aic_relative_likelihood,
                alpha,
                min_effect,
                no_of_samples,
                seed,
                delta,
                delta_units,
                sampling,
                power_threshold,
                n_subsamples,
                ridge=ridge,
                delta_measure=delta_measure,
                runner=self._grouped_model_selection,
            )
        if not (self.max_score_vector == self.max_score_vector.iloc[0]).all():
            raise ValueError(
                "RSM vs PCM comparison requires uniform max scores across items."
            )
        if not hasattr(self, "thresholds_uncentred"):
            self.calibrate(constant=constant, method=method, log_lik_tol=log_lik_tol)
        self._rsm_pcm_model_selection(
            test,
            aic_relative_likelihood,
            alpha,
            min_effect,
            no_of_samples,
            seed,
            delta,
            delta_units,
            sampling,
            power_threshold,
            n_subsamples,
            ridge=ridge,
            delta_measure=delta_measure,
        )

    # ------------------------------------------------------------------
    # model_selection() with scale_groups: the chain max-score groups < groups < PCM
    # ------------------------------------------------------------------

    @staticmethod
    def _nested_blocks(names, Ks, small_blocks, big_blocks):
        """The directions a larger grouped model adds to a smaller one (both with a location per item): for each
        block of the smaller model (items sharing a threshold pattern), the larger model's patterns on those items
        (one per block of the larger model inside it) with the smaller model's shared pattern projected out.
        small_blocks, big_blocks: lists of item-name lists (an item in no block has its own pattern in both).
        Returns [(block label, E_b)], E_b orthonormal columns in the stacked uncentred thresholds (none for a block
        with nothing added)."""
        Ks = [int(k) for k in Ks]
        off = np.concatenate([[0], np.cumsum(Ks)]).astype(int)
        p = int(off[-1])
        pos = {n: i for i, n in enumerate(names)}

        def pattern(items, K):  # the shared centred pattern of items: (p, K - 1)
            Zk = _rcl.zero_sum_basis(K)
            V = np.zeros((p, K - 1))
            for n in items:
                i = pos[n]
                V[off[i] : off[i + 1]] += Zk
            return V

        out = []
        for label, items in small_blocks:
            K = Ks[pos[items[0]]]
            if K < 2:
                continue
            inner = [b for b in big_blocks if set(b) <= set(items)]
            inner += [[n] for n in items if not any(n in b for b in big_blocks)]
            if len(inner) < 2:
                continue
            S = pattern(items, K)
            V = np.hstack([pattern(b, K) for b in inner])
            Q, _ = np.linalg.qr(S)
            M = V - Q @ (Q.T @ V)
            U, sv, _ = np.linalg.svd(M, full_matrices=False)
            Eb = U[:, sv > 1e-9 * max(sv[0], 1e-300)]
            if Eb.shape[1]:
                out.append((label, Eb))
        return out

    def _grouped_chain_fits(self, X, names, Ks, est, pcm_ridge=None):
        """The three fits of grouped rating scales' chain to responses X (items names, maximum scores Ks), each with
        the object's calibrate() settings: one group per maximum score (None when the object's grouping is already
        that), the object's grouping, and PCM (with pcm_ridge if given). Returns (max-score fit, grouped fit, PCM fit,
        max-score groups)."""
        kw = self._calibration_kw()
        kw.pop("scale_groups", None)
        groups = {
            g: [n for n in v if n in set(names)] for g, v in self.scale_groups.items()
        }
        groups = {g: v for g, v in groups.items() if len(v) > 1}
        by_k = {}
        for n, k in zip(names, Ks):
            by_k.setdefault(int(k), []).append(n)
        ms_groups = {f"Max score {k}": v for k, v in sorted(by_k.items()) if len(v) > 1}

        def fit(sg, **extra):
            m = PCM(X, max_score_vector=list(Ks), validate=False)
            with warnings.catch_warnings():
                warnings.simplefilter(
                    "ignore"
                )  # the object's own fit has already reported on the data
                m.calibrate(**{**kw, **extra}, **({"scale_groups": sg} if sg else {}))
            return m

        grouped = fit(groups)
        pcm = fit(None, **({} if pcm_ridge is None else {"ridge": pcm_ridge}))
        coarser = {frozenset(v) for v in ms_groups.values()} != {
            frozenset(v) for v in groups.values()
        } or any(
            n not in {m for v in groups.values() for m in v}
            for v in ms_groups.values()
            for n in v
        )
        ms = fit(ms_groups) if (ms_groups and coarser) else None
        for m in [grouped, pcm] + ([ms] if ms is not None else []):
            if list(m.item_names) != list(names):
                raise ValueError(
                    "model_selection() with scale_groups needs every item kept by each model's fit; items were "
                    f"removed ({sorted(set(names) - set(m.item_names))}). "
                    + (
                        "Use estimation='cp-full-rcl', which keeps them."
                        if est == "cml"
                        else "Collapse the categories behind them or drop the items."
                    )
                )
        return ms, grouped, pcm, ms_groups

    def _grouped_model_selection(
        self,
        test,
        aic_relative_likelihood,
        alpha,
        min_effect,
        no_of_samples,
        seed,
        delta,
        delta_units,
        sampling,
        power_threshold,
        n_subsamples,
        ridge,
        delta_measure,
        delta_default,
        dynamic,
    ):
        """model_selection() with scale_groups (arguments checked by _rsm_pcm_model_selection): the chain, tested
        from the top. Step 1 (model_comparison_groups_pcm_*): the grouping within PCM, its per-unit close-fit test
        over the groups. Step 2, when the grouping is finer than one group per maximum score
        (model_comparison_maxscore_groups_*): one group per maximum score (RSM when every item has the same one)
        within the grouping, its units the maximum scores. Each step as RSM within PCM (_compare_nested). The chosen
        model is PCM if step 1 prefers it, else the grouping if step 2 prefers it (or there is no step 2), else the
        coarser grouping. Sets model_selection_chain and model_selection_preferred."""
        est = getattr(self, "estimation", None)
        if est not in ("cml", "cp-full-rcl"):
            raise ValueError(
                f"model_selection() with scale_groups needs estimation='cml' or 'cp-full-rcl', got {est!r}."
            )
        names = list(self.item_names)
        X = self.responses.loc[:, names]
        Ks = [int(k) for k in self.max_score_vector.reindex(names)]
        res = self._grouped_chain_steps(
            X,
            names,
            Ks,
            est,
            test,
            aic_relative_likelihood,
            alpha,
            min_effect,
            delta,
            delta_units,
            sampling,
            power_threshold,
            ridge,
            delta_measure,
            delta_default,
        )
        for prefix, _, _ in res:
            setattr(self, f"{prefix}_sampling", None)
        if isinstance(sampling, int):
            self._grouped_subsample(
                res,
                X,
                names,
                Ks,
                est,
                sampling,
                n_subsamples,
                alpha,
                min_effect,
                seed,
                ridge,
                dynamic,
            )
        self._grouped_chain_summary(res, min_effect)

    def _grouped_chain_steps(
        self,
        X,
        names,
        Ks,
        est,
        test,
        aic_relative_likelihood,
        alpha,
        min_effect,
        delta,
        delta_units,
        sampling,
        power_threshold,
        ridge,
        delta_measure,
        delta_default,
    ):
        """Fit the chain to X and run its steps (see _grouped_model_selection). Returns a list of
        (prefix, small name, big name) for the steps made."""
        ms, grouped, pcm, ms_groups = self._grouped_chain_fits(
            X, names, Ks, est, pcm_ridge=ridge
        )

        def stack(m):
            return np.concatenate(
                [m.thresholds_uncentred.loc[n].dropna().to_numpy(float) for n in names]
            )

        Xf = X.loc[:, names]
        scores = Xf.sum(axis=1)
        n_obs_max = (Xf.notna() * np.asarray(Ks)).sum(axis=1)
        n_persons = int(((scores > 0) & (scores < n_obs_max)).sum())
        groups = grouped.scale_groups
        member = {n for v in groups.values() for n in v}
        A_g = PCM._scale_group_design(names, Ks, groups)
        route = "cml" if est == "cml" else "composite"
        uniform = len(set(Ks)) == 1
        small2 = "RSM" if uniform and len(ms_groups) == 1 else "Max-score groups"
        common = dict(
            test=test,
            aic_relative_likelihood=aic_relative_likelihood,
            alpha=alpha,
            min_effect=min_effect,
            X=Xf,
            estimation=est,
            n_persons=n_persons,
            delta=delta,
            delta_units=delta_units,
            sampling=sampling,
            power_threshold=power_threshold,
            delta_measure=delta_measure,
            delta_default=delta_default,
        )
        steps = []
        # step 1: the grouping within PCM
        units1 = self._nested_blocks(names, Ks, list(groups.items()), [])
        E1 = np.hstack([Eb for _, Eb in units1])
        patterns1 = [names.index(v[0]) for v in groups.values()] + [
            i for i, n in enumerate(names) if n not in member
        ]
        detail = (
            dict(
                ll_rsm=grouped.convergence["log_likelihood"],
                ll_pcm=pcm.convergence["log_likelihood"],
            )
            if route == "cml"
            else None
        )
        small1 = (
            "RSM"
            if (uniform and len(groups) == 1 and len(member) == len(names))
            else "Groups"
        )
        self._compare_nested(
            stack(grouped),
            stack(pcm),
            route,
            Ks=Ks,
            A0=A_g,
            E=E1,
            detail=detail,
            small=small1,
            big="PCM",
            prefix="model_comparison_groups_pcm",
            units=units1,
            patterns=patterns1,
            unit_name="group",
            **common,
        )
        steps.append(("model_comparison_groups_pcm", small1, "PCM"))
        # step 2: one group per maximum score within the grouping
        for k in [
            k
            for k in self.__dict__
            if k.startswith("model_comparison_maxscore_groups_")
        ]:
            del self.__dict__[k]
        if ms is not None:
            big_blocks = list(groups.values())
            units2 = self._nested_blocks(names, Ks, list(ms_groups.items()), big_blocks)
            if units2:
                E2 = np.hstack([Eb for _, Eb in units2])
                A_ms = PCM._scale_group_design(names, Ks, ms_groups)
                patterns2 = [names.index(v[0]) for v in ms_groups.values()] + [
                    i
                    for i, n in enumerate(names)
                    if not any(n in v for v in ms_groups.values())
                ]
                detail = (
                    dict(
                        ll_rsm=ms.convergence["log_likelihood"],
                        ll_pcm=grouped.convergence["log_likelihood"],
                    )
                    if route == "cml"
                    else None
                )
                self._compare_nested(
                    stack(ms),
                    stack(grouped),
                    route,
                    Ks=Ks,
                    A0=A_ms,
                    E=E2,
                    detail=detail,
                    small=small2,
                    big="Groups",
                    prefix="model_comparison_maxscore_groups",
                    units=units2,
                    patterns=patterns2,
                    unit_name="maximum score",
                    **common,
                )
                steps.append(("model_comparison_maxscore_groups", small2, "Groups"))
        return steps

    def _grouped_subsample(
        self,
        steps,
        X,
        names,
        Ks,
        est,
        n,
        n_subsamples,
        alpha,
        min_effect,
        seed,
        ridge,
        dynamic,
    ):
        """sampling=n with scale_groups: each step's likelihood ratio test refitted on n persons drawn at random,
        n_subsamples times; a step prefers its larger model if more than half the subsamples reject the smaller (and
        min_effect holds on the full data). The seed is recorded."""
        N = len(X)
        if seed is None:
            seed = int(np.random.default_rng().integers(2**31 - 1))
        rng = np.random.default_rng(seed)
        ps = {prefix: [] for prefix, _, _ in steps}
        stems = tuple(f"{prefix}_" for prefix, _, _ in steps) + tuple(
            f"_{prefix}_" for prefix, _, _ in steps
        )
        full = {
            k: v for k, v in self.__dict__.items() if k.startswith(stems)
        }  # the full data's results
        if n < N:
            for _ in range(n_subsamples):
                Z = X.iloc[np.sort(rng.choice(N, n, replace=False))]
                sub = self._grouped_chain_steps(
                    Z,
                    names,
                    Ks,
                    est,
                    "LR",
                    True,
                    alpha,
                    0,
                    0.0,
                    "logits",
                    None,
                    0.8,
                    ridge,
                    "overall",
                    False,
                )
                rng.integers(
                    2**31 - 1
                )  # as RSM within PCM's subsampling (its bootstrap seed), so the draws match
                for prefix, _, _ in sub:
                    ps.setdefault(prefix, []).append(
                        float(getattr(self, f"{prefix}_p"))
                    )
            for k in [k for k in self.__dict__ if k.startswith(stems)]:
                del self.__dict__[k]
            self.__dict__.update(full)
        for prefix, small, big in steps:
            rec = dict(n=n, n_subsamples=n_subsamples, dynamic=dynamic)
            s = getattr(self, f"{prefix}_lr_summary")
            if n >= N or not ps.get(prefix):
                rec.update(decision="full data (n is at least the number of persons)")
                setattr(self, f"{prefix}_sampling", rec)
                setattr(
                    self,
                    f"{prefix}_lr_summary",
                    pd.concat(
                        [
                            s.drop("Preferred"),
                            pd.Series({"Subsample size": n, "Subsamples": 0}),
                            s[["Preferred"]],
                        ]
                    ).rename(s.name),
                )
                continue
            share = float(np.mean(np.asarray(ps[prefix]) <= alpha))
            dh = getattr(self, f"{prefix}_delta_hat", np.nan)
            effect_ok = min_effect <= 0 or (np.isfinite(dh) and dh >= min_effect)
            preferred = big if (share > 0.5 and effect_ok) else small
            rec.update(
                decision="subsamples", seed=seed, p=ps[prefix], share_rejecting=share
            )
            setattr(self, f"{prefix}_sampling", rec)
            setattr(self, f"{prefix}_lr_preferred", preferred)
            extra = {
                "Subsample size": n,
                "Subsamples": n_subsamples,
                f"Share rejecting {small}": share,
                "Seed": seed,
            }
            if n_subsamples == 1:
                extra["p-value (subsample)"] = ps[prefix][0]
            setattr(
                self,
                f"{prefix}_lr_summary",
                pd.concat(
                    [
                        s.drop("Preferred"),
                        pd.Series(extra),
                        pd.Series({"Preferred": preferred}),
                    ]
                ).rename(s.name),
            )
        return ps, seed

    def _grouped_chain_summary(self, steps, min_effect=0):
        """model_selection_chain (one row per step: the comparison, the test, its preferred model) and
        model_selection_preferred (the chain's choice, tested from the top)."""
        rows, chosen = [], None
        for prefix, small, big in steps:
            t = getattr(self, f"{prefix}_test")
            pref = getattr(self, f"{prefix}_{t.lower()}_preferred")
            rows.append(
                {"Comparison": f"{small} vs {big}", "Test": t, "Preferred": pref}
            )
            if chosen is None:
                if pref == big:
                    chosen = big
                elif prefix == steps[-1][0]:
                    chosen = small
        if chosen is None:
            chosen = steps[-1][1]
        self.model_selection_chain = pd.DataFrame(rows, index=[p for p, _, _ in steps])
        self.model_selection_preferred = chosen

    def res_corr_analysis(
        self,
        warm_corr=True,
        tolerance=0.00001,
        max_iters=100,
        ext_score_adjustment=0.5,
        constant=None,
        method="log-lik",
        matrix_power=None,
        log_lik_tol=0.000001,
        no_of_samples=500,
        interval=None,
        se=True,
    ):
        """
        Analyse residual correlations for local item dependence.

        Computes the inter-item correlations of the residuals (Q3), and a PCA
        of the correlations of the standardised residuals, to detect
        violations of local independence and unidimensionality.
        A first eigenvalue > 2.0 conventionally suggests a second dimension.
        For a sample-specific cutoff in place of that rule of thumb, see
        fit_statistics(conditional=True, bootstrap_samples=...)
        (residual_contrast_bootstrap).
        Auto-triggers fit_statistics() if not yet run.

        Parameters
        ----------
        warm_corr : bool, default True
            Warm bias correction.
        tolerance : float, default 0.00001
            Newton-Raphson convergence tolerance.
        max_iters : int, default 100
            Maximum iterations.
        ext_score_adjustment : float, default 0.5
            Extreme score adjustment.
        constant : float, default 0.1
            Additive smoothing constant.
        method : str, default 'log-lik'
            Priority vector extraction method.
        matrix_power : int or None, default None
            Matrix power for calibration. None resolves to 0 for
            method='log-lik' (no powering), else 5.
        log_lik_tol : float, default 0.000001
            Convergence tolerance for calibration.
        no_of_samples : int, default 500
            Bootstrap samples. Unused if se=False.
        interval : float or None, default None
            CI width. Unused if se=False.
        se : bool, default True
            Passed through to the internal fit_statistics() call (only
            used if not already computed). If False, skips the SEs
            entirely — this analysis's output (residual correlations,
            PCA) does not depend on it, so se=False is purely a speed-up
            (e.g. for repeated simulation runs) with no effect on the
            output.

        Attributes set
        --------------
        residual_correlations : pandas.DataFrame
            Item-by-item correlation matrix of the residuals (observed minus
            expected).
        eigenvectors, eigenvalues, variance_explained, loadings : DataFrame or None
            PCA results. None if PCA fails.
        q3_star : pandas.DataFrame
            Q3* (Christensen, Makransky & Horton, 2017): Yen's Q3 (the
            correlations of the raw residuals) minus the mean of the
            off-diagonal ones; with fit_statistics(conditional=True), from
            conditional residuals.
        q3_star_max : float
            The largest off-diagonal Q3*.
        pca_fail : bool
            True only if PCA raises an exception.
        """
        if not hasattr(self, "std_residual_df"):
            self.fit_statistics(
                se=se,
                warm_corr=warm_corr,
                tolerance=tolerance,
                max_iters=max_iters,
                ext_score_adjustment=ext_score_adjustment,
                constant=constant,
                method=method,
                matrix_power=matrix_power,
                log_lik_tol=log_lik_tol,
                no_of_samples=no_of_samples,
                interval=interval,
            )

        self.residual_correlations = self.residual_df.corr(numeric_only=False)
        # Q3* (Christensen, Makransky & Horton, 2017): Yen's Q3 (correlations of the raw residuals) relative
        # to the mean off-diagonal Q3
        q3 = self.residual_df.corr(numeric_only=False)
        off = ~np.eye(len(q3), dtype=bool)
        self.q3_star = q3 - np.nanmean(q3.values[off])
        self.q3_star_max = float(np.nanmax(self.q3_star.values[off]))
        try:
            (
                self.eigenvectors,
                self.eigenvalues,
                self.variance_explained,
                self.loadings,
            ) = self._residual_pca()
        except Exception:
            self.pca_fail = True
            warnings.warn(
                "PCA of standardised residuals failed. "
                "Eigenvectors and loadings set to None.",
                UserWarning,
                stacklevel=2,
            )
            self.eigenvectors = None
            self.eigenvalues = None
            self.variance_explained = None
            self.loadings = None

    # ------------------------------------------------------------------
    # Output tables
    # ------------------------------------------------------------------

    def item_stats_df(
        self,
        full=False,
        zstd=False,
        point_measure_corr=False,
        dp=3,
        se=True,
        warm_corr=True,
        tolerance=0.00001,
        max_iters=100,
        ext_score_adjustment=0.5,
        method="log-lik",
        constant=None,
        matrix_power=None,
        log_lik_tol=0.000001,
        no_of_samples=500,
        interval=None,
        seed=None,
        filename=None,
        file_format="csv",
    ):
        """
        Build and store the item statistics summary table.

        Auto-triggers std_errors() and fit_statistics() if not yet run.
        Always includes central item location estimates, response counts,
        facilities, and Infit/Outfit MS. Additional columns (SE, Z
        statistics, point-measure correlations, CI bounds) are included
        based on flags or when full=True.

        Parameters
        ----------
        full : bool, default False
            If True, sets zstd=True, point_measure_corr=True, and
            interval=0.95. Overrides individual flags.
        zstd : bool, default False
            If True, includes Infit Z and Outfit Z columns.
        point_measure_corr : bool, default False
            If True, includes observed and expected point-measure
            correlation columns.
        dp : int, default 3
            Number of decimal places for rounding numeric output.
        se : bool, default True
            If True, computes and includes the SE column (and CI bound
            columns, if interval is set). If False, skips the SEs
            entirely — useful when only Infit/Outfit MS are needed (e.g.
            repeated simulation runs), since those do not depend on the
            bootstrap. Forces interval to None when False.
        warm_corr : bool, default True
            Warm bias correction for person location estimates.
        tolerance : float, default 0.00001
            Newton-Raphson convergence tolerance.
        max_iters : int, default 100
            Maximum Newton-Raphson iterations.
        ext_score_adjustment : float, default 0.5
            Extreme score adjustment for person location estimation.
        method : str, default 'log-lik'
            Priority vector extraction method for calibration.
        constant : float, default 0.1
            Additive smoothing constant for calibration.
        matrix_power : int or None, default None
            Matrix power for calibration. None resolves to 0 for
            method='log-lik' (no powering), else 5.
        log_lik_tol : float, default 0.000001
            Log-likelihood tolerance for calibration.
        no_of_samples : int, default 500
            Bootstrap samples for SE estimation. Unused if se=False.
        interval : float or None, default None
            Confidence interval width (e.g. 0.95). If provided, lower
            and upper percentile columns are included. Ignored if se=False.
        seed : int or None, default None
            Seed passed through to the internal std_errors()/fit_statistics()
            calls (only used if not already computed). None draws fresh
            entropy each call.
        filename : str or None, default None
            If given, also saves the returned table to
            ``{filename}.{file_format}`` (path without extension, as for
            the plotting methods).
        file_format : {'csv', 'xlsx'}, default 'csv'
            File format used when filename is given.

        Attributes set
        --------------
        item_stats : pandas.DataFrame
            Item statistics table with items as rows. Always contains
            'Estimate', 'Count', 'Facility', 'Infit MS', 'Outfit MS'.
            Optional: 'SE' and CI bounds (if se=True), 'Infit Z',
            'Outfit Z', 'PM corr', 'Exp PM corr'.

        Returns
        -------
        pandas.DataFrame
            The table, also stored as the attribute listed above.
        """

        if full:
            zstd = True
            point_measure_corr = True
            if interval is None:
                interval = 0.95

        if not se:
            interval = None

        if se and (
            not hasattr(self, "threshold_low") or self._interval_stale(interval)
        ):
            self.std_errors(
                interval=interval,
                no_of_samples=no_of_samples,
                constant=constant,
                method=method,
                matrix_power=matrix_power,
                log_lik_tol=log_lik_tol,
                seed=seed,
            )
        if not hasattr(self, "item_infit_ms"):
            self.fit_statistics(
                se=se,
                warm_corr=warm_corr,
                tolerance=tolerance,
                max_iters=max_iters,
                ext_score_adjustment=ext_score_adjustment,
                method=method,
                constant=constant,
                matrix_power=matrix_power,
                log_lik_tol=log_lik_tol,
                no_of_samples=no_of_samples,
                interval=interval,
                seed=seed,
            )

        stats = pd.DataFrame(index=self.item_names)
        stats["Estimate"] = self.items.round(dp)
        if se:
            stats["SE"] = self.item_se.round(dp)
            if interval is not None:
                stats[f"{round((1 - interval) * 50, 1)}%"] = self.central_low.round(dp)
                stats[f"{round((1 + interval) * 50, 1)}%"] = self.central_high.round(dp)
        stats["Count"] = self.response_counts.astype(int)
        stats["Facility"] = self.item_facilities.round(dp)
        stats["Infit MS"] = self.item_infit_ms.round(dp)
        if zstd:
            stats["Infit Z"] = self.item_infit_zstd.round(dp)
        stats["Outfit MS"] = self.item_outfit_ms.round(dp)
        if zstd:
            stats["Outfit Z"] = self.item_outfit_zstd.round(dp)
        if point_measure_corr:
            stats["PM corr"] = self.point_measure.round(dp)
            stats["Exp PM corr"] = self.exp_point_measure.round(dp)
        stats = self._add_conditional_item_columns(stats, full, dp)
        self.item_stats = self._with_scale_group_level(stats)
        _save_table(self.item_stats, filename, file_format)
        return self.item_stats

    def threshold_stats_df(
        self,
        full=False,
        zstd=True,
        disc=False,
        point_measure_corr=False,
        dp=3,
        warm_corr=True,
        tolerance=0.00001,
        max_iters=100,
        ext_score_adjustment=0.5,
        method="log-lik",
        constant=None,
        no_of_samples=500,
        interval=None,
        filename=None,
        file_format="csv",
    ):
        """
        Build and store the threshold statistics summary tables.

        Auto-triggers fit_statistics() if not yet run, and std_errors()
        when interval asks for confidence bounds the stored standard errors
        do not have (none, or another width). Produces two tables:
        uncentred thresholds (absolute logit values) and centred thresholds
        (offsets from the central item location). Both always include
        estimates, SEs, and Infit/Outfit MS. Additional columns are included
        based on flags or when full=True.

        Parameters
        ----------
        full : bool, default False
            If True, sets zstd=True, disc=True, point_measure_corr=True,
            and interval=0.95.
        zstd : bool, default True
            If True, includes Infit Z and Outfit Z columns.
        disc : bool, default False
            If True, includes threshold discrimination column.
        point_measure_corr : bool, default False
            If True, includes observed and expected point-measure
            correlation columns.
        dp : int, default 3
            Number of decimal places for rounding numeric output.
        warm_corr : bool, default True
            Warm bias correction for person location estimates.
        tolerance : float, default 0.00001
            Newton-Raphson convergence tolerance.
        max_iters : int, default 100
            Maximum Newton-Raphson iterations.
        ext_score_adjustment : float, default 0.5
            Extreme score adjustment for person location estimation.
        method : str, default 'log-lik'
            Priority vector extraction method for calibration.
        constant : float, default 0.1
            Additive smoothing constant for calibration.
        no_of_samples : int, default 500
            Bootstrap samples for SE estimation.
        interval : float or None, default None
            Confidence interval width. If provided, lower and upper
            percentile columns are included.
        filename : str or None, default None
            If given, also saves the returned table to
            ``{filename}.{file_format}`` (path without extension, as for
            the plotting methods).
        file_format : {'csv', 'xlsx'}, default 'csv'
            File format used when filename is given.

        Attributes set
        --------------
        threshold_stats_uncentred : pandas.DataFrame
            Threshold statistics using absolute (uncentred) threshold values.
            MultiIndex rows (item, threshold number); with scale_groups,
            (scale group, item, threshold number), an item in no group
            labelled by its name.
        threshold_stats : pandas.DataFrame
            Threshold statistics using centred threshold offsets (uncentred
            estimate minus central item location), with the standard errors
            and confidence bounds of those centred values (they differ from
            the uncentred thresholds': centring removes the item location's
            uncertainty and adds that of the item mean). See also
            category_stats_df() for category-*width* statistics — the
            physically meaningful, full-rank quantity for step-structure
            questions (each item's zero-summed threshold vector only has
            max_score_vector[item]-1 true degrees of freedom, so per-
            threshold SEs here are correlated, not independent). With
            scale_groups: one row per shared threshold, MultiIndex rows
            (scale group, threshold number), as RSM's threshold table for
            each group (an item in no group labelled by its name):
            the shared centred estimate, its standard error, and fit
            statistics pooled over the group's items as RSM pools over all
            items.

        Returns
        -------
        pandas.DataFrame
            The table, also stored as the attribute listed above.
        """

        if full:
            zstd = True
            disc = True
            point_measure_corr = True
            if interval is None:
                interval = 0.95

        if not hasattr(self, "threshold_infit_ms"):
            self.fit_statistics(
                warm_corr=warm_corr,
                tolerance=tolerance,
                max_iters=max_iters,
                ext_score_adjustment=ext_score_adjustment,
                method=method,
                constant=constant,
                no_of_samples=no_of_samples,
                interval=interval,
            )
        if self._interval_stale(interval):
            self.std_errors(interval=interval, no_of_samples=no_of_samples)

        estimate_array = np.concatenate(
            [
                self.thresholds_uncentred.loc[item].dropna().values
                for item in self.responses.columns
            ]
        )
        se_array = np.concatenate(
            [self.threshold_se[item] for item in self.responses.columns]
        )

        stats = pd.DataFrame(index=self.threshold_infit_ms.index)
        stats["Estimate"] = estimate_array.round(dp)
        stats["SE"] = se_array.round(dp)

        if interval is not None:
            low_array = np.concatenate(
                [self.threshold_low[item] for item in self.responses.columns]
            )
            high_array = np.concatenate(
                [self.threshold_high[item] for item in self.responses.columns]
            )
            stats[f"{round((1 - interval) * 50, 1)}%"] = low_array.round(dp)
            stats[f"{round((1 + interval) * 50, 1)}%"] = high_array.round(dp)

        stats["Infit MS"] = (
            self.threshold_infit_ms.reset_index(drop=True).round(dp).values
        )
        if zstd:
            stats["Infit Z"] = (
                self.threshold_infit_zstd.reset_index(drop=True).round(dp).values
            )
        stats["Outfit MS"] = (
            self.threshold_outfit_ms.reset_index(drop=True).round(dp).values
        )
        if zstd:
            stats["Outfit Z"] = (
                self.threshold_outfit_zstd.reset_index(drop=True).round(dp).values
            )
        if disc:
            stats["Discrim"] = (
                self.threshold_discrimination.reset_index(drop=True).round(dp).values
            )
        if point_measure_corr:
            stats["PM corr"] = (
                self.threshold_point_measure.reset_index(drop=True).round(dp).values
            )
            stats["Exp PM corr"] = (
                self.threshold_exp_point_measure.reset_index(drop=True).round(dp).values
            )

        self.threshold_stats_uncentred = stats

        central_array = np.concatenate(
            [
                np.full(self.max_score_vector[item], self.items[item])
                for item in self.responses.columns
            ]
        )
        self.threshold_stats = stats.copy()
        self.threshold_stats["Estimate"] -= central_array.round(dp)
        if interval is not None:
            self.threshold_stats[
                f"{round((1 - interval) * 50, 1)}%"
            ] -= central_array.round(dp)
            self.threshold_stats[
                f"{round((1 + interval) * 50, 1)}%"
            ] -= central_array.round(dp)
        # standard errors and bounds of the centred thresholds themselves (b_ik - delta_i), not of the uncentred ones
        ses = self._scale_group_centred_se(interval)
        lo_col = f"{round((1 - interval) * 50, 1)}%" if interval is not None else None
        hi_col = f"{round((1 + interval) * 50, 1)}%" if interval is not None else None
        for item in self.responses.columns:
            got = ses.get(item)
            if got is None:
                continue
            se, lo, hi = got
            self.threshold_stats.loc[item, "SE"] = np.round(se, dp)
            if lo is not None and lo_col in self.threshold_stats.columns:
                self.threshold_stats.loc[item, lo_col] = np.round(lo, dp)
                self.threshold_stats.loc[item, hi_col] = np.round(hi, dp)
        # increase in mean measure from category k-1 to k (observed, its person-clustered SE, expected, ratio)
        parts = self._category_parts()
        inc = pd.concat(
            {item: self._category_increases(*p[:4], dp) for item, p in parts.items()}
        )
        cols = list(inc.columns)
        self.threshold_stats_uncentred = self.threshold_stats_uncentred.join(inc)
        if not getattr(self, "scale_groups", None):
            self.threshold_stats = self.threshold_stats.join(inc)
        if getattr(self, "scale_groups", None):
            self.threshold_stats = self._scale_group_threshold_table(
                stats.columns, interval, dp
            )
            pooled = pd.concat(
                {
                    label: self._category_increases(
                        *self._pool_parts([parts[i] for i in items]), dp
                    )
                    for label, items in self._scale_group_blocks()
                }
            )
            pooled.index = pooled.index.set_names(self.threshold_stats.index.names)
            self.threshold_stats = self.threshold_stats.join(
                pooled.reindex(columns=cols)
            )
            label = {n: g for g, items in self._scale_group_blocks() for n in items}
            self.threshold_stats_uncentred.index = pd.MultiIndex.from_tuples(
                [(label[it], it, k) for it, k in self.threshold_stats_uncentred.index],
                names=["Scale group", "Item", "Threshold"],
            )
        _save_table(self.threshold_stats, filename, file_format)
        return self.threshold_stats

    def _scale_group_threshold_table(self, columns, interval, dp):
        """threshold_stats with scale_groups: one row per shared centred threshold, rows (Scale group, Threshold);
        an item in no group is labelled by its name. Estimates and standard errors of the shared pattern, fit
        statistics pooled over the group's items (scale_group_threshold_fit); the same columns as the per-item
        table."""
        ses = self._scale_group_centred_se(interval)
        fit = self.scale_group_threshold_fit
        lo_col, hi_col = (
            (f"{round((1 - interval) * 50, 1)}%", f"{round((1 + interval) * 50, 1)}%")
            if interval is not None
            else (None, None)
        )
        rows, index = [], []
        for label, items in self._scale_group_blocks():
            est = self.thresholds.loc[items[0]].dropna().to_numpy(float)
            se, lo, hi = (
                ses[label]
                if ses[label] is not None
                else (np.full(len(est), np.nan), None, None)
            )
            for k in range(len(est)):
                row = {}
                for c in columns:
                    if c == "Estimate":
                        row[c] = est[k]
                    elif c == "SE":
                        row[c] = se[k]
                    elif c == lo_col:
                        row[c] = np.nan if lo is None else lo[k]
                    elif c == hi_col:
                        row[c] = np.nan if hi is None else hi[k]
                    else:
                        row[c] = fit.loc[(label, k + 1), c]
                rows.append(row)
                index.append((label, k + 1))
        return pd.DataFrame(
            rows,
            index=pd.MultiIndex.from_tuples(index, names=["Scale group", "Threshold"]),
        ).round(dp)

    def category_stats_df(
        self,
        dp=3,
        constant=None,
        method="log-lik",
        matrix_power=None,
        log_lik_tol=0.000001,
        no_of_samples=500,
        interval=None,
        seed=None,
        filename=None,
        file_format="csv",
    ):
        """
        Build and store the category width statistics summary table.

        Reports each item's category *widths* (thresholds[k+1] -
        thresholds[k]) rather than raw threshold locations — see
        threshold_stats_df for the full rationale: each item's zero-summed
        threshold vector has only max_score_vector[item]-1 true degrees of
        freedom, so the per-threshold SEs threshold_stats_df reports are
        correlated, not independent, and understate the true uncertainty
        of the physically meaningful step-structure quantity. Reported
        *alongside* threshold_stats_df's output, not instead of it —
        threshold-level SEs remain the expected, standard report. Widths
        are identical whether computed from centred or uncentred
        thresholds (a constant per-item shift cancels in the difference),
        so there is only one category_stats table, not a centred/uncentred
        pair.

        Deliberately lighter than threshold_stats_df: no Infit/Outfit or
        other fit statistics, since those aren't naturally defined for a
        difference of two threshold locations. Auto-triggers calibrate()/
        std_errors() directly if not yet run (not the full, heavier
        fit_statistics()).

        Widths can be negative — a negative width at category k means
        thresholds k and k+1 are disordered for that item (category k
        is never the most likely response at any person location
        level). Prop disordered makes this a continuous diagnostic
        rather than a single point-estimate yes/no: the proportion of
        bootstrap resamples in which that item's category width was
        negative — reasonably read as the probability that the true
        category is disordered. With analytic standard errors (no
        bootstrap resamples) it is instead P(width < 0) from a
        t-distribution on persons - 1 degrees of freedom centred on
        the estimate, with scale the width's SE (the SE column).

        Parameters
        ----------
        dp : int, default 3
            Decimal places.
        constant, method, matrix_power, log_lik_tol : floats
            Calibration kwargs, used only if calibrate() hasn't already
            been run (matrix_power is accepted for signature consistency
            but PCM's calibrate() does not take it).
        no_of_samples : int, default 500
            Bootstrap samples, used only if std_errors() hasn't already
            been run.
        interval : float or None, default None
            CI width. If provided, lower/upper bound columns are included;
            std_errors() is run again if the stored standard errors have no
            bounds at this width.
        seed : int or None, default None
            Seed for std_errors(), used only if it hasn't already been
            run.
        filename : str or None, default None
            If given, also saves the returned table to
            ``{filename}.{file_format}`` (path without extension, as for
            the plotting methods).
        file_format : {'csv', 'xlsx'}, default 'csv'
            File format used when filename is given.

        Attributes set
        --------------
        category_stats : pandas.DataFrame
            MultiIndex rows (item, category number), one fewer row per
            item than threshold_stats. Items with max_score_vector==1
            (binary — no category width to report) are excluded. Columns:
            Estimate (the width itself, can be negative), SE (from
            cat_width_se — differenced *within* each bootstrap resample
            before taking the std, so it already reflects
            Cov(threshold_k, threshold_{k+1})), CI bounds if interval is
            not None, Disordered (Estimate < 0; NaN for a width next to a score category no person used,
            kept with unused_categories='null' (the data do not identify
            it): such a category is never the most probable, the extreme
            case of disordered categories), and Prop disordered — the
            bootstrap proportion of resamples with a negative width (with
            analytic SEs, the t probability of a negative width, as above),
            reasonably read as the probability that the true category is
            disordered. Useful for interpreting Disordered in both
            directions: a True that's only weakly supported (Prop
            disordered close to 0.5) vs. robust, or a False that's
            nonetheless uncertain (Prop disordered not small) vs.
            clear-cut. With scale_groups, one block per group, rows (Scale
            group, Category): the group's shared widths (the same for each
            of its items), with an item in no group labelled by its own
            name, as in threshold_stats; one group of all items gives RSM's
            table, no groups PCM's.

        Returns
        -------
        pandas.DataFrame
            The table, also stored as the attribute listed above.
        """
        if not hasattr(self, "thresholds"):
            self.calibrate(constant=constant, method=method, log_lik_tol=log_lik_tol)
        if not hasattr(self, "cat_width_se") or self._interval_stale(interval):
            self.std_errors(
                interval=interval,
                no_of_samples=no_of_samples,
                constant=constant,
                method=method,
                matrix_power=matrix_power,
                log_lik_tol=log_lik_tol,
                seed=seed,
            )

        cat_items = [
            item
            for item in self.responses.columns
            if len(self.thresholds.loc[item].dropna()) >= 2
        ]
        if cat_items:
            cat_widths = {
                item: self._category_widths(self.thresholds.loc[item].dropna().values)
                for item in cat_items
            }
            cat_mi = pd.MultiIndex.from_tuples(
                [
                    (item, k)
                    for item in cat_items
                    for k in range(1, len(cat_widths[item]) + 1)
                ]
            )
            stats = pd.DataFrame(index=cat_mi)
            stats["Estimate"] = np.concatenate(
                [cat_widths[item] for item in cat_items]
            ).round(dp)
            stats["SE"] = np.concatenate(
                [self.cat_width_se[item].values for item in cat_items]
            ).round(dp)
            if interval is not None:
                stats[f"{round((1 - interval) * 50, 1)}%"] = np.concatenate(
                    [self.cat_width_low[item] for item in cat_items]
                ).round(dp)
                stats[f"{round((1 + interval) * 50, 1)}%"] = np.concatenate(
                    [self.cat_width_high[item] for item in cat_items]
                ).round(dp)
            stats["Disordered"] = _disorder_flag(
                np.concatenate([cat_widths[item] for item in cat_items])
            )
            if getattr(self, "cat_width_bootstrap", None) is not None:
                prop = np.concatenate(
                    [
                        (self.cat_width_bootstrap[item] < 0).mean(axis=0).values
                        for item in cat_items
                    ]
                )
            else:
                # analytic SEs: P(width < 0) from a t on persons - 1 around the estimate
                se = self.cat_width_se
                df = max(int(self.no_of_persons) - 1, 1)
                prop = np.concatenate(
                    [
                        t_dist.cdf(
                            -np.asarray(cat_widths[item], float)
                            / np.asarray(se[item], float),
                            df,
                        )
                        for item in cat_items
                    ]
                )
            stats["Prop disordered"] = prop.round(dp)
            if getattr(self, "scale_groups", None):
                # one block per scale group (its items' widths, SEs and Prop disordered are those of the shared
                # thresholds, identical across the group: the first item's rows), and per item in no group
                blocks = [
                    (label, items[0])
                    for label, items in self._scale_group_blocks()
                    if items[0] in cat_items
                ]
                stats = pd.concat(
                    [
                        stats.loc[[first]].set_axis(
                            pd.MultiIndex.from_tuples(
                                [(label, k) for k in stats.loc[first].index]
                            ),
                            axis=0,
                        )
                        for label, first in blocks
                    ]
                )
                stats.index.names = ["Scale group", "Category"]
        else:
            stats = pd.DataFrame(
                columns=["Estimate", "SE", "Disordered", "Prop disordered"]
            )
        self.category_stats = stats
        _save_table(self.category_stats, filename, file_format)
        return self.category_stats

    def person_stats_df(
        self,
        full=False,
        rsem=False,
        dp=3,
        se=True,
        warm_corr=True,
        tolerance=0.00001,
        max_iters=100,
        ext_score_adjustment=0.5,
        method="log-lik",
        constant=None,
        filename=None,
        file_format="csv",
    ):
        """
        Build and store the person statistics summary table.

        Auto-triggers fit_statistics() if not yet run. One row per person
        with person location estimate, CSEM, raw score, max score, proportion correct,
        and Infit/Outfit MS and Z statistics.

        Parameters
        ----------
        full : bool, default False
            If True, sets rsem=True.
        rsem : bool, default False
            If True, includes Realistic SEM (RSEM) column.
        dp : int, default 3
            Decimal places.
        se : bool, default True
            Passed through to the internal fit_statistics() call (only
            used if not already computed). If False, skips the SEs
            entirely — this table's columns (CSEM, RSEM, Infit/Outfit)
            do not depend on it, so se=False is purely a speed-up (e.g.
            for repeated simulation runs) with no effect on the output.
        warm_corr : bool, default True
            Warm bias correction.
        tolerance : float, default 0.00001
            Newton-Raphson convergence tolerance.
        max_iters : int, default 100
            Maximum Newton-Raphson iterations.
        ext_score_adjustment : float, default 0.5
            Extreme score adjustment.
        method : str, default 'log-lik'
            Priority vector extraction method.
        constant : float, default 0.1
            Additive smoothing constant.
        filename : str or None, default None
            If given, also saves the returned table to
            ``{filename}.{file_format}`` (path without extension, as for
            the plotting methods).
        file_format : {'csv', 'xlsx'}, default 'csv'
            File format used when filename is given.

        Attributes set
        --------------
        person_stats : pandas.DataFrame
            Person statistics with persons as rows. Contains 'Estimate',
            'CSEM', 'Score', 'Max score', 'p', 'Infit MS', 'Infit Z',
            'Outfit MS', 'Outfit Z'. Optional: 'RSEM'.

        Returns
        -------
        pandas.DataFrame
            The table, also stored as the attribute listed above.
        """
        if not hasattr(self, "person_infit_ms"):
            self.fit_statistics(
                se=se,
                warm_corr=warm_corr,
                tolerance=tolerance,
                max_iters=max_iters,
                ext_score_adjustment=ext_score_adjustment,
                method=method,
                constant=constant,
            )
        if full:
            rsem = True

        idx = self.responses.index
        stats = pd.DataFrame(index=idx)
        stats["Estimate"] = self.persons.round(dp)
        stats["CSEM"] = self.csem_vector.round(dp)
        if rsem:
            stats["RSEM"] = self.rsem_vector.round(dp)
        stats["Score"] = self.responses.sum(axis=1).astype(int)
        stats["Max score"] = (
            self.responses.notna()
            .astype(int)
            .mul(self.max_score_vector, axis=1)
            .sum(axis=1)
            .astype(int)
        )
        stats["p"] = (stats["Score"] / stats["Max score"]).round(dp)

        # BUG FIX: original used .update(dict) which ignores index alignment.
        # Direct assignment aligns on index correctly.
        for col, src in [
            ("Infit MS", self.person_infit_ms),
            ("Infit Z", self.person_infit_zstd),
            ("Outfit MS", self.person_outfit_ms),
            ("Outfit Z", self.person_outfit_zstd),
        ]:
            stats[col] = np.nan
            stats.loc[src.index, col] = src.round(dp).values

        stats = self._add_conditional_person_columns(stats, dp)
        self.person_stats = stats
        _save_table(self.person_stats, filename, file_format)
        return self.person_stats

    def test_stats_df(
        self,
        dp=3,
        warm_corr=True,
        tolerance=0.00001,
        max_iters=100,
        ext_score_adjustment=0.5,
        method="log-lik",
        constant=None,
        alpha=False,
        seed=None,
        filename=None,
        file_format="csv",
    ):
        """
        Build and store the test-level summary statistics table.

        Auto-triggers fit_statistics() if not yet run. Produces a compact
        three-column table (Items, Thresholds, Persons) covering mean, SD,
        separation ratio, strata, and reliability.

        Parameters
        ----------
        dp : int, default 3
            Number of decimal places for rounding numeric output.
        warm_corr : bool, default True
            Warm bias correction for person location estimates.
        tolerance : float, default 0.00001
            Newton-Raphson convergence tolerance.
        max_iters : int, default 100
            Maximum Newton-Raphson iterations.
        ext_score_adjustment : float, default 0.5
            Extreme score adjustment for person location estimation.
        method : str, default 'log-lik'
            Priority vector extraction method for calibration.
        constant : float, default 0.1
            Additive smoothing constant for calibration.
        alpha : bool, default False
            If True, adds a 'Cronbach alpha' row (Persons column only —
            Items and Thresholds are left NaN, since Cronbach's alpha is a
            person-side reliability statistic). Computed on complete cases;
            if the data contain missing responses, a UserWarning is raised
            and alpha is computed after listwise deletion, which may
            underestimate the true value.
        seed : int or None, default None
            Seed passed through to the internal fit_statistics() call (only
            used if not already computed). None draws fresh entropy.
        filename : str or None, default None
            If given, also saves the returned table to
            ``{filename}.{file_format}`` (path without extension, as for
            the plotting methods).
        file_format : {'csv', 'xlsx'}, default 'csv'
            File format used when filename is given.

        Attributes set
        --------------
        test_stats : pandas.DataFrame
            Three-column table (Items, Thresholds, Persons) with rows:
            Mean, SD, Separation ratio, Strata, Reliability. With
            scale_groups, the Thresholds column covers the uncentred
            thresholds of the items in no group only (a group's thresholds
            are shared, as in RSM, whose table has no Thresholds column),
            and is left out when every item is in a group: one group of all
            items gives RSM's table, no groups PCM's.

        Returns
        -------
        pandas.DataFrame
            The table, also stored as the attribute listed above.
        """

        if not hasattr(self, "psi"):
            self.fit_statistics(
                warm_corr=warm_corr,
                tolerance=tolerance,
                max_iters=max_iters,
                ext_score_adjustment=ext_score_adjustment,
                method=method,
                constant=constant,
                seed=seed,
            )

        items_col = [
            self.items.mean(),
            self.items.std(),
            self.isi_central,
            self.item_strata,
            self.item_reliability,
        ]
        thr = getattr(self, "_test_thresholds", self.threshold_list)
        thr_col = [
            thr.mean(),
            thr.std(),
            self.isi_thresholds,
            self.threshold_strata,
            self.threshold_reliability,
        ]
        persons_col = [
            self.persons.mean(),
            self.persons.std(),
            self.psi,
            self.person_strata,
            self.person_reliability,
        ]
        index = ["Mean", "SD", "Separation ratio", "Strata", "Reliability"]

        if alpha:
            items_col.append(np.nan)
            thr_col.append(np.nan)
            persons_col.append(self._cronbach_alpha())
            index.append("Cronbach alpha")

        cols = {"Items": items_col, "Thresholds": thr_col, "Persons": persons_col}
        if (
            self.isi_thresholds is None
        ):  # every item in a scale group: no item-specific thresholds, as RSM
            del cols["Thresholds"]
        self.test_stats = pd.DataFrame(cols, index=index)
        self.test_stats = self.test_stats.round(dp)
        _save_table(self.test_stats, filename, file_format)
        return self.test_stats

    def save_stats(
        self,
        filename,
        format="csv",
        dp=3,
        warm_corr=True,
        tolerance=0.00001,
        max_iters=100,
        ext_score_adjustment=0.5,
        method="log-lik",
        constant=None,
        no_of_samples=500,
        interval=None,
    ):
        """
        Export item, threshold, category, person, and test statistics to file.

        Auto-triggers item_stats_df(), threshold_stats_df(), category_stats_df(),
        person_stats_df(), and test_stats_df() if not yet run. Saves all tables to
        either a single Excel workbook (one sheet per table) or separate CSV files.

        Parameters
        ----------
        filename : str
            Output filename or path (without extension for CSV; '.xlsx'
            appended automatically for Excel format).
        format : str, default 'csv'
            Output format: 'csv' saves six separate CSV files; 'xlsx'
            saves all tables to sheets in a single Excel workbook.
        dp : int, default 3
            Decimal places for rounding.
        warm_corr : bool, default True
            Warm bias correction. Passed to stats_df methods if needed.
        tolerance : float, default 0.00001
            Newton-Raphson convergence tolerance.
        max_iters : int, default 100
            Maximum Newton-Raphson iterations.
        ext_score_adjustment : float, default 0.5
            Extreme score adjustment.
        method : str, default 'log-lik'
            Priority vector extraction method.
        constant : float, default 0.1
            Additive smoothing constant.
        no_of_samples : int, default 500
            Bootstrap samples for SE estimation.
        interval : float or None, default None
            Confidence interval width.

        Returns
        -------
        None
        """

        if not hasattr(self, "item_stats"):
            self.item_stats_df(
                dp=dp,
                warm_corr=warm_corr,
                tolerance=tolerance,
                max_iters=max_iters,
                ext_score_adjustment=ext_score_adjustment,
                method=method,
                constant=constant,
                no_of_samples=no_of_samples,
                interval=interval,
            )
        if not hasattr(self, "threshold_stats_uncentred"):
            self.threshold_stats_df(
                dp=dp,
                warm_corr=warm_corr,
                tolerance=tolerance,
                max_iters=max_iters,
                ext_score_adjustment=ext_score_adjustment,
                method=method,
                constant=constant,
                no_of_samples=no_of_samples,
                interval=interval,
            )
        if not hasattr(self, "category_stats"):
            self.category_stats_df(
                dp=dp,
                constant=constant,
                method=method,
                no_of_samples=no_of_samples,
                interval=interval,
            )
        if not hasattr(self, "person_stats"):
            self.person_stats_df(
                dp=dp,
                warm_corr=warm_corr,
                tolerance=tolerance,
                max_iters=max_iters,
                ext_score_adjustment=ext_score_adjustment,
                method=method,
                constant=constant,
            )
        if not hasattr(self, "test_stats"):
            self.test_stats_df(
                dp=dp,
                warm_corr=warm_corr,
                tolerance=tolerance,
                max_iters=max_iters,
                ext_score_adjustment=ext_score_adjustment,
                method=method,
                constant=constant,
            )

        if getattr(self, "category_measures", None) is None:
            self.category_measures_df(dp=dp)
        if format == "xlsx":
            if not filename.endswith(".xlsx"):
                filename += ".xlsx"
            with pd.ExcelWriter(
                filename, engine="openpyxl"
            ) as writer:  # BUG FIX: writer.save() deprecated
                self.item_stats.to_excel(writer, sheet_name="Item statistics")
                self.threshold_stats_uncentred.to_excel(
                    writer, sheet_name="Threshold statistics uncentred"
                )
                self.threshold_stats.to_excel(
                    writer, sheet_name="Threshold statistics centred"
                )
                self.category_stats.to_excel(writer, sheet_name="Category statistics")
                self.category_measures.to_excel(
                    writer, sheet_name="Category mean measures"
                )
                self.person_stats.to_excel(writer, sheet_name="Person statistics")
                self.test_stats.to_excel(writer, sheet_name="Test statistics")
        else:
            if filename.endswith(".csv"):
                filename = filename[:-4]
            self.item_stats.to_csv(f"{filename}_item_stats.csv")
            self.category_measures.to_csv(f"{filename}_category_measures.csv")
            self.threshold_stats_uncentred.to_csv(
                f"{filename}_threshold_stats_uncentred.csv"
            )
            self.threshold_stats.to_csv(f"{filename}_threshold_stats_centred.csv")
            self.category_stats.to_csv(f"{filename}_category_stats.csv")
            self.person_stats.to_csv(f"{filename}_person_stats.csv")
            self.test_stats.to_csv(f"{filename}_test_stats.csv")

    def save_residuals(
        self,
        filename,
        format="csv",
        single=True,
        dp=3,
        warm_corr=True,
        tolerance=0.00001,
        max_iters=100,
        ext_score_adjustment=0.5,
        method="log-lik",
        constant=None,
    ):
        """
        Export residual correlation analysis results to file.

        Auto-triggers res_corr_analysis() if not yet run. Saves eigenvectors,
        eigenvalues, variance explained, and PCA loadings to either a single
        file or separate files.

        Parameters
        ----------
        filename : str
            Output filename or path (without extension for CSV).
        format : str, default 'csv'
            Output format: 'csv' or 'xlsx'.
        single : bool, default True
            If True, writes all four tables into a single file (CSV:
            sequentially separated by blank lines; xlsx: one sheet at
            successive row offsets). If False, writes separate files/sheets.
        dp : int, default 3
            Decimal places for rounding.
        warm_corr : bool, default True
            Warm bias correction for person location estimates.
        tolerance : float, default 0.00001
            Newton-Raphson convergence tolerance.
        max_iters : int, default 100
            Maximum Newton-Raphson iterations.
        ext_score_adjustment : float, default 0.5
            Extreme score adjustment.
        method : str, default 'log-lik'
            Priority vector extraction method.
        constant : float, default 0.1
            Additive smoothing constant.

        Returns
        -------
        None
        """

        if not hasattr(self, "eigenvectors"):
            # BUG FIX: must call res_corr_analysis (not just fit_statistics) to set eigenvectors
            self.res_corr_analysis(
                warm_corr=warm_corr,
                tolerance=tolerance,
                max_iters=max_iters,
                ext_score_adjustment=ext_score_adjustment,
                method=method,
                constant=constant,
            )

        frames = [
            self.eigenvectors,
            self.eigenvalues,
            self.variance_explained,
            self.loadings,
        ]
        sheet_names_single = "Item residual analysis"
        sheet_names_multi = [
            "Eigenvectors",
            "Eigenvalues",
            "Variance explained",
            "Principal Component loadings",
        ]
        csv_suffixes = [
            "_eigenvectors",
            "_eigenvalues",
            "_variance_explained",
            "_principal_component_loadings",
        ]

        if format == "xlsx":
            if not filename.endswith(".xlsx"):
                filename += ".xlsx"
            with pd.ExcelWriter(
                filename, engine="openpyxl"
            ) as writer:  # BUG FIX: writer.save()
                if single:
                    row = 0
                    for frame in frames:
                        frame.round(dp).to_excel(
                            writer,
                            sheet_name=sheet_names_single,
                            startrow=row,
                            startcol=0,
                        )
                        row += frame.shape[0] + 2
                else:
                    for frame, sheet in zip(frames, sheet_names_multi):
                        frame.round(dp).to_excel(writer, sheet_name=sheet)
        else:
            if single:
                if not filename.endswith(".csv"):
                    filename += ".csv"
                with open(filename, "a") as f:
                    for frame in frames:
                        frame.round(dp).to_csv(f)
                        f.write("\n")
            else:
                if filename.endswith(".csv"):
                    filename = filename[:-4]
                for frame, suffix in zip(frames, csv_suffixes):
                    frame.round(dp).to_csv(f"{filename}{suffix}.csv")

    # ------------------------------------------------------------------
    # Class intervals (for ICC/CRC observed data overlay)
    # ------------------------------------------------------------------

    def class_intervals(self, person_locations, items=None, no_of_classes=5):
        """
        Compute class interval mean person locations and observed mean scores.

        Divides persons into quantile-based person-location groups and computes
        the mean person location and mean total score for each group. Used
        internally by ICC and TCC plot methods to overlay observed data.

        Parameters
        ----------
        person_locations : pandas.Series
            Person location estimates, indexed by person name.
        items : list of str or None, default None
            Item subset to use. None uses all items.
        no_of_classes : int, default 5
            Number of class intervals (quantile groups).

        Returns
        -------
        mean_person_locations : pandas.Series
            Mean person location estimate within each class interval.
        obs : pandas.Series
            Mean total observed score within each class interval.
        """
        class_groups = [f"class_{i + 1}" for i in range(no_of_classes)]
        if items is None:
            items = self.responses.columns.tolist()
        df = self.responses[items].dropna(how="all")
        estimates = person_locations.loc[df.index]

        quantiles = estimates.quantile(
            [(i + 1) / no_of_classes for i in range(no_of_classes - 1)]
        )
        mask_dict = {
            "class_1": estimates < quantiles.values[0],
            f"class_{no_of_classes}": estimates >= quantiles.values[-1],
            **{
                f"class_{i + 2}": (
                    (estimates >= quantiles.values[i])
                    & (estimates < quantiles.values[i + 1])
                )
                for i in range(no_of_classes - 2)
            },
        }
        mean_person_locations = pd.Series(
            {cg: estimates[mask_dict[cg]].mean() for cg in class_groups}
        )
        obs = pd.concat(
            {
                cg: pd.Series(
                    [
                        pd.Series(
                            np.atleast_1d(df[mask_dict[cg]].mean()).astype(float)
                        ).sum(min_count=1)
                    ]
                )
                for cg in class_groups
            }
        )
        return mean_person_locations, obs

    def class_intervals_cats(self, item, no_of_classes=5):
        """
        Compute class interval mean person locations and observed category proportions.

        Divides persons into quantile-based person-location groups for a single item
        and computes the mean person location and the proportion of responses in each
        response category for each group. Used internally by CRC plot methods.

        Parameters
        ----------
        item : str
            Item identifier.
        no_of_classes : int, default 5
            Number of class intervals (quantile groups).

        Returns
        -------
        mean_person_locations : pandas.Series
            Mean person location estimate within each class interval.
        obs_props : numpy.ndarray
            Shape (no_of_classes, max_score_vector[item] + 1). Proportion
            of responses in each category for each class interval.
        """
        class_groups = [f"class_{i + 1}" for i in range(no_of_classes)]
        df = self.responses[item].dropna()
        estimates = self.persons[df.index]
        quantiles = estimates.quantile(
            [(i + 1) / no_of_classes for i in range(no_of_classes - 1)]
        )
        mask_dict = {
            "class_1": estimates < quantiles.values[0],
            f"class_{no_of_classes}": estimates >= quantiles.values[-1],
            **{
                f"class_{i + 2}": (
                    (estimates >= quantiles.values[i])
                    & (estimates < quantiles.values[i + 1])
                )
                for i in range(no_of_classes - 2)
            },
        }
        mean_person_locations = pd.Series(
            {cg: estimates[mask_dict[cg]].mean() for cg in class_groups}
        )
        obs_props = np.array(
            [
                [
                    (df[mask_dict[cg]] == cat).sum()
                    for cat in range(self.max_score_vector[item] + 1)
                ]
                for cg in class_groups
            ],
            dtype=float,
        )
        obs_props /= obs_props.sum(axis=1, keepdims=True)
        return mean_person_locations, obs_props

    def class_intervals_thresholds(self, item, no_of_classes=5):
        """
        Compute class interval mean person locations and observed threshold proportions.

        For each threshold of an item, conditions on persons scoring in the
        two adjacent categories, divides them into quantile-based person-location
        groups, and computes mean person location and observed proportion of the
        higher category in each group. Used internally by threshold CCS plots.

        Parameters
        ----------
        item : str
            Item identifier.
        no_of_classes : int, default 5
            Number of class intervals (quantile groups) per threshold.

        Returns
        -------
        mean_person_locations : numpy.ndarray
            Shape (no_of_classes, max_score_vector[item]). Mean person location
            within each class interval for each threshold.
        obs_props : numpy.ndarray
            Shape (no_of_classes, max_score_vector[item]). Observed proportion
            choosing the higher category in each class interval for each threshold.
        """
        if not hasattr(self, "persons"):
            self.person_estimates(warm_corr=False)

        class_groups = [f"class_{i + 1}" for i in range(no_of_classes)]
        df = self.responses[item]
        estimates = self.persons

        def make_masks(person_locations_subset):
            q = person_locations_subset.quantile(
                [(i + 1) / no_of_classes for i in range(no_of_classes - 1)]
            )
            return {
                "class_1": person_locations_subset < q.values[0],
                f"class_{no_of_classes}": person_locations_subset >= q.values[-1],
                **{
                    f"class_{i + 2}": (
                        (person_locations_subset >= q.values[i])
                        & (person_locations_subset < q.values[i + 1])
                    )
                    for i in range(no_of_classes - 2)
                },
            }

        mean_person_locations, obs_props = [], []
        for t in range(self.max_score_vector[item]):
            mask = df.isin([t, t + 1])
            cond_df = df[mask]
            adj_estimates = estimates[mask]
            masks = make_masks(adj_estimates)
            combined = pd.DataFrame({"estimate": adj_estimates, "score": cond_df})
            mean_person_locations.append(
                [combined["estimate"][masks[cg]].mean() for cg in class_groups]
            )
            obs_props.append(
                [(combined["score"][masks[cg]] - t).mean() for cg in class_groups]
            )

        return np.array(mean_person_locations).T, np.array(obs_props).T

    def _label_height_frac(self, font, axis_font_size, figsize):
        """
        Fraction of the axes' pixel height that one line of label
        text occupies, at the given font/size/figure size -- measured
        directly via a probe render (not guessed), so callers can
        convert it into an exact data-unit label height for whatever
        y-range they end up using (that height scales linearly with the
        y-range, since the axes' pixel height itself doesn't depend on
        the data plotted). Used to size ymax and place stacked
        central_location labels with a small, guaranteed gap rather
        than a fixed fraction of y_max (see feedback_plot_layout_rigor
        -- measure, don't guess).
        """
        probe_fig = plt.figure(figsize=figsize)
        probe_ax = probe_fig.add_subplot(111)
        probe_txt = probe_ax.text(
            0, 0, "Item_1: 0.000", fontsize=axis_font_size, fontfamily=font
        )
        probe_fig.canvas.draw()
        renderer = probe_fig.canvas.get_renderer()
        label_h_px = probe_txt.get_window_extent(renderer=renderer).height
        ax_h_px = probe_ax.get_window_extent(renderer=renderer).height
        plt.close(probe_fig)
        return label_h_px / ax_h_px

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------

    def plot_data(
        self,
        x_data,
        y_data,
        x_min=-5,
        x_max=5,
        y_max=0,
        items=None,
        curve_labels=None,
        legend_loc=None,
        max_score_lines=None,
        obs=None,
        obs_curve_index=None,
        marker_border=True,
        line_border=False,
        x_obs_data=np.array([]),
        y_obs_data=np.array([]),
        thresh_lines=False,
        central_location=False,
        central_location_fit=False,
        score_lines_item=[None, None],
        score_lines_test=None,
        point_info_lines_item=[None, None],
        point_info_lines_test=None,
        point_csem_lines=None,
        score_labels=False,
        warm=True,
        cat_highlight=None,
        graph_title="",
        y_label="",
        plot_style="white",
        palette="colorblind multi",
        black=False,
        figsize=(8, 6),
        font="Times New Roman",
        title_font_size=15,
        axis_font_size=12,
        labelsize=12,
        tex=True,
        plot_density=300,
        filename=None,
        file_format="png",
    ):
        """
        Core plotting engine for all PCM item and test characteristic curves.

        Renders one or more curves against a person-location x-axis with optional
        observed-data overlays, threshold lines, central difference lines,
        score lines, information lines, and CSEM lines. Called internally
        by icc(), crcs(), threshold_ccs(), iic(), tcc(), test_info(), and
        test_csem(). Not normally called directly by users.

        Parameters
        ----------
        x_data : array-like
            X-axis values (typically person-location grid from -20 to 20).
        y_data : numpy.ndarray
            2-D array shape (len(x_data), n_curves).
        x_min : float, default -5
            Left x-axis limit.
        x_max : float, default 5
            Right x-axis limit.
        y_max : float, default 0
            Upper y-axis limit. If <= 0, auto-scaled to 110% of peak.
        items : str, list, or None
            Item(s) being plotted, for threshold/score line lookups.
        curve_labels : list of str, or None, default None
            One label per curve (matching y_data's columns), shown in a
            legend. None (default) leaves curves unlabelled, as before.
            icc() passes item names here when plotting more than one
            item at once.
        max_score_lines : list of float, or None, default None
            One value per curve (matching y_data's columns) -- draws a
            dotted horizontal line at that value, in the same colour as
            its curve. icc() uses this to mark each item's max score
            when items have different ones and are plotted together (so
            the shared y-axis, scaled to the tallest item, doesn't leave
            shorter items' ceilings ambiguous).
        obs : bool, list, or None
            Controls observed data overlay.
        obs_curve_index : list of int, or None, default None
            Only relevant when y_obs_data has more than one column
            (multiple observed series). Maps each column position to the
            curve index (in y_data) it belongs to, so its marker is
            coloured to match that curve -- needed whenever the observed
            series have been subsetted/reordered relative to the full
            curve set (crcs()'s obs= is a list of category indices, not
            necessarily 0..n in order). None means the identity mapping
            (position i belongs to curve i), correct whenever the two
            already line up.
        marker_border : bool, default True
            If True, observed-data markers get a black edge (matching
            plot_anchor_selection's marker style). If False, markers
            are drawn with no edge.
        line_border : bool, default False
            If True, each curve line gets a thin contrasting stroke
            (white on the darker plot_style schemes -- see
            _DARK_BACKGROUND_STYLES -- black otherwise), so it stays
            legible against a background/gridline colour close to its
            own. Off by default; the 'colorblind multi' palette's
            black entry is separately swapped for white on those same
            dark schemes regardless of this flag.
        x_obs_data, y_obs_data : array-like
            Observed data point coordinates.
        thresh_lines : bool, default False
            Draw vertical lines at each uncentred threshold.
        central_location : bool, default False
            Draw a vertical line at the item's central location.
        score_lines_item : list, default [None, None]
            [item_name, list_of_scores] for item-level score lines.
        score_lines_test : list or None
            Raw total scores for test-level score reference lines.
        point_info_lines_item : list, default [None, None]
            [item_name, list_of_person_locations] for item-level information lines.
        point_info_lines_test : list or None
            Person locations for test-level information reference lines.
        point_csem_lines : list or None
            Person locations for CSEM reference lines.
        score_labels : bool, default False
            Annotate score/CSEM line intersections with values.
        warm : bool, default True
            Unused; passed for API consistency.
        cat_highlight : int or None
            Category index to shade blue on the plot.
        graph_title : str, default ''
            Plot title.
        y_label : str, default ''
            Y-axis label.
        plot_style : str, default 'white'
            One of self._PLOT_STYLE_RC's keys: 'white', 'dark', 'black',
            'parchment', 'minimal', 'print', 'solarized-light',
            'solarized-dark', 'slate', 'blueprint', 'newsprint', or
            'chalkboard'.
        palette : str, default 'dark blue'
            Colour palette name.
        black : bool, default False
            If True, all curves are black.
        figsize : tuple, default (8, 6)
            Figure size in inches.
        font : str, default 'Times New Roman'
            Font family.
        title_font_size : int, default 15
            Title font size.
        axis_font_size : int, default 12
            Axis label font size.
        labelsize : int, default 12
            Tick label font size.
        tex : bool, default True
            Attempt LaTeX rendering.
        plot_density : int, default 300
            Output DPI when saving.
        filename : str or None
            If provided, saves the plot.
        file_format : str, default 'png'
            File format for saved plots.

        Returns
        -------
        matplotlib.figure.Figure
            The rendered Figure object.
        """
        self._apply_plot_style(plot_style)

        palette_dict = {
            "dark blue": ["dark", "royalblue"],
            "light blue": ["light", "cornflowerblue"],
            "dark red": ["dark", "firebrick"],
            "light red": ["light", "indianred"],
            "dark green": ["dark", "forestgreen"],
            "light green": ["light", "mediumseagreen"],
            "dark grey": ["dark", "dimgrey"],
            "light grey": ["light", "darkgrey"],
            "dark multi": ["dark", "dark"],
            "light multi": ["light", "muted"],
            "colorblind multi": ["dark", "colorblind"],
        }

        shade, base_color = palette_dict[palette]
        if palette == "colorblind multi":
            # Okabe & Ito (2008) -- colour-vision-deficiency-safe
            # qualitative palette, the scientific-publishing standard.
            # The 8th (black) entry is swapped for white on dark
            # backgrounds, where it would otherwise be invisible.
            color_map = [
                "#E69F00",
                "#56B4E9",
                "#009E73",
                "#F0E442",
                "#0072B2",
                "#D55E00",
                "#CC79A7",
                "#FFFFFF" if plot_style in self._DARK_BACKGROUND_STYLES else "#000000",
            ]
        elif shade == "dark":
            color_map = (
                sns.color_palette("dark", as_cmap=True)
                if palette == "dark multi"
                else sns.dark_palette(base_color, reverse=True, as_cmap=True)
            )
        else:
            color_map = (
                sns.color_palette("muted", as_cmap=True)
                if palette == "light multi"
                else sns.light_palette(base_color, reverse=True, as_cmap=True)
            )

        with plt.rc_context({"font.family": font, "font.size": axis_font_size}):
            graph, ax = plt.subplots(figsize=figsize)
            no_of_plots = y_data.shape[1]
            cNorm = colors.Normalize(vmin=0, vmax=no_of_plots + 2)

            if "multi" not in palette:
                scalarMap = cmx.ScalarMappable(norm=cNorm, cmap=color_map)

            # A thin contrasting stroke around each curve line, so it stays
            # legible on a background/gridline colour close to its own --
            # white on the darker plot_style schemes, black otherwise.
            line_fx = (
                [
                    path_effects.withStroke(
                        linewidth=2.5,
                        foreground=(
                            "white"
                            if plot_style in self._DARK_BACKGROUND_STYLES
                            else "black"
                        ),
                    )
                ]
                if line_border
                else None
            )

            for i in range(no_of_plots):
                col = (
                    "black"
                    if black
                    else (
                        scalarMap.to_rgba(i) if "multi" not in palette else color_map[i]
                    )
                )
                label = curve_labels[i] if curve_labels is not None else i + 1
                ax.plot(
                    x_data,
                    y_data[:, i],
                    "",
                    color=col,
                    label=label,
                    path_effects=line_fx,
                )
                if max_score_lines is not None:
                    ax.axhline(
                        max_score_lines[i], color=col, linestyle=":", linewidth=1
                    )

            if curve_labels is not None:
                ax.legend(loc=legend_loc if legend_loc is not None else "best")

            if obs is not None:
                x_is_series = isinstance(x_obs_data, pd.Series)
                if np.ndim(y_obs_data) == 1:
                    col = (
                        scalarMap.to_rgba(0) if "multi" not in palette else color_map[0]
                    )
                    ax.scatter(
                        x_obs_data,
                        y_obs_data,
                        color=col,
                        s=40,
                        alpha=0.7,
                        edgecolors="k" if marker_border else "none",
                        zorder=3,
                    )
                else:
                    try:
                        no_obs_cats = y_obs_data.shape[1]
                        for j in range(no_obs_cats):
                            k = obs_curve_index[j] if obs_curve_index is not None else j
                            col = (
                                scalarMap.to_rgba(k)
                                if "multi" not in palette
                                else color_map[k]
                            )
                            xd = x_obs_data if x_is_series else x_obs_data[:, j]
                            ax.scatter(
                                xd,
                                y_obs_data[:, j],
                                color=col,
                                s=40,
                                alpha=0.7,
                                edgecolors="k" if marker_border else "none",
                                zorder=3,
                            )
                    except Exception:
                        pass

            if (
                thresh_lines
                and isinstance(items, str)
                and items not in ("all", "none", None)
            ):
                item_thresholds = self.thresholds_uncentred.loc[items].dropna()
                for idx, (thr_num, thr) in enumerate(item_thresholds.items()):
                    ax.axvline(x=thr, color="black", linestyle="--")
                    # Staggered onto two rows near the bottom so that any
                    # two adjacent thresholds (the only ones close enough
                    # in x to clash) never share a row.
                    label_y = y_max * (0.05 if idx % 2 == 0 else 0.11)
                    ax.text(
                        thr + (x_max - x_min) / 100,
                        label_y,
                        str(thr_num),
                        color="black",
                        va="bottom",
                        ha="left",
                    )

            if items is not None and central_location:
                # items may be a list (one curve per item) -- draw each
                # item's central location, always plain darkred
                # (colour isn't needed to disambiguate since each line
                # is labelled with its own item name).
                items_multi = isinstance(items, list)
                items_list = items if items_multi else [items]
                n_labels = len(items_list)
                if central_location_fit and items_multi and n_labels > 0:
                    # "Fit" style (iic): the curve's peak sits right
                    # at each item's central location, so labels are
                    # stacked with a probe-measured height above that
                    # peak -- ymax is pre-widened by the caller to fit
                    # them exactly (measure, don't guess -- see
                    # feedback_plot_layout_rigor).
                    k = self._label_height_frac(font, axis_font_size, figsize)
                    label_h_data = k * y_max
                    gap = 0.3 * label_h_data
                    curve_peak = float(np.nanmax(y_data))
                for idx, it in enumerate(items_list):
                    if it in (None, "all", "none"):
                        continue
                    xval = np.mean(list(self.thresholds_uncentred.loc[it].dropna()))
                    ax.axvline(x=xval, color="darkred", linestyle="--")
                    label = (
                        f"{it}: {round(xval, 2)}"
                        if items_multi
                        else str(round(xval, 2))
                    )
                    if central_location_fit and items_multi:
                        label_y = (
                            curve_peak + gap + label_h_data * (n_labels - idx - 0.5)
                        )
                        label_x = xval - (x_max - x_min) / 100
                        ha = "right"
                    elif items_multi:
                        # "Top" style (icc): the curve is an ogive, near
                        # its ceiling by the time it nears max score, so
                        # labels just stack near the top of the fixed
                        # y_max instead -- placed to the *left* of each
                        # line (curves rise left-to-right, so that side
                        # stays clear of the curve even close to the
                        # ceiling) rather than boosting y_max past its
                        # meaningful value.
                        label_y = y_max * 0.95 - idx * y_max * 0.05
                        label_x = xval - (x_max - x_min) / 100
                        ha = "right"
                    else:
                        label_y = y_max * 0.95
                        label_x = xval + (x_max - x_min) / 100
                        ha = "left"
                        label = f"Central location: {round(xval, 2)}"
                    ax.text(
                        label_x,
                        label_y,
                        label,
                        color="black",
                        va="center",
                        ha=ha,
                    )

            if score_lines_item[1] is not None:
                # score_lines_item[0] may be a list (one curve per item)
                # -- draw each item's score lines in that item's own
                # curve colour. Single-item calls keep the original plain
                # black lines.
                items_arg = score_lines_item[0]
                items_multi = isinstance(items_arg, list)
                items_list = items_arg if items_multi else [items_arg]
                valid = all(s > 0 for s in score_lines_item[1]) and all(
                    s < self.max_score_vector[it]
                    for it in items_list
                    for s in score_lines_item[1]
                )
                if valid:
                    for idx, it in enumerate(items_list):
                        colorVal = (
                            "black"
                            if black or not items_multi
                            else (
                                scalarMap.to_rgba(idx)
                                if "multi" not in palette
                                else color_map[idx]
                            )
                        )
                        for s in score_lines_item[1]:
                            estimate = self.score_lookup(s, items=[it], warm_corr=False)
                            ax.vlines(
                                x=estimate,
                                ymin=-100,
                                ymax=s,
                                color=colorVal,
                                linestyles="dashed",
                            )
                            ax.hlines(
                                y=s,
                                xmin=-100,
                                xmax=estimate,
                                color=colorVal,
                                linestyles="dashed",
                            )
                            if score_labels:
                                # Stagger each item's estimate label a bit
                                # higher up than the last, so nearby
                                # curves' labels don't overwrite each
                                # other -- single-item calls keep the
                                # original fixed height.
                                label_y = y_max / 50 + (
                                    idx * y_max * 0.05 if items_multi else 0
                                )
                                ax.text(
                                    estimate + (x_max - x_min) / 100,
                                    label_y,
                                    str(round(estimate, 2)),
                                    color=colorVal,
                                )
                                ax.text(
                                    x_min + (x_max - x_min) / 100,
                                    s + y_max / 50,
                                    str(s),
                                    color=colorVal,
                                )
                else:
                    warnings.warn(
                        "Invalid score for score line: values must be "
                        "strictly between 0 and the item maximum score.",
                        UserWarning,
                        stacklevel=2,
                    )

            if score_lines_test is not None:
                max_score = (
                    sum(self.max_score_vector)
                    if items is None
                    else sum(self.max_score_vector[items])
                )
                if all(s > 0 for s in score_lines_test) and all(
                    s < max_score for s in score_lines_test
                ):
                    item_keys = self.responses.columns if items is None else items
                    for s in score_lines_test:
                        estimate = self.score_lookup(
                            s, items=list(item_keys), warm_corr=False
                        )
                        ax.vlines(
                            x=estimate,
                            ymin=-100,
                            ymax=s,
                            color="black",
                            linestyles="dashed",
                        )
                        ax.hlines(
                            y=s,
                            xmin=-100,
                            xmax=estimate,
                            color="black",
                            linestyles="dashed",
                        )
                        if score_labels:
                            ax.text(
                                estimate + (x_max - x_min) / 100,
                                y_max / 50,
                                str(round(estimate, 2)),
                            )
                            ax.text(
                                x_min + (x_max - x_min) / 100, s + y_max / 50, str(s)
                            )
                else:
                    warnings.warn(
                        "Invalid score for score line: values must be "
                        "strictly between 0 and the test maximum score.",
                        UserWarning,
                        stacklevel=2,
                    )

            if point_info_lines_item[1] is not None:
                # items may be a list (one curve per item) -- for a
                # given location, every item's information value is
                # genuinely different (that's the whole point of
                # comparing them), so each gets its own "item: info"
                # label at its natural height, nudged sideways per
                # item so close values don't collide. Single-item calls
                # keep the original separate location/info label pair.
                items_arg = point_info_lines_item[0]
                items_multi = isinstance(items_arg, list)
                items_list = items_arg if items_multi else [items_arg]
                for idx, it in enumerate(items_list):
                    colorVal = (
                        "black"
                        if black or not items_multi
                        else (
                            scalarMap.to_rgba(idx)
                            if "multi" not in palette
                            else color_map[idx]
                        )
                    )
                    for estimate in point_info_lines_item[1]:
                        info = self.variance_uncentred(
                            estimate, self.thresholds_uncentred.loc[it].dropna()
                        )
                        ax.vlines(
                            x=estimate,
                            ymin=-100,
                            ymax=info,
                            color=colorVal,
                            linestyles="dashed",
                        )
                        ax.hlines(
                            y=info,
                            xmin=-100,
                            xmax=estimate,
                            color=colorVal,
                            linestyles="dashed",
                        )
                        if score_labels:
                            if items_multi:
                                label_x = (
                                    x_min
                                    + (x_max - x_min) / 100
                                    + idx * (x_max - x_min) * 0.03
                                )
                                ax.text(
                                    label_x,
                                    info + y_max / 50,
                                    f"{it}: {round(info, 3)}",
                                    color=colorVal,
                                )
                            else:
                                ax.text(
                                    estimate + (x_max - x_min) / 100,
                                    y_max / 50,
                                    str(round(estimate, 2)),
                                )
                                ax.text(
                                    x_min + (x_max - x_min) / 100,
                                    info + y_max / 50,
                                    str(round(info, 3)),
                                )

            if point_info_lines_test is not None:
                item_keys = self.responses.columns if items is None else items
                for estimate in point_info_lines_test:
                    info = sum(
                        self.variance_uncentred(
                            estimate, self.thresholds_uncentred.loc[it].dropna()
                        )
                        for it in item_keys
                    )
                    ax.vlines(
                        x=estimate,
                        ymin=-100,
                        ymax=info,
                        color="black",
                        linestyles="dashed",
                    )
                    ax.hlines(
                        y=info,
                        xmin=-100,
                        xmax=estimate,
                        color="black",
                        linestyles="dashed",
                    )
                    if score_labels:
                        ax.text(
                            estimate + (x_max - x_min) / 100,
                            y_max / 50,
                            str(round(estimate, 2)),
                        )
                        ax.text(
                            x_min + (x_max - x_min) / 100,
                            info + y_max / 50,
                            str(round(info, 3)),
                        )

            if point_csem_lines is not None:
                item_keys = self.responses.columns if items is None else items
                for estimate in point_csem_lines:
                    info = sum(
                        self.variance_uncentred(
                            estimate, self.thresholds_uncentred.loc[it].dropna()
                        )
                        for it in item_keys
                    )
                    csem = 1.0 / (info**0.5)
                    ax.vlines(
                        x=estimate,
                        ymin=-100,
                        ymax=csem,
                        color="black",
                        linestyles="dashed",
                    )
                    ax.hlines(
                        y=csem,
                        xmin=-100,
                        xmax=estimate,
                        color="black",
                        linestyles="dashed",
                    )
                    if score_labels:
                        ax.text(
                            estimate + (x_max - x_min) / 100,
                            y_max / 50,
                            str(round(estimate, 2)),
                        )
                        ax.text(
                            x_min + (x_max - x_min) / 100,
                            csem + y_max / 50,
                            str(round(csem, 3)),
                        )

            if cat_highlight is not None and isinstance(items, str):
                item = items
                if cat_highlight in range(self.max_score_vector[item] + 1):
                    if cat_highlight == 0:
                        ax.axvspan(
                            -100,
                            self.thresholds_uncentred.loc[item].dropna().iloc[0],
                            facecolor="blue",
                            alpha=0.2,
                        )
                    elif cat_highlight == self.max_score_vector[item]:
                        ax.axvspan(
                            self.thresholds_uncentred.loc[item].dropna().iloc[-1],
                            100,
                            facecolor="blue",
                            alpha=0.2,
                        )
                    else:
                        lo = (
                            self.thresholds_uncentred.loc[item]
                            .dropna()
                            .iloc[cat_highlight - 1]
                        )
                        hi = (
                            self.thresholds_uncentred.loc[item]
                            .dropna()
                            .iloc[cat_highlight]
                        )
                        if hi > lo:
                            ax.axvspan(lo, hi, facecolor="blue", alpha=0.2)

            if y_max <= 0:
                y_max = float(y_data.max()) * 1.1

            ax.set_xlim(x_min, x_max)
            ax.set_ylim(0, y_max)
            ax.set_xlabel(
                "Person location", fontsize=axis_font_size, fontweight="bold", wrap=True
            )
            ax.set_ylabel(
                y_label, fontsize=axis_font_size, fontweight="bold", wrap=True
            )
            ax.set_title(
                graph_title, fontsize=title_font_size, fontweight="bold", wrap=True
            )
            ax.grid(True)
            ax.tick_params(axis="x", labelsize=labelsize)
            ax.tick_params(axis="y", labelsize=labelsize)

            if filename is not None:
                graph.savefig(filename + f".{file_format}", dpi=plot_density)

            # Close the figure before returning. In Jupyter, two display events
            # fire if the figure is still open when returned: one from show()
            # and one from the notebook's auto-display of the returned object.
            # Closing here prevents the second. The figure data is preserved in
            # the returned object so callers can still inspect axes, save etc.
            plt.close(graph)

        return graph

    def icc(
        self,
        items=None,
        obs=False,
        no_of_classes=5,
        cond_obs=False,
        cond_obs_bars=True,
        obs_groups=None,
        title=None,
        thresh_lines=False,
        central_location=False,
        score_lines=None,
        score_labels=False,
        cat_highlight=None,
        xmin=-5,
        xmax=5,
        plot_style="white",
        palette="colorblind multi",
        black=False,
        marker_border=True,
        line_border=False,
        font="Times New Roman",
        title_font_size=15,
        axis_font_size=12,
        labelsize=12,
        filename=None,
        file_format="png",
        dpi=300,
        item=None,
    ):
        """
        Plot the Item Characteristic Curve (ICC) for one item, or several
        overlaid on the same axes.

        Displays modelled expected score as a function of person location.
        Optionally overlays observed class-interval mean scores -- single-item
        only, see item below.

        Parameters
        ----------
        items : str or list of str
            Item identifier(s). A single name draws one curve, as before.
            A list overlays one curve per item (in the given order), each
            in its own colour with a legend keyed by item name.
            thresh_lines/cat_highlight only make sense for one item's
            location, so they just silently no-op with several
            plotted at once rather than erroring. obs, central_location,
            and score_lines all work fine with a list -- each item's
            point(s)/line(s) are drawn in that item's own curve colour,
            so they stay distinguishable. Items can have different
            max_score_vector values; the y-axis is scaled to the largest
            among the plotted items.
        item : str or list of str, optional
            Deprecated name for items (a FutureWarning; it will be removed in a
            future release).
        obs : bool, default False
            If True, overlays observed class-interval mean scores. Works
            with a list of items too -- one column of observed points
            per item, in that item's own curve colour (class intervals
            are the same person-location quantile groups for every item,
            computed from self.persons, so the same x-axis positions are
            shared).
        no_of_classes : int, default 5
            Number of class intervals for the observed overlay.
        cond_obs : bool, default False
            With obs=True: also draws, for each class interval, the mean
            expected item score given each person's total and items
            (hollow diamonds), which does not involve the person locations
            -- the comparison the conditional item chi-square (Q1,
            fit_statistics(conditional=True)) tests. The observed and
            expected points then use Q1's grouping: persons with a
            non-extreme total, no_of_classes groups ordered by location
            with tied locations kept together (smaller groups merged). No
            effect if obs=False.
        cond_obs_bars : bool, default True
            With cond_obs: bars of +/- 1.96 standard deviations of each
            class interval's observed mean under the model, around its
            expected mean, so an observed point outside its bar is
            unexpected. No effect otherwise.
        obs_groups : str, pandas.Series, array-like or None, default None
            With obs=True and a single item: observed points split by group
            (a column of the exogenous data, a Series indexed by person, or
            labels in responses order), one colour and marker per group --
            with cond_obs, each against its conditional expectations --
            for a visual check of DIF. Silently ignored if item is a list.
        title : str or None, default None
            Plot title.
        thresh_lines : bool, default False
            Draw vertical lines at each threshold. Single item only --
            silently ignored if item is a list.
        central_location : bool, default False
            Draw a line at the central item location, labelled with the
            value (and item name, when item is a list -- staggered
            downward from the top, one step per item, so nearby curves'
            labels don't overwrite each other). Works with a list of
            items too.
        score_lines : list or None, default None
            Raw scores at which to draw reference lines. Works with a
            list of items too.
        score_labels : bool, default False
            Annotate score line intersections.
        cat_highlight : int or None, default None
            Category to shade. Single item only -- silently ignored if
            item is a list.
        xmin, xmax : float
            Person-location axis limits.
        plot_style : str, default 'white'
            Background style.
        palette : str, default 'dark blue'
            Colour palette.
        black : bool, default False
            If True, renders in black.
        font : str, default 'Times New Roman'
            Font family.
        title_font_size, axis_font_size, labelsize : int
            Font sizes.
        filename : str or None, default None
            If provided, saves the plot.
        file_format : str, default 'png'
            Output format.
        dpi : int, default 300
            Output resolution.

        Returns
        -------
        matplotlib.figure.Figure
        """
        item = self._items_arg(items, item, "icc")
        multi = isinstance(item, list)
        if multi:
            # thresh_lines/cat_highlight each only make sense for a single
            # item's location -- silently no-op with several items
            # plotted at once rather than erroring, since they'd just be
            # visual clutter with no obvious single "right" item anyway.
            thresh_lines = False
            cat_highlight = None

        # BUG FIX: variable name typo in original; now self.persons
        if obs and not hasattr(self, "persons"):
            self.person_estimates(warm_corr=False)

        xobsdata = yobsdata = np.array(np.nan)
        if obs:
            if multi:
                # Same person-location class intervals for every item
                # (quantile groups come from self.persons, the overall
                # ability estimate, not an item-specific one -- so they
                # line up across items with complete data; the first
                # item's x values are reused for the rest). One
                # observed mean-score column per item, in that item's
                # own curve colour.
                xobsdata = None
                yobs_cols = []
                for it in item:
                    mpl, om = self.class_intervals(
                        items=[it],
                        person_locations=self.persons,
                        no_of_classes=no_of_classes,
                    )
                    if xobsdata is None:
                        xobsdata = pd.Series(mpl)
                    yobs_cols.append(np.array(om))
                yobsdata = np.column_stack(yobs_cols)
            else:
                mean_person_locations, obs_means = self.class_intervals(
                    items=item,
                    person_locations=self.persons,
                    no_of_classes=no_of_classes,
                )
                xobsdata = pd.Series(mean_person_locations)
                yobsdata = np.array(obs_means).reshape(-1, 1)

        estimates = np.arange(-20, 20, 0.1)
        if multi:
            y = np.column_stack(
                [
                    [
                        self.exp_score_uncentred(
                            a, self.thresholds_uncentred.loc[it].dropna()
                        )
                        for a in estimates
                    ]
                    for it in item
                ]
            )
            y_max = max(self.max_score_vector[it] for it in item)
        else:
            y = np.array(
                [
                    self.exp_score_uncentred(
                        a, self.thresholds_uncentred.loc[item].dropna()
                    )
                    for a in estimates
                ]
            ).reshape(-1, 1)
            y_max = self.max_score_vector[item]

        overlay = bool(obs) and (cond_obs or (obs_groups is not None and not multi))
        graph = self.plot_data(
            x_data=estimates,
            y_data=y,
            x_obs_data=xobsdata,
            y_obs_data=yobsdata,
            x_min=xmin,
            x_max=xmax,
            y_max=y_max,
            items=item,
            curve_labels=item if multi else None,
            legend_loc="upper left" if score_lines is not None else "lower right",
            max_score_lines=(
                [self.max_score_vector[it] for it in item] if multi else None
            ),
            graph_title=title or "",
            y_label="Expected score",
            obs=None if overlay else obs,
            marker_border=marker_border,
            line_border=line_border,
            thresh_lines=thresh_lines,
            central_location=central_location,
            score_lines_item=[item, score_lines],
            score_labels=score_labels,
            plot_style=plot_style,
            palette=palette,
            cat_highlight=cat_highlight,
            black=black,
            font=font,
            title_font_size=title_font_size,
            axis_font_size=axis_font_size,
            labelsize=labelsize,
            filename=None if overlay else filename,
            plot_density=dpi,
            file_format=file_format,
        )
        if overlay:
            graph = self._icc_overlay(
                graph,
                item,
                no_of_classes,
                cond_obs,
                cond_obs_bars,
                obs_groups,
                marker_border,
                "upper left" if score_lines is not None else "lower right",
                filename,
                file_format,
                dpi,
            )
        return graph

    def crcs(
        self,
        item,
        obs=None,
        no_of_classes=5,
        title=None,
        thresh_lines=False,
        central_location=False,
        cat_highlight=None,
        xmin=-5,
        xmax=5,
        plot_style="white",
        palette="colorblind multi",
        black=False,
        marker_border=True,
        line_border=False,
        font="Times New Roman",
        title_font_size=15,
        axis_font_size=12,
        labelsize=12,
        filename=None,
        file_format="png",
        dpi=300,
    ):
        """
        Plot Category Response Curves (CRCs) for a single item.

        Displays the probability of each response category as a function of
        person location using uncentred PCM parameterisation. Optionally overlays
        observed class-interval category proportions.

        Parameters
        ----------
        item : str
            Item identifier.
        obs : list, 'all', or None, default None
            Observed overlay: 'all' for all categories, list of indices,
            or None for no overlay.
        no_of_classes : int, default 5
            Number of class intervals.
        title : str or None, default None
            Plot title.
        thresh_lines : bool, default False
            Draw vertical lines at each threshold.
        central_location : bool, default False
            Draw a line at the central location.
        cat_highlight : int or None, default None
            Category to shade.
        xmin, xmax : float
            Person-location axis limits.
        plot_style, palette, black, font : see plot_data().
        title_font_size, axis_font_size, labelsize : int
            Font sizes.
        filename : str or None, default None
            If provided, saves the plot.
        file_format : str, default 'png'
            Output format.
        dpi : int, default 300
            Output resolution.

        Returns
        -------
        matplotlib.figure.Figure
        """
        # BUG FIX: variable name typo in original (now self.persons)
        if obs is not None and not hasattr(self, "persons"):
            self.person_estimates(warm_corr=False)
        if item == "none":
            item = None

        xobsdata = yobsdata = np.array(np.nan)
        obs_curve_index = None
        if obs is not None:
            mean_person_locations, obs_props = self.class_intervals_cats(
                item=item, no_of_classes=no_of_classes
            )
            xobsdata, yobsdata = mean_person_locations, obs_props
            if obs != "all":
                if not all(
                    c in np.arange(self.max_score_vector[item] + 1) for c in obs
                ):
                    warnings.warn(
                        "Invalid 'obs' value. Valid values are None, 'all', "
                        "or a list of category indices.",
                        UserWarning,
                        stacklevel=2,
                    )
                    return
                yobsdata = yobsdata[:, obs]
                obs_curve_index = list(obs)

        estimates = np.arange(-20, 20, 0.1)
        y = np.array(
            [
                [
                    self.cat_prob_uncentred(
                        a, cat, self.thresholds_uncentred.loc[item].dropna()
                    )
                    for cat in range(self.max_score_vector[item] + 1)
                ]
                for a in estimates
            ]
        )

        return self.plot_data(
            x_data=estimates,
            y_data=y,
            x_min=xmin,
            x_max=xmax,
            y_max=1,
            x_obs_data=xobsdata,
            y_obs_data=yobsdata,
            items=item,
            curve_labels=[
                f"Category {c}" for c in range(self.max_score_vector[item] + 1)
            ],
            graph_title=title or "",
            y_label="Probability",
            obs=obs,
            obs_curve_index=obs_curve_index,
            marker_border=marker_border,
            line_border=line_border,
            thresh_lines=thresh_lines,
            central_location=central_location,
            cat_highlight=cat_highlight,
            plot_style=plot_style,
            palette=palette,
            black=black,
            font=font,
            title_font_size=title_font_size,
            axis_font_size=axis_font_size,
            labelsize=labelsize,
            filename=filename,
            plot_density=dpi,
            file_format=file_format,
        )

    def threshold_ccs(
        self,
        item,
        obs=None,
        no_of_classes=5,
        title=None,
        thresh_lines=False,
        central_location=False,
        cat_highlight=None,
        xmin=-5,
        xmax=5,
        plot_style="white",
        palette="colorblind multi",
        black=False,
        marker_border=True,
        line_border=False,
        font="Times New Roman",
        title_font_size=15,
        axis_font_size=12,
        labelsize=12,
        filename=None,
        file_format="png",
        dpi=300,
    ):
        """
        Plot Threshold Characteristic Curves (TCCs) for a single item.

        Displays the probability of scoring in the higher of two adjacent
        categories at each threshold, as a function of person location.

        Parameters
        ----------
        item : str
            Item identifier.
        obs : list, 'all', or None, default None
            Observed overlay: 'all' for all thresholds, list of 1-based
            threshold indices, or None.
        no_of_classes : int, default 5
            Number of class intervals.
        title : str or None, default None
            Plot title.
        thresh_lines : bool, default False
            Draw vertical lines at threshold locations.
        central_location : bool, default False
            Draw a line at the central location.
        cat_highlight : int or None, default None
            Threshold category to shade.
        xmin, xmax : float
            Person-location axis limits.
        plot_style, palette, black, font : see plot_data().
        title_font_size, axis_font_size, labelsize : int
            Font sizes.
        filename : str or None, default None
            If provided, saves the plot.
        file_format : str, default 'png'
            Output format.
        dpi : int, default 300
            Output resolution.

        Returns
        -------
        matplotlib.figure.Figure
        """
        if obs is not None and not hasattr(self, "persons"):
            self.person_estimates(warm_corr=False)

        xobsdata = yobsdata = np.array(np.nan)
        obs_curve_index = None
        if obs is not None:
            mean_person_locations, obs_props = self.class_intervals_thresholds(
                item, no_of_classes=no_of_classes
            )
            xobsdata, yobsdata = mean_person_locations, obs_props
            if obs != "all":
                if not all(
                    c in np.arange(self.max_score_vector[item]) + 1 for c in obs
                ):
                    warnings.warn(
                        "Invalid 'obs' value. Valid values are None, 'all', "
                        "or a list of threshold indices.",
                        UserWarning,
                        stacklevel=2,
                    )
                    return
                obs_idx = [o - 1 for o in obs]
                xobsdata = xobsdata[:, obs_idx]
                yobsdata = yobsdata[:, obs_idx]
                obs_curve_index = obs_idx

        estimates = np.arange(-20, 20, 0.1)
        item_thresholds = self.thresholds_uncentred.loc[item].dropna()
        y = np.array(
            [
                [1.0 / (1.0 + np.exp(thr - a)) for thr in item_thresholds]
                for a in estimates
            ]
        )

        return self.plot_data(
            x_data=estimates,
            y_data=y,
            y_max=1,
            x_min=xmin,
            x_max=xmax,
            items=item,
            curve_labels=[f"Threshold {t}" for t in item_thresholds.index],
            x_obs_data=xobsdata,
            y_obs_data=yobsdata,
            graph_title=title or "",
            y_label="Probability",
            obs=obs,
            obs_curve_index=obs_curve_index,
            marker_border=marker_border,
            line_border=line_border,
            thresh_lines=thresh_lines,
            central_location=central_location,
            cat_highlight=cat_highlight,
            plot_style=plot_style,
            palette=palette,
            black=black,
            font=font,
            title_font_size=title_font_size,
            axis_font_size=axis_font_size,
            labelsize=labelsize,
            filename=filename,
            plot_density=dpi,
            file_format=file_format,
        )

    def iic(
        self,
        items=None,
        ymax=None,
        thresh_lines=False,
        central_location=False,
        point_info_lines=None,
        point_info_labels=False,
        cat_highlight=None,
        title=None,
        xmin=-5,
        xmax=5,
        plot_style="white",
        palette="colorblind multi",
        black=False,
        font="Times New Roman",
        title_font_size=15,
        axis_font_size=12,
        labelsize=12,
        filename=None,
        file_format="png",
        dpi=300,
        item=None,
    ):
        """
        Plot the Item Information Curve (IIC) for one item, or several
        overlaid on the same axes.

        Displays Fisher information (item variance) as a function of person location
        using uncentred threshold parameterisation.

        Parameters
        ----------
        items : str or list of str
            Item identifier(s). A single name draws one curve, as before.
            A list overlays one curve per item (in the given order), each
            in its own colour with a legend keyed by item name.
            thresh_lines/cat_highlight only make sense for one item's
            location, so they just silently no-op with several
            plotted at once rather than erroring. central_location and
            point_info_lines both work fine with a list -- central_location
            draws each item's line, labelled with its value (and
            name); point_info_lines draws every item's information
            value at each requested location, labelled "item: info",
            since that comparison across items at a shared location is
            the point.
        item : str or list of str, optional
            Deprecated name for items (a FutureWarning; it will be removed in a
            future release).
        ymax : float or None, default None
            Upper y-axis limit. Auto-scaled if None.
        thresh_lines : bool, default False
            Draw vertical lines at each threshold. Single item only --
            silently ignored if item is a list.
        central_location : bool, default False
            Draw a line at the central location. Works with a list of
            items too.
        point_info_lines : list or None, default None
            Person location values at which to draw information reference lines.
            Works with a list of items too.
        point_info_labels : bool, default False
            Annotate information line intersections.
        cat_highlight : int or None, default None
            Category to shade. Single item only -- silently ignored if
            item is a list.
        title : str or None, default None
            Plot title.
        xmin, xmax : float
            Person-location axis limits.
        plot_style, palette, black, font : see plot_data().
        title_font_size, axis_font_size, labelsize : int
            Font sizes.
        filename : str or None, default None
            If provided, saves the plot.
        file_format : str, default 'png'
            Output format.
        dpi : int, default 300
            Output resolution.

        Returns
        -------
        matplotlib.figure.Figure
        """
        item = self._items_arg(items, item, "iic")
        multi = isinstance(item, list)
        if multi:
            # thresh_lines/cat_highlight each only make sense for a
            # single item's location -- silently no-op with several
            # items plotted at once rather than erroring, since they'd
            # just be visual clutter with no obvious single "right" item
            # anyway.
            thresh_lines = False
            cat_highlight = None

        estimates = np.arange(-20, 20, 0.1)
        if multi:
            y = np.column_stack(
                [
                    [
                        self.variance_uncentred(
                            a, self.thresholds_uncentred.loc[it].dropna()
                        )
                        for a in estimates
                    ]
                    for it in item
                ]
            )
        else:
            y = np.array(
                [
                    self.variance_uncentred(
                        a, self.thresholds_uncentred.loc[item].dropna()
                    )
                    for a in estimates
                ]
            ).reshape(-1, 1)
        if ymax is None:
            ymax = float(y.max()) * 1.1
            if central_location and multi and len(item) > 0:
                # central_location's labels stack above the curve's
                # peak (which sits right at each item's central
                # location -- exactly where those labels are), so widen
                # ymax by exactly the measured label-stack height plus a
                # small gap, rather than guessing a fixed fraction (see
                # _label_height_frac / feedback_plot_layout_rigor --
                # measure, don't guess). Labels are then placed using
                # this same y.max()/k/gap_frac relationship in plot_data,
                # so the fit is exact, not approximate.
                n_labels = len(item)
                k = self._label_height_frac(font, axis_font_size, (8, 6))
                gap_frac = 0.3
                denom = max(1 - k * (n_labels + 2 * gap_frac), 0.1)
                ymax = max(ymax, float(y.max()) / denom)

        return self.plot_data(
            x_data=estimates,
            y_data=y,
            x_min=xmin,
            x_max=xmax,
            y_max=ymax,
            thresh_lines=thresh_lines,
            items=item,
            curve_labels=item if multi else None,
            central_location=central_location,
            central_location_fit=True,
            point_info_lines_item=[item, point_info_lines],
            score_labels=point_info_labels,
            cat_highlight=cat_highlight,
            graph_title=title or "",
            y_label="Fisher information",
            plot_style=plot_style,
            palette=palette,
            black=black,
            font=font,
            title_font_size=title_font_size,
            axis_font_size=axis_font_size,
            labelsize=labelsize,
            filename=filename,
            file_format=file_format,
            plot_density=dpi,
        )

    def tcc(
        self,
        items=None,
        obs=False,
        xmin=-5,
        xmax=5,
        no_of_classes=5,
        title=None,
        score_lines=None,
        score_labels=False,
        warm=True,
        plot_style="white",
        palette="colorblind multi",
        black=False,
        marker_border=True,
        line_border=False,
        font="Times New Roman",
        title_font_size=15,
        axis_font_size=12,
        labelsize=12,
        filename=None,
        file_format="png",
        dpi=300,
    ):
        """
        Plot the Test Characteristic Curve (TCC).

        Displays expected total score as a function of person location. Optionally
        overlays observed class-interval mean total scores.

        Parameters
        ----------
        items : str, list, or None, default None
            Item subset. None uses all items.
        obs : bool, default False
            If True, overlays observed mean total scores.
        xmin, xmax : float
            Person-location axis limits.
        no_of_classes : int, default 5
            Number of class intervals for observed overlay.
        title : str or None, default None
            Plot title.
        score_lines : list or None, default None
            Raw total scores at which to draw reference lines.
        score_labels : bool, default False
            Annotate score line intersections.
        warm : bool, default True
            Passed for API consistency.
        plot_style, palette, black, font : see plot_data().
        title_font_size, axis_font_size, labelsize : int
            Font sizes.
        filename : str or None, default None
            If provided, saves the plot.
        file_format : str, default 'png'
            Output format.
        dpi : int, default 300
            Output resolution.

        Returns
        -------
        matplotlib.figure.Figure
        """
        if isinstance(items, str) and items in ("all", "none"):
            items = None
        elif isinstance(items, str):
            items = [items]

        # BUG FIX: variable name typo in original (now self.persons)
        if obs and not hasattr(self, "persons"):
            self.person_estimates(warm_corr=False)

        xobsdata = yobsdata = np.array(np.nan)
        if obs:
            mean_person_locations, obs_means = self.class_intervals(
                items=items, person_locations=self.persons, no_of_classes=no_of_classes
            )
            xobsdata = mean_person_locations
            yobsdata = np.array(obs_means).reshape(no_of_classes, 1)

        estimates = np.arange(-20, 20, 0.1)
        item_keys = self.responses.columns if items is None else items
        y = np.array(
            [
                sum(
                    self.exp_score_uncentred(
                        a, self.thresholds_uncentred.loc[it].dropna()
                    )
                    for it in item_keys
                )
                for a in estimates
            ]
        ).reshape(-1, 1)
        y_max = sum(self.max_score_vector[it] for it in item_keys)

        return self.plot_data(
            x_data=estimates,
            y_data=y,
            x_obs_data=xobsdata,
            y_obs_data=yobsdata,
            x_min=xmin,
            x_max=xmax,
            y_max=y_max,
            items=items,
            score_lines_test=score_lines,
            score_labels=score_labels,
            warm=warm,
            graph_title=title or "",
            y_label="Expected score",
            obs=obs,
            marker_border=marker_border,
            line_border=line_border,
            plot_style=plot_style,
            palette=palette,
            black=black,
            font=font,
            title_font_size=title_font_size,
            axis_font_size=axis_font_size,
            labelsize=labelsize,
            filename=filename,
            file_format=file_format,
            plot_density=dpi,
        )

    def test_info(
        self,
        items=None,
        point_info_lines=None,
        point_info_labels=False,
        xmin=-5,
        xmax=5,
        ymax=None,
        title=None,
        plot_style="white",
        palette="colorblind multi",
        black=False,
        font="Times New Roman",
        title_font_size=15,
        axis_font_size=12,
        labelsize=12,
        filename=None,
        file_format="png",
        dpi=300,
    ):
        """
        Plot the Test Information Curve.

        Displays sum of item Fisher information values as a function of person location.

        Parameters
        ----------
        items : str, list, or None, default None
            Item subset. None uses all items.
        point_info_lines : list or None, default None
            Person location values at which to draw reference lines.
        point_info_labels : bool, default False
            Annotate information line intersections.
        xmin, xmax : float
            Person-location axis limits.
        ymax : float or None, default None
            Upper y-axis limit. Auto-scaled if None.
        title : str or None, default None
            Plot title.
        plot_style, palette, black, font : see plot_data().
        title_font_size, axis_font_size, labelsize : int
            Font sizes.
        filename : str or None, default None
            If provided, saves the plot.
        file_format : str, default 'png'
            Output format.
        dpi : int, default 300
            Output resolution.

        Returns
        -------
        matplotlib.figure.Figure
        """
        if isinstance(items, str) and items in ("all", "none"):
            items = None
        elif isinstance(items, str):
            items = [items]
        item_keys = self.responses.columns if items is None else items
        estimates = np.arange(-20, 20, 0.1)
        y = np.array(
            [
                sum(
                    self.variance_uncentred(
                        a, self.thresholds_uncentred.loc[it].dropna()
                    )
                    for it in item_keys
                )
                for a in estimates
            ]
        ).reshape(-1, 1)
        if ymax is None:
            ymax = float(y.max()) * 1.1

        return self.plot_data(
            x_data=estimates,
            y_data=y,
            x_min=xmin,
            x_max=xmax,
            y_max=ymax,
            items=items,
            graph_title=title or "",
            point_info_lines_test=point_info_lines,
            score_labels=point_info_labels,
            y_label="Fisher information",
            plot_style=plot_style,
            palette=palette,
            black=black,
            font=font,
            title_font_size=title_font_size,
            axis_font_size=axis_font_size,
            labelsize=labelsize,
            filename=filename,
            file_format=file_format,
            plot_density=dpi,
        )

    def test_csem(
        self,
        items=None,
        point_csem_lines=None,
        point_csem_labels=False,
        xmin=-5,
        xmax=5,
        ymax=5,
        title=None,
        plot_style="white",
        palette="colorblind multi",
        black=False,
        font="Times New Roman",
        title_font_size=15,
        axis_font_size=12,
        labelsize=12,
        filename=None,
        file_format="png",
        dpi=300,
    ):
        """
        Plot the Test Conditional Standard Error of Measurement (CSEM) Curve.

        Displays 1 / sqrt(I(theta)) as a function of person location, where I(theta)
        is total test information.

        Parameters
        ----------
        items : str, list, or None, default None
            Item subset. None uses all items.
        point_csem_lines : list or None, default None
            Person location values at which to draw CSEM reference lines.
        point_csem_labels : bool, default False
            Annotate CSEM line intersections.
        xmin, xmax : float
            Person-location axis limits.
        ymax : float, default 5
            Upper y-axis limit.
        title : str or None, default None
            Plot title.
        plot_style, palette, black, font : see plot_data().
        title_font_size, axis_font_size, labelsize : int
            Font sizes.
        filename : str or None, default None
            If provided, saves the plot.
        file_format : str, default 'png'
            Output format.
        dpi : int, default 300
            Output resolution.

        Returns
        -------
        matplotlib.figure.Figure
        """
        if isinstance(items, str) and items in ("all", "none"):
            items = None
        elif isinstance(items, str):
            items = [items]
        item_keys = self.responses.columns if items is None else items
        estimates = np.arange(-20, 20, 0.1)
        info = np.array(
            [
                sum(
                    self.variance_uncentred(
                        a, self.thresholds_uncentred.loc[it].dropna()
                    )
                    for it in item_keys
                )
                for a in estimates
            ]
        )
        y = (1.0 / (info**0.5)).reshape(-1, 1)

        return self.plot_data(
            x_data=estimates,
            y_data=y,
            x_min=xmin,
            x_max=xmax,
            y_max=ymax,
            items=items,
            graph_title=title or "",
            point_csem_lines=point_csem_lines,
            score_labels=point_csem_labels,
            y_label="Conditional SEM",
            plot_style=plot_style,
            palette=palette,
            black=black,
            font=font,
            title_font_size=title_font_size,
            axis_font_size=axis_font_size,
            labelsize=labelsize,
            filename=filename,
            file_format=file_format,
            plot_density=dpi,
        )

    def std_residuals_plot(
        self,
        items=None,
        bin_width=0.5,
        x_min=-6,
        x_max=6,
        normal=False,
        title=None,
        plot_style="white",
        black=False,
        font="Times New Roman",
        title_font_size=15,
        axis_font_size=12,
        labelsize=12,
        filename=None,
        file_format="png",
        dpi=300,
        plot_density=None,
    ):
        """
        Plot a histogram of standardised residuals.

        Displays the distribution of standardised residuals across all
        person-item combinations (or a subset of items). Under a well-fitting
        Rasch model these should approximate a standard normal distribution.
        Optionally overlays a standard normal density curve.

        Requires fit_statistics() to have been run first.

        Parameters
        ----------
        items : str, list, or None, default None
            Item subset. None uses all items.
        bin_width : float, default 0.5
            Width of histogram bins.
        x_min : float, default -6
            Left x-axis limit.
        x_max : float, default 6
            Right x-axis limit.
        normal : bool, default False
            If True, overlays a standard normal density curve.
        title : str or None, default None
            Plot title.
        plot_style : str, default 'white'
            Background style.
        black : bool, default False
            If True, renders the histogram in black.
        font : str, default 'Times New Roman'
            Font family.
        title_font_size, axis_font_size, labelsize : int
            Font sizes.
        filename : str or None, default None
            If provided, saves the plot.
        file_format : str, default 'png'
            Output format.
        plot_density : int, default 300
            Output resolution.

        Returns
        -------
        matplotlib.figure.Figure
        """
        if plot_density is not None:
            warnings.warn(
                "plot_density= is deprecated and will be removed in a future version; use dpi= instead.",
                FutureWarning,
                stacklevel=2,
            )
            dpi = plot_density
        if isinstance(items, str) and items in ("all", "none"):
            items = None
        elif isinstance(items, str):
            items = [items]

        std_residual_df = (
            self.std_residual_df if items is None else self.std_residual_df[items]
        )
        std_residual_list = std_residual_df.unstack().dropna()

        return self.std_residuals_hist(
            std_residual_list,
            bin_width=bin_width,
            x_min=x_min,
            x_max=x_max,
            normal=normal,
            title=title,
            plot_style=plot_style,
            black=black,
            font=font,
            title_font_size=title_font_size,
            axis_font_size=axis_font_size,
            labelsize=labelsize,
            filename=filename,
            file_format=file_format,
            plot_density=dpi,
        )

    # ------------------------------------------------------------------
    # Simulation recovery diagnostics
    # ------------------------------------------------------------------

    @staticmethod
    def _item_category_widths(thresholds_uncentred):
        """
        Per-item category widths from an items x threshold-position
        DataFrame (NaN-padded per item's max_score_vector[item]),
        returned in the same items x width-position shape (width position
        k = threshold position k+1 minus threshold position k, relabelled
        1..len-1 per item -- matches cat_width_bootstrap's convention
        in std_errors()).
        """
        widths = {}
        for item in thresholds_uncentred.index:
            row = thresholds_uncentred.loc[item].dropna()
            w = row.diff().dropna()
            w.index = range(1, len(row))
            widths[item] = w
        return pd.DataFrame(widths).T

    def _flatten_per_item(self, template, values_by_item):
        """
        Build a flat (threshold_position, item) Series matching
        template.unstack().dropna()'s index exactly, from a dict of
        {item: array-like of per-item values in template's own column
        order for that item}. Used to align self.threshold_se/
        self.cat_width_se (plain per-item arrays, no own index) with
        self.thresholds_uncentred/category-widths' flattened index.
        """
        filled = pd.DataFrame(
            index=template.index, columns=template.columns, dtype=float
        )
        for item in template.index:
            valid_cols = template.loc[item].dropna().index
            vals = np.asarray(values_by_item[item], dtype=float).ravel()
            filled.loc[item, valid_cols] = vals[: len(valid_cols)]
        return filled.unstack().dropna()

    @_progress.with_progress
    def recovery_stats(
        self,
        anchor=False,
        alpha=0.05,
        correction="bh",
        divergence_tol=0.1,
        plot=True,
        **plot_kwargs,
    ):
        """
        Compare recovered parameter estimates against the true generating
        values from the simulation this object was constructed from.

        No-op (warns, returns None) unless this object was built from a
        simulation (self.generating exists) -- NOT restricted to
        self.generating.model == 'PCM'. Person recovery is valid across
        any appropriate model pairing (e.g. this PCM's persons compared
        against pseudo-estimates built from RSM_Sim-generated data), so
        it's always attempted. Item recovery is always attempted too
        (item difficulties are comparable across SLM/PCM/RSM regardless
        of threshold structure).

        The PCM<->RSM pairing specifically is stricter than a per-
        parameter-type skip: if the generating side is an RSM_Sim,
        NOTHING fires at all (the whole method no-ops, not just
        thresholds) unless EVERY max score matches -- this PCM object's
        max_score_vector must be constant across items AND equal
        RSM_Sim's max_score. A partial mismatch means the two models
        aren't testing the same category structure at all, not merely a
        threshold-shape mismatch, so allowing items/persons through while
        just skipping thresholds would be misleading. When every max
        score does match, thresholds/category_widths compare this PCM's
        per-item thresholds against RSM's single shared vector,
        broadcast across every item. Against SLM-generated data (no
        thresholds at all), thresholds/category_widths are skipped with a
        warning (self.recovery.thresholds/.category_widths left as None,
        items/persons still proceed) rather than raising or fabricating a
        meaningless comparison -- unlike the RSM case above, SLM doesn't
        trigger a whole-method no-op, since SLM's items are still
        directly comparable regardless of its lack of thresholds.

        Person recovery does NOT compare self.persons directly against
        self.generating.persons -- that would conflate threshold
        estimation and model-specification error with the irreducible
        stochastic noise of a single finite response pattern (even a
        perfect model, perfectly calibrated, shows nonzero residuals
        against true theta, purely from response-pattern discreteness).
        Instead, following Elliott & Buttery (2022a), a pseudo-estimate is
        computed: the same Newton-Raphson person() procedure re-run on the
        same self.responses, but using the TRUE generating (uncentred)
        thresholds in place of the estimated ones. The persons table's
        'error' column is (recovered estimate - pseudo-estimate), not
        (recovered estimate - true theta) -- both share the same actual
        response-pattern noise, so differencing cancels that shared
        stochastic component. What remains is the COMBINED effect of (a)
        threshold parameter estimation error and (b) any model
        misspecification (fitting a model form that doesn't match how the
        data were actually generated) on person measurement -- this
        method does not, and cannot, separate those two; Elliott & Buttery
        (2022a) used exactly this construction to demonstrate the
        person-measurement impact of (b), not just (a). Its 'generating'
        column holds this pseudo-estimate, not the raw true theta --
        unlike every other parameter type's 'generating' column, which
        does hold the actual true value.

        Parameters
        ----------
        anchor : bool, default False
            If True, compare self.anchor_items (from calibrate_anchor())
            against self.generating.items, instead of self.items. Raises
            ValueError if calibrate_anchor() has not been run. PCM has no
            anchored threshold/person-estimate attributes (only the
            diagnostic anchor_threshold_test(_aggregate)), so thresholds/
            category_widths/persons recovery are unaffected by this flag
            either way.
        alpha : float, default 0.05
            Significance level for the per-parameter tests (Flagged/
            Flagged_corrected). For items, thresholds and category widths: t =
            error / SE on persons - 1 degrees of freedom (columns t and df),
            with the SEs of std_errors(). For persons: z = error / SE
            against the normal distribution (column z).
        correction : {'bh', 'bonferroni', None}, default 'bh'
            Multiple-comparison correction, applied within each parameter
            type's family of tests (matches dif_test's convention).
        divergence_tol : float, default 0.1
            Threshold for the OLS-vs-Huber slope divergence flag.
        plot : bool, default True
            If True, also produce a recovery plot per parameter type via
            self._recovery_plot().
        **plot_kwargs
            Forwarded to _recovery_plot() (filename, file_format, dpi,
            plot_style, font, title_font_size, axis_font_size, labelsize,
            figsize).

        Returns
        -------
        None
            Results are stored in self.recovery, not returned directly --
            a namespace with .items/.persons/.thresholds/.category_widths,
            each holding .table (a per-parameter DataFrame: generating,
            estimated, SE, error, abs_error, t and df (persons: z), p,
            p_corrected, Flagged, Flagged_corrected) and .summary (a DataFrame, column
            'Overall': RMSE, MAE, bias, r, r_squared, SD_ratio, OLS_slope,
            OLS_intercept, Huber_slope, Huber_intercept, Divergence_flag,
            Prop_flagged). thresholds/category_widths tables are indexed
            by (threshold_position, item) -- self.thresholds_uncentred.
            unstack().dropna()'s convention. Also sets
            self.recovery.parameter_estimation_residual (float, or None
            when thresholds/category_widths are skipped): the Elliott &
            Buttery (2022) expected-score-space RMS residual between
            generating and estimated (uncentred) thresholds at the true
            generating theta -- see _parameter_estimation_residual.
        """
        from raschpy.base import _SimParams

        if not hasattr(self, "generating"):
            warnings.warn(
                "recovery_stats() is a no-op: this object was not built "
                "from a simulation (no self.generating found).",
                UserWarning,
                stacklevel=2,
            )
            return None

        if anchor and not hasattr(self, "anchor_items"):
            raise ValueError(
                "anchor=True requires calibrate_anchor() to have been run "
                "first (no self.anchor_items found)."
            )

        gen_model = self.generating.model
        if gen_model == "RSM":
            # Cross-model PCM<->RSM comparison: nothing fires at all
            # (not just thresholds) unless EVERY max score matches -- this
            # PCM object's max_score_vector must be constant AND
            # equal RSM_Sim's max_score. A partial mismatch means the
            # two models aren't testing the same category structure at
            # all, not just a threshold-shape mismatch.
            own_msv = self.max_score_vector
            own_values = (
                set(own_msv.values) if hasattr(own_msv, "values") else set(own_msv)
            )
            if len(own_values) != 1 or list(own_values)[0] != self.generating.max_score:
                warnings.warn(
                    "recovery_stats() is a no-op: PCM<->RSM comparison "
                    "requires every max score to match -- this PCM "
                    f"object's max_score_vector={dict(own_msv) if hasattr(own_msv, 'items') else list(own_msv)} "
                    "must be constant and equal RSM_Sim's max_score="
                    f"{self.generating.max_score}.",
                    UserWarning,
                    stacklevel=2,
                )
                return None
        elif gen_model == "SLM":
            # SLM_Sim's data is genuinely dichotomous -- only a valid
            # nested comparison when this PCM object's
            # max_score_vector is also constant at 1 (same "every max
            # score must match" rule as the RSM case above, SLM
            # implicitly being max_score=1).
            own_msv = self.max_score_vector
            own_values = (
                set(own_msv.values) if hasattr(own_msv, "values") else set(own_msv)
            )
            if own_values != {1}:
                warnings.warn(
                    "recovery_stats() is a no-op: SLM_Sim-generated data "
                    "is dichotomous, only a valid nested comparison when "
                    "this PCM's max_score_vector is constant at 1 "
                    f"(got {dict(own_msv) if hasattr(own_msv, 'items') else list(own_msv)}).",
                    UserWarning,
                    stacklevel=2,
                )
                return None

        # interval=0.95 here (not strictly needed by recovery_stats() itself,
        # which only reads item_se/csem_vector) so a later full=True call to
        # item_stats_df()/etc. doesn't crash: those check hasattr(self,
        # "item_se") to decide whether to (re-)bootstrap, and would otherwise
        # find item_se already set but item_low/item_high still missing --
        # a real crash discovered via testing, not a hypothetical.
        if not hasattr(self, "item_se"):
            self.std_errors(interval=0.95)
        if not hasattr(self, "csem_vector"):
            self.fit_statistics(interval=0.95)

        self.recovery = _SimParams()
        # item-side rows: t on persons - 1
        df_items = max(int(self.no_of_persons) - 1, 1)

        est_items = self.anchor_items if anchor else self.items
        items_table, items_summary = self._parameter_recovery_table(
            self.generating.items,
            est_items,
            se=self.item_se,
            alpha=alpha,
            correction=correction,
            divergence_tol=divergence_tol,
            df=df_items,
        )
        self.recovery.items = _SimParams()
        self.recovery.items.table = items_table
        self.recovery.items.summary = items_summary

        gen_uncentred = None
        if gen_model == "PCM":
            # PCM_Sim's thresholds_uncentred can use a different
            # column-label convention (e.g. 0-indexed) than the analysis
            # class's (1..max_score) -- relabel onto the analysis
            # class's columns before unstacking, so the two sides
            # align by threshold POSITION within each item's row rather
            # than by a raw label that may not mean the same thing on both
            # sides. Confirmed empirically this matters: without it, a
            # plain .unstack().dropna() union produces spurious extra rows
            # from labels that only exist on one side.
            gen_uncentred = self.generating.thresholds_uncentred.copy()
            gen_uncentred.columns = self.thresholds_uncentred.columns
        elif gen_model == "RSM":
            # Max-score match already verified above -- safe to proceed.
            # RSM's single shared vector broadcasts across every item
            # this PCM object has.
            gen_uncentred = pd.DataFrame(
                {item: self.generating.thresholds for item in self.item_names}
            ).T
            gen_uncentred.columns = self.thresholds_uncentred.columns
        else:
            warnings.warn(
                f"recovery_stats(): thresholds/category_widths skipped "
                f"-- generating model {gen_model!r} has no threshold "
                f"structure comparable to PCM's.",
                UserWarning,
                stacklevel=2,
            )

        self.recovery.thresholds = None
        self.recovery.category_widths = None
        gen_thresh = est_thresh = gen_widths = est_widths = None
        if gen_uncentred is not None:
            gen_thresh = gen_uncentred.unstack().dropna()
            est_thresh = self.thresholds_uncentred.unstack().dropna()
            threshold_se = self._flatten_per_item(
                self.thresholds_uncentred,
                self.threshold_se,
            )
            thresholds_table, thresholds_summary = self._parameter_recovery_table(
                gen_thresh,
                est_thresh,
                se=threshold_se,
                alpha=alpha,
                correction=correction,
                divergence_tol=divergence_tol,
                df=df_items,
            )
            self.recovery.thresholds = _SimParams()
            self.recovery.thresholds.table = thresholds_table
            self.recovery.thresholds.summary = thresholds_summary

            gen_widths_wide = self._item_category_widths(gen_uncentred)
            est_widths_wide = self._item_category_widths(self.thresholds_uncentred)
            gen_widths = gen_widths_wide.unstack().dropna()
            est_widths = est_widths_wide.unstack().dropna()
            cat_width_se = self._flatten_per_item(est_widths_wide, self.cat_width_se)
            widths_table, widths_summary = self._parameter_recovery_table(
                gen_widths,
                est_widths,
                se=cat_width_se,
                alpha=alpha,
                correction=correction,
                divergence_tol=divergence_tol,
                df=df_items,
            )
            self.recovery.category_widths = _SimParams()
            self.recovery.category_widths.table = widths_table
            self.recovery.category_widths.summary = widths_summary

        # Persons -- pseudo-estimate construction (Elliott & Buttery, 2022a).
        # Dispatches on self.generating.model, so this works even when the
        # generating structure came from a different model class (see
        # _pseudo_estimate_persons).
        pseudo_estimate = self._pseudo_estimate_persons()

        persons_table, persons_summary = self._parameter_recovery_table(
            pseudo_estimate,
            self.persons,
            se=self.csem_vector,
            alpha=alpha,
            correction=correction,
            divergence_tol=divergence_tol,
        )
        self.recovery.persons = _SimParams()
        self.recovery.persons.table = persons_table
        self.recovery.persons.summary = persons_summary

        # Parameter-estimation residual (Elliott & Buttery, 2022): RMS
        # expected-score residual between generating and estimated
        # (uncentred, per-item absolute-scale) thresholds -- these already
        # encode item location jointly with threshold shape, so no
        # separate item-location term is needed. Only meaningful when
        # thresholds/category_widths themselves were (gen_uncentred is not
        # None) -- see _parameter_estimation_residual.
        self.recovery.parameter_estimation_residual = None
        if gen_uncentred is not None:
            gen_thresh_by_item = gen_uncentred
            est_thresh_by_item = self.thresholds_uncentred
            self.recovery.parameter_estimation_residual = (
                self._parameter_estimation_residual(
                    self.generating.persons,
                    lambda theta, item: self.exp_score_uncentred(
                        theta, gen_thresh_by_item.loc[item].dropna().values
                    ),
                    lambda theta, item: self.exp_score_uncentred(
                        theta, est_thresh_by_item.loc[item].dropna().values
                    ),
                )
            )

        if plot:
            self._recovery_plot(
                self.generating.items, est_items, "items", **plot_kwargs
            )
            if gen_uncentred is not None:
                self._recovery_plot(gen_thresh, est_thresh, "thresholds", **plot_kwargs)
                self._recovery_plot(
                    gen_widths, est_widths, "category widths", **plot_kwargs
                )
            self._recovery_plot(pseudo_estimate, self.persons, "persons", **plot_kwargs)

        return None


_calibrate_on_demand(PCM, "thresholds_uncentred")
