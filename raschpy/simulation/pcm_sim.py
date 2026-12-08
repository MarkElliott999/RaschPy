import itertools
import statistics

import numpy as np
import pandas as pd

from raschpy.simulation.base_sim import Rasch_Sim


class PCM_Sim(Rasch_Sim):
    """
    Simulate polytomous response data according to the Partial Credit Model (PCM).

    Generates item difficulties, per-item Rasch-Andrich thresholds, and person
    locations, then computes category probabilities and samples scores. Unlike
    the RSM, each item has its own independent threshold structure. Simulation
    runs automatically on instantiation; access results via self.responses.

    Parameters
    ----------
    no_of_items : int
        Number of items to simulate.
    no_of_persons : int
        Number of persons to simulate.
    max_score_vector : list of int
        Maximum possible score for each item, in item order. Length must
        equal no_of_items. Items may have different maximum scores.
    item_range : float, default 3
        Total spread of item difficulties in logits.
    category_base : float, default 2
        Base width of each rating category per item. Larger values produce
        wider, more ordered categories.
    person_sd : float, default 1.5
        Standard deviation of the person location distribution (normal).
    max_disorder : float, default 0
        Maximum threshold disorder per item. 0 produces perfectly ordered
        thresholds; values > 0 introduce random disordering.
    offset : float, default 0
        Mean shift applied to person locations after centring.
    missing : float, default 0
        Proportion of responses to set as missing at random, in [0, 1).
    manual_persons : array-like or None, default None
        Custom person measures. Length must equal no_of_persons.
    manual_items : array-like or None, default None
        Custom item difficulties. Length must equal no_of_items.
    manual_thresholds : list of array-like, dict or None, default None
        Custom centred threshold vectors. A list of no_of_items arrays, one
        per item, each of length max_score_vector[i] and summing to 0; with
        scale_groups, the items in a group must be given the same thresholds.
        Or a dict with one array per scale group and per item in no group,
        keyed by group name or item name (without scale_groups, one per
        item).
    manual_person_names : list of str or None, default None
        Custom person labels. If None, labels are 'Person_1', 'Person_2', etc.
    manual_item_names : list of str or None, default None
        Custom item labels. If None, labels are 'Item_1', 'Item_2', etc.
    seed : int or None, default None
        Seed for the random number generator. Pass an int for a fully
        reproducible simulation; None (default) draws fresh entropy each run.
        This seed only affects this simulation's own local random generator
        (numpy.random.default_rng(seed)), not the global numpy.random.seed()
        state -- a prior call to numpy.random.seed(N) has no effect on this
        simulation's output. Always pass seed= directly here for a
        reproducible run.
    missing_method : {'bernoulli', 'exact'}, default 'bernoulli'
        How `missing` is applied. 'bernoulli' makes each response missing
        independently with probability `missing`, so the realised proportion
        varies around it. 'exact' makes exactly round(missing * cells)
        responses missing. Both use the same random draws, so observed scores
        are identical and the missing patterns differ only in the few cells
        nearest the cut-off; seeded results are reproducible either way.
    scale_groups : None, 'max_score', dict or pandas.Series, default None
        Grouped rating scales: the items in each group share the same set of
        centred thresholds, with only item locations varying; items in no
        group have their own thresholds, as in PCM. Given as for
        PCM.calibrate(scale_groups=): 'max_score' (one group per maximum
        score), a dict, group name -> items, each a list of item names and/or
        positions given as range or slice objects (0-based, end excluded, as
        iloc), or a pandas Series, item -> group name (NaN: no group). Items
        in a group must have the same maximum score. Random thresholds are
        drawn once per group. A group of one item is dropped with a
        UserWarning (its item is in no group). The groups are stored in
        self.scale_groups, to be passed to PCM.calibrate(scale_groups=...)
        (e.g. scale_groups=pcm.generating.scale_groups); they are not used
        by default.

    Attributes set
    --------------
    responses : pandas.DataFrame
        Simulated response matrix, shape (no_of_persons, no_of_items).
        Values are integers in [0, max_score_vector[i]] or NaN (missing).
    persons : pandas.Series
        True person location parameters, indexed by person.
    items : pandas.Series
        True item difficulty parameters (central difficulties), indexed by item.
    thresholds : pandas.DataFrame
        Centred Rasch-Andrich threshold offsets, items x threshold index,
        NaN-padded beyond each item's max score.
    thresholds_uncentred : pandas.DataFrame
        Uncentred (absolute) thresholds, items x threshold index, NaN-padded
        beyond each item's max score.
    scale_groups : dict or None
        Group name -> item names, in item order (None without scale_groups).
    scale_group_thresholds : pandas.DataFrame or None
        Each group's shared centred thresholds, groups x threshold index
        (None without scale_groups).
    cat_probs : dict
        {cat: DataFrame} of category probabilities used for simulation.
    person_names : list of str
        Person labels.
    item_names : list of str
        Item labels.
    no_of_items : int
        Number of items.
    no_of_persons : int
        Number of persons.
    max_score_vector : list of int
        Maximum score per item.
    """

    def __init__(
        self,
        no_of_items,
        no_of_persons,
        max_score_vector,
        item_range=3,
        category_base=2,
        person_sd=1.5,
        max_disorder=0,
        offset=0,
        missing=0,
        manual_persons=None,
        manual_items=None,
        manual_thresholds=None,
        manual_person_names=None,
        manual_item_names=None,
        seed=None,
        missing_method="bernoulli",
        scale_groups=None,
    ):
        """
        Instantiate and run a PCM simulation.

        See class docstring for full parameter and attribute documentation.
        All simulation output is generated on instantiation and stored as
        instance attributes; see self.responses for the primary output.
        """

        self._rng = np.random.default_rng(seed)
        self.model = "PCM"
        self.no_of_items = int(no_of_items)
        self.no_of_persons = int(no_of_persons)
        self.item_range = item_range
        self.max_score_vector = max_score_vector
        self.category_base = category_base
        self.person_sd = person_sd
        self.max_disorder = max_disorder
        self.offset = offset
        self.missing = missing
        self._check_missing_method(missing_method)
        self.persons = manual_persons
        self.items = manual_items
        self.person_names = manual_person_names
        self.item_names = manual_item_names
        self._dummy_df = pd.DataFrame([1])

        # Generate person, item, and threshold parameters

        assert (
            len(self.max_score_vector) == self.no_of_items
        ), "Length of max score vector must match number of items."

        if self.person_names is not None:
            assert (
                len(self.person_names) == self.no_of_persons
            ), "Length of person names must match number of persons."

        if self.item_names is not None:
            assert (
                len(self.item_names) == self.no_of_items
            ), "Length of item names must match number of items."

        if manual_person_names is not None:
            self.person_names = manual_person_names

        else:
            self.person_names = [
                f"Person_{person + 1}" for person in range(self.no_of_persons)
            ]

        if self.persons is None:
            self.persons = self._rng.normal(0, self.person_sd, self.no_of_persons)
            self.persons -= np.mean(self.persons)
            self.persons += self.offset

        else:
            assert (
                len(self.persons) == self.no_of_persons
            ), "Length of manual persons must match number of persons."
            self.persons = np.array(self.persons)

        self.persons = {
            person: location
            for person, location in zip(self.person_names, self.persons)
        }
        self.persons = pd.Series(self.persons)

        if manual_item_names is not None:
            self.item_names = manual_item_names

        else:
            self.item_names = [f"Item_{item + 1}" for item in range(self.no_of_items)]

        if self.items is None:
            self.items = self._rng.uniform(0, 1, self.no_of_items)
            self.items *= self.item_range / (np.max(self.items) - np.min(self.items))
            self.items -= np.mean(self.items)

        else:
            assert (
                len(self.items) == self.no_of_items
            ), "Length of manual difficulties must match number of items."
            self.items = np.array(self.items)

        self.items = {item: diff for item, diff in zip(self.item_names, self.items)}
        self.items = pd.Series(self.items)
        self.max_score_vector = pd.Series(
            {item: int(ms) for item, ms in zip(self.item_names, self.max_score_vector)}
        )

        self.scale_groups = None
        if scale_groups is not None:
            from raschpy.pcm import PCM

            self.scale_groups = PCM._resolve_scale_groups(
                scale_groups,
                list(self.item_names),
                self.max_score_vector,
                stacklevel=3,
                sim=True,
            )
        group_of = {
            n: g for g, items in (self.scale_groups or {}).items() for n in items
        }

        if manual_thresholds is None:

            # one draw per scale group (shared by its items) and per item in no group
            drawn = {}
            category_widths = {}
            for item, max_score in zip(self.item_names, self.max_score_vector):
                key = ("group", group_of[item]) if item in group_of else ("item", item)
                if key not in drawn:
                    drawn[key] = self._rng.uniform(
                        self.max_disorder,
                        2 * self.category_base - self.max_disorder,
                        max_score - 1,
                    )
                category_widths[item] = drawn[key]

            thr_dict = {
                item: np.array(
                    [
                        np.sum(category_widths[item][:category])
                        for category in range(max_score)
                    ]
                )
                for item, max_score in zip(self.item_names, self.max_score_vector)
            }

            for item in self.item_names:
                thr_dict[item] -= np.mean(thr_dict[item])

        else:
            if isinstance(manual_thresholds, dict):
                expected = list(self.scale_groups or {}) + [
                    n for n in self.item_names if n not in group_of
                ]
                missing_keys = [k for k in expected if k not in manual_thresholds]
                unknown = [k for k in manual_thresholds if k not in expected]
                if missing_keys or unknown:
                    raise ValueError(
                        "manual_thresholds as a dict needs one set of thresholds per scale group and per item in "
                        "no group, keyed by group or item name"
                        + (
                            f"; missing: {', '.join(map(str, missing_keys))}"
                            if missing_keys
                            else ""
                        )
                        + (
                            f"; not a group or an item in no group: {', '.join(map(str, unknown))}"
                            if unknown
                            else ""
                        )
                        + "."
                    )
                manual_thresholds = [
                    manual_thresholds[group_of.get(n, n)] for n in self.item_names
                ]
            assert (
                len(manual_thresholds) == self.no_of_items
            ), "No of sets of manual thresholds must match number of items."
            for item in range(no_of_items):
                assert (
                    len(manual_thresholds[item]) == self.max_score_vector.iloc[item]
                ), (
                    "All sets of item thresholds "
                    + "in manual thresholds must be max score vector for the corresponding item."
                )
            for item in range(no_of_items):
                assert np.isclose(sum(manual_thresholds[item]), 0), (
                    "All sets of item thresholds in manual thresholds must "
                    + "sum to zero."
                )

            thr_dict = {
                item: np.array(thresholds, dtype=float)
                for item, thresholds in zip(self.item_names, manual_thresholds)
            }
            for g, items in (self.scale_groups or {}).items():
                differ = [
                    n
                    for n in items[1:]
                    if not np.allclose(thr_dict[n], thr_dict[items[0]])
                ]
                if differ:
                    raise ValueError(
                        f"manual_thresholds: the items in scale group {g!r} share their thresholds, but "
                        f"{', '.join(map(str, differ))} {'differs' if len(differ) == 1 else 'differ'} from {items[0]}. Give one "
                        f"set per group, e.g. as a "
                        f"dict keyed by group name."
                    )

        # thresholds as NaN-padded DataFrame (items × threshold indices)
        max_len = max(len(thr_dict[item]) for item in self.item_names)
        thr_rows = {}
        for item in self.item_names:
            arr = thr_dict[item]
            row = np.full(max_len, np.nan)
            row[: len(arr)] = arr
            thr_rows[item] = row
        self.thresholds = pd.DataFrame(thr_rows).T
        self.scale_group_thresholds = (
            None
            if self.scale_groups is None
            else pd.DataFrame(
                {
                    g: self.thresholds.loc[items[0]]
                    for g, items in self.scale_groups.items()
                }
            ).T.dropna(axis=1, how="all")
        )

        unc_dict = {item: thr_dict[item] + self.items[item] for item in self.item_names}

        threshold_list = itertools.chain.from_iterable(unc_dict.values())
        threshold_mean = statistics.mean(threshold_list)

        for item in self.item_names:
            self.items[item] -= threshold_mean
            unc_dict[item] -= threshold_mean

        # thresholds_uncentred as DataFrame (items × threshold indices)
        self.thresholds_uncentred = pd.DataFrame(
            {item: pd.Series(unc_dict[item]) for item in self.item_names}
        ).T

        # Calculate scores and apply missing data

        max_max_score = max(self.max_score_vector)
        self._theta = self.persons.to_numpy()
        self._item_max = self.max_score_vector.to_numpy()
        # _tau_sums[cat, i]: sum of item i's first `cat` uncentred thresholds
        # (NaN where cat exceeds the item's max score)
        self._tau_sums = np.full((max_max_score + 1, self.no_of_items), np.nan)
        for i, item in enumerate(self.item_names):
            unc = self.thresholds_uncentred.loc[item].dropna()
            for cat in range(self._item_max[i] + 1):
                self._tau_sums[cat, i] = sum(unc.iloc[:cat])
        self._prob_labels = (list(self.person_names), list(self.item_names))
        self._cat_probs = None

        scores = self._draw_scores(self.no_of_persons, self._cat_prob_rows)
        self.responses = self._responses_frame(
            scores, self._missing_mask(), self.person_names
        )

    def _cat_prob_rows(self, start, stop):
        """
        Category probabilities [P(X=0), ..., P(X=K)] for persons start:stop,
        K the largest max score; zero above each item's own max score.
        """
        theta = self._theta[start:stop, None]
        num = []
        for cat in range(len(self._tau_sums)):
            x = np.exp(theta * cat - self._tau_sums[cat][None, :])
            num.append(np.where(cat <= self._item_max, x, 0.0))
        den = num[0].copy()
        for x in num[1:]:
            den += x
        return [x / den for x in num]

    @property
    def cat_probs(self):
        """
        {cat: DataFrame} of category probabilities (computed on first access).
        Columns for items whose max score is below `cat` hold integer zeros.
        """
        if self._cat_probs is None:
            index, columns = self._prob_labels
            probs = self._cat_prob_rows(0, self.no_of_persons)
            self._cat_probs = {}
            for cat, p in enumerate(probs):
                df = pd.DataFrame(p, index=index, columns=columns)
                above = [c for c, m in zip(columns, self._item_max) if cat > m]
                if above:
                    df = df.astype({c: np.int64 for c in above})
                self._cat_probs[cat] = df
        return self._cat_probs

    @cat_probs.setter
    def cat_probs(self, value):
        self._cat_probs = value
