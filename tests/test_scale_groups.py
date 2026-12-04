"""PCM grouped rating scales: calibrate(scale_groups=)."""
import warnings

import numpy as np
import pandas as pd
import pytest

import raschpy as rp
from raschpy import _rcl


def _data(seed=3, N=600):
    """Nine items: Q1-Q3 and Q4-Q6 (max score 3) and Q7-Q9 (max score 2), thresholds shared within each trio."""
    rng = np.random.default_rng(seed)
    shapes = {0: np.array([-0.8, 0.0, 0.8]), 1: np.array([-0.3, -0.2, 0.5]), 2: np.array([-0.6, 0.6])}
    group = [0, 0, 0, 1, 1, 1, 2, 2, 2]
    loc = np.linspace(-1, 1, 9)
    th = rng.normal(0, 1.2, N)
    X = np.full((N, 9), np.nan)
    for i, g in enumerate(group):
        d = loc[i] + shapes[g]
        lp = np.c_[np.zeros(N), np.cumsum(th[:, None] - d[None, :], 1)]
        P = np.exp(lp - lp.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        X[:, i] = (P.cumsum(1) > rng.random((N, 1))).argmax(1)
    X[rng.random(X.shape) < 0.1] = np.nan
    names = [f"Q{i + 1}" for i in range(9)]
    return pd.DataFrame(X, columns=names), [3] * 6 + [2] * 3


GROUPS = {"A": ["Q1", "Q2", "Q3"], "B": ["Q4", "Q5", "Q6"], "C": ["Q7", "Q8", "Q9"]}


def _stacked(m):
    return np.concatenate([m.thresholds_uncentred.loc[n].dropna().to_numpy(float) for n in m.item_names])


def _fit(scale_groups, estimation=None, data=None, **kw):
    df, Ks = _data()
    if data is not None:
        df = data
    m = rp.PCM(df, max_score_vector=Ks, validate=data is None)
    m.calibrate(estimation=estimation, scale_groups=scale_groups, **kw)
    return m


@pytest.mark.parametrize("estimation", ["cp-full-rcl", "cml"])
def test_thresholds_tied_within_groups(estimation):
    m = _fit(GROUPS, estimation)
    assert m.ridge == 0.0
    assert m.scale_groups == GROUPS
    for g, items in GROUPS.items():
        t = m.thresholds.loc[items].to_numpy(float)
        assert np.nanmax(np.abs(t - t[0])) < 1e-9
        np.testing.assert_allclose(m.scale_group_thresholds.loc[g].dropna(), t[0][~np.isnan(t[0])])
    # 9 locations + shared patterns 2 + 2 + 1, less the common shift
    assert m._cml_free_parameters() == 13


def _group_smoothing(df, Ks, groups, constant=None, threshold_constant=None):
    """RSM's smoothing within each group, built independently of PCM._scale_group_smoothing."""
    names = list(df.columns)
    I = len(names)
    Ci, Ct = np.zeros((I, I)), np.zeros((I, I))
    for items in groups.values():
        ii = [names.index(n) for n in items]
        K = Ks[ii[0]]
        n_g = int(df[items].notna().any(axis=1).sum())
        c = rp.RSM._default_constant(n_g, len(ii), K) if constant is None else constant
        t = threshold_constant if threshold_constant is not None else (0.03 if constant is None else constant)
        for i in ii:
            for j in ii:
                Ci[i, j], Ct[i, j] = c / K, t
    return Ci, Ct


def test_rcl_matches_direct_fit():
    df, Ks = _data()
    m = _fit(GROUPS)
    A = rp.PCM._scale_group_design(list(df.columns), Ks, GROUPS)
    f = _rcl.fit_pcm(df.to_numpy(float), Ks, np.zeros(sum(Ks)), A=A, smooth=_group_smoothing(df, Ks, GROUPS))
    b = _stacked(m)
    np.testing.assert_allclose(b - b.mean(), f["b"] - f["b"].mean(), atol=1e-8)
    # constant=0: no smoothing
    m0 = _fit(GROUPS, constant=0)
    f0 = _rcl.fit_pcm(df.to_numpy(float), Ks, np.zeros(sum(Ks)), A=A)
    b0 = _stacked(m0)
    np.testing.assert_allclose(b0 - b0.mean(), f0["b"] - f0["b"].mean(), atol=1e-8)
    assert np.abs(b - b0).max() > 1e-4


def test_input_forms_agree():
    ref = _stacked(_fit(GROUPS))
    positions = {"A": range(0, 3), "B": slice(3, 6), "C": [range(6, 8), "Q9"]}
    series = pd.Series({n: g for g, items in GROUPS.items() for n in items})
    for sg in (positions, series):
        np.testing.assert_allclose(_stacked(_fit(sg)), ref, atol=1e-10)
    m = _fit("max_score")
    assert m.scale_groups == {"Max score 2": ["Q7", "Q8", "Q9"], "Max score 3": [f"Q{i}" for i in range(1, 7)]}


def test_ungrouped_items_stay_free():
    m = _fit({"A": ["Q1", "Q2", "Q3"]})
    t = m.thresholds.loc[["Q4", "Q5", "Q6"]].to_numpy(float)
    assert np.nanmax(np.abs(t - t[0])) > 1e-3
    assert m._cml_free_parameters() == 9 + 2 + 3 * 2 + 3 * 1 - 1


def test_no_groups_unchanged():
    df, Ks = _data()
    m = rp.PCM(df, max_score_vector=Ks)
    m.calibrate()
    assert m.scale_groups is None and m.scale_group_thresholds is None
    assert m.ridge > 0  # 'minimise_bias' as before


def test_no_ridge_when_every_item_is_grouped():
    for ridge in (None, "minimise_bias", 0.5):
        assert _fit(GROUPS, ridge=ridge).ridge == 0.0


@pytest.mark.parametrize("estimation", ["cp-full-rcl", "cml"])
def test_ridge_acts_on_ungrouped_items_only(estimation):
    """The ridge of a grouped fit is PCM's ridge for the items in no group (weight from their PAIR thresholds),
    with the groups unpenalised."""
    df, Ks = _data()
    groups = {"A": ["Q1", "Q2", "Q3"]}
    m = _fit(groups, estimation)
    pair = rp.PCM(df, max_score_vector=Ks)
    pair.calibrate(estimation="pair")
    b0 = np.concatenate([pair.thresholds_uncentred.loc[n].dropna().to_numpy(float) for n in df.columns])
    free = list(range(3, 9))
    pos = np.concatenate([np.arange(3 * i, 3 * i + 3) if i < 6 else np.arange(18 + 2 * (i - 6), 20 + 2 * (i - 6))
                          for i in free])
    Kf = [Ks[i] for i in free]
    rcl = estimation == "cp-full-rcl"
    kappa = m._resolve_ridge("minimise_bias", b0[pos], Kf, rcl=rcl)
    assert m.ridge == pytest.approx(kappa) and kappa > 0
    if rcl:
        Pb = np.zeros((24, 24))
        Pb[np.ix_(pos, pos)] = rp.PCM._ridge_penalty(Kf, kappa, group_widths=rp.PCM.RCL_RIDGE_GROUP_WIDTHS)
        A = rp.PCM._scale_group_design(list(df.columns), Ks, groups)
        f = _rcl.fit_pcm(df.to_numpy(float), Ks, b0, Pb, A=A, smooth=_group_smoothing(df, Ks, groups))
        b = _stacked(m)
        np.testing.assert_allclose(b - b.mean(), f["b"] - f["b"].mean(), atol=1e-7)
    # ridge=0 changes the ungrouped items' estimates only through the fit
    m0 = _fit(groups, estimation, ridge=0)
    assert m0.ridge == 0.0
    assert np.abs(_stacked(m) - _stacked(m0)).max() > 1e-4


def _rsm_data(seed, N, I, K, miss, drop_cat=None):
    rng = np.random.default_rng(seed)
    tau = np.sort(rng.normal(0, 1, K))
    tau -= tau.mean()
    loc = rng.uniform(-1.5, 1.5, I)
    th = rng.normal(0, 1.3, N)
    X = np.full((N, I), np.nan)
    for i in range(I):
        lp = np.c_[np.zeros(N), np.cumsum(th[:, None] - (loc[i] + tau)[None, :], 1)]
        P = np.exp(lp - lp.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        X[:, i] = (P.cumsum(1) > rng.random((N, 1))).argmax(1)
    X[rng.random(X.shape) < miss] = np.nan
    if drop_cat is not None:  # item 0 never uses category drop_cat (merged down)
        X[X[:, 0] == drop_cat, 0] = drop_cat - 1
    X[: max(2, N // 50)] = np.nan  # some persons with no responses
    X[N // 50 : N // 50 + 3] = K  # some extreme persons
    return pd.DataFrame(X, columns=[f"I{i}" for i in range(I)])


RSM_CASES = [
    (1, 40, 4, 2, 0.0, None), (2, 80, 6, 3, 0.3, None), (3, 300, 10, 4, 0.1, None), (4, 1500, 5, 5, 0.0, None),
    (5, 200, 20, 3, 0.5, None), (6, 500, 8, 4, 0.2, 2), (7, 120, 3, 6, 0.0, None), (8, 600, 12, 1, 0.2, None),
]


@pytest.mark.parametrize("case", RSM_CASES)
@pytest.mark.parametrize("kw", [{}, {"constant": 0.5}, {"constant": 0.5, "threshold_constant": 0.2},
                                {"constant": 0}])
def test_one_group_reproduces_rsm(case, kw):
    """One group of all items is RSM: the same estimates and sandwich SEs ('cp-full-rcl', every constant setting)."""
    df = _rsm_data(*case)
    K = case[3]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = rp.RSM(df, max_score=K, validate=False)
        r.calibrate(estimation="cp-full-rcl", **kw)
        r.std_errors()
        p = rp.PCM(df, max_score_vector=[K] * df.shape[1], validate=False)
        p.calibrate(estimation="cp-full-rcl", scale_groups="max_score", **kw)
        p.std_errors()
    ri, pi = np.asarray(r.items, float), np.asarray(p.items, float)
    # to RSM's stopping rule (Newton decrement below 1e-10; with a tighter one the two agree to 1e-12)
    np.testing.assert_allclose(pi - pi.mean(), ri - ri.mean(), atol=5e-6)
    np.testing.assert_allclose(p.scale_group_thresholds.iloc[0].dropna().to_numpy(float),
                               np.asarray(r.thresholds, float), atol=5e-6)
    np.testing.assert_allclose(np.asarray(p.item_se, float), np.asarray(r.item_se, float), rtol=1e-4)
    assert p.scale_group_constants.iloc[0].tolist() == pytest.approx([r.constant, r.threshold_constant])
    assert p.ridge == 0.0


@pytest.mark.parametrize("case", RSM_CASES[:6])
def test_one_group_reproduces_rsm_cml(case):
    df = _rsm_data(*case)
    K = case[3]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = rp.RSM(df, max_score=K, validate=False)
        r.calibrate(estimation="cml")
        p = rp.PCM(df, max_score_vector=[K] * df.shape[1], validate=False)
        p.calibrate(estimation="cml", scale_groups="max_score")
    ri, pi = np.asarray(r.items, float), np.asarray(p.items, float)
    np.testing.assert_allclose(pi - pi.mean(), ri - ri.mean(), atol=1e-6)
    np.testing.assert_allclose(p.scale_group_thresholds.iloc[0].dropna().to_numpy(float),
                               np.asarray(r.thresholds, float), atol=1e-6)


def test_group_constants_use_the_groups_own_persons():
    df, Ks = _data()
    df.loc[:299, ["Q7", "Q8", "Q9"]] = np.nan  # half the persons never see group C
    m = _fit(GROUPS, data=df)
    c = m.scale_group_constants
    assert list(c.index) == ["A", "B", "C"] and c.index.name == "Scale group"
    for g, items in GROUPS.items():
        n_g = int(df[items].notna().any(axis=1).sum())
        K = 3 if g != "C" else 2
        assert c.loc[g, "Item constant"] == pytest.approx(rp.RSM._default_constant(n_g, 3, K))
        assert c.loc[g, "Threshold constant"] == 0.03
    assert _fit(GROUPS, "cml").scale_group_constants is None


def test_threshold_constant_ignored_without_groups_warns():
    df, Ks = _data()
    m = rp.PCM(df, max_score_vector=Ks)
    with pytest.warns(UserWarning, match="threshold_constant applies to scale_groups"):
        m.calibrate(threshold_constant=0.1)
    with pytest.warns(UserWarning, match="threshold_constant applies to scale_groups"):
        _fit(GROUPS, "cml", threshold_constant=0.1)


def _unused(df, item, cat):
    df = df.copy()
    df.loc[df[item] == cat, item] = cat - 1
    return df


@pytest.mark.parametrize("estimation", ["cp-full-rcl", "cml"])
def test_ungrouped_item_with_unused_category_kept_for_the_ridge(estimation):
    df = _unused(_data()[0], "Q5", 2)  # Q4-Q6 ungrouped, Q5 never uses category 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = _fit({"A": ["Q1", "Q2", "Q3"]}, estimation, data=df)
    assert "Q5" in m.item_names and m.convergence["converged"]
    assert np.all(np.isfinite(m.thresholds.loc["Q5"].to_numpy(float)))
    assert m.no_data_parameters["Q5"]["thresholds"] == [2, 3]
    assert set(m.no_data_parameters) == {"Q5"}


def test_ungrouped_item_with_unused_category_dropped():
    df = _unused(_data()[0], "Q5", 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = _fit({"A": ["Q1", "Q2", "Q3"]}, unused_categories="drop", data=df)
        assert "Q5" not in m.item_names
        # the ridge cannot reach it: the only ungrouped item, so no other item or maximum score to pull towards
        m = _fit({"A": ["Q1", "Q2", "Q3", "Q4", "Q6"], "C": ["Q7", "Q8", "Q9"]}, data=df)
    assert "Q5" not in m.item_names
    assert "unused category 2" in m.convergence["dropped_items"]["Q5"]


@pytest.mark.parametrize(
    "bad, match",
    [
        ({"A": ["Q1", "Q7"]}, "mixes maximum scores"),
        ({"A": ["Q1", "Qx"]}, "not in the data"),
        ({"A": [1, 2]}, "Integers are read as item names"),
        ({"A": range(5, 12)}, "run past the items"),
        ({"A": ["Q1"], "B": ["Q1", "Q2"]}, "more than one group"),
        ({"A": ["Q1", "Q2", range(0, 2)]}, "more than once"),
        ({"A": []}, "has no items"),
        ({"A": {"Q1", "Q2"}}, "must be a list"),
        ("rsm", "must be 'max_score'"),
        (pd.Series({"Qx": "A"}), "not in the data"),
    ],
)
def test_validation_errors(bad, match):
    with pytest.raises(ValueError, match=match):
        _fit(bad)


def test_single_item_group_is_ungrouped():
    with pytest.warns(UserWarning, match="group\\(s\\) with one item"):
        m = _fit({"A": ["Q1"], "B": ["Q4", "Q5"]})
    assert m.scale_groups == {"B": ["Q4", "Q5"]}
    assert m.ridge > 0  # Q1 and the other ungrouped items get PCM's ridge
    with pytest.raises(ValueError, match="no scale group has more than one item"):
        _fit({"A": ["Q1"], "B": ["Q4"]})
    with pytest.raises(ValueError, match="no scale group has more than one item"):
        _fit(pd.Series({"Q1": "A", "Q4": "B", "Q7": "C"}))


@pytest.mark.parametrize("estimation", ["pair", "cpat-rcl"])
def test_other_estimators_refused(estimation):
    with pytest.raises(ValueError, match="needs estimation='cml' or 'cp-full-rcl'"):
        _fit(GROUPS, estimation)


def test_null_unused_categories_refused():
    with pytest.raises(ValueError, match="not available with scale_groups"):
        _fit(GROUPS, "cml", unused_categories="null")


@pytest.mark.parametrize("estimation", ["cp-full-rcl", "cml"])
def test_category_unused_by_whole_group_ridge(estimation):
    # a category no item in a group uses is handled by a width ridge, as in RSM; with ridge=0, CML raises (as RSM)
    df, Ks = _data()
    for q in ("Q1", "Q2", "Q3"):
        df.loc[df[q] == 2, q] = 1
    m = rp.PCM(df, max_score_vector=Ks, validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate(estimation=estimation, scale_groups=GROUPS)
    assert m.convergence["converged"] and np.isfinite(m.scale_group_thresholds.loc["A"].to_numpy(float)).all()
    if estimation == "cml":
        m = rp.PCM(df, max_score_vector=Ks, validate=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match="category 2"):
                m.calibrate(estimation="cml", ridge=0, scale_groups=GROUPS)


def test_one_group_unused_category_cml_equals_rsm():
    s = rp.RSM_Sim(no_of_items=8, no_of_persons=600, max_score=4, seed=5)
    d = s.responses.where(s.responses != 2, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = rp.RSM(d, max_score=4)
        r.calibrate(estimation="cml")
        p = rp.PCM(d, max_score_vector=[4] * 8)
        p.calibrate(estimation="cml", scale_groups={"All": list(d.columns)})
    np.testing.assert_allclose(p.scale_group_thresholds.loc["All"].to_numpy(float), r.thresholds.to_numpy(float),
                               atol=1e-6)
    np.testing.assert_allclose(p.items.reindex(r.items.index).to_numpy(float), r.items.to_numpy(float), atol=1e-6)


def test_category_unused_by_one_item_is_fine():
    df, Ks = _data()
    df.loc[df["Q1"] == 2, "Q1"] = 1  # Q2 and Q3 still use category 2
    m = rp.PCM(df, max_score_vector=Ks, validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate(scale_groups=GROUPS)
    assert "Q1" in m.item_names and m.convergence["converged"]


@pytest.mark.parametrize("estimation", ["cp-full-rcl", "cml"])
def test_standard_errors_and_downstream(estimation):
    m = _fit(GROUPS, estimation)
    m.std_errors()
    assert np.all(np.isfinite(m.item_se))
    m.fit_statistics()


def _chain_data(case, truth, seed=7, N=1500):
    """ms_chain_sim-style data: 'sameK' (two max-score-3 groups + a max-score-2 group) or 'mixed' (a max-score-3
    group, a max-score-2 group and 3 ungrouped max-score-3 items); truth 'ms', 'groups' or 'pcm'."""
    rng = np.random.default_rng(seed)
    if case == "sameK":
        Ks = [3] * 8 + [2] * 4
        groups = {"A": list(range(0, 4)), "B": list(range(4, 8)), "C": list(range(8, 12))}
    else:
        Ks = [3] * 5 + [2] * 4 + [3] * 3
        groups = {"A": list(range(0, 5)), "B": list(range(5, 9))}
    base = {K: np.sort(rng.normal(0, 0.9, K)) for K in (2, 3)}
    member = {i: g for g, v in groups.items() for i in v}
    pat = {}
    for u in list(groups) + [f"u{i}" for i in range(12) if i not in member]:
        K = Ks[groups[u][0]] if u in groups else Ks[int(u[1:])]
        w = base[K] - base[K].mean()
        if truth != "ms":
            dv = rng.normal(0, 0.6, K)
            w = w + dv - dv.mean()
        pat[u] = w
    th = rng.normal(0, 1.2, N)
    X = np.zeros((N, 12))
    for i, K in enumerate(Ks):
        w = pat[member.get(i, f"u{i}")].copy()
        if truth == "pcm":
            dv = rng.normal(0, 0.6, K)
            w = w + dv - dv.mean()
        d = rng.uniform(-1, 1) + w
        lp = np.c_[np.zeros(N), np.cumsum(th[:, None] - d[None, :], 1)]
        P = np.exp(lp - lp.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        X[:, i] = (P.cumsum(1) > rng.random((N, 1))).argmax(1)
    names = [f"I{i}" for i in range(12)]
    return pd.DataFrame(X, columns=names), Ks, {g: [names[i] for i in v] for g, v in groups.items()}


@pytest.mark.parametrize("estimation", ["cp-full-rcl", "cml"])
@pytest.mark.parametrize("kw", [{}, {"test": "LR"}, {"test": "BIC"}, {"test": "LR", "delta": 0},
                                {"delta_measure": "overall"}, {"min_effect": 0.05},
                                {"test": "LR", "sampling": "power", "delta": 0.3},
                                {"test": "LR", "sampling": 200, "n_subsamples": 3, "seed": 2}])
def test_model_selection_one_group_is_rsm_vs_pcm(estimation, kw):
    """One group of all items: the chain is RSM within PCM, with model_selection()'s results on the PCM object (the
    per-unit close-fit test over the one group aside, which RSM's makes per item)."""
    df = _rsm_data(3, 600, 10, 4, 0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = rp.PCM(df, max_score_vector=[4] * 10, validate=False)
        a.calibrate(estimation=estimation)
        a.model_selection(**kw)
        g = rp.PCM(df, max_score_vector=[4] * 10, validate=False)
        g.calibrate(estimation=estimation, scale_groups="max_score")
        g.model_selection(**kw)
    t = a.model_comparison_rsm_pcm_test
    sa = getattr(a, f"model_comparison_rsm_pcm_{t.lower()}_summary")
    sg = getattr(g, f"model_comparison_groups_pcm_{t.lower()}_summary")
    keep_a = [k for k in sa.index if "per item" not in k and k != "Preferred"]
    keep_g = [k for k in sg.index if "per group" not in k and k != "Preferred"]
    assert keep_a == keep_g
    np.testing.assert_allclose(pd.to_numeric(sg[keep_g], errors="coerce").to_numpy(float),
                               pd.to_numeric(sa[keep_a], errors="coerce").to_numpy(float), rtol=1e-5, atol=1e-6)
    assert sa["Preferred"] == sg["Preferred"] == g.model_selection_preferred
    assert list(g.model_selection_chain.index) == ["model_comparison_groups_pcm"]


@pytest.mark.parametrize("case, truth, expect", [("sameK", "groups", "Groups"), ("sameK", "ms", "RSM"),
                                                  ("mixed", "groups", "Groups"), ("mixed", "ms", "Max-score groups"),
                                                  ("sameK", "pcm", "PCM")])
def test_model_selection_chain_chooses(case, truth, expect):
    df, Ks, sg = _chain_data(case, truth)
    m = rp.PCM(df, max_score_vector=Ks, validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate(scale_groups=sg)
        m.model_selection()
    if case == "sameK" and truth == "ms":
        expect = "Max-score groups"  # mixed maximum scores: no RSM
    assert m.model_selection_preferred == expect
    assert list(m.model_selection_chain.index) == ["model_comparison_groups_pcm", "model_comparison_maxscore_groups"]


def test_model_selection_units_and_df():
    df, Ks, sg = _chain_data("mixed", "groups")
    m = rp.PCM(df, max_score_vector=Ks, validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate(scale_groups=sg)
        m.model_selection(test="LR", delta=0.1)
    u1 = m.model_comparison_groups_pcm_unit_close_fit
    assert list(u1.index) == ["A", "B"] and list(u1["df"]) == [(5 - 1) * 2, (4 - 1) * 1]
    u2 = m.model_comparison_maxscore_groups_unit_close_fit
    # max score 3: group A and the 3 ungrouped items, 4 patterns; max score 2: one group, nothing tested
    assert list(u2.index) == ["Max score 3"] and list(u2["df"]) == [(4 - 1) * 2]
    assert m.model_comparison_groups_pcm_df == 8 + 3
    assert m.model_comparison_maxscore_groups_df == 6


def test_model_selection_no_second_step_when_grouping_is_by_max_score():
    df, Ks, sg = _chain_data("mixed", "ms")
    m = rp.PCM(df, max_score_vector=Ks, validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate(scale_groups="max_score")
        m.model_selection()
    assert list(m.model_selection_chain.index) == ["model_comparison_groups_pcm"]
    assert getattr(m, "model_comparison_maxscore_groups_test", None) is None



def test_refit_keeps_groups():
    m = _fit(GROUPS)
    assert m._calibration_kw()["scale_groups"] == GROUPS
    sub = rp.PCM(_data()[0][["Q1", "Q2", "Q4", "Q5"]], max_score_vector=[3] * 4)
    sub.calibrate(**m._calibration_kw())
    assert sub.scale_groups == {"A": ["Q1", "Q2"], "B": ["Q4", "Q5"]}


@pytest.mark.parametrize("estimation", ["cp-full-rcl", "cml"])
def test_threshold_stats_one_row_per_group(estimation):
    m = _fit({"A": ["Q1", "Q2", "Q3"], "C": ["Q7", "Q8", "Q9"]}, estimation)
    t = m.threshold_stats_df(full=True)
    assert t.index.names == ["Scale group", "Threshold"]
    assert list(dict.fromkeys(t.index.get_level_values(0))) == ["A", "Q4", "Q5", "Q6", "C"]
    assert len(t) == 3 + 3 * 3 + 2
    np.testing.assert_allclose(t.loc["A", "Estimate"], m.scale_group_thresholds.loc["A"].dropna(), atol=1e-3)
    # the uncentred table stays per item
    u = m.threshold_stats_uncentred
    assert u.index.names == ["Scale group", "Item", "Threshold"] and len(u) == 24
    assert list(u.loc["A"].index.get_level_values(0).unique()) == ["Q1", "Q2", "Q3"]
    # an item in no group: its pooled fit statistics are its own
    for c in ["Infit MS", "Outfit MS", "Infit Z", "Outfit Z", "Discrim", "PM corr", "Exp PM corr"]:
        np.testing.assert_allclose(t.loc["Q4", c].to_numpy(float), u.loc[("Q4", "Q4"), c].to_numpy(float), atol=1e-3)


def test_threshold_stats_bootstrap_interval():
    m = _fit(GROUPS)
    m.std_errors(se_method="bootstrap", no_of_samples=30, interval=0.9, seed=1)
    t = m.threshold_stats_df(interval=0.9)
    assert (t["5.0%"] < t["Estimate"]).all() and (t["Estimate"] < t["95.0%"]).all()


def test_group_name_clashing_with_item_refused():
    with pytest.raises(ValueError, match="also names of items outside the group"):
        _fit({"Q4": ["Q1", "Q2", "Q3"]})


@pytest.mark.parametrize("estimation", ["cp-full-rcl", "cml", "pair"])
def test_pcm_centred_threshold_se_is_of_centred_values(estimation):
    """v2.1.0 fix: the centred threshold table reports the SEs of the centred thresholds (L V L'), not the
    uncentred ones."""
    df, Ks = _data()
    m = rp.PCM(df, max_score_vector=Ks)
    m.calibrate(estimation=estimation)
    m.std_errors(interval=0.95)
    t = m.threshold_stats_df(interval=0.95)
    for item in ["Q1", "Q7"]:
        K = int(m.max_score_vector[item])
        V = m.se_covariance.loc[item, item].to_numpy(float)
        L = np.eye(K) - 1.0 / K
        se = np.sqrt(np.diag(L @ V @ L.T))
        np.testing.assert_allclose(t.loc[item, "SE"].to_numpy(float), se, atol=1e-3)
        est = t.loc[item, "Estimate"].to_numpy(float)
        np.testing.assert_allclose(t.loc[item, "97.5%"].to_numpy(float) - est, est - t.loc[item, "2.5%"].to_numpy(float),
                                   atol=2e-3)
    # the uncentred table keeps the uncentred SEs
    np.testing.assert_allclose(m.threshold_stats_uncentred.loc["Q1", "SE"].to_numpy(float),
                               np.sqrt(np.diag(m.se_covariance.loc["Q1", "Q1"].to_numpy(float))), atol=1e-3)


def test_pcm_centred_threshold_se_bootstrap():
    df, Ks = _data()
    m = rp.PCM(df, max_score_vector=Ks)
    m.calibrate()
    m.std_errors(se_method="bootstrap", no_of_samples=30, seed=2)
    t = m.threshold_stats_df()
    d = m.threshold_bootstrap["Q1"].to_numpy(float)
    d = d - d.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(t.loc["Q1", "SE"].to_numpy(float), d.std(axis=0), atol=1e-3)


def test_thin_distance_pulled_and_warned_as_in_rsm():
    df = _rsm_data(*RSM_CASES[6])  # 3 items, K = 6, N = 120: thin distances
    with pytest.warns(UserWarning, match="scale_groups: the distance"):
        p = rp.PCM(df, max_score_vector=[6] * 3, validate=False)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="^(?!scale_groups: the distance)")
            p.calibrate(scale_groups="max_score")


@pytest.mark.parametrize("se_method", ["analytic", "bootstrap"])
def test_category_stats_one_block_per_group(se_method):
    m = _fit({"A": ["Q1", "Q2", "Q3"], "C": ["Q7", "Q8", "Q9"]})
    kw = dict(se_method="bootstrap", no_of_samples=30, seed=1) if se_method == "bootstrap" else {}
    m.std_errors(interval=0.95, **kw)
    t = m.category_stats_df(interval=0.95)
    assert t.index.names == ["Scale group", "Category"]
    assert list(dict.fromkeys(t.index.get_level_values(0))) == ["A", "Q4", "Q5", "Q6", "C"]
    assert len(t) == 2 + 3 * 2 + 1
    # the group's rows are its items' (identical) widths, SEs and Prop disordered
    for g, items, K in (("A", ["Q1", "Q2", "Q3"], 3), ("C", ["Q7", "Q8", "Q9"], 2)):
        for n in items:
            np.testing.assert_allclose(np.diff(m.thresholds.loc[n].dropna().to_numpy(float)),
                                       t.loc[g, "Estimate"].to_numpy(float), atol=1e-3)
            np.testing.assert_allclose(np.asarray(m.cat_width_se[n], float), t.loc[g, "SE"].to_numpy(float), atol=1e-3)


def test_category_stats_one_group_matches_rsm_and_no_groups_matches_pcm():
    df = _rsm_data(*RSM_CASES[2])  # 10 items, K = 4
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = rp.RSM(df, max_score=4, validate=False)
        r.calibrate()
        r.std_errors(interval=0.9)
        p = rp.PCM(df, max_score_vector=[4] * 10, validate=False)
        p.calibrate(scale_groups="max_score")
        p.std_errors(interval=0.9)
    tr, tp = r.category_stats_df(interval=0.9), p.category_stats_df(interval=0.9)
    assert list(tp.index) == [("Max score 4", k) for k in (1, 2, 3)]
    np.testing.assert_allclose(tp.to_numpy(float), tr.to_numpy(float), atol=2e-3)
    df, Ks = _data()
    a = rp.PCM(df, max_score_vector=Ks)
    a.calibrate()
    a.std_errors()
    ta = a.category_stats_df()
    assert ta.index.names == [None, None] and len(ta) == 6 * 2 + 3


def test_test_stats_thresholds_column():
    """Threshold separation covers item-specific thresholds only: the items in no group; none when every item is
    grouped (as RSM, whose table has no Thresholds column); unchanged without groups."""
    df, Ks = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = _fit(GROUPS)
        t = m.test_stats_df()
        assert list(t.columns) == ["Items", "Persons"] and m.isi_thresholds is None
        m = _fit({"A": ["Q1", "Q2", "Q3"], "C": ["Q7", "Q8", "Q9"]})
        t = m.test_stats_df()
    free = ["Q4", "Q5", "Q6"]
    thr = np.concatenate([m.thresholds_uncentred.loc[n].dropna().to_numpy(float) for n in free])
    se = np.concatenate([np.asarray(m.threshold_se[n], float) for n in free])
    isi = (thr.var() / (se ** 2).mean() - 1) ** 0.5
    assert list(t.columns) == ["Items", "Thresholds", "Persons"]
    assert t.loc["Mean", "Thresholds"] == pytest.approx(thr.mean(), abs=1e-3)
    assert t.loc["Separation ratio", "Thresholds"] == pytest.approx(isi, abs=1e-3)
    # one group = RSM's table
    df = _rsm_data(*RSM_CASES[2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = rp.RSM(df, max_score=4, validate=False)
        r.calibrate()
        tr = r.test_stats_df()
        p = rp.PCM(df, max_score_vector=[4] * 10, validate=False)
        p.calibrate(scale_groups="max_score")
        tp = p.test_stats_df()
    assert list(tp.columns) == list(tr.columns)
    np.testing.assert_allclose(tp.loc[["Mean", "SD"], "Items"].to_numpy(float),
                               tr.loc[["Mean", "SD"], "Items"].to_numpy(float), atol=2e-3)


@pytest.mark.parametrize("estimation", ["cml", "cp-full-rcl"])
@pytest.mark.parametrize("groups, df", [(GROUPS, 13), ({"A": ["Q1", "Q2", "Q3"]}, 19)])
def test_global_fit_grouped(estimation, groups, df):
    """global_fit() on a grouped fit: the groups are refitted with the scale groups, df = the grouped free
    parameters (item locations + shared patterns + ungrouped items' patterns - 1)."""
    m = _fit(groups, estimation)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w = m.global_fit(method="wald", split="random", seed=3)
        a = m.global_fit(method="andersen", split="random", seed=3, p_method="chi2")
    assert w["df"] == df and a["df"] == df
    assert 0 <= w["p-value"] <= 1 and 0 <= a["p-value"] <= 1
    for g in m.global_fit_groups.values():
        assert g.scale_groups == groups


def test_composite_layout_uses_the_grouped_design():
    m = _fit(GROUPS)
    Ks, Bm, _ = m._composite_layout(list(m.item_names))
    A = m._scale_group_A
    # the same column space
    np.testing.assert_allclose(Bm @ np.linalg.lstsq(Bm, A, rcond=None)[0], A, atol=1e-10)
    assert Bm.shape[1] == A.shape[1] == 13


def test_andersen_lr_test_alias_on_grouped_fit():
    df, Ks = _data()
    exo = pd.DataFrame({"g": np.where(np.arange(len(df)) % 2, "a", "b")}, index=df.index)
    m = rp.PCM(df, max_score_vector=Ks, exogenous=exo)
    m.calibrate(estimation="cml", scale_groups=GROUPS)
    with pytest.warns(FutureWarning, match="global_fit"):
        r = m.andersen_lr_test(split_by="exogenous", covariate="g")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = m.global_fit(method="andersen", split="exogenous", covariate="g")
    assert r["statistic"] == pytest.approx(g["statistic"]) and r["df"] == g["df"] == 13


def test_martin_lof_one_group_reproduces_rsm():
    """global_fit(method='martin-lof') on a grouped fit: each item subset refits the groups (a group split across
    the subsets gets its pattern in each, as RSM's thresholds); one group of all items gives RSM's test."""
    df = _rsm_data(*RSM_CASES[2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = rp.RSM(df, max_score=4, validate=False)
        r.calibrate(estimation="cml")
        p = rp.PCM(df, max_score_vector=[4] * 10, validate=False)
        p.calibrate(estimation="cml", scale_groups="max_score")
        a, b = r.global_fit(method="martin-lof"), p.global_fit(method="martin-lof")
        c = _fit({"A": ["Q1", "Q2", "Q3"]}, "cml").global_fit(method="martin-lof")
    assert b["statistic"] == pytest.approx(a["statistic"], rel=1e-8) and b["df"] == a["df"]
    assert np.isfinite(c["statistic"]) and c["df"] > 0


def test_fixed_anchors_one_group_reproduces_rsm():
    """calibrate_anchor(fix_anchors=True) on a grouped CML fit: one group of all items gives RSM's fit."""
    df = _rsm_data(*RSM_CASES[2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = rp.RSM(df, max_score=4, validate=False)
        r.calibrate(estimation="cml")
        p = rp.PCM(df, max_score_vector=[4] * 10, validate=False)
        p.calibrate(estimation="cml", scale_groups="max_score")
        anchors = pd.Series(np.asarray(r.items, float)[:6] * 1.1 + 0.3, index=r.item_names[:6])
        r.calibrate_anchor(anchors, plot=False, selection_method="none")
        p.calibrate_anchor(anchors, plot=False, selection_method="none")
    np.testing.assert_allclose(p.anchor_items.to_numpy(float), r.anchor_items.to_numpy(float), atol=1e-8)
    np.testing.assert_allclose(p.anchor_cml.item_se.to_numpy(float), r.anchor_cml.item_se.to_numpy(float), atol=1e-8)
    assert p.anchor_cml.log_likelihood == pytest.approx(r.anchor_cml.log_likelihood)


def test_fixed_anchors_grouped_keep_groups_tied():
    m = _fit(GROUPS, "cml")
    a = pd.Series(np.asarray(m.items, float)[[0, 3, 6]] + 0.5, index=["Q1", "Q4", "Q7"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate_anchor(a, plot=False, selection_method="none", min_anchors=2)
    th = m.anchor_cml.thresholds
    c = th.sub(th.mean(axis=1), axis=0)
    for items in GROUPS.values():
        t = c.loc[items].to_numpy(float)
        assert np.nanmax(np.abs(t - t[0])) < 1e-9
    np.testing.assert_allclose(m.anchor_items[a.index].to_numpy(float), a.to_numpy(float), atol=1e-12)
    # a mixed design: ungrouped items keep their own patterns
    m = _fit({"A": ["Q1", "Q2", "Q3"]}, "cml")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate_anchor(a, plot=False, selection_method="none", min_anchors=2)
    assert m.anchor_cml.convergence["converged"]


def test_calibrate_anchor_translation_and_recalibration_keep_groups():
    m = _fit({"A": ["Q1", "Q2", "Q3"]})
    a = pd.Series([0.2, -0.1, 0.4], index=["Q1", "Q4", "Q7"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate_anchor(a, plot=False, selection_method="none", min_anchors=2, calibrate=True, fix_anchors=False)
    assert m.scale_groups == {"A": ["Q1", "Q2", "Q3"]} and m.anchor_cml is None and m.anchor_rcl is None
    shift = (m.anchor_items - m.items).drop(a.index).to_numpy(float)  # anchors keep their values (overwrite 'none')
    np.testing.assert_allclose(shift, shift[0])
    np.testing.assert_allclose(m.anchor_items[a.index].to_numpy(float), a.to_numpy(float))


@pytest.mark.parametrize("estimation", ["cml", "cp-full-rcl"])
def test_anchor_threshold_test_grouped(estimation):
    m = _fit(GROUPS, estimation)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.std_errors()
        a = pd.Series(np.asarray(m.items, float)[[0, 1, 3, 6]], index=["Q1", "Q2", "Q4", "Q7"])
        m.calibrate_anchor(a, plot=False, selection_method="none", min_anchors=2,
                           anchor_thresholds={"Q1": [-0.8, 0, 0.8], "Q2": [-0.8, 0, 0.8], "Q7": [-0.6, 0.6]})
    # Q1 and Q2 share their widths: the aggregate test has 2 + 1 df
    assert m.anchor_threshold_test_aggregate["df"] == 3
    assert m.anchor_threshold_test.loc["Q1", "W"] == pytest.approx(m.anchor_threshold_test.loc["Q2", "W"])


def _cols(a, b):
    return [c for c in a.columns if c in b.columns and pd.api.types.is_numeric_dtype(a[c])
            and not pd.api.types.is_bool_dtype(a[c])]


@pytest.mark.parametrize("estimation, tol", [("cp-full-rcl", 2e-6), ("cml", 1e-7)])
def test_dif_one_group_reproduces_rsm(estimation, tol):
    """dif_test() on one group of all items: RSM's dif_table (Wald and LR), threshold-DIF table and omnibus test."""
    df = _rsm_data(3, 600, 10, 4, 0.1)
    rng = np.random.default_rng(5)
    exo = pd.DataFrame({"g": rng.choice(["a", "b", "c"], len(df))}, index=df.index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = rp.RSM(df, max_score=4, validate=False, exogenous=exo)
        r.calibrate(estimation=estimation)
        p = rp.PCM(df, max_score_vector=[4] * 10, validate=False, exogenous=exo)
        p.calibrate(estimation=estimation, scale_groups="max_score")
        for m in (r, p):
            m.dif_test("g", test="both", category=True, seed=1)
    a, b = r.dif_table, p.dif_table
    for c in _cols(a, b):
        np.testing.assert_allclose(b[c].to_numpy(float), a[c].to_numpy(float), atol=tol * 100, rtol=tol)
    assert (a["Flagged"].to_numpy() == b["Flagged"].to_numpy()).all()
    assert list(b.index.get_level_values("Item")) == list(a.index)
    ta, tb = r.dcf_table, p.dcf_table
    assert tb.index.names == ["Scale group", "Category"]
    assert list(tb.index.get_level_values(1)) == list(ta["Category"])
    for c in _cols(ta, tb):
        np.testing.assert_allclose(tb[c].to_numpy(float), ta[c].to_numpy(float), atol=tol * 100, rtol=tol)
    oa, ob = r.dif_omnibus_table, p.dif_omnibus_table
    np.testing.assert_allclose(ob["LR"].to_numpy(float), oa["LR"].to_numpy(float), rtol=tol * 10)
    assert (ob["df"] == oa["df"]).all()


@pytest.mark.parametrize("estimation", ["cp-full-rcl", "cml"])
@pytest.mark.parametrize("groups, full_df, blocks", [
    (GROUPS, 8 + 2 + 2 + 1, ["A", "B", "C"]),
    ({"A": ["Q1", "Q2", "Q3"]}, 8 + 2 + 3 * 2 + 3 * 1, ["A", "Q4", "Q5", "Q6", "Q7", "Q8", "Q9"]),
])
def test_dif_grouped_blocks_and_omnibus_df(estimation, groups, full_df, blocks):
    df, Ks = _data()
    exo = pd.DataFrame({"g": np.where(np.arange(len(df)) % 2, "a", "b")}, index=df.index)
    for scope, expect in (("item", 8), ("full", full_df)):
        m = rp.PCM(df, max_score_vector=Ks, exogenous=exo)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.calibrate(estimation=estimation, scale_groups=groups)
            m.dif_test("g", omnibus_scope=scope)
        assert int(m.dif_omnibus_table["df"].iloc[0]) == expect
        assert list(dict.fromkeys(m.dcf_table.index.get_level_values(0))) == blocks
        assert len(m.dif_table) == 9
        for g in m.dif_focal_models.values():
            assert g.scale_groups == groups


def test_dif_size_adjust_grouped_runs():
    df, Ks = _data()
    exo = pd.DataFrame({"g": np.where(np.arange(len(df)) % 2, "a", "b")}, index=df.index)
    m = rp.PCM(df, max_score_vector=Ks, exogenous=exo)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate(scale_groups={"A": ["Q1", "Q2", "Q3"]})
        m.dif_test("g", size_adjust=True)
    assert np.isfinite(m.dcf_table["SE"]).all()


def test_item_and_dif_tables_have_scale_group_level():
    df, Ks = _data()
    exo = pd.DataFrame({"g": np.where(np.arange(len(df)) % 2, "a", "b")}, index=df.index)
    m = rp.PCM(df, max_score_vector=Ks, exogenous=exo)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate(scale_groups={"A": ["Q1", "Q2", "Q3"]})
        it = m.item_stats_df()
        m.dif_test("g")
    expect = [("A", "Q1"), ("A", "Q2"), ("A", "Q3")] + [(f"Q{i}", f"Q{i}") for i in range(4, 10)]
    for t in (it, m.dif_table):
        assert t.index.names == ["Scale group", "Item"] and list(t.index) == expect
    # without groups: the item index as before
    a = rp.PCM(df, max_score_vector=Ks)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a.calibrate()
    assert a.item_stats_df().index.nlevels == 1
