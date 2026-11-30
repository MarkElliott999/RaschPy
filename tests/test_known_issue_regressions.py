"""
Regression tests for specific known issues that already bit RaschPy in
production once — see RaschPy_remediation_plan.docx item 2. Each test
guards one concrete, previously-real failure mode, so it can't silently
regress the way it already has at least once:

- #19/#32: MFRM row-order corruption (fixed, then silently reverted by
  an unrelated refactor commit and shipped in a released version,
  before being caught and re-fixed).
- #29: mfrm.py called scipy.stats.chi2/norm in several places without
  ever importing them -- those call paths raised a bare NameError the
  moment they actually ran, and nothing in the existing suite exercised
  them, so this had shipped undetected.
- #11: MFRM ICC/CRC/threshold-CC observed-overlay alignment in the
  non-anchor case -- investigated as a suspected regression, found NOT
  to be one (the curve-averaging mechanism was intact); guarded here so
  a real future regression in that mechanism is actually caught.
- #27/#36: model='mixed' support in fit_statistics()/rater_stats_df().
  #27 (crash) is fixed; #36 (rater_stats_df's table is missing its
  per-rater columns) is not, so that half is captured as a strict
  xfail that will loudly demand attention once it's fixed.

Uses raschpy's own simulation classes with an explicit seed= for
reproducibility -- see raschpy_architecture notes: np.random.seed()
has no effect on *_Sim output, only each sim's own seed= argument does.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import raschpy as rp
from raschpy.simulation import MFRM_Sim_Global


def _make_mfrm(no_of_items=6, no_of_persons=250, no_of_raters=6,
                max_score=3, facet_range=2.0, seed=42):
    sim = MFRM_Sim_Global(
        no_of_items=no_of_items,
        no_of_persons=no_of_persons,
        no_of_facet_elements=no_of_raters,
        max_score=max_score,
        facet_range=facet_range,
        seed=seed,
    )
    return sim, rp.MFRM(sim.responses, max_score=max_score)


# ---------------------------------------------------------------------------
# #19 / #32 -- MFRM row-order corruption
# ---------------------------------------------------------------------------

def test_shuffled_rater_block_does_not_collapse_global_effect_spread():
    """
    Guards known-issues #19/#32.

    item_diffs() / _estimate_raters_*() read self.responses.values via a
    raw positional reshape(no_of_facet_elements, no_of_persons, -1) --
    only correct if every facet_element's block is laid out in identical
    person order. MFRM.__init__ must canonicalise this itself
    (reindex each facet_element's block to self.person_names) since
    nothing else guarantees it; a caller handing in a boolean-filtered,
    resampled, or otherwise reordered subset would otherwise silently
    collapse estimated rater global effects toward zero while item estimates
    stayed fine (item_diffs never needs cross-block alignment, so it was
    accidentally immune -- which is exactly why this bug went unnoticed
    for as long as it did).

    This fix already shipped once, was then silently reverted by an
    unrelated large refactor commit, and shipped that way in a released
    version before being caught a second time -- so this test exists to
    make a third occurrence structurally impossible to miss.
    """
    sim, _ = _make_mfrm()
    responses = sim.responses

    # Reorder one rater's rows into a different person order than every
    # other rater -- the exact shape of input the canonical-grid fix
    # guards against (e.g. what a boolean-filtered or resampled subset
    # could look like before MFRM.__init__ gets a chance to fix it up).
    r0 = sim.rater_names[0]
    shuffled_block = responses.loc[r0].sample(frac=1, random_state=1)
    other_blocks = {r: responses.xs(r) for r in sim.rater_names[1:]}
    reordered = pd.concat({r0: shuffled_block, **other_blocks})

    m = rp.MFRM(reordered, max_score=3)
    m.calibrate(model="global")

    true_spread = sim.facet_effects.max() - sim.facet_effects.min()
    est_spread = m.facet_effects_global.max() - m.facet_effects_global.min()

    # Pre-fix symptom (documented in known-issues #19): a true spread of
    # ~1-2 logits collapsed to an estimated ~0.1-0.2 logits. Recovery
    # need not be exact -- just nowhere near that collapse.
    assert est_spread > 0.5 * true_spread, (
        f"rater global effect spread collapsed under a reordered rater block: "
        f"true={true_spread:.3f}, estimated={est_spread:.3f} -- this is "
        f"the #19/#32 row-order corruption symptom"
    )


# ---------------------------------------------------------------------------
# #29 -- missing scipy.stats imports (chi2 / norm)
# ---------------------------------------------------------------------------

def test_check_anchor_homogeneity_runs_without_nameerror():
    """
    Guards known-issues #29.

    check_anchor_homogeneity()'s 'cochran' path calls chi2.sf/norm.cdf,
    which were never imported anywhere in mfrm.py -- this call path
    raised a bare NameError the instant it actually ran, undetected
    because nothing in the pre-existing suite exercised it (confirmed
    at the time: grepping tests/*.py for check_anchor_homogeneity
    returned nothing).
    """
    sim, m = _make_mfrm(no_of_raters=6, seed=11)
    anchors = sim.rater_names[:3]

    m.check_anchor_homogeneity(
        model="global", anchors=anchors, rater_homogeneity_test="cochran", no_of_samples=50, seed=1,
    )

    # anchor_homogeneity_test is the single Cochran's Q summary (Q, df, p,
    # Flagged, ...) for this anchor set -- checking it holds real,
    # finite values (not NaN, and no exception on the way here) is what
    # actually demonstrates chi2.sf/norm.cdf ran successfully.
    summary = m.anchor_homogeneity_test
    assert summary is not None
    for field in ("Q", "df", "p", "Flagged"):
        assert field in summary.index
    assert pd.notna(summary["Q"])
    assert pd.notna(summary["p"])

    # anchor_homogeneity_per_rater is the per-rater breakdown (sequential
    # exclusion), one row per originally-supplied anchor rater.
    assert len(m.anchor_homogeneity_per_rater) == len(anchors)


def test_per_rater_model_selection_lr_runs_without_nameerror():
    """
    Guards known-issues #29's other affected call path:
    per_rater_model_selection(test='LR') also calls chi2.sf and hit the
    same missing-import NameError.
    """
    sim, m = _make_mfrm(no_of_raters=5, seed=12)

    m.per_rater_model_selection(test="LR", estimation="pair-cpat")  # the LR ladder is the derived (pair-cpat) path

    assert m.rater_models is not None
    assert set(m.rater_models.index) == set(sim.rater_names)


# ---------------------------------------------------------------------------
# check_anchor_homogeneity -- bistretch per-component breakdown
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("test", ["cochran", "robust"])
def test_check_anchor_homogeneity_bistretch_per_component(test):
    """
    check_anchor_homogeneity(model='bistretch') passed validation and ran
    the omnibus test, but its component list had no 'bistretch' case and
    fell through to an empty list -- so anchor_homogeneity_per_component
    was silently None even with per_component=True. bistretch's full
    vector has the same (rater, item) x threshold layout as bivector, so
    it should get the same one-row-per-(item, threshold)-cell breakdown.
    """
    sim, m = _make_mfrm(no_of_raters=5, seed=14)
    anchors = sim.rater_names[:4]

    m.check_anchor_homogeneity(
        model="bistretch", anchors=anchors, rater_homogeneity_test=test,
        per_component=True, no_of_samples=50, seed=1,
    )

    comp = m.anchor_homogeneity_per_component
    assert comp is not None
    assert len(comp) == len(m.item_names) * m.max_score


# ---------------------------------------------------------------------------
# #11 -- ICC/CRC/threshold-CC curve-averaging in the non-anchor case
# ---------------------------------------------------------------------------

def test_mean_facet_effects_averages_across_real_raters():
    """
    Guards known-issues #11.

    Investigated as a suspected regression (curves drawn against a
    dummy rater with global effect zero instead of the mean of real raters) and
    found NOT to be one: icc/crcs/threshold_ccs's facet_element=None
    case draws the theoretical curve via _mean_facet_effects(), which
    sets the requested key to the mean across every other real rater --
    never a dummy zero global effect. This test pins that mechanism down
    directly so a *real* future regression here is actually caught,
    unlike the first (false-alarm) investigation.
    """
    sim, m = _make_mfrm(no_of_raters=5, seed=13)
    m.calibrate(model="global")

    placeholder = sim.rater_names[0]
    result = m._mean_facet_effects("global", m.facet_effects_global, placeholder)

    assert result[placeholder] == pytest.approx(m.facet_effects_global.mean())


def test_icc_crcs_threshold_ccs_no_facet_element_do_not_crash():
    """
    Companion smoke check for #11: the actual plotting entry points run
    cleanly with facet_element=None (the non-anchor, averaged-curve
    case), across all three curve types.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sim, m = _make_mfrm(no_of_raters=4, seed=14)
    m.calibrate(model="global")
    m.fit_statistics(model="global")
    item0 = sim.item_names[0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.icc(items=item0, model="global", facet_element=None, obs=True)
        plt.close("all")
        m.crcs(item=item0, model="global", facet_element=None)
        plt.close("all")
        m.threshold_ccs(item=item0, model="global", facet_element=None)
        plt.close("all")


# ---------------------------------------------------------------------------
# #27 / #36 -- model='mixed' support
# ---------------------------------------------------------------------------

def test_fit_statistics_mixed_does_not_crash():
    """
    Guards known-issues #27 (fixed): fit_statistics(model='mixed') used
    to crash immediately -- 'mixed' wasn't wired into std_errors()'s
    bootstrap loop, _cat_probs_mfrm(), or _diff_df_dict(). Also
    confirms the lazy-calibration path (auto-running
    per_rater_model_selection() when no rater_models assignment exists
    yet) still works, matching every other model's lazy-calibrate
    convention.
    """
    _, m = _make_mfrm(no_of_raters=5, seed=15)
    m.fit_statistics(model="mixed")
    assert hasattr(m, "rater_models")


def test_rater_stats_df_mixed_has_per_rater_columns():
    """
    Guards known-issues #36 (fixed, remediation-plan item 4, 2026-09-16):
    rater_stats_df(model='mixed') used to run cleanly but silently return
    only the 'Overall statistics' fit block -- no per-rater Estimate/SE
    columns for any item/threshold, and no indication of which
    parameterisation each rater was assigned. Fixed by adding a 'mixed'
    branch mirroring matrix's marginal=False (full cell table) path,
    plus a 'Rater model' column from self.rater_models. This was
    previously a strict xfail (by design, so it would start failing the
    moment the fix landed, forcing this exact update) -- now a real
    assertion.
    """
    sim, m = _make_mfrm(no_of_raters=5, seed=16)
    m.rater_stats_df(model="mixed")

    groups = set(m.rater_stats_mixed.columns.get_level_values(0))
    assert groups != {"Overall statistics"}, (
        "rater_stats_mixed only has the Overall statistics block -- "
        "per-rater Estimate/SE/Model columns are missing again (#36)"
    )
    assert "Rater model" in groups
    assert m.rater_stats_mixed.shape[0] == len(sim.rater_names)
    # Estimate/SE columns should be numeric, not tainted to object dtype
    # by the string-valued Rater model column sharing the same table.
    item0 = sim.item_names[0]
    assert m.rater_stats_mixed[(f"{item0}, Threshold 1", "Estimate")].dtype == float


def test_rater_stats_df_mixed_warns_only_for_explicit_marginal():
    """'mixed' has no marginal table: the default call returns the full table without a warning;
    marginal=True still warns, and 'matrix' keeps its marginal table by default."""
    _, m = _make_mfrm(no_of_raters=5, seed=16)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        m.rater_stats_df(model="mixed", full=True)
    full = m.rater_stats_mixed.copy()
    with pytest.warns(UserWarning, match="no marginal=True"):
        m.rater_stats_df(model="mixed", full=True, marginal=True)
    assert m.rater_stats_mixed.equals(full)
    m.rater_stats_df(model="matrix")
    default = m.rater_stats_matrix.copy()
    m.rater_stats_df(model="matrix", marginal=True)
    assert m.rater_stats_matrix.equals(default)


@pytest.mark.parametrize("kind", ["slm", "rsm", "pcm", "mfrm"])
def test_warm_extreme_scores_finite_and_adjustment_free(kind):
    """
    Guards the one-step Warm correction bug (fixed 2026-10-02): person
    locations were ML + J/(2I^2) evaluated at the ML estimate. For extreme
    scores I is near zero there, so the correction overshot -- a smaller
    ext_score_adjustment pulled extreme persons towards the middle and then
    flipped their sign (e.g. RSM score 0 -> +40.9 logits at 0.01). Warm
    estimates are now the root of the weighted likelihood equation, which
    is finite for extreme scores, so they must not depend on
    ext_score_adjustment, must be ordered (0 below max), and person() must
    agree with score_lookup().
    """
    from raschpy.simulation import SLM_Sim, RSM_Sim, PCM_Sim, MFRM_Sim_Global
    import numpy as np
    kw = {}
    if kind == "slm":
        sim = SLM_Sim(no_of_items=8, no_of_persons=300, seed=21)
        d = sim.responses.copy(); top = 8
        m_cls = lambda d: rp.SLM(d)
    elif kind == "rsm":
        sim = RSM_Sim(no_of_items=6, no_of_persons=300, max_score=3, seed=22)
        d = sim.responses.copy(); top = 18
        m_cls = lambda d: rp.RSM(d, max_score=3)
    elif kind == "pcm":
        sim = PCM_Sim(no_of_items=6, no_of_persons=300, max_score_vector=[3] * 6, seed=23)
        d = sim.responses.copy(); top = 18
        m_cls = lambda d: rp.PCM(d, max_score_vector=[3] * 6)
    else:
        sim = MFRM_Sim_Global(no_of_items=4, no_of_persons=300, no_of_facet_elements=3,
                              max_score=3, seed=24)
        d = sim.responses.copy(); top = 36
        m_cls = lambda d: rp.MFRM(d, max_score=3)
        kw = {"model": "global"}

    if kind == "mfrm":
        persons = list(dict.fromkeys(d.index.get_level_values(1)))[:2]
        d.loc[pd.IndexSlice[:, persons[0]], :] = 0
        d.loc[pd.IndexSlice[:, persons[1]], :] = 3
    else:
        persons = list(d.index[:2])
        d.loc[persons[0]] = 0
        d.loc[persons[1]] = 1 if kind == "slm" else 3
    m = m_cls(d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate(**kw)
        est = {a: m.person(persons, ext_score_adjustment=a, **kw) for a in (0.5, 0.1, 0.01)}
        lookup = (m.score_lookup(0, **kw), m.score_lookup(top, **kw))

    for a in (0.1, 0.01):
        assert np.allclose(est[a].values, est[0.5].values, atol=1e-4), (
            f"{kind}: Warm estimates of extreme scores depend on ext_score_adjustment again"
        )
    lo, hi = est[0.5].values
    assert np.isfinite([lo, hi]).all() and lo < -1 and hi > 1, f"{kind}: extreme estimates {lo}, {hi}"
    assert np.allclose([lo, hi], lookup, atol=1e-3), f"{kind}: person() {lo, hi} vs score_lookup() {lookup}"


def _rsm_sim(**kw):
    from raschpy.simulation import RSM_Sim
    return RSM_Sim(**kw)


def test_rsm_threshold_method_options():
    """
    RSM threshold_method (added 2026-10-02, estimation='pair-cpat'): 'cpat-cl' is the default (named
    'cpat-cml' before v2.0.0: still accepted, with a FutureWarning, and gives the same estimates),
    'cpat-info-weighted' reproduces the pre-v1.4.0 estimator, anything else raises, and both recover
    well-informed thresholds closely.
    """
    import numpy as np
    sim = _rsm_sim(no_of_items=10, no_of_persons=1500, max_score=4, seed=31)
    true = np.array(sim.thresholds, dtype=float); true -= true.mean()
    m = rp.RSM(sim.responses, max_score=4)
    m.calibrate(estimation="pair-cpat")
    assert m.threshold_method == "cpat-cl"
    cl = m.thresholds.values.copy()
    with pytest.warns(FutureWarning, match="renamed 'cpat-cl'"):
        m.calibrate(threshold_method="cpat-cml")
    assert m.threshold_method == "cpat-cl" and np.array_equal(m.thresholds.values, cl)
    m.calibrate(threshold_method="cpat-info-weighted")
    info = m.thresholds.values.copy()
    for est in (cl, info):
        assert np.sqrt(np.mean((est - true) ** 2)) < 0.3
    assert not np.allclose(cl, info)
    with pytest.raises(ValueError):
        m.calibrate(threshold_method="cml")


def test_rsm_empty_middle_category_warns_and_stays_finite():
    """
    An empty middle category leaves the distances touching it unidentified.
    threshold_set() must warn (describing the problem and options), return
    finite thresholds, and keep the categories away from the gap close to
    the full-data estimates (targeted smoothing, not a flat constant that
    distorts the whole scale).
    """
    import numpy as np
    sim = _rsm_sim(no_of_items=10, no_of_persons=1500, max_score=5, seed=32)
    full = rp.RSM(sim.responses, max_score=5); full.calibrate()
    d = sim.responses.mask(sim.responses == 3, 2)
    m = rp.RSM(d, max_score=5, validate=False)
    with pytest.warns(UserWarning, match="Score category 3 has no responses"):
        m.calibrate()
    th = m.thresholds.values
    assert np.isfinite(th).all()
    # distance 1-2 does not touch category 3 (touches 0,1,2)
    assert abs((th[1] - th[0]) - (full.thresholds.values[1] - full.thresholds.values[0])) < 0.5


@pytest.mark.parametrize("cats, side, ths", [((5,), "high", "τ₅"), ((4, 5), "high", "τ₄ and τ₅"),
                                              ((0,), "low", "τ₁")])
def test_unused_bottom_or_top_category_warns(cats, side, ths):
    """An unused bottom or top category (no middle one empty): RSM and MFRM warn that the thresholds beyond the
    used range cannot be estimated, and say how to rescore."""
    import numpy as np
    import pandas as pd
    sim = _rsm_sim(no_of_items=8, no_of_persons=600, max_score=5, seed=34)
    lo, hi = min(c for c in range(6) if c not in cats), max(c for c in range(6) if c not in cats)
    d = sim.responses.clip(lo, hi)
    pattern = rf"(?s)no responses, so thresholds? {ths} cannot be estimated.*infinitely {side}"
    with pytest.warns(UserWarning, match=pattern):
        rp.RSM(d, max_score=5, validate=False).calibrate()
    stacked = pd.concat({f"Rater_{r}": d for r in (1, 2)})
    with pytest.warns(UserWarning, match=pattern):
        rp.MFRM(stacked, max_score=5, validate=False).calibrate(model="global")
    fix = (f"subtract {lo} from every response" if side == "low" else f"set max_score={hi - lo}")
    with pytest.warns(UserWarning, match=fix):
        rp.RSM(d, max_score=5, validate=False).calibrate()


def test_rsm_empty_category_collapsed_width_fallback():
    """max_score=3 with category 1 empty: every distance touches it, so the
    smoothing is set from a collapsed fit. Must stay finite and ordered at
    the merged boundary's neighbours (no runaway disordering)."""
    import numpy as np
    sim = _rsm_sim(no_of_items=10, no_of_persons=1000, max_score=3, seed=33)
    d = sim.responses.mask(sim.responses == 1, 0)
    m = rp.RSM(d, max_score=3, validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate()
    assert np.isfinite(m.thresholds.values).all()
    assert np.ptp(m.thresholds.values) < 15


def test_rsm_no_information_placeholder_and_raise():
    """A distance with no comparison patterns at all gets a placeholder and
    a warning by default, or raises with no_info='raise'."""
    import numpy as np
    sim = _rsm_sim(no_of_items=3, no_of_persons=50, max_score=5, missing=0.5, seed=5)
    m = rp.RSM(sim.responses, max_score=5, validate=False)
    with pytest.warns(UserWarning, match="no information on the distance"):
        m.calibrate()
    assert np.isfinite(m.thresholds.values).all()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="could not be estimated"):
            rp.RSM(sim.responses, max_score=5, validate=False).calibrate(no_info="raise")


def test_rsm_thin_distance_warning():
    """A threshold distance observed fewer than 20 times triggers the
    poorly-informed warning (this path once raised a NameError while
    building the warning text) and still returns finite thresholds."""
    import numpy as np
    sim = _rsm_sim(no_of_items=6, no_of_persons=60, max_score=5, missing=0.3, seed=40)
    m = rp.RSM(sim.responses, max_score=5, validate=False)
    with pytest.warns(UserWarning, match="poorly informed"):
        m.calibrate()
    assert np.isfinite(m.thresholds.values).all()


def test_mfrm_no_information_threshold_placeholder():
    """After the CPAT same-item fix, an MFRM threshold distance with no
    comparison patterns raised a ValueError (7/50 benchmark runs at K=7,
    N=20). It now gets a placeholder with a warning, as in RSM."""
    import numpy as np
    sim = MFRM_Sim_Global(no_of_items=4, no_of_persons=20, no_of_facet_elements=5,
                          max_score=7, seed=1)
    m = rp.MFRM(sim.responses, max_score=7, validate=False)
    with pytest.warns(UserWarning, match="no information on the distance"):
        m.calibrate(model="global")
    assert np.isfinite(m.thresholds.values).all()


def test_rsm_sandwich_standard_errors():
    """RSM.std_errors() defaults to analytic sandwich SEs (stacked item and
    threshold estimating equations, persons as units), which should agree
    with the bootstrap on well-informed data, and falls back to the
    bootstrap when a category is empty."""
    import numpy as np
    sim = _rsm_sim(no_of_items=12, no_of_persons=800, max_score=4, missing=0.2, seed=8)
    m = rp.RSM(sim.responses, max_score=4); m.calibrate(); m.std_errors(interval=0.95)
    assert m.se_method == "sandwich" and m.item_bootstrap is None
    assert np.isfinite(m.item_se).all() and np.isfinite(m.threshold_se).all()
    assert np.all(m.threshold_low < m.thresholds.values) and np.all(m.threshold_high > m.thresholds.values)
    b = rp.RSM(sim.responses, max_score=4); b.calibrate(); b.std_errors(se_method="bootstrap", no_of_samples=300, seed=1)
    assert b.se_method == "bootstrap"
    assert 0.8 < np.median(b.item_se / m.item_se) < 1.25
    assert np.all((b.threshold_se / m.threshold_se > 0.75) & (b.threshold_se / m.threshold_se < 1.33))
    m.category_stats_df()   # disorder probability without bootstrap draws
    d = sim.responses.mask(sim.responses == 2, 1)
    e = rp.RSM(d, max_score=4, validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e.calibrate()
    with pytest.warns(UserWarning, match="bootstrap rather than analytically"):
        e.std_errors(no_of_samples=30, seed=1)
    assert e.se_method == "bootstrap"


def test_slm_pcm_sandwich_standard_errors():
    """SLM and PCM std_errors() default to analytic sandwich SEs (Bradley-
    Terry estimating equations of PAIR, persons as units), agreeing with the
    bootstrap on well-informed data; PCM falls back to the bootstrap when a
    category is unused, and dif_test still runs on bootstrap draws."""
    import numpy as np
    from raschpy.simulation import SLM_Sim, PCM_Sim
    s = SLM_Sim(no_of_items=15, no_of_persons=800, seed=12)
    m = rp.SLM(s.responses); m.calibrate(); m.std_errors(interval=0.95)
    assert m.se_method == "sandwich" and m.item_bootstrap is None
    b = rp.SLM(s.responses); b.calibrate(); b.std_errors(se_method="bootstrap", no_of_samples=300, seed=1)
    assert 0.85 < np.median(b.item_se / m.item_se) < 1.18
    m.fit_statistics()   # separation index without bootstrap draws
    assert np.isfinite(m.isi)

    p = PCM_Sim(no_of_items=8, no_of_persons=1500, max_score_vector=[3] * 8,
                manual_items=list(np.linspace(-1, 1, 8)), manual_thresholds=[[-1.0, 0.0, 1.0]] * 8, seed=13)
    q = rp.PCM(p.responses, max_score_vector=[3] * 8); q.calibrate(estimation="pair"); q.std_errors(interval=0.95)
    assert q.se_method == "sandwich" and q.central_bootstrap is None
    qb = rp.PCM(p.responses, max_score_vector=[3] * 8); qb.calibrate(estimation="pair"); qb.std_errors(se_method="bootstrap", no_of_samples=300, seed=1)
    ratio = np.concatenate([qb.threshold_se[it] / q.threshold_se[it] for it in q.item_names])
    assert 0.8 < np.median(ratio) < 1.25
    q.category_stats_df()   # disorder probability without bootstrap draws

    d = p.responses.copy(); d.iloc[:, 0] = d.iloc[:, 0].replace(3, 2)   # item 1 never uses category 3
    e = rp.PCM(d, max_score_vector=[3] * 8, validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e.calibrate(estimation="pair")
    with pytest.warns(UserWarning, match="bootstrap rather than analytically"):
        e.std_errors(no_of_samples=30, seed=1)
    assert e.se_method == "bootstrap"


def test_global_fit_wald():
    """global_fit(): Wald test of parameter invariance across two person groups,
    for SLM, RSM and PCM. Under the null it should mostly not reject; with
    large DIF between exogenous groups it should reject; parameters next to a
    category unused in one group are excluded and reported; andersen_lr_test
    is deprecated, and method='andersen' needs CML or 'cp-full-rcl' estimates."""
    import numpy as np
    from raschpy.simulation import SLM_Sim, RSM_Sim, PCM_Sim
    I = 12; items = np.linspace(-1.5, 1.5, I); shifted = items.copy(); shifted[[2, 8]] += 1.0
    for kind in ("slm", "rsm", "pcm"):
        def sim(it, seed):
            if kind == "slm": return SLM_Sim(no_of_items=I, no_of_persons=600, manual_items=list(it), seed=seed).responses
            if kind == "rsm": return RSM_Sim(no_of_items=I, no_of_persons=600, max_score=3, manual_items=list(it), manual_thresholds=[-1.0, 0.0, 1.0], seed=seed).responses
            return PCM_Sim(no_of_items=I, no_of_persons=600, max_score_vector=[3] * I, manual_items=list(it), manual_thresholds=[[-0.8, 0.0, 0.8]] * I, seed=seed).responses
        a, b = sim(items, 41), sim(shifted, 42)
        a.index = ["A_" + x for x in a.index]; b.index = ["B_" + x for x in b.index]
        resp = pd.concat([a, b]); exo = pd.DataFrame({"G": [x[0] for x in resp.index]}, index=resp.index)
        kw = dict(exogenous=exo, validate=False)
        m = rp.SLM(resp, **kw) if kind == "slm" else rp.RSM(resp, max_score=3, **kw) if kind == "rsm" else rp.PCM(resp, max_score_vector=[3] * I, **kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.calibrate()
            assert m.global_fit(split="exogenous", covariate="G")["reject"]
            r = m.global_fit(split="random", seed=3)
        assert r["method"] == "wald" and r["df"] > 0 and 0 <= r["p-value"] <= 1
        assert r["se_correction"] == "kauermann-carroll"
        assert set(m.global_fit_table.columns) >= {"Difference", "SE", "z"}
        # the small-sample correction only inflates the covariance, slightly
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r0 = m.global_fit(split="random", seed=3, se_correction=None)
        assert r0["df"] == r["df"]
        assert 1.0 <= r0["statistic"] / r["statistic"] < 1.2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate(estimation="pair")
    with pytest.raises(ValueError, match="estimation='cml'"):
        m.global_fit(method="andersen", split="exogenous", covariate="G")
    with pytest.raises(ValueError):
        m.global_fit(se_correction="hc1")
    with pytest.warns(FutureWarning):
        try:
            m.andersen_lr_test(split_by="exogenous", covariate="G")
        except Exception:
            pass


def test_mfrm_empty_and_thin_rater_warnings_and_drop():
    """Raters with no responses are removed at construction with a warning;
    raters that rated fewer than min_persons persons are reported and can be
    removed with drop_facet_elements=; stretch models with no restriction warn."""
    import numpy as np
    sim = MFRM_Sim_Global(no_of_items=4, no_of_persons=60, no_of_facet_elements=5, max_score=3, seed=11)
    resp = sim.responses.copy()
    resp.loc["Rater_4"] = np.nan
    persons = resp.loc["Rater_5"].index
    resp.loc[("Rater_5", list(persons[2:])), :] = np.nan
    with pytest.warns(UserWarning) as rec:
        m = rp.MFRM(resp, max_score=3, validate=False)
    msgs = " ".join(str(w.message) for w in rec)
    assert "no responses and was removed" in msgs and "fewer than 3 persons" in msgs
    assert m.empty_raters == ["Rater_4"] and m.thin_raters == ["Rater_5"]
    assert m.dropped_raters == ["Rater_4"] and m.no_of_raters == 4 and m.rater_person_counts["Rater_5"] == 2
    with pytest.raises(ValueError):
        rp.MFRM(resp, max_score=3, validate=False, drop_facet_elements="empty")
    with pytest.warns(UserWarning, match="removed"):
        m = rp.MFRM(resp, max_score=3, validate=False, drop_facet_elements="thin")
    assert m.dropped_raters == ["Rater_4", "Rater_5"] and list(m.rater_names) == ["Rater_1", "Rater_2", "Rater_3"]
    with pytest.raises(ValueError):
        rp.MFRM(resp, max_score=3, validate=False, drop_facet_elements=["Rater_99"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        m = rp.MFRM(sim.responses, max_score=3, validate=False)
    assert m.empty_raters == [] and m.thin_raters == []
    two = MFRM_Sim_Global(no_of_items=4, no_of_persons=60, no_of_facet_elements=4, max_score=2, seed=12)
    m = rp.MFRM(two.responses, max_score=2, validate=False)
    with pytest.warns(UserWarning, match="imposes no restriction"):
        m.calibrate(model="centrality")


def test_mfrm_facet_label_and_sparse_category_warning():
    """Messages say 'facet element (e.g. rater)' unless a facet name is passed (aliases keep
    'rater' by default); threshold-varying sub-models warn about facet elements
    that used a category twice or less, other sub-models don't."""
    sim = rp.MFRM_Sim_Thresholds(no_of_items=6, no_of_persons=60, no_of_facet_elements=5, max_score=5, seed=21)
    with pytest.warns(UserWarning, match=r"facet elements? \(e\.g\. raters?\) used some score categories twice or less"):
        m = rp.MFRM(sim.responses, max_score=5, validate=False)
        m.calibrate(model="thresholds")
    assert hasattr(m, "rater_names") and m.facet_label == "facet element"
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        m.calibrate(model="items")
    with pytest.warns(UserWarning, match=r"judges? used some score categories"):
        mj = rp.MFRM(sim.responses, max_score=5, validate=False, facet="judge")
        mj.calibrate(model="thresholds")
    assert hasattr(mj, "judge_names") and mj.facets_label == "judges"


def test_mfrm_drop_facet_elements_method_and_alias():
    """drop_facet_elements() (alias drop_{facets}()) rebuilds the object
    without the named/thin facet elements, clears results, keeps renames and
    accumulates dropped_facet_elements."""
    sim = rp.MFRM_Sim_Global(no_of_items=6, no_of_persons=80, no_of_facet_elements=5, max_score=3, seed=3)
    r = sim.responses.copy()
    keep = r.index.get_level_values(1).unique()[:2]
    r[(r.index.get_level_values(0) == "Rater_5") & ~r.index.get_level_values(1).isin(keep)] = float("nan")
    with pytest.warns(UserWarning, match="drop_raters"):
        m = rp.MFRM(r, max_score=3, validate=False)
    m.calibrate(model="global")
    m.rename_facet_element("Rater_1", "Alice")
    with pytest.warns(UserWarning, match="removed"):
        m.drop_raters("thin")
    assert list(m.facet_names) == ["Alice", "Rater_2", "Rater_3", "Rater_4"]
    assert not hasattr(m, "facet_effects_global") and m.max_score == 3
    m.drop_facet_elements(["Alice"])  # by name: no announcement (a rule-based drop names what it removed)
    assert m.dropped_raters == ["Rater_5", "Alice"]
    m.calibrate(model="global")
    assert len(m.facet_effects_global) == 3
    with pytest.raises(ValueError):
        m.drop_raters("bogus")


def test_mfrm_sim_drop_facet_elements():
    """MFRM_Sim.drop_facet_elements() (alias drop_{facets}()) removes the
    facet elements' responses and generating parameters (renames relabel the
    parameters too), leaving the other category probabilities unchanged."""
    for cls in (rp.MFRM_Sim_Global, rp.MFRM_Sim_Bivector, rp.MFRM_Sim_Bistretch):
        s = cls(no_of_items=5, no_of_persons=60, no_of_facet_elements=5, max_score=3, seed=4)
        before = s.cat_probs[1].loc["Rater_2"].to_numpy().copy()
        s.rename_rater("Rater_1", "Alice")
        assert list(dict.fromkeys(s.facet_effects.index.get_level_values(0)))[0] == "Alice"
        with pytest.warns(UserWarning, match="removed"):
            s.drop_raters(["Alice", "Rater_4"])
        assert s.facet_names == ["Rater_2", "Rater_3", "Rater_5"] and s.no_of_raters == 3
        assert list(dict.fromkeys(s.facet_effects.index.get_level_values(0))) == s.facet_names
        if hasattr(s, "omega_items"):
            assert list(s.omega_items.index) == s.facet_names
        assert s.dropped_raters == ["Alice", "Rater_4"]
        assert (s.cat_probs[1].loc["Rater_2"].to_numpy() == before).all()
        m = rp.MFRM(s, validate=False)
        assert list(m.facet_names) == s.facet_names
    with pytest.raises(ValueError):
        s.drop_raters(["Rater_99"])


@pytest.mark.parametrize("make, model_cls", [
    (lambda: rp.SLM_Sim(no_of_items=5, no_of_persons=150, seed=2), "SLM"),
    (lambda: rp.RSM_Sim(no_of_items=5, no_of_persons=150, max_score=3, seed=2), "RSM"),
    (lambda: rp.PCM_Sim(no_of_items=5, no_of_persons=150, max_score_vector=[2, 3, 3, 2, 3], seed=2), "PCM"),
    (lambda: rp.MFRM_Sim_Bivector(no_of_items=5, no_of_persons=150, no_of_facet_elements=4, max_score=3, seed=2), "MFRM"),
    (lambda: rp.MFRM_Sim_Bistretch(no_of_items=5, no_of_persons=150, no_of_facet_elements=4, max_score=3, seed=2), "MFRM"),
])
def test_sim_renames_relabel_generating_parameters(make, model_cls):
    """Sim item/person/facet renames relabel the generating parameters and
    probability caches too (previously only responses), so recovery_stats()
    lines up instead of raising KeyError; values are unchanged."""
    s = make()
    items_before = s.items.to_numpy().copy()
    s.rename_items_all([f"Q{i}" for i in range(1, 6)])
    s.rename_person(s.person_names[0], "Ann")
    if hasattr(s, "facet_names"):
        s.rename_rater("Rater_2", "Bob")
        assert "Bob" in set(s.facet_effects.index.get_level_values(0))
    assert list(s.items.index) == s.item_names and s.persons.index[0] == "Ann"
    assert (s.items.to_numpy() == items_before).all()
    m = getattr(rp, model_cls)(s, validate=False) if model_cls == "MFRM" else getattr(rp, model_cls)(s)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate(**({"model": s.model} if model_cls == "MFRM" else {}))
        m.recovery_stats(plot=False)
    assert not m.recovery.items.table["generating"].isna().any()
    assert not m.recovery.persons.table["generating"].isna().any()
    with pytest.warns(UserWarning, match="duplicate"):
        s.rename_item("Q1", "Q2")
    assert s.item_names[:2] == ["Q1", "Q2"]


def test_rsm_rcl_cpat_default_and_options():
    """RSM calibrates by RCL-CPAT by default (converging, beating the old
    two-stage items here), keeps 'pair-cpat' as an option that persists
    across refits, warns about ignored pair-cpat arguments, and its sandwich
    SEs agree with the bootstrap."""
    import numpy as np
    sim = _rsm_sim(no_of_items=12, no_of_persons=600, max_score=4, missing=0.1, seed=7)
    m = rp.RSM(sim.responses, max_score=4)
    m.calibrate()
    assert m.estimation == "cp-full-rcl" and m.convergence["converged"]
    true_items = sim.items.reindex(m.items.index)
    p = rp.RSM(sim.responses, max_score=4)
    p.calibrate(estimation="pair-cpat")
    assert np.sqrt(((m.items - true_items) ** 2).mean()) < np.sqrt(((p.items - true_items) ** 2).mean())
    with pytest.warns(UserWarning, match="ignored with estimation='cp-full-rcl'"):
        m.calibrate(method="cos")
    m.std_errors()
    assert m.se_method == "sandwich"
    b = rp.RSM(sim.responses, max_score=4)
    b.calibrate()
    b.std_errors(se_method="bootstrap", no_of_samples=200, seed=1)
    assert np.allclose(m.item_se, b.item_se, rtol=0.25)
    p.calibrate()
    assert p.estimation == "pair-cpat"


def test_mfrm_rcl_cpat_per_model_items_and_anchoring():
    """MFRM RCL-CPAT: each sub-model has its own item locations/thresholds,
    used by its own tables; regularisation arguments for another sub-model
    warn; stretch anchoring leaves every location unchanged but for one
    common shift."""
    import numpy as np
    sim = rp.MFRM_Sim_Bistretch(no_of_items=6, no_of_persons=200, no_of_facet_elements=5,
                                max_score=3, seed=2, global_range=2, stretch_range=1)
    m = rp.MFRM(sim.responses, max_score=3, validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate(model="global")
        m.calibrate(model="bistretch")
    assert m.estimation == "cp-full-rcl" and m.convergence["converged"]
    assert not np.allclose(m.items_global, m.items_bistretch)
    assert np.allclose(m.item_stats_df(model="global", se=False)["Estimate"], m.items_global.round(3))
    with pytest.warns(UserWarning, match="stretch_ridge=2 does not apply"):
        m.calibrate(model="global", stretch_ridge=2)
    m.calibrate_anchor("bistretch", anchors=["Rater_1", "Rater_3"])

    def grid(anchor):
        items, thr, sev = m._get_params("bistretch", anchor=anchor)
        return items.to_numpy()[None, :, None] + thr.to_numpy()[None, None, :] + sev.to_numpy().reshape(5, 6, 3)
    shift = grid(True) - grid(False)
    assert np.ptp(shift) < 1e-10
    assert np.isclose(m.anchor_lambda_bistretch.loc[["Rater_1", "Rater_3"]].mean(), 0)
    assert np.isclose(m.anchor_omega_items_bistretch.loc[["Rater_1", "Rater_3"]].mean(), 1)


def test_mfrm_rcl_sandwich_standard_errors():
    """MFRM std_errors() defaults to sandwich SEs for RCL-CPAT sub-models,
    agreeing with the bootstrap; store_bootstrap=True, 'pair-cpat' and an
    empty category fall back to the bootstrap."""
    import numpy as np
    sim = rp.MFRM_Sim_Bistretch(no_of_items=8, no_of_persons=400, no_of_facet_elements=5,
                                max_score=3, seed=5, global_range=2, stretch_range=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = rp.MFRM(sim.responses, max_score=3, validate=False)
        m.calibrate(model="bistretch")
        m.std_errors(model="bistretch", interval=0.95)
        b = rp.MFRM(sim.responses, max_score=3, validate=False)
        b.calibrate(model="bistretch")
        b.std_errors(model="bistretch", se_method="bootstrap", no_of_samples=300, seed=1)
    assert m.se_method_bistretch == "sandwich" and b.se_method_bistretch == "bootstrap"
    for attr in ("item_se_bistretch", "rater_se_bistretch", "omega_items_se_bistretch"):
        ratio = np.asarray(getattr(m, attr), float) / np.asarray(getattr(b, attr), float)
        assert 0.85 < np.nanmedian(ratio) < 1.15
    from scipy.stats import t as t_dist  # intervals: estimate +/- t (persons - 1) SE
    tq = t_dist.ppf(0.975, m.no_of_persons - 1)
    assert np.allclose(m.item_high_bistretch - m.item_low_bistretch, 2 * tq * m.item_se_bistretch)
    assert set(m.stretch_param_cov_bistretch) == {"lambda_omega_items", "lambda_omega_thresholds",
                                                  "omega_items_omega_thresholds"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.std_errors(model="bistretch", store_bootstrap=True, no_of_samples=20, seed=1)
    assert m.se_method_bistretch == "bootstrap"
    with pytest.raises(ValueError):
        m.std_errors(model="bistretch", se_method="sandwich", store_bootstrap=True)


def test_mfrm_unlinked_facet_groups_and_isolation_warnings():
    """Facet elements in groups never compared with each other get one
    warning (both estimation methods), standard errors fall back to the
    bootstrap (NaN only for an explicit sandwich request), and pair-cpat's per-item zero-comparison
    findings are reported in a single warning."""
    import numpy as np
    sim = MFRM_Sim_Global(no_of_items=6, no_of_persons=200, no_of_facet_elements=4, max_score=3, seed=1)
    resp = sim.responses.copy()
    first = set(resp.index.get_level_values(1).unique()[:100])
    resp[np.array([(r in ("Rater_1", "Rater_2")) != (p in first) for r, p in resp.index])] = np.nan
    for est in ("cp-full-rcl", "cpat-rcl", "pair-cpat"):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            rp.MFRM(resp, max_score=3, validate=False).calibrate(model="items", estimation=est)
        assert sum("fall into 2 groups" in str(w.message) for w in rec) == 1
    m = rp.MFRM(resp, max_score=3, validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # global_ridge=0: the groups' relative global effect is then not identified at all (the default ridge pins
        # it towards no difference)
        m.calibrate(model="centrality", global_ridge=0)
    with pytest.warns(UserWarning, match="computed by bootstrap rather than analytically"):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*bootstrap resamples raised")
            m.std_errors(model="centrality", no_of_samples=20, seed=1)
    assert m.se_method_centrality == "bootstrap" and m.lambda_se_centrality.notna().all()
    with pytest.warns(UserWarning, match="standard errors are set to NaN"):
        m.std_errors(model="centrality", se_method="sandwich")
    assert m.lambda_se_centrality.isna().all() and m.item_se_centrality.notna().all()
    resp2 = sim.responses.copy()
    resp2.loc["Rater_4", ["Item_1", "Item_2"]] = np.nan
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        rp.MFRM(resp2, max_score=3, validate=False).calibrate(model="items", estimation="pair-cpat")
    iso = [str(w.message) for w in rec if "zero PAIR comparisons" in str(w.message)]
    assert len(iso) == 1 and "Rater_4 (Item_1, Item_2)" in iso[0]


def test_mfrm_model_selection_drops_equivalent_models():
    """With max_score=2 centrality and thresholds are the same model (with
    max_score=1 several more collapse): the later model in ladder order is
    left out with one warning, and every other comparison still runs."""
    sim = MFRM_Sim_Global(no_of_items=4, no_of_persons=300, no_of_facet_elements=4, max_score=2, seed=1)
    m = rp.MFRM(sim.responses, max_score=2, validate=False)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="^(?!.*parameterisations)")
        with pytest.warns(UserWarning, match="'centrality' is the same model as 'thresholds' and has been left out"):
            m.model_selection(test="LR", seed=1)
        pairs = m.model_comparison_mfrm_lr_summary.index
        assert not any("centrality" in p for p in pairs) and "global vs pseudo_halo" in pairs
        with pytest.warns(UserWarning, match="'centrality' is the same model as 'thresholds'"):
            m.per_rater_model_selection(seed=1)
        with pytest.raises(ValueError, match="at least 2 distinct models"):
            m.model_selection(candidate_models=["centrality", "thresholds"])
    sim1 = MFRM_Sim_Global(no_of_items=4, no_of_persons=300, no_of_facet_elements=4, max_score=1, seed=1)
    m1 = rp.MFRM(sim1.responses, max_score=1, validate=False)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="^(?!.*same model)")
        with pytest.warns(UserWarning, match="'thresholds' and 'centrality' are the same model as 'global'"):
            m1.model_selection(test="LR", seed=1)
    tab = m1.model_comparison_mfrm_lr_summary
    assert list(tab.index) == ["global vs items", "global vs pseudo_halo", "pseudo_halo vs items"]
    assert (tab["df"] > 0).all()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for test in ("AIC", "LR"):
            m1.per_rater_model_selection(test=test, seed=1, estimation="pair-cpat")
            sel = m1.per_rater_model_selection_table["selected_model"]
            assert set(sel) <= {"global", "items", "pseudo_halo"}
        m1.per_rater_model_selection(test="AIC")  # on fitted candidates (cp-full-rcl)
        assert set(m1.per_rater_model_selection_table["Representation"]) <= {"global", "items", "pseudo_halo"}


def test_mfrm_anchored_per_rater_selection_uses_anchored_frame():
    """Anchored per_rater_model_selection must evaluate the anchored facet
    effects against the anchored item locations and thresholds; with the
    unanchored ones, the anchors' mean pattern made flat raters look like
    stretch models (here Rater_5/6 came out as pseudo_halo/bistretch)."""
    import numpy as np
    I, K = 6, 5
    i = np.arange(I)[:, None] - 2.5
    k = np.arange(K)[None, :] - 2.0
    pats = [np.zeros((I, K))] * 6 + [np.zeros((I, K)) + k + i] * 6
    names = [f"Rater_{j + 1}" for j in range(len(pats))]
    raters = {n: {f"Item_{a + 1}": list(p[a]) for a in range(I)} for n, p in zip(names, pats)}
    sim = rp.MFRM_Sim_Matrix(no_of_items=I, no_of_persons=1500, no_of_facet_elements=len(pats), max_score=K,
                             person_sd=2.5, manual_items=list(i.ravel()), manual_thresholds=list(2 * k.ravel()),
                             manual_raters=raters, seed=1)
    m = rp.MFRM(sim.responses, max_score=K, validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.per_rater_model_selection(anchors=names[:4], seed=1, estimation="pair-cpat")
        sel = m.anchor_per_rater_model_selection_table["selected_model"]
        assert list(sel[["Rater_5", "Rater_6"]]) == ["global", "global"]
        assert (sel[names[6:]] == "bistretch").all()
        # on fitted candidates, in the same frame
        m.per_rater_model_selection(anchors=names[:4])
    sel = m.per_rater_model_selection_table["Representation"]
    assert list(sel[["Rater_5", "Rater_6"]]) == ["global", "global"]
    assert (sel[names[6:]] == "bistretch").all()


def test_mfrm_rcl_stretch_divergence_test_fits_parent():
    """Under estimation='cpat-rcl' a stretch model is fitted directly, so its
    bootstrap resamples carry no parent (thresholds/items/bivector) fit; the
    divergence test must fit the parent itself (it raised AttributeError),
    anchored or not, without changing the object's latest calibration."""
    from raschpy import MFRM_Sim_Centrality, MFRM_Sim_Bistretch
    for cls, mod in ((MFRM_Sim_Centrality, "centrality"), (MFRM_Sim_Bistretch, "bistretch")):
        sim = cls(no_of_items=6, no_of_persons=150, no_of_facet_elements=5, max_score=3, seed=2)
        m = rp.MFRM(sim)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.calibrate(model=mod)
            items = m.items.copy()
            m.rater_stats_df(model=mod, divergence_test="wald", no_of_samples=20, seed=1)
            m.calibrate_anchor(mod, ["Rater_1", "Rater_2"])
            m.rater_stats_df(model=mod, divergence_test="wald", no_of_samples=20, seed=1,
                             anchors=["Rater_1", "Rater_2"])
        assert (m.items == items).all()


def test_mfrm_extreme_facet_elements():
    """A facet element that used only the lowest or only the highest category
    is reported once on creation, listed in extreme_facet_elements (alias
    extreme_raters) and removable with 'extreme'; a constant middle-category
    rater is not extreme; estimates stay finite."""
    import numpy as np
    sim = MFRM_Sim_Global(no_of_items=6, no_of_persons=150, no_of_facet_elements=5, max_score=3, seed=11)
    resp = sim.responses.copy().astype(float)
    resp.loc["Rater_3"] = 1.0
    resp.loc["Rater_4"] = 0.0
    resp.loc["Rater_5"] = 3.0
    with pytest.warns(UserWarning, match=r"Rater_4: lowest, Rater_5: highest"):
        m = rp.MFRM(resp, max_score=3, validate=False)
    assert m.extreme_facet_elements == m.extreme_raters == ["Rater_4", "Rater_5"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate(model="global")
        assert np.isfinite(m.facet_effects_global).all()
        m.drop_raters("extreme")
    assert list(m.rater_names) == ["Rater_1", "Rater_2", "Rater_3"]
    assert m.dropped_raters == ["Rater_4", "Rater_5"]
    sim.responses.loc["Rater_5"] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim.drop_raters("extreme")
    assert sim.facet_names == ["Rater_1", "Rater_2", "Rater_3", "Rater_4"]


def test_rcl_sandwich_after_quasi_newton_fit(monkeypatch):
    """Large designs are fitted by L-BFGS, which stores no bread; the sandwich
    must form it on demand (it raised KeyError) and agree with the Newton-
    Raphson fit's, and fall back to the bootstrap beyond SANDWICH_LIMIT."""
    import numpy as np
    from raschpy import _rcl, MFRM_Sim_Bivector
    sim = MFRM_Sim_Bivector(no_of_items=6, no_of_persons=300, no_of_facet_elements=5, max_score=3, seed=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = rp.MFRM(sim); a.calibrate(model="bivector"); a.std_errors(model="bivector")
        monkeypatch.setattr(_rcl, "DENSE_LIMIT", 10)
        b = rp.MFRM(sim); b.calibrate(model="bivector"); b.std_errors(model="bivector")
    assert b._rcl_fits["bivector"]["info"]["optimiser"] == "l-bfgs-b"
    assert b.se_method_bivector == "sandwich"
    assert np.allclose(a.item_se_bivector, b.item_se_bivector, atol=1e-6)
    monkeypatch.setattr(_rcl, "SANDWICH_LIMIT", 10)
    c = rp.MFRM(sim)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c.calibrate(model="bivector")
    with pytest.warns(UserWarning, match="too large to form the analytic standard errors"):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*bootstrap resamples raised")
            c.std_errors(model="bivector", no_of_samples=10, seed=1)
    assert c.se_method_bivector == "bootstrap"


def test_mfrm_global_fit_errors():
    """MFRM's global_fit() offers Andersen's test only, on a 'cp-full-rcl' fit of the sub-model: other
    methods, an uncalibrated sub-model and other estimation methods raise clear ValueErrors."""
    m = rp.MFRM(MFRM_Sim_Global(no_of_items=5, no_of_persons=100, no_of_facet_elements=3, max_score=3, seed=1))
    with pytest.raises(ValueError, match="Calibrate model='global' first"):
        m.global_fit()
    with pytest.raises(ValueError, match="method must be 'andersen'"):
        m.global_fit(method="wald")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate(estimation="pair-cpat")
    with pytest.raises(ValueError, match="estimation='pair-cpat'"):
        m.global_fit()


def test_rcl_full_patterns():
    """estimation='cp-full-rcl' (default) fits all response-pattern pairs: it differs from 'cpat-rcl', converges and
    gives sandwich SEs for every sub-model kind."""
    import numpy as np
    sim = _rsm_sim(no_of_items=10, no_of_persons=400, max_score=4, seed=11)
    a = rp.RSM(sim.responses, max_score=4); a.calibrate()
    b = rp.RSM(sim.responses, max_score=4); b.calibrate(estimation="cpat-rcl")
    assert a.estimation == "cp-full-rcl" and a.convergence["converged"]
    assert not np.allclose(a.thresholds, b.thresholds)
    a.std_errors()
    assert a.se_method == "sandwich" and np.isfinite(a.threshold_se).all()
    from raschpy.simulation.mfrm_sim import MFRM_Sim_Bistretch
    s2 = MFRM_Sim_Bistretch(no_of_items=6, no_of_persons=300, max_score=3, no_of_facet_elements=4, seed=3)
    m = rp.MFRM(s2.responses, max_score=3, validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for model in ("global", "matrix", "bistretch"):
            m.calibrate(model=model)
            assert getattr(m, f"estimation_{model}") == "cp-full-rcl"
            m.std_errors(model=model)
            assert getattr(m, f"se_method_{model}") == "sandwich"


# ---------------------------------------------------------------------------
# calibrate_anchor(calibrate=True) passes estimation= (and the MFRM
# regularisation arguments) on to calibrate()
# ---------------------------------------------------------------------------

def test_calibrate_anchor_passes_estimation():
    sim = _rsm_sim(no_of_items=10, no_of_persons=400, max_score=3, seed=1)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = rp.RSM(sim.responses)
        r.calibrate_anchor(sim.items.iloc[:8], calibrate=True, plot=False)
    assert r.estimation == "cp-full-rcl"
    assert not [x for x in w if "ignored" in str(x.message)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r.calibrate_anchor(sim.items.iloc[:8], calibrate=True, plot=False, estimation="pair-cpat")
    assert r.estimation == "pair-cpat"

    _, m = _make_mfrm()
    anchors = list(m.facet_names[:2])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m.calibrate_anchor("items", anchors, calibrate=True)
    assert m.estimation_items == "cp-full-rcl"
    assert not [x for x in w if "ignored" in str(x.message)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate_anchor("matrix", anchors, calibrate=True, ridge=0.5, interaction_ridge=1.0)
        assert m.ridge == 0.5 and m.interaction_ridge == 1.0
        m.calibrate_anchor("items", anchors, calibrate=True, estimation="pair-cpat")
    assert m.estimation_items == "pair-cpat"
    assert hasattr(m, "anchor_items_items")


def test_mfrm_dif_issue17_warning_pair_cpat_only():
    """The known issue #17 DIF warning (compression from pair-cpat's staged estimation) is raised
    for representations at risk only with estimation='pair-cpat' and groups scored by different
    facet elements, and names the re-run with estimation='cp-full-rcl'."""
    for est, raters_b, expected in (
        ("cp-full-rcl", slice(2, 6), False),
        ("pair-cpat", slice(0, 4), False),
        ("pair-cpat", slice(2, 6), True),
    ):
        m = _mfrm_dif_two_panels("thresholds", 3, slice(0, 4), raters_b, no_of_persons=300)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m.calibrate(model="thresholds", estimation=est)
            m.dif_test("g", model="thresholds", no_of_samples=20, seed=1, omnibus=False)
        hit = [x for x in w if "compresses item locations" in str(x.message)]
        assert bool(hit) == expected, (est, raters_b)
        if hit:
            assert "estimation='cp-full-rcl'" in str(hit[0].message)


def _mfrm_dif_two_panels(model, seed, raters_a, raters_b, no_of_persons=400):
    """MFRM with no true DIF whose two person groups were scored by different
    facet elements (positions into the rater list)."""
    import numpy as np
    from raschpy.simulation.mfrm_sim import MFRM_Sim
    sim = MFRM_Sim(6, no_of_persons, 6, 3, model=model, seed=seed)
    resp = sim.responses
    persons = resp.index.get_level_values(1).unique()
    raters = resp.index.get_level_values(0).unique()
    g = pd.Series(np.where(np.arange(len(persons)) < no_of_persons // 2, "a", "b"), index=persons)
    in_a = g.reindex(resp.index.get_level_values(1)).values == "a"
    r_lvl = resp.index.get_level_values(0)
    keep = np.where(in_a, r_lvl.isin(raters[raters_a]), r_lvl.isin(raters[raters_b]))
    return rp.MFRM(resp[keep], max_score=3, exogenous=pd.DataFrame({"g": g}), validate=False)


def test_mfrm_dif_partly_overlapping_raters_anchored_on_common():
    """With groups scored by partly overlapping facet elements and no true DIF, dif_test anchors
    both groups on the common facet elements before comparing item locations (v2.0.0 item 0).
    Comparing each group's own averages gave max |Difference| = 0.67 logits here."""
    m = _mfrm_dif_two_panels("items", 3, slice(0, 4), slice(2, 6))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.dif_test("g", model="items", reference="a", no_of_samples=50, seed=1, omnibus=False)
    assert m.dif_table["Difference"].abs().max() < 0.25
    assert m.dif_reference_model.anchor_rater_names_items == ["Rater_3", "Rater_4"]


def test_mfrm_calibrate_anchor_preserves_likelihood():
    """calibrate_anchor() changes only the reference: with persons re-estimated, the
    log-likelihood is unchanged for every representation. Before the fix, 'matrix' dropped the
    anchors' item-by-threshold remainder from every facet element (-9638.5 -> -9660.9 here)."""
    from raschpy.simulation.mfrm_sim import MFRM_Sim
    sim = MFRM_Sim(6, 300, 6, 3, model="matrix", seed=2)
    anchors = ["Rater_1", "Rater_2", "Rater_3"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for model in ("global", "items", "thresholds", "bivector", "matrix",
                      "centrality", "pseudo_halo", "bistretch"):
            m = rp.MFRM(sim.responses, max_score=3, validate=False)
            m.calibrate(model=model)
            m.person_estimates(model=model)
            ll = m._log_likelihood(model=model)
            m.calibrate_anchor(model, anchors)
            items, thresholds, fe = m._get_params(model, anchor=True)
            a = rp.MFRM(sim.responses, max_score=3, validate=False)
            a.items, a.thresholds = items, thresholds
            setattr(a, f"items_{model}", items)
            setattr(a, f"thresholds_{model}", thresholds)
            setattr(a, m._sev_attr(model), fe)
            a.person_estimates(model=model)
            assert abs(a._log_likelihood(model=model) - ll) < 1e-6, model


def _split_items(r, g, items_a, items_b):
    """Blank out the items each group did not take."""
    r = r.copy()
    for j, it in enumerate(r.columns):
        if j not in items_a:
            r.loc[g == "a", it] = float("nan")
        if j not in items_b:
            r.loc[g == "b", it] = float("nan")
    return r


def test_dif_and_global_fit_groups_took_different_items():
    """When the groups took partly overlapping item sets, each group model uses only its own
    items: dif_test compares the common items, and global_fit leaves the others out. Before the
    fix, SLM raised, RSM gave differences of ~1e14, and PCM reported items one group never took."""
    import numpy as np
    from raschpy.simulation import SLM_Sim, PCM_Sim
    common = ["Item_3", "Item_4", "Item_5", "Item_6"]
    sims = [
        (rp.SLM, SLM_Sim(no_of_items=8, no_of_persons=400, seed=1), {}),
        (rp.PCM, PCM_Sim(no_of_items=8, no_of_persons=400, max_score_vector=[2] * 8, seed=1),
         {"max_score_vector": [2] * 8}),
        (rp.RSM, _rsm_sim(no_of_items=8, no_of_persons=400, max_score=2, seed=1), {"max_score": 2}),
    ]
    for cls, sim, kw in sims:
        g = pd.Series(np.where(np.arange(400) < 200, "a", "b"), index=sim.responses.index)
        r = _split_items(sim.responses, g, range(0, 6), range(2, 8))
        m = cls(r, exogenous=pd.DataFrame({"g": g}), **kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.dif_test("g", reference="a", no_of_samples=50, seed=1)
            m.global_fit(split="exogenous", covariate="g")
        assert list(m.dif_table.index) == common, cls.__name__
        assert m.dif_table["Difference"].abs().max() < 1, cls.__name__
        assert all(x.split(",")[0] not in common for x in m.global_fit_excluded), cls.__name__


def test_mfrm_dif_drf_groups_took_different_items():
    """MFRM dif_test and drf_test with groups taking partly overlapping item sets compare the
    common items only, and raise when a pair of groups took none in common."""
    import numpy as np
    from raschpy.simulation.mfrm_sim import MFRM_Sim
    sim = MFRM_Sim(8, 300, 4, 3, model="items", seed=4)
    persons = sim.responses.index.get_level_values(1).unique()
    g = pd.Series(np.where(np.arange(300) < 150, "a", "b"), index=persons)
    gl = pd.Series(g.reindex(sim.responses.index.get_level_values(1)).values, index=sim.responses.index)
    r = _split_items(sim.responses, gl, range(0, 6), range(2, 8))
    m = rp.MFRM(r, max_score=3, exogenous=pd.DataFrame({"g": g}), validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.dif_test("g", model="items", reference="a", no_of_samples=30, seed=1, omnibus=False)
        m.drf_test("g", model="items", reference="a")
    assert sorted(m.dif_table.index.unique()) == ["Item_3", "Item_4", "Item_5", "Item_6"]
    assert sorted(c[len("Difference "):] for c in m.drf_item_table if c.startswith("Difference ")) == [
        "Item_3", "Item_4", "Item_5", "Item_6"]
    r = _split_items(sim.responses, gl, range(0, 4), range(4, 8))
    m = rp.MFRM(r, max_score=3, exogenous=pd.DataFrame({"g": g}), validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="no shared items"):
            m.dif_test("g", model="items", reference="a", no_of_samples=20, seed=1, omnibus=False)
        with pytest.raises(ValueError, match="no shared items"):
            m.drf_test("g", model="items", reference="a")


def test_dif_focal_group_linked_only_through_another_group():
    """Three groups: 'b' shares no items with the reference 'a', but the data are connected
    through 'c', which took every item. dif_test leaves 'b' out with one warning and compares
    'c'; with 'b' the only focal group it raises."""
    import numpy as np
    from raschpy.simulation import SLM_Sim
    sim = SLM_Sim(no_of_items=8, no_of_persons=600, seed=3)
    g = pd.Series(np.repeat(["a", "b", "c"], 200), index=sim.responses.index)
    r = sim.responses.copy()
    r.loc[g == "a", r.columns[4:]] = np.nan
    r.loc[g == "b", r.columns[:4]] = np.nan
    m = rp.SLM(r, exogenous=pd.DataFrame({"g": g}))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m.dif_test("g", reference="a", no_of_samples=30, seed=1)
    assert any("left out of dif_test()" in str(x.message) and "'b'" in str(x.message) for x in w)
    assert set(m.dif_table["Group"]) == {"c"}
    assert list(m.dif_excluded_groups) == ["b"]
    assert np.isnan(m.dif_omnibus_table.loc["b", "p"])
    m2 = rp.SLM(r[g != "c"], exogenous=pd.DataFrame({"g": g[g != "c"]}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="No focal group can be compared"):
            m2.dif_test("g", reference="a", no_of_samples=30, seed=1)


def test_se_method_and_refits_follow_calibration_method():
    """Standard errors match the estimator: the sandwich for method='log-lik', the bootstrap for
    'cos'/'ls'/'evm' (an explicit sandwich raises), and dif_test()/global_fit() calibrate their
    group models with the object's own settings."""
    import numpy as np
    from raschpy.simulation import SLM_Sim, PCM_Sim
    cases = [
        (rp.SLM, SLM_Sim(no_of_items=6, no_of_persons=300, seed=1), {}, {"method": "cos"}),
        (rp.PCM, PCM_Sim(no_of_items=5, no_of_persons=300, max_score_vector=[2] * 5, seed=1),
         {"max_score_vector": [2] * 5}, {"method": "ls"}),
        (rp.RSM, _rsm_sim(no_of_items=5, no_of_persons=300, max_score=2, seed=1), {"max_score": 2},
         {"estimation": "pair-cpat", "method": "evm"}),
    ]
    for cls, sim, kw, ckw in cases:
        g = pd.Series(np.where(np.arange(300) < 150, "a", "b"), index=sim.responses.index)
        m = cls(sim.responses, exogenous=pd.DataFrame({"g": g}), **kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.calibrate(**ckw)
            m.std_errors(no_of_samples=20, seed=1)
            assert m.se_method == "bootstrap", cls.__name__
            with pytest.raises(ValueError, match="se_method='sandwich'"):
                m.std_errors(se_method="sandwich")
            m.dif_test("g", reference="a", no_of_samples=20, seed=1, omnibus=False)
            assert m.dif_reference_model._calibrate_args["method"] == ckw["method"]
            assert m.dif_reference_model.se_method == "bootstrap"
            m.global_fit(split="exogenous", covariate="g", no_of_samples=20, seed=1)
            assert m.global_fit_summary["covariance"] == "bootstrap"
            m.calibrate()
            m.std_errors()
            assert m.se_method == "sandwich", cls.__name__


def test_mfrm_dif_liberal_design_warnings():
    """dif_test warns where a test was liberal in null simulations, naming the alternative:
    'matrix' with groups scored by different facet elements, and the omnibus test when the
    groups took different items."""
    m = _mfrm_dif_two_panels("matrix", 3, slice(0, 4), slice(2, 6))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m.dif_test("g", model="matrix", reference="a", no_of_samples=20, seed=1, omnibus=False)
    assert any("model='bivector'" in str(x.message) for x in w)
    import numpy as np
    from raschpy.simulation.mfrm_sim import MFRM_Sim
    sim = MFRM_Sim(8, 300, 4, 3, model="items", seed=4)
    persons = sim.responses.index.get_level_values(1).unique()
    g = pd.Series(np.where(np.arange(300) < 150, "a", "b"), index=persons)
    gl = pd.Series(g.reindex(sim.responses.index.get_level_values(1)).values, index=sim.responses.index)
    m = rp.MFRM(_split_items(sim.responses, gl, range(0, 6), range(2, 8)), max_score=3,
                exogenous=pd.DataFrame({"g": g}), validate=False)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m.dif_test("g", model="items", reference="a", no_of_samples=20, seed=1)
    assert any("dif_omnibus_table" in str(x.message) and "dif_table" in str(x.message) for x in w)
    assert m.df_omnibus_table is None


def test_mfrm_dif_no_common_facet_elements():
    """Disjoint facet elements: dif_test raises for representations with facet-element-specific
    item locations or thresholds, but runs under 'global'."""
    m = _mfrm_dif_two_panels("items", 3, slice(0, 3), slice(3, 6))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="no shared"):
            m.dif_test("g", model="items", reference="a", no_of_samples=20, seed=1, omnibus=False)
        m.dif_test("g", model="global", reference="a", no_of_samples=20, seed=1, omnibus=False)
    assert len(m.dif_table) == 6


def test_std_residuals_plot_dpi_and_deprecated_plot_density(tmp_path):
    """std_residuals_plot takes dpi= like every other plot; plot_density= still works, with a FutureWarning."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from raschpy.simulation import SLM_Sim, PCM_Sim
    sims = [
        (rp.SLM, SLM_Sim(no_of_items=6, no_of_persons=150, seed=1), {}),
        (rp.PCM, PCM_Sim(no_of_items=5, no_of_persons=150, max_score_vector=[2] * 5, seed=1), {}),
        (rp.RSM, _rsm_sim(no_of_items=5, no_of_persons=150, max_score=2, seed=1), {"max_score": 2}),
    ]
    _, mf = _make_mfrm()
    objs = []
    for cls, sim, kw in sims:
        objs.append(cls(sim.responses, **kw))
    objs.append(mf)
    for i, m in enumerate(objs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit_statistics()
            m.std_residuals_plot(filename=str(tmp_path / f"a{i}"), dpi=50)
        with pytest.warns(FutureWarning, match="plot_density"):
            m.std_residuals_plot(filename=str(tmp_path / f"b{i}"), plot_density=50)
        plt.close("all")
    assert len(list(tmp_path.iterdir())) == 8


def test_mfrm_sandwich_unused_extreme_category_and_extreme_facet_element_se():
    """MFRM falls back to the bootstrap when the lowest or highest category is unused (as for a middle
    one), and reports NaN standard errors for a facet element that used only one extreme category."""
    import numpy as np
    sim = MFRM_Sim_Global(no_of_items=6, no_of_persons=300, no_of_facet_elements=5, max_score=3, seed=2)
    r = sim.responses.copy()
    m = rp.MFRM(r.where(r != 3, 2), max_score=3, validate=False)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m.calibrate(model="global")
        m.std_errors(model="global", no_of_samples=20, seed=1)
    assert m.se_method_global == "bootstrap"
    assert any("bootstrap rather than analytically" in str(x.message) for x in w)

    r = sim.responses.astype(float).copy()
    name = r.index.get_level_values(0).unique()[0]
    mask = r.index.get_level_values(0) == name
    vals = r.values.copy(); sub = vals[mask]; sub[~np.isnan(sub)] = 3; vals[mask] = sub
    r.loc[:, :] = vals
    for model in ("global", "items"):
        m = rp.MFRM(r, max_score=3, validate=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.calibrate(model=model)
            m.std_errors(model=model)
        se = getattr(m, f"rater_se_{model}")
        assert np.all(np.isnan(np.asarray(se.loc[name], float)))
        assert np.isfinite(np.asarray(se.drop(name), float)).all()


# ---------------------------------------------------------------------------
# Confidence bounds in the statistics tables
# ---------------------------------------------------------------------------

def _interval_models():
    from raschpy.simulation import PCM_Sim, RSM_Sim, SLM_Sim
    slm = SLM_Sim(no_of_items=8, no_of_persons=300, seed=1).responses
    pcm = PCM_Sim(no_of_items=6, no_of_persons=300, max_score_vector=[3] * 6, seed=1).responses
    rsm = RSM_Sim(no_of_items=6, no_of_persons=300, max_score=3, seed=1).responses
    mfrm = MFRM_Sim_Global(no_of_items=6, no_of_persons=300, no_of_facet_elements=4,
                           max_score=3, seed=1).responses
    return {
        "SLM": (lambda: rp.SLM(slm), ["item_stats_df"]),
        "PCM": (lambda: rp.PCM(pcm), ["item_stats_df", "threshold_stats_df", "category_stats_df"]),
        "RSM": (lambda: rp.RSM(rsm, max_score=3),
                ["item_stats_df", "threshold_stats_df", "category_stats_df"]),
        "MFRM": (lambda: rp.MFRM(mfrm, max_score=3),
                 ["item_stats_df", "threshold_stats_df", "category_stats_df", "rater_stats_df"]),
    }


def _bounds(table):
    return table[[c for c in table.columns if str(c).endswith("%")]]


@pytest.mark.parametrize("cls", ["SLM", "PCM", "RSM", "MFRM"])
def test_tables_recompute_bounds_for_a_new_interval(cls):
    """A table asking for confidence bounds once the standard errors are stored without them
    (PCM/RSM threshold_stats_df raised; category_stats_df left the columns out), or at another
    width (every table relabelled the old bounds), gets bounds at the width asked for: the same
    as from a fresh fit asked for that width directly."""
    make, tables = _interval_models()[cls]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in tables:
            m = make(); m.calibrate()
            m.std_errors(no_of_samples=30, seed=1)
            assert not _bounds(getattr(m, name)(interval=0.9, no_of_samples=30)).empty, name

            m = make(); m.calibrate()
            getattr(m, name)(interval=0.95, no_of_samples=30)
            changed = _bounds(getattr(m, name)(interval=0.5, no_of_samples=30))
            f = make(); f.calibrate()
            direct = _bounds(getattr(f, name)(interval=0.5, no_of_samples=30))
            assert list(changed.columns) == ["25.0%", "75.0%"], name
            pd.testing.assert_frame_equal(changed, direct, obj=name)


def test_mfrm_anchored_tables_recompute_bounds_for_a_new_interval():
    """As above, for MFRM's anchored standard errors (stored separately from the unanchored)."""
    sim, m = _make_mfrm(no_of_raters=4, seed=1)
    _, f = _make_mfrm(no_of_raters=4, seed=1)
    anchors = list(sim.responses.index.get_level_values(0).unique()[:2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for x in (m, f):
            x.calibrate(model="global")
            x.calibrate_anchor("global", anchors=anchors)
        m.item_stats_df(model="global", anchors=anchors, interval=0.95)
        changed = _bounds(m.item_stats_df(model="global", anchors=anchors, interval=0.5))
        direct = _bounds(f.item_stats_df(model="global", anchors=anchors, interval=0.5))
    pd.testing.assert_frame_equal(changed, direct)


@pytest.mark.parametrize("stretch, parent, attrs", [
    ("centrality", "thresholds", ["facet_effects_thresholds"]),
    ("pseudo_halo", "items", ["facet_effects_items"]),
    ("bistretch", "bivector", ["facet_effects_bivector", "facet_effects_bivector_items",
                               "facet_effects_bivector_thresholds", "facet_effects_matrix"]),
])
def test_pair_cpat_stretch_keeps_parent_results(stretch, parent, attrs):
    """A pair-cpat stretch model re-estimates its parent with the stretch model's settings. That re-estimate used to
    replace the parent's own stored results (unanchored and anchored), so model_selection's bootstrap compared
    the parent's refits with a grid the parent's own settings never produce. The parent's results must be those of
    a fresh object, and the stretch model's results those of a fresh object fitted the stretch model only."""
    sim, m = _make_mfrm(no_of_raters=5, seed=3)
    anchors = list(sim.responses.index.get_level_values(0).unique()[:2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, p = _make_mfrm(no_of_raters=5, seed=3)
        p.calibrate(model=parent, estimation="pair-cpat"); p.calibrate_anchor(parent, anchors)
        _, s = _make_mfrm(no_of_raters=5, seed=3)
        s.calibrate(model=stretch, estimation="pair-cpat"); s.calibrate_anchor(stretch, anchors)
        m.calibrate(model=parent, estimation="pair-cpat"); m.calibrate_anchor(parent, anchors)
        m.calibrate(model=stretch, estimation="pair-cpat"); m.calibrate_anchor(stretch, anchors)
    for a in attrs + [f"anchor_{a}" for a in attrs if a != "facet_effects_matrix"]:
        pd.testing.assert_frame_equal(getattr(m, a), getattr(p, a), obj=a)
    for a in (f"facet_effects_{stretch}", f"anchor_facet_effects_{stretch}"):
        pd.testing.assert_frame_equal(getattr(m, a), getattr(s, a), obj=a)


def test_mfrm_pickles():
    """MFRM's facet-named method aliases ({facet}_stats_df_{model}, {facet}_res_corr_analysis_{model}) were lambdas
    defined in __init__, so no MFRM object could be pickled (or sent to a multiprocessing worker)."""
    import pickle
    _, m = _make_mfrm(no_of_raters=3, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate(model="global")
        r = pickle.loads(pickle.dumps(m))
        pd.testing.assert_series_equal(r.facet_effects_global, m.facet_effects_global)
        assert r.rater_stats_df_global.func.__self__ is r


def test_kc_scores_corrects_low_rank_person_contributions():
    """Rasch._kc_scores eigendecomposed the non-symmetric I - B_n B^+, whose eigenvector matrix is singular when a
    person's bread contribution B_n has low rank (e.g. RSM with each person answering 3 of 10 items), so the
    Kauermann-Carroll correction was silently left out for whole chunks of persons. Every person must get
    (I - B_n B^+)^(-1/2) u_n."""
    from scipy.linalg import fractional_matrix_power
    from raschpy.base import Rasch
    rng = np.random.default_rng(1)
    N, p = 200, 6
    G = rng.normal(size=(N, p, 1)) / np.sqrt(N)
    Bn = G @ G.transpose(0, 2, 1)
    A = np.linalg.pinv(Bn.sum(0))
    U = rng.normal(size=(N, p)) / np.sqrt(N)
    out = Rasch._kc_scores(U, lambda sl: Bn[sl], A)
    exact = np.array([np.real(fractional_matrix_power(np.eye(p) - b @ A, -0.5)) @ u for u, b in zip(U, Bn)])
    np.testing.assert_allclose(out, exact, atol=1e-12)


@pytest.mark.parametrize("model", ["items", "bistretch", "mixed"])
def test_mfrm_refit_does_not_keep_the_previous_fit_results(model):
    """Methods compute derived results (fit matrices, fit statistics, CSEM, stats tables, SE tables) when they are
    missing and reuse them when present, so after a refit fit_statistics() and the stats tables kept reporting the
    previous fit, and a 'mixed' refit on other representations made recovery_stats() fail on a missing SE table.
    A refitted object must give what a fresh object fitted the same way gives."""
    from raschpy.simulation import MFRM_Sim
    sim = MFRM_Sim(5, 200, 4, 3, model="mixed", rater_models=["global", "items", "bivector", "bistretch"], seed=2)
    if model == "mixed":
        first = dict(model="mixed", rater_models=["global"] * 4)
        second = dict(model="mixed", rater_models=["items", "thresholds", "centrality", "bistretch"])
    else:
        first, second = dict(model=model, estimation="cml"), dict(model=model, estimation="cp-full-rcl")

    def pipeline(m):
        m.std_errors(model=model)
        m.person_estimates(model=model)
        m.fit_statistics(model=model)
        m.rater_stats_df(model=model)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = rp.MFRM(sim, max_score=3, validate=False)
        a.calibrate(**first)
        pipeline(a)
        a.calibrate(**second)
        pipeline(a)
        b = rp.MFRM(sim, max_score=3, validate=False)
        b.calibrate(**second)
        pipeline(b)
        for name in (f"item_infit_ms_{model}", f"rater_outfit_ms_{model}", f"csem_vector_{model}",
                     f"person_reliability_{model}"):
            np.testing.assert_allclose(np.asarray(getattr(a, name), float), np.asarray(getattr(b, name), float),
                                       atol=1e-10)
        if model == "mixed":
            a.recovery_stats(model="mixed", plot=False)
        assert a.no_of_items == 5 and callable(a.rater_stats_df_items)


def test_non_cml_refit_drops_the_cml_notes():
    """A CML fit's notes (cml_dropped_responses, cml_unused_categories) stayed after a refit with another
    estimation, describing a fit that no longer existed."""
    from raschpy.simulation import RSM_Sim
    sim = RSM_Sim(6, 200, 3, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = rp.RSM(sim)
        m.calibrate(estimation="cml")
        assert hasattr(m, "cml_unused_categories")
        m.calibrate(estimation="pair-cpat")
        assert not hasattr(m, "cml_unused_categories") and not hasattr(m, "cml_dropped_responses")


def _gfit_pcm():
    from raschpy.simulation import PCM_Sim

    I = 8
    r = PCM_Sim(no_of_items=I, no_of_persons=240, max_score_vector=[3] * I,
                manual_items=list(np.linspace(-1.2, 1.2, I)), manual_thresholds=[[-0.8, 0.0, 0.8]] * I,
                seed=11).responses
    m = rp.PCM(r, max_score_vector=[3] * I, validate=False)
    m.calibrate()
    return m


def test_pcm_rcl_global_fit_applies_kauermann_carroll():
    """PCM 'cp-full-rcl' global_fit ignored se_correction (its RCL sandwich had no Kauermann-Carroll path) while
    the summary reported 'kauermann-carroll'. The per-person breads must sum (with the ridge) to the information."""
    from raschpy import _rcl

    m = _gfit_pcm()
    assert m.estimation == "cp-full-rcl"
    names, st = list(m.item_names), m._rcl_state
    Ks = [int(k) for k in m.max_score_vector.reindex(names)]
    X = np.array(m.responses.loc[:, names], float)
    B = _rcl.pcm_person_bread(X, Ks, st["b"], st.get("cpat", False)).sum(0)
    Pb = (m._ridge_penalty(Ks, m.ridge, group_widths=m.RCL_RIDGE_GROUP_WIDTHS,
                           two_used=m._two_categories_used(names)) if m.ridge > 0 else 0.0)
    np.testing.assert_allclose(st["A"].T @ (B + Pb) @ st["A"], st["info"], atol=1e-8)
    v0, v1 = (np.diag(m._rcl_covariance(small_sample=s)[0]) for s in (False, True))
    assert np.all(v1 > v0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w_kc = m.global_fit(split="random", seed=1)["statistic"]
        w_none = m.global_fit(split="random", seed=1, se_correction=None)["statistic"]
    assert w_kc < w_none


def test_global_fit_f_reference_and_welch_deprecated():
    """global_fit's Wald test uses the multivariate Welch F reference (Nel and van der Merwe, 1986) from the two
    groups' covariances and sizes; welch= warns, and welch=True gives the previous smaller-group reference."""
    from scipy.stats import f

    m = _gfit_pcm()
    m.exogenous = pd.DataFrame({"g": np.where(np.arange(len(m.responses)) % 10 < 3, "a", "b")},
                               index=m.responses.index)
    rec, orig = [], type(m)._global_fit_params

    def spy(mm, *a, **k):
        out = orig(mm, *a, **k)
        rec.append(out)
        return out

    m._global_fit_params = spy
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = m.global_fit(covariate="g").copy()
    (lab, e1, V1, ok1, blk), (_, e2, V2, ok2, _) = rec[-2:]
    assert lab == rec[-1][0]
    idx = np.flatnonzero(ok1 & ok2)
    C = np.eye(len(idx)) - 1.0 / len(idx)
    A, B = C @ V1[np.ix_(idx, idx)] @ C.T, C @ V2[np.ix_(idx, idx)] @ C.T
    n1, n2 = s["group sizes"].values()
    w, Q = np.linalg.eigh(A + B)
    P = Q[:, w > 1e-10 * w.max()]
    A, B = P.T @ A @ P, P.T @ B @ P
    S = A + B
    nu = (np.trace(S @ S) + np.trace(S) ** 2) / sum(
        (np.trace(G @ G) + np.trace(G) ** 2) / (n - 1) for G, n in ((A, n1), (B, n2)))
    q, W = s["df"], s["statistic"]
    assert q == P.shape[1]
    np.testing.assert_allclose(s["denominator df"], nu - q + 1, rtol=1e-10)
    np.testing.assert_allclose(s["p-value"], f.sf(W * (nu - q + 1) / (q * nu), q, nu - q + 1), rtol=1e-10)
    assert nu < n1 + n2 - 2  # unequal groups (30/70): fewer df than the pooled two-sample form
    with pytest.warns(FutureWarning, match="welch"):
        t = m.global_fit(covariate="g", welch=False)
    assert t["p-value"] == s["p-value"]
    with pytest.warns(FutureWarning, match="welch"):  # deprecated previous reference: df from the smaller group
        t = m.global_fit(covariate="g", welch=True)
    n_s = min(n1, n2)
    assert t["statistic"] == W and t["denominator df"] == n_s - q
    np.testing.assert_allclose(t["p-value"], f.sf(W / q, q, n_s - q), rtol=1e-12)


def test_dif_welch_deprecated_t_default():
    """dif_test's Wald tests default to Welch's t (df column, p from t); welch= warns, welch=False gives z."""
    from scipy.stats import norm, t as t_dist
    from raschpy.simulation import SLM_Sim

    X = SLM_Sim(no_of_items=8, no_of_persons=240, manual_items=list(np.linspace(-1.2, 1.2, 8)), seed=4).responses
    exo = pd.DataFrame({"G": ["a"] * 120 + ["b"] * 120}, index=X.index)
    m = rp.SLM(X, exogenous=exo, validate=False)
    m.calibrate()
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        m.dif_test("G", reference="a", omnibus=False)
    d = m.dif_table.copy()
    np.testing.assert_allclose(d["p"], 2 * t_dist.sf(np.abs(d["t"]), d["df"]), rtol=1e-12)
    with pytest.warns(FutureWarning, match="welch"):
        m.dif_test("G", reference="a", omnibus=False, welch=False)
    assert "df" not in m.dif_table
    np.testing.assert_allclose(m.dif_table["p"], 2 * norm.sf(np.abs(d["t"])), rtol=1e-12)
    with pytest.warns(FutureWarning, match="welch"):
        m.dif_test("G", reference="a", omnibus=False, welch=True)
    np.testing.assert_allclose(m.dif_table["p"], d["p"], rtol=1e-12)


def test_wald_anchor_selection_uses_both_groups_and_t():
    """Anchor selection (DIF purification): each deviation's SE counts both groups' covariances and the item's
    own share of tc, the reference is t with Welch-Satterthwaite df, and swapping the groups gives the same
    selection (the previous rule used the focal SEs only, so it depended on which group was the reference)."""
    import numpy as np
    import pandas as pd
    from raschpy.base import Rasch

    rng = np.random.default_rng(7)
    n = 10
    names = [f"I{i}" for i in range(n)]
    A, B = rng.normal(size=(n, n)), rng.normal(size=(n, n))
    Vr = pd.DataFrame(A @ A.T / 40 + np.eye(n) * 0.01, index=names, columns=names)
    Vf = pd.DataFrame(B @ B.T / 15 + np.eye(n) * 0.01, index=names, columns=names)
    ref = pd.Series(rng.normal(size=n), index=names)
    foc = ref + rng.normal(scale=0.3, size=n)
    foc.iloc[0] += 2.0
    se_f, se_r = pd.Series(np.sqrt(np.diag(Vf)), index=names), pd.Series(np.sqrt(np.diag(Vr)), index=names)
    m = Rasch.__new__(Rasch)
    a = m._wald_anchor_selection(ref, foc, se_f, alpha=0.05, min_anchors=2, anchor_cov=Vr, observed_cov=Vf,
                                 n_anchor=400, n_observed=150)
    b = m._wald_anchor_selection(foc, ref, se_r, alpha=0.05, min_anchors=2, anchor_cov=Vf, observed_cov=Vr,
                                 n_anchor=150, n_observed=400)
    assert list(a["table"]["Selected"]) == list(b["table"]["Selected"])
    assert "I0" in a["dropped_anchors"]
    np.testing.assert_allclose(a["table"]["t"], -b["table"]["t"], rtol=1e-10)
    # the selected items' SEs and df from the formula
    keep = a["table"]["Selected"].to_numpy()
    w = 1 / (np.diag(Vr) + np.diag(Vf))
    wk = w * keep / (w * keep).sum()
    for i in np.where(keep)[0]:
        c = np.eye(n)[i] - wk
        vr, vf = c @ Vr.values @ c, c @ Vf.values @ c
        assert np.isclose(a["table"]["SE (deviation)"].iloc[i] ** 2, vr + vf)
        assert np.isclose(a["table"]["df"].iloc[i], (vr + vf) ** 2 / (vr**2 / 399 + vf**2 / 149))
    # fixed anchors (calibrate_anchor): no anchor variance, t on n_observed - 1
    c = m._wald_anchor_selection(ref, foc, se_f, alpha=0.05, min_anchors=2, observed_cov=Vf, n_observed=150)
    assert (c["table"]["df"].dropna() == 149).all()


def test_rsm_anchor_category_width_test_uses_t():
    """RSM calibrate_anchor(anchor_thresholds=...): the per-category width test refers Difference / SE to a
    t-distribution on persons - 1 df (the given widths are fixed), and the omnibus test is a Wald F; both use the
    Kauermann-Carroll corrected sandwich covariance."""
    import warnings
    import numpy as np
    import pandas as pd
    from scipy import stats
    import raschpy as rp
    from raschpy.simulation import RSM_Sim

    X = RSM_Sim(no_of_items=8, no_of_persons=40, max_score=3, manual_items=list(np.linspace(-1, 1, 8)),
                manual_thresholds=[-0.8, 0.0, 0.8], seed=11).responses
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = rp.RSM(X, max_score=3, validate=False)
        m.calibrate()
        m.calibrate_anchor(pd.Series(np.linspace(-1, 1, 8), index=X.columns),
                           anchor_thresholds=pd.Series([-0.8, 0.0, 0.8]), selection_method="none", plot=False)
    t = m.anchor_category_width_test
    assert (t["df"] == 39).all()
    np.testing.assert_allclose(t["t"], t["Difference"] / t["SE"])
    np.testing.assert_allclose(t["p"], 2 * stats.t.sf(np.abs(t["t"]), 39))
    # omnibus: W = d' V^-1 d on the widths' covariance, Hotelling F on persons - 1
    o = m.anchor_threshold_test
    d = t["Difference"].to_numpy(float)
    # Kauermann-Carroll corrected sandwich (as global_fit's default)
    V = (np.asarray(m._sandwich_covariance(small_sample=True)[1], float) if m.se_method == "sandwich"
         else np.cov(m.cat_width_bootstrap.to_numpy(float).T))
    np.testing.assert_allclose(t["SE"], np.sqrt(np.diag(V)))
    W = float(d @ np.linalg.solve(V, d))
    assert o["df"] == 2 and o["denominator df"] == 38
    assert np.isclose(o["W"], W)
    assert np.isclose(o["F"], W * 38 / (2 * 39))
    assert np.isclose(o["p"], stats.f.sf(W * 38 / (2 * 39), 2, 38))
    # the previous LR test's person-estimation arguments are deprecated
    import pytest
    with pytest.warns(FutureWarning, match="deprecated and has no effect"):
        m.calibrate_anchor(pd.Series(np.linspace(-1, 1, 8), index=X.columns),
                           anchor_thresholds=pd.Series([-0.8, 0.0, 0.8]), selection_method="none", plot=False,
                           max_iters=50)


def test_pcm_anchor_threshold_tests_are_wald_f():
    """PCM calibrate_anchor(anchor_thresholds=...): per-item and aggregate Wald tests of the category widths,
    W = d' V^-1 d from the threshold covariance, Hotelling F on persons - 1; the given offsets' centring does not
    matter (widths)."""
    import warnings
    import numpy as np
    import pandas as pd
    from scipy import stats
    import raschpy as rp
    from raschpy.simulation import PCM_Sim

    I, n = 6, 60
    X = PCM_Sim(no_of_items=I, no_of_persons=n, max_score_vector=[3] * I, manual_items=list(np.linspace(-1, 1, I)),
                manual_thresholds=[[-0.8, 0.0, 0.8]] * I, seed=5).responses
    cols = list(X.columns)
    given = {cols[0]: [-0.8, 0.0, 0.8], cols[1]: [-0.5, 0.5, 1.5]}  # second: shifted offsets, same widths 1, 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = rp.PCM(X, max_score_vector=[3] * I, validate=False)
        m.calibrate()
        m.calibrate_anchor(pd.Series(np.linspace(-1, 1, I), index=cols), anchor_thresholds=given,
                           selection_method="none", plot=False)
    t, agg = m.anchor_threshold_test, m.anchor_threshold_test_aggregate
    D = np.zeros((4, 6)); D[0:2, 0:3] = np.diff(np.eye(3), axis=0); D[2:4, 3:6] = np.diff(np.eye(3), axis=0)
    labels = [(c, k) for c in cols[:2] for k in (1, 2, 3)]
    if m.se_method in ("sandwich", "hessian"):
        Vt = pd.DataFrame(m._threshold_covariance(small_sample=True)[0], index=m.se_covariance.index,
                          columns=m.se_covariance.columns)
        V = D @ Vt.loc[labels, labels].to_numpy(float) @ D.T
    else:
        Xb = np.array([np.concatenate([np.diff(S.loc[c].values[:3].astype(float)) for c in cols[:2]])
                       for S in m.bootstrap_sample_thresholds.values()])
        V = np.cov(Xb.T)
    est = np.concatenate([np.diff(m.thresholds_uncentred.loc[c].values[:3].astype(float)) for c in cols[:2]])
    d = est - np.array([0.8, 0.8, 1.0, 1.0])
    W = float(d @ np.linalg.solve(V, d))
    assert agg["df"] == 4 and agg["denominator df"] == n - 4
    assert np.isclose(agg["W"], W)
    assert np.isclose(agg["p"], stats.f.sf(W * (n - 4) / (4 * (n - 1)), 4, n - 4))
    Wi = float(d[:2] @ np.linalg.solve(V[:2, :2], d[:2]))
    assert np.isclose(t.loc[cols[0], "W"], Wi) and t.loc[cols[0], "df"] == 2
    assert np.isclose(t.loc[cols[0], "p"], stats.f.sf(Wi * (n - 2) / (2 * (n - 1)), 2, n - 2))


def test_item_restscore_conditional_monte_carlo():
    """fit_statistics(conditional=True): the item-restscore test refers the observed gamma to its distribution in
    datasets drawn given each person's total (studentised by default; raw Monte Carlo p as an option)."""
    import warnings
    import numpy as np
    import pandas as pd
    import pytest
    from scipy import stats
    import raschpy as rp
    from raschpy import _esf
    from raschpy.simulation import PCM_Sim

    X = PCM_Sim(no_of_items=8, no_of_persons=200, max_score_vector=[2] * 8, manual_items=list(np.linspace(-1, 1, 8)),
                manual_thresholds=[[-0.5, 0.5]] * 8, seed=9).responses
    X.iloc[::5, 1] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = rp.PCM(X, max_score_vector=[2] * 8)
        m.calibrate()
        m.fit_statistics(conditional=True, se=False, conditional_samples=200, seed=3)
    t = m.item_restscore_table
    names = list(m.item_names)
    Xa = np.array(m.responses.loc[:, names], float)
    np.testing.assert_allclose(t["Observed gamma"], _esf.restscore_gammas(Xa, [2] * 8, np.arange(8)), atol=1e-12)
    np.testing.assert_allclose(t["z"], (t["Observed gamma"] - t["Simulated mean"]) / t["Simulated SD"])
    np.testing.assert_allclose(t["p"], 2 * stats.norm.sf(np.abs(t["z"])))
    # the draws are at the null fit's thresholds, reproducible from the seed
    rng = m._restscore_rng(3)
    sims = _esf.restscore_monte_carlo(Xa, m._conditional_null(names)[0], [2] * 8, np.arange(8), 200, rng)
    np.testing.assert_allclose(t["Simulated mean"], sims.mean(0))
    np.testing.assert_allclose(t["Simulated SD"], sims.std(0, ddof=1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit_statistics(conditional=True, se=False, conditional_samples=200, seed=3, restscore_p_method="monte-carlo")
    dev = np.abs(sims - sims.mean(0))
    p_mc = (1 + (dev >= np.abs(t["Observed gamma"].values - sims.mean(0)) - 1e-12).sum(0)) / 201
    np.testing.assert_allclose(m.item_restscore_table["p"], p_mc)
    with pytest.raises(ValueError, match="restscore_p_method"):
        m.fit_statistics(conditional=True, se=False, restscore_p_method="asymptotic")


def test_reported_ses_are_kc_and_tests_use_t():
    """F audit 2026-11-15: std_errors() reports the sandwich with the Kauermann-Carroll small-sample correction by
    default (se_correction=None: uncorrected), with t intervals on persons - 1; recovery_stats() refers item-side
    error / SE to t on persons - 1 with those SEs (persons stay z), and category_stats_df()'s Prop disordered with
    analytic SEs is the t probability of a negative width."""
    from scipy import stats
    from raschpy.simulation import RSM_Sim, PCM_Sim
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = rp.RSM(RSM_Sim(no_of_items=8, no_of_persons=60, max_score=3, seed=4))
        r.calibrate()
        r.std_errors(interval=0.95)
        r.recovery_stats(plot=False)
        cs = r.category_stats_df()
    n = r.no_of_persons
    assert r.se_correction == "kauermann-carroll"
    Vi, Vw = r._sandwich_covariance(small_sample=True)
    np.testing.assert_allclose(r.item_se.values, np.sqrt(np.diag(Vi)))
    np.testing.assert_allclose(r.cat_width_se.values, np.sqrt(np.diag(Vw)))
    q = stats.t.ppf(0.975, n - 1)
    np.testing.assert_allclose(r.item_high - r.items.reindex(r.item_se.index), q * r.item_se)
    t = r.recovery.items.table.loc[r.item_names]
    np.testing.assert_allclose(t["SE"], r.item_se.loc[r.item_names])
    assert (t["df"] == n - 1).all()
    np.testing.assert_allclose(t["p"], 2 * stats.t.sf(np.abs(t["error"] / t["SE"]), n - 1))
    assert "z" in r.recovery.persons.table and "df" not in r.recovery.persons.table
    widths = np.diff(r.thresholds.values)
    np.testing.assert_allclose(cs["Prop disordered"], stats.t.cdf(-widths / np.sqrt(np.diag(Vw)), n - 1).round(3))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r.std_errors(se_correction=None)
    assert r.se_correction is None
    np.testing.assert_allclose(r.item_se.values, np.sqrt(np.diag(r._sandwich_covariance()[0])))
    with pytest.raises(ValueError, match="se_correction"):
        r.std_errors(se_correction="mancl-derouen")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pm = rp.PCM(PCM_Sim(no_of_items=6, no_of_persons=60, max_score_vector=[3] * 6, seed=4))
        pm.calibrate()
        pm.std_errors()
    Vt, _ = pm._threshold_covariance(small_sample=True)
    np.testing.assert_allclose(pm.se_covariance.to_numpy(), Vt)
