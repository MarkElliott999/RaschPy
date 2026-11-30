"""v2.1.0 category_measures_df(): observed and expected mean measures per category (PCM, RSM; MFRM pooled and
per facet element)."""
import warnings

import numpy as np
import pytest

import raschpy as rp
from raschpy import simulation as S


def _q(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


def test_pcm_per_item_and_rsm_pooled():
    p = rp.PCM(S.PCM_Sim(5, 500, [2, 3, 3, 2, 3], seed=1), validate=False)
    _q(p.calibrate)
    t = _q(p.category_measures_df)
    assert list(t.columns) == ["Observed mean measure", "Expected mean measure", "Mean measure disordered"]
    assert len(t.loc["Item_1"]) == 3 and len(t.loc["Item_2"]) == 4 and not t["Mean measure disordered"].any()
    assert (t.groupby(level=0)["Observed mean measure"].apply(lambda s: s.is_monotonic_increasing)).all()
    with pytest.raises(ValueError, match="same maximum score"):
        p.category_measures_df(by="all")
    r = rp.RSM(S.RSM_Sim(6, 500, 3, seed=1), validate=False)
    _q(r.calibrate)
    t = _q(r.category_measures_df)
    assert list(t.index) == [0, 1, 2, 3]
    np.testing.assert_allclose(t["Observed mean measure"], t["Expected mean measure"], atol=0.15)
    with pytest.raises(ValueError, match="polytomous"):
        rp.SLM(S.SLM_Sim(5, 100, seed=1), validate=False).category_measures_df()


def test_mfrm_flags_a_reversing_rater():
    sim = S.MFRM_Sim(5, 300, 6, 3, model="global", seed=2)
    resp = sim.responses.copy()
    resp.loc["Rater_5"] = (3 - resp.loc["Rater_5"]).to_numpy()
    m = _q(rp.MFRM, resp, max_score=3, validate=False)
    _q(m.calibrate, model="global")
    pooled = _q(m.category_measures_df, model="global")
    per = m.category_measures_raters_global
    assert list(pooled.index) == [0, 1, 2, 3] and per.index.names == ["Rater", "Category"]
    assert per.loc["Rater_5", "Mean measure disordered"].sum() == 3
    assert not per.loc["Rater_1", "Mean measure disordered"].any()


def test_increases_in_threshold_tables_are_one_under_fit():
    r = rp.RSM(S.RSM_Sim(8, 1000, 3, seed=11), validate=False)
    _q(r.calibrate)
    t = _q(r.threshold_stats_df)
    assert {"Observed increase", "Observed increase SE", "Expected increase", "Increase ratio"} <= set(t.columns)
    assert abs(t["Increase ratio"].mean() - 1) < 0.05
    cm = r.category_measures_df()
    assert (cm["Observed mean measure"] - cm["Expected mean measure"]).abs().max() < 0.05
    p = rp.PCM(S.PCM_Sim(6, 600, [3] * 6, seed=2), validate=False)
    _q(p.calibrate, scale_groups={"A": ["Item_1", "Item_2", "Item_3"]})
    t = _q(p.threshold_stats_df)
    assert t.loc["A", "Increase ratio"].notna().all()


def test_save_stats_exports_category_measures(tmp_path):
    p = rp.PCM(S.PCM_Sim(4, 300, [2, 3, 3, 2], seed=1), validate=False)
    _q(p.calibrate)
    _q(p.save_stats, str(tmp_path / "pcm"))
    assert (tmp_path / "pcm_category_measures.csv").exists()
    m = _q(rp.MFRM, S.MFRM_Sim(4, 200, 4, 3, model="global", seed=1), max_score=3, validate=False)
    _q(m.calibrate, model="global")
    _q(m.save_stats, model="global", filename=str(tmp_path / "mfrm"))
    assert (tmp_path / "mfrm_category_measures.csv").exists()
    assert (tmp_path / "mfrm_category_measures_raters.csv").exists()
