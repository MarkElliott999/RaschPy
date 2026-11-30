"""save_stats() includes the category statistics table (PCM, RSM, MFRM)."""
import os
import warnings

import numpy as np
import pandas as pd
import pytest

import raschpy as rp


def _poly(seed=1, N=300, I=6, K=3):
    rng = np.random.default_rng(seed)
    tau = np.array([-0.8, 0.0, 0.8])[:K]
    loc = np.linspace(-1, 1, I)
    th = rng.normal(0, 1.2, N)
    X = np.zeros((N, I))
    for i in range(I):
        lp = np.c_[np.zeros(N), np.cumsum(th[:, None] - (loc[i] + tau)[None, :], 1)]
        P = np.exp(lp - lp.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        X[:, i] = (P.cumsum(1) > rng.random((N, 1))).argmax(1)
    return pd.DataFrame(X, columns=[f"Q{i + 1}" for i in range(I)])


def _models():
    df = _poly()
    from raschpy.simulation import MFRM_Sim

    sim = MFRM_Sim(no_of_items=4, no_of_persons=150, no_of_facet_elements=3, max_score=2, model="global", seed=6)
    return [
        ("pcm", lambda: rp.PCM(df, max_score_vector=[3] * 6), {}, "category_stats"),
        ("rsm", lambda: rp.RSM(df, max_score=3), {}, "category_stats"),
        ("mfrm", lambda: rp.MFRM(sim.responses), {"model": "global"}, "category_stats_global"),
    ]


@pytest.mark.parametrize("fmt", ["csv", "xlsx"])
@pytest.mark.parametrize("which", [0, 1, 2])
def test_save_stats_writes_category_table(tmp_path, which, fmt):
    name, make, kw, attr = _models()[which]
    m = make()
    base = str(tmp_path / name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.save_stats(filename=base, format=fmt, no_of_samples=10, **kw)
    table = getattr(m, attr)
    assert len(table) > 0
    if fmt == "csv":
        path = f"{base}_category_stats.csv"
        assert os.path.exists(path)
        saved = pd.read_csv(path)
    else:
        sheets = pd.read_excel(f"{base}.xlsx", sheet_name=None)
        assert "Category statistics" in sheets
        saved = sheets["Category statistics"]
    np.testing.assert_allclose(saved["Estimate"].to_numpy(float), table["Estimate"].to_numpy(float))


def test_save_stats_grouped_pcm(tmp_path):
    m = rp.PCM(_poly(), max_score_vector=[3] * 6)
    m.calibrate(scale_groups={"A": ["Q1", "Q2", "Q3"]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.save_stats(filename=str(tmp_path / "g"), format="xlsx", no_of_samples=10)
    sheets = pd.read_excel(tmp_path / "g.xlsx", sheet_name=None)
    cat = sheets["Category statistics"]
    assert list(cat["Scale group"].dropna()) == ["A", "Q4", "Q5", "Q6"]


@pytest.mark.parametrize("correction, col", [("bh", "p (BH)"), ("bonferroni", "p (Bonferroni)"), (None, None)])
def test_local_dependence_gamma_correction(correction, col):
    m = rp.PCM(_poly(), max_score_vector=[3] * 6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate()
        t = m.local_dependence_gamma(correction=correction)
    adj = t["p"] if col is None else t[col]
    if col == "p (Bonferroni)":
        np.testing.assert_allclose(adj, np.minimum(t["p"] * len(t), 1.0))
    assert ((adj <= 0.05) == t["Flagged"]).all()
    assert m.local_dependence_gamma_info["correction"] == correction
    if col is None:
        assert "p (BH)" not in t and "p (Bonferroni)" not in t
