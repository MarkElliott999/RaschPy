"""dif_test()'s composite likelihood ratio tests ('cp-full-rcl'/'cpat-rcl'): per-item and omnibus."""
import warnings

import numpy as np
import pandas as pd
import pytest

import raschpy as rp
from raschpy import _rcl, _selection


def _data(K, seed=1, N=800, I=8, dif=None):
    rng = np.random.default_rng(seed)
    loc = np.linspace(-1, 1, I)
    tau = np.array([-0.6, 0.0, 0.6])[:K] if K > 1 else np.zeros(1)
    th = rng.normal(0, 1.2, N)
    foc = np.arange(N) % 2 == 1
    X = np.zeros((N, I))
    for i in range(I):
        d = np.tile(loc[i] + tau, (N, 1))
        if dif and i in dif:
            d[foc] += dif[i]
        lp = np.c_[np.zeros(N), np.cumsum(th[:, None] - d, 1)]
        P = np.exp(lp - lp.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        X[:, i] = (P.cumsum(1) > rng.random((N, 1))).argmax(1)
    df = pd.DataFrame(X, columns=[f"I{i}" for i in range(I)])
    exo = pd.DataFrame({"g": np.where(foc, "f", "r")}, index=df.index)
    return df, exo


def _model(kind, df, exo):
    if kind == "slm":
        return rp.SLM(df, exogenous=exo, validate=False)
    if kind == "rsm":
        return rp.RSM(df, max_score=3, exogenous=exo, validate=False)
    return rp.PCM(df, max_score_vector=[3] * df.shape[1], exogenous=exo, validate=False)


@pytest.mark.parametrize("kind, K", [("slm", 1), ("rsm", 3), ("pcm", 3)])
def test_composite_omnibus_matches_direct_nested_fits(kind, K):
    """The omnibus statistic is 2 x (composite log-likelihood with focal location shifts - pooled), both fits
    unpenalised here (no ridge for SLM/RSM; PCM with ridge=0)."""
    df, exo = _data(K)
    m = _model(kind, df, exo)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate(**({"ridge": 0} if kind == "pcm" else {}))
        m.dif_test("g", reference="r")
    X, names, Ks, foc = m._composite_dif_data(df.index[~exo["g"].eq("f").to_numpy()], df.index[exo["g"].eq("f").to_numpy()])
    A0 = m._composite_dif_free_design(names, Ks)
    f0 = _rcl.fit_pcm(X, Ks, np.zeros(sum(Ks)), A=A0)
    # H1: every item's focal responses in their own columns, each focal item's location free (less a common shift)
    I = len(names)
    Xa = np.hstack([np.where(foc[:, None], np.nan, X), np.where(foc[:, None], X, np.nan)])
    p = sum(Ks)
    S = np.zeros((2 * p, I))
    off = np.concatenate([[0], np.cumsum(Ks)])
    for i in range(I):
        S[p + off[i]:p + off[i + 1], i] = 1.0
    A1 = np.hstack([np.vstack([A0, A0]), S @ _rcl.zero_sum_basis(I)])
    f1 = _rcl.fit_pcm(Xa, Ks + Ks, np.concatenate([f0["b"], f0["b"]]), A=A1)
    lr = 2 * (f1["ll"] - f0["ll"])
    np.testing.assert_allclose(m.dif_omnibus_table["LR"].iloc[0], lr, rtol=1e-6, atol=1e-6)
    assert m.dif_omnibus_table["df"].iloc[0] == I - 1


def test_per_item_lr_links_through_anchors():
    """Items left out of the anchor set shift freely in both fits of the per-item test: a large DIF item does
    not make a DIF-free item's test reject."""
    df, exo = _data(3, seed=4, N=2000, dif={0: 1.2})
    m = _model("pcm", df, exo)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate()
        m.dif_test("g", reference="r", test="both")
    t = m.dif_table
    assert not bool(t.loc["I0", "Selected"])
    assert t.loc["I0", "p_LR"] < 1e-6
    assert (t.drop("I0")["p_LR"] > 0.001).all()


@pytest.mark.parametrize("kind, K", [("slm", 1), ("rsm", 3), ("pcm", 3)])
def test_composite_tests_run_and_differ_from_pair(kind, K):
    df, exo = _data(K, seed=2)
    out = {}
    for est in ("cp-full-rcl", "pair-cpat" if kind == "rsm" else "pair"):
        m = _model(kind, df, exo)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.calibrate(estimation=est)
            m.dif_test("g", reference="r", test="both")
        out[est] = (m.dif_omnibus_table["LR"].iloc[0], m.dif_table["p_LR"].to_numpy(float))
        assert np.all((0 <= out[est][1]) & (out[est][1] <= 1))
    assert out["cp-full-rcl"][0] != pytest.approx(out["pair-cpat" if kind == "rsm" else "pair"][0])


@pytest.mark.parametrize("kind, K", [("slm", 1), ("rsm", 3), ("pcm", 3)])
def test_cml_per_item_lr_is_conditional(kind, K):
    """CML estimates: the per-item LR test is a conditional likelihood ratio between nested CML fits (the tested
    item's focal location shifted; the items left out of the anchors shifted in both fits), on chi-square(1)."""
    from scipy.stats import chi2

    from raschpy import _esf

    df, exo = _data(K, seed=4, N=1500, dif={0: 0.8})
    m = _model(kind, df, exo)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate(estimation="cml")
        m.dif_test("g", reference="r", test="both")
    t = m.dif_table
    assert t.loc["I0", "p_LR"] < 1e-6 and not bool(t.loc["I0", "Selected"])
    assert (t.drop("I0")["p_LR"] > 0.001).all()
    # item I3 directly: H0 frees I0 (left out of the anchors) for the focal persons; H1 also I3
    pooled = _model(kind, df, exo)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pooled.calibrate(estimation="cml")
    names = list(pooled.item_names)
    Ks = [int(k) for k in pooled._cml_max_scores(names)]
    b0 = np.concatenate(pooled._cml_threshold_list(names))
    A0 = pooled._cml_design(len(b0))
    X = df[names].to_numpy(float)
    foc = exo["g"].eq("f").to_numpy()
    lr_direct = []
    for free in (["I0"], ["I0", "I3"]):
        idx = [names.index(c) for c in free]
        Xa = np.hstack([X, np.full((len(X), len(idx)), np.nan)])
        Xa[np.ix_(foc, np.arange(X.shape[1], X.shape[1] + len(idx)))] = X[np.ix_(foc, idx)]
        Xa[np.ix_(foc, idx)] = np.nan
        off = np.concatenate([[0], np.cumsum(Ks)])
        rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in idx])
        S = np.zeros((len(b0) + len(rows), len(idx)))
        r = len(b0)
        for j, i in enumerate(idx):
            S[r:r + Ks[i], j] = 1.0
            r += Ks[i]
        A = np.hstack([np.vstack([A0, A0[rows]]), S])
        Q = None
        if getattr(pooled, "_cml_Pb", None) is not None:
            q = A0.T @ pooled._cml_Pb @ A0
            Q = np.zeros((A.shape[1],) * 2)
            Q[:q.shape[0], :q.shape[0]] = q
        f = _esf.fit_cml(Xa, A, np.concatenate([b0, b0[rows]]), Ks + [Ks[i] for i in idx], penalty=Q)
        lr_direct.append(f["ll"])
    lr = 2 * (lr_direct[1] - lr_direct[0])
    np.testing.assert_allclose(t.loc["I3", "LR"], max(lr, 0.0), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(t.loc["I3", "p_LR"], chi2.sf(max(lr, 0.0), 1), rtol=1e-5, atol=1e-8)
