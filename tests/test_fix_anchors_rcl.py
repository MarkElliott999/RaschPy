"""calibrate_anchor(fix_anchors=True) with pairwise conditional (composite) likelihood estimates."""
import warnings

import numpy as np
import pandas as pd
import pytest

import raschpy as rp


def _data(K, seed=3, N=800, I=10, miss=0.0):
    rng = np.random.default_rng(seed)
    loc = np.linspace(-1, 1, I)
    tau = np.array([-0.6, 0.0, 0.6])[:K] if K > 1 else np.zeros(1)
    th = rng.normal(0, 1.2, N)
    X = np.zeros((N, I))
    for i in range(I):
        lp = np.c_[np.zeros(N), np.cumsum(th[:, None] - (loc[i] + tau)[None, :], 1)]
        P = np.exp(lp - lp.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        X[:, i] = (P.cumsum(1) > rng.random((N, 1))).argmax(1)
    X[rng.random(X.shape) < miss] = np.nan
    return pd.DataFrame(X, columns=[f"I{i}" for i in range(I)])


def _model(kind, df):
    if kind == "slm":
        return rp.SLM(df, validate=False)
    if kind == "rsm":
        return rp.RSM(df, max_score=3, validate=False)
    return rp.PCM(df, max_score_vector=[3] * df.shape[1], validate=False)


def _anchor(m, anchors, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate_anchor(anchors, plot=False, selection_method="none", min_anchors=2, **kw)


@pytest.mark.parametrize("kind, K, estimation, kw", [
    ("slm", 1, "cp-full-rcl", {}),
    ("rsm", 3, "cp-full-rcl", {}),
    ("rsm", 3, "cpat-rcl", {}),
    ("pcm", 3, "cp-full-rcl", {}),
    ("pcm", 3, "cpat-rcl", {}),
    ("pcm", 3, "cp-full-rcl", {"scale_groups": {"A": ["I0", "I1", "I2"], "B": ["I3", "I4", "I5", "I6"]}}),
])
@pytest.mark.parametrize("miss", [0.0, 0.2])
def test_fixed_anchors_reproduce_a_shift(kind, K, estimation, kw, miss):
    """Anchors at the estimates plus a constant: the composite fit with them fixed is the estimates plus that
    constant for every item, which holds only if it maximises the object's own objective (smoothing, penalties)."""
    m = _model(kind, _data(K, miss=miss))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate(estimation=estimation, **kw)
    est = m.items.copy()
    _anchor(m, est.iloc[:5] + 0.4, fix_anchors=True)
    np.testing.assert_allclose(m.anchor_items.to_numpy(float), (est + 0.4).to_numpy(float), atol=2e-6)
    assert m.anchor_cml is None and m.anchor_rcl.convergence["converged"]
    se = m.anchor_rcl.item_se
    assert (se.iloc[:5] == 0).all() and (se.iloc[5:] > 0).all()
    assert m.anchor_summary["Anchors fixed (RCL)"] == 5


@pytest.mark.parametrize("kind, K", [("slm", 1), ("rsm", 3), ("pcm", 3)])
def test_default_fixes_the_anchors(kind, K):
    m = _model(kind, _data(K))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate()
    _anchor(m, m.items.iloc[:5] + 0.4)
    assert m.anchor_rcl is not None and m.anchor_cml is None
    _anchor(m, m.items.iloc[:5] + 0.4, fix_anchors=False)
    assert m.anchor_rcl is None


def test_rsm_unused_category_defaults_to_the_translation():
    df = _data(3)
    df = df.where(df != 2, 1)
    m = rp.RSM(df, max_score=3, validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate()
    _anchor(m, m.items.iloc[:5])
    assert m.anchor_rcl is None


def test_pair_estimates_refuse_fix_anchors():
    m = _model("pcm", _data(3))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate(estimation="pair", method="cos")
    with pytest.raises(ValueError, match="fix_anchors=True needs CML or pairwise conditional likelihood"):
        _anchor(m, m.items.iloc[:5], fix_anchors=True)


def test_slm_pair_log_lik_is_the_same_likelihood():
    df = _data(1)
    a, b = _model("slm", df), _model("slm", df)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a.calibrate(estimation="cp-full-rcl")
        b.calibrate(estimation="pair", method="log-lik")
    anchors = a.items.iloc[:5] + 0.3
    _anchor(a, anchors, fix_anchors=True)
    _anchor(b, anchors, fix_anchors=True)
    np.testing.assert_allclose(a.anchor_items.to_numpy(float), b.anchor_items.to_numpy(float), atol=1e-6)


def test_rsm_unused_category_refuses():
    df = _data(3)
    df = df.where(df != 2, 1)
    m = rp.RSM(df, max_score=3, validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate()
    with pytest.raises(ValueError, match="not available when a score category is unused"):
        _anchor(m, m.items.iloc[:5], fix_anchors=True)
