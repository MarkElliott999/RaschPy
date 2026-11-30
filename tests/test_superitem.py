"""v2.1.0 superitem analysis of local item dependence: superitem_test(), superitem_plot(), dif_test(split=),
dif_difference_plot()."""
import itertools
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest

import raschpy as rp
from raschpy.base import Rasch

matplotlib.use("Agg")


def _create_pcm_item(diffs):  # the author's reference code (SLM_to_PCM note)
    n = len(diffs)
    el = [sum(np.exp([-sum(i) for i in itertools.combinations(diffs, k)])) for k in range(n + 1)]
    return [np.log(el[i] / el[i + 1]) for i in range(n)]


@pytest.mark.parametrize("diffs", [[0.0, 0.0], [0.3, -1.2, 2.0], list(np.random.default_rng(1).normal(0, 1.5, 7))])
def test_theoretical_superitem_matches_the_subset_sums(diffs):
    got = Rasch._superitem_thresholds([np.array([d]) for d in diffs])
    np.testing.assert_allclose(got, _create_pcm_item(diffs), atol=1e-12)


def test_equal_difficulties_give_the_binomial_thresholds():
    n = 5
    got = Rasch._superitem_thresholds([np.zeros(1)] * n)
    np.testing.assert_allclose(got, [np.log(i) - np.log(n - i + 1) for i in range(1, n + 1)], atol=1e-14)


def test_pcm_superitem_has_the_sum_response_function():
    rng = np.random.default_rng(2)
    items = [np.sort(rng.normal(0, 1, k)) + rng.normal() for k in (2, 3, 1, 4)]
    sup = Rasch._superitem_thresholds(items)

    def probs(d, th):
        lp = np.r_[0, np.cumsum(th - np.asarray(d))]
        p = np.exp(lp - lp.max())
        return p / p.sum()

    for th in np.linspace(-4, 4, 9):
        conv = np.array([1.0])
        for d in items:
            conv = np.convolve(conv, probs(d, th))
        np.testing.assert_allclose(conv, probs(sup, th), atol=1e-14)


def _testlet(N=800, r=0.3, seed=7, K=1):
    rng = np.random.default_rng(seed)
    theta = rng.normal(0, 1, N)
    th2 = r * theta + np.sqrt(1 - r ** 2) * rng.normal(0, 1, N)

    def gen(t, n):
        X = np.zeros((N, n))
        for j in range(n):
            d = np.sort(rng.normal(0, 1, K)) + rng.normal(0, 0.5)
            lp = np.c_[np.zeros(N), np.cumsum(t[:, None] - d[None, :], 1)]
            p = np.exp(lp - lp.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            X[:, j] = (p.cumsum(1) > rng.random((N, 1))).argmax(1)
        return X

    df = pd.DataFrame(np.c_[gen(theta, 12), gen(th2, 5)], columns=[f"Item_{i + 1}" for i in range(17)])
    return df, [f"Item_{i}" for i in range(13, 18)]


@pytest.mark.parametrize("cls, K", [("SLM", 1), ("PCM", 2), ("RSM", 2)])
def test_superitem_test_runs_and_reports(cls, K):
    df, dep = _testlet(K=K)
    m = getattr(rp, cls)(df, validate=False) if cls == "SLM" else (
        rp.PCM(df, max_score_vector=[K] * 17, validate=False) if cls == "PCM" else rp.RSM(df, max_score=K,
                                                                                          validate=False))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate()
        tab = m.superitem_test({"testlet": dep, "control": ["Item_1", "Item_2", "Item_3"]}, no_of_samples=40,
                               seed=1, progress=False)
    assert list(tab.index) == ["testlet", "control"] and tab.loc["testlet", "Max score"] == 5 * K
    assert {"Range ratio", "Slope", "Slope SE", "Slope 2.5%", "Slope 97.5%", "Range ratio SE", "p (slope, BH)",
            "Thresholds compared", "Flagged", "Samples"} <= set(tab.columns)
    assert (tab["Slope SE"] > 0).all() and (tab["Slope 2.5%"] < tab["Slope"]).all()
    assert tab.loc["testlet", "Range ratio"] < 1
    assert len(m.superitem_thresholds.loc["testlet"]) == 5 * K
    assert type(m.superitem_model) is rp.PCM and "testlet" in m.superitem_model.item_names
    fig = m.superitem_plot()
    assert len(fig.axes) == 2


def test_groups_as_a_series_and_no_correction():
    df, dep = _testlet()
    m = rp.SLM(df, validate=False)
    task = pd.Series({i: ("T1" if i in dep else np.nan) for i in df.columns})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate()
        tab = m.superitem_test(task, no_of_samples=30, seed=2, correction=None, progress=False)
    assert list(tab.index) == ["T1"] and "p (slope, BH)" not in tab
    with pytest.raises(ValueError, match="at least two items"):
        m.superitem_test({"T": ["Item_1"]})
    with pytest.raises(ValueError, match="more than one set"):
        m.superitem_test({"A": ["Item_1", "Item_2"], "B": ["Item_2", "Item_3"]})


def test_ability_split_dif():
    df, dep = _testlet(N=600, r=0.4)
    m = rp.SLM(df, validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate()
        m.dif_test(split="score", split_prop=1 / 3)
    assert set(m.dif_table["Group"]) == {"high"} and m.exogenous is None
    assert m.dif_table.loc[dep, "Difference"].mean() > m.dif_table.drop(index=dep)["Difference"].mean()
    fig = m.dif_difference_plot(highlight=dep, order=pd.Series(np.arange(17.0), index=df.columns))
    assert fig is not None
    with pytest.raises(ValueError, match="covariate or split, not both"):
        m.dif_test("x", split="score")
    with pytest.raises(ValueError, match="give covariate"):
        m.dif_test()
