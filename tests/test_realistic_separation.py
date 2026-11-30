"""v2.1.0: person separation and reliability from Wright's (1996) realistic SE with the person infit conditional on
the total (main figures), and from the model SEs (_model)."""
import warnings

import numpy as np
import pandas as pd
import pytest

import raschpy as rp
from raschpy import simulation as S


def _fit(obj, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        obj.calibrate(**kw)
        obj.test_stats_df(**({"model": kw["model"]} if "model" in kw else {}))
    return obj


@pytest.mark.parametrize("cls, sim", [("SLM", lambda: S.SLM_Sim(20, 1000, seed=1)),
                                      ("PCM", lambda: S.PCM_Sim(12, 1000, [2] * 12, seed=1)),
                                      ("RSM", lambda: S.RSM_Sim(12, 1000, 3, seed=1))])
def test_realistic_matches_model_when_the_data_fit(cls, sim):
    m = _fit(getattr(rp, cls)(sim(), validate=False))
    assert abs(m.person_infit_conditional.mean() - 1) < 0.02
    assert abs(m.person_reliability - m.person_reliability_model) < 0.005
    np.testing.assert_allclose(m.person_reliability, m.psi**2 / (1 + m.psi**2))
    np.testing.assert_allclose(m.person_strata_model, (4 * m.psi_model + 1) / 3)
    rsem = m.csem_vector * np.sqrt(m.person_infit_conditional.reindex(m.csem_vector.index).fillna(1.0))
    pd.testing.assert_series_equal(m.rsem_vector, rsem, check_names=False)


def test_realistic_se_enlarges_for_underfitting_persons():
    rng = np.random.default_rng(5)
    N, I = 600, 20
    theta = rng.normal(0, 1.2, N)
    d = rng.normal(0, 1, I)
    X = (rng.random((N, I)) < 1 / (1 + np.exp(-(theta[:, None] - d[None, :])))).astype(float)
    bad = rng.random(N) < 0.2
    X[bad] = rng.integers(0, 2, (bad.sum(), I))
    df = pd.DataFrame(X, columns=[f"Item_{i + 1}" for i in range(I)])
    m = _fit(rp.SLM(df, validate=False))
    ratio = (m.rsem_vector / m.csem_vector).reindex(df.index).to_numpy()
    assert np.nanmean(ratio[bad]) > 1.05 > np.nanmean(ratio[~bad])


def test_mfrm_realistic_separation():
    m = _fit(rp.MFRM(S.MFRM_Sim(5, 400, 6, 3, model="global", seed=1), max_score=3, validate=False), model="global")
    assert abs(m.person_infit_conditional_global.mean() - 1) < 0.02
    assert abs(m.person_reliability_global - m.person_reliability_model_global) < 0.005
