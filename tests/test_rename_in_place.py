"""Renames are made in place (v2.1.0): an analysis renamed after it was run must equal, attribute by attribute, the
same analysis run with the new names from the start; undoing the renames restores the original names."""
import warnings

import numpy as np
import pandas as pd
import pytest

import raschpy as rp
from raschpy import simulation as S
from raschpy.base import _RENAME_EXCLUDE

ITEM, PERSON, RATER = ("Item_2", "Q_two"), ("Person_5", "P_five"), ("Rater_1", "R_one")
SKIP = set(_RENAME_EXCLUDE) | {"_original_max", "_original_exogenous", "original_data", "_init_kwargs_responses"}


def _data(cls):
    if cls == "MFRM":
        s = S.MFRM_Sim(no_of_items=5, no_of_persons=150, no_of_facet_elements=4, max_score=3, seed=11)
        X = s.responses
        persons = X.index.get_level_values(1).unique()
    elif cls == "SLM":
        X = S.SLM_Sim(8, 300, seed=11).responses
        persons = X.index
    elif cls == "PCM":
        X = S.PCM_Sim(6, 300, [3, 3, 2, 3, 2, 3], seed=11).responses
        persons = X.index
    else:
        X = S.RSM_Sim(6, 300, 3, seed=11).responses
        persons = X.index
    exo = pd.DataFrame({"g": np.random.default_rng(3).choice(["a", "b"], len(persons))}, index=persons)
    return X, exo


def _renamed(X, exo):
    X = X.rename(columns={ITEM[0]: ITEM[1]})
    if isinstance(X.index, pd.MultiIndex):
        X = X.rename(index={PERSON[0]: PERSON[1]}, level=1).rename(index={RATER[0]: RATER[1]}, level=0)
    else:
        X = X.rename(index={PERSON[0]: PERSON[1]})
    return X, exo.rename(index={PERSON[0]: PERSON[1]})


def _make(cls, X, exo):
    kw = dict(exogenous=exo)
    if cls == "PCM":
        kw["max_score_vector"] = [3, 3, 2, 3, 2, 3]
    elif cls in ("RSM", "MFRM"):
        kw["max_score"] = 3
    return getattr(rp, cls)(X, **kw)


def _battery(m, cls):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if cls == "MFRM":
            m.calibrate(model="global")
            m.std_errors(model="global", se_method="sandwich")
            m.fit_statistics(model="global")
            m.item_stats_df(model="global"); m.threshold_stats_df(model="global"); m.rater_stats_df(model="global")
            m.person_stats_df(model="global"); m.category_measures_df(model="global", by="facet_element")
            m.dif_test("g", seed=1)
        else:
            m.calibrate()
            m.std_errors(se_method="sandwich")
            m.fit_statistics()
            m.item_stats_df(); m.person_stats_df(); m.test_stats_df()
            if cls != "SLM":
                m.threshold_stats_df(); m.category_stats_df(); m.category_measures_df()
            m.dif_test("g")
    return m


def _cmp(a, b, path, out, depth=0):
    if depth > 6 or len(out) > 40:
        return
    if isinstance(a, (pd.DataFrame, pd.Series)):
        if type(a) is not type(b):
            out.append(f"{path}: type {type(a).__name__} v {type(b).__name__}"); return
        try:
            a2 = a.sort_index(); b2 = b.sort_index()
            if isinstance(a, pd.DataFrame):
                a2 = a2.sort_index(axis=1); b2 = b2.sort_index(axis=1)
            if isinstance(a, pd.DataFrame):
                pd.testing.assert_frame_equal(a2, b2, check_exact=False, rtol=1e-9, atol=1e-12)
            else:
                pd.testing.assert_series_equal(a2, b2, check_exact=False, rtol=1e-9, atol=1e-12)
        except (AssertionError, TypeError) as e:
            out.append(f"{path}: {str(e).splitlines()[0][:160]}")
        return
    if isinstance(a, pd.Index):
        if sorted(map(str, a)) != sorted(map(str, b)):
            out.append(f"{path}: index labels differ")
        return
    if isinstance(a, dict):
        if not isinstance(b, dict) or set(map(str, a)) != set(map(str, b)):
            out.append(f"{path}: dict keys differ {sorted(set(map(str, a)) ^ set(map(str, b if isinstance(b, dict) else {})))[:6]}")
            return
        bk = {str(k): k for k in b}
        for k in a:
            _cmp(a[k], b[bk[str(k)]], f"{path}[{k!r}]", out, depth + 1)
        return
    if isinstance(a, (list, tuple, set, frozenset)):
        if not isinstance(b, (list, tuple, set, frozenset)) or len(a) != len(b):
            out.append(f"{path}: length/type differs"); return
        if all(isinstance(x, (str, tuple)) for x in a):
            if sorted(map(str, a)) != sorted(map(str, b)):
                out.append(f"{path}: elements differ {sorted(set(map(str, a)) ^ set(map(str, b)))[:6]}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _cmp(x, y, f"{path}[{i}]", out, depth + 1)
        return
    if isinstance(a, np.ndarray):
        if a.dtype == object:
            if sorted(map(str, a.ravel())) != sorted(map(str, np.asarray(b).ravel())):
                out.append(f"{path}: object array differs")
            return
        if a.shape != np.shape(b) or not np.allclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True):
            out.append(f"{path}: array differs")
        return
    if isinstance(a, rp.base.Rasch):
        for k in vars(a):
            if k not in SKIP and not k.startswith("_call"):
                _cmp(vars(a)[k], vars(b).get(k), f"{path}.{k}", out, depth + 1)
        return
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        if not (np.isclose(a, b, rtol=1e-9, atol=1e-12) or (np.isnan(a) and np.isnan(b))):
            out.append(f"{path}: {a} v {b}")
        return
    if isinstance(a, (str, int, bool, np.integer, np.bool_, type(None))):
        if a != b and not (a is None and b is None):
            out.append(f"{path}: {a!r} v {b!r}")
        return


@pytest.mark.parametrize("cls", ["SLM", "PCM", "RSM", "MFRM"])
def test_rename_after_analysis_equals_analysis_with_new_names(cls):
    X, exo = _data(cls)
    a = _battery(_make(cls, X, exo), cls)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        a.rename_item(*ITEM)
        a.rename_person(*PERSON)
        if cls == "MFRM":
            a.rename_facet_element(*RATER)
    assert not [x for x in w if "cleared" in str(x.message)], "a rename cleared the results"
    assert "_pre_fit_attrs" in vars(a)
    Xb, exob = _renamed(X, exo)
    b = _battery(_make(cls, Xb, exob), cls)
    out = []
    for k in sorted(set(vars(a)) | set(vars(b))):
        if k in SKIP or k.startswith("_call") or k in ("edits",):
            continue
        if k not in vars(a) or k not in vars(b):
            out.append(f"{k}: only in {'renamed' if k in vars(a) else 'fresh'}"); continue
        _cmp(vars(a)[k], vars(b)[k], k, out)
    assert not out, "\n".join(out[:40])
    # undoing the renames (the last edits) restores the original names, in place
    n = 3 if cls == "MFRM" else 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a.undo_edits(n)
    assert ITEM[0] in a.responses.columns and "_pre_fit_attrs" in vars(a)
    assert ITEM[0] in a.item_stats.index.get_level_values(-1) if hasattr(a, "item_stats") else True


def test_rename_clash_raises():
    """An old or new name that is also another kind of label (an item and a person both named 'X'): ValueError, and
    nothing is renamed."""
    X, exo = _data("SLM")
    m = _battery(_make("SLM", X, exo), "SLM")
    n_edits = len(m.edits)
    with pytest.raises(ValueError, match="another kind of label"):
        m.rename_item("Item_1", "Person_7")
    assert "Item_1" in m.responses.columns and "_pre_fit_attrs" in vars(m) and len(m.edits) == n_edits


@pytest.mark.parametrize("cls", ["PCM", "MFRM"])
def test_rename_then_edit_save_and_replay(cls, tmp_path):
    """After an in-place rename, a data edit rebuilds from the history with the new names; the renamed analysis
    saves, loads and replays from its script with the new names."""
    import subprocess, sys, os
    X, exo = _data(cls)
    m = _battery(_make(cls, X, exo), cls)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.rename_item(*ITEM)
        m.drop_items("Item_4")
    assert ITEM[1] in m.responses.columns and "Item_4" not in m.responses.columns and ITEM[0] not in m.responses.columns
    assert [e.get("kind", e["method"]) for e in m.edits] == ["rename_items", "drop_items"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate(**({"model": "global"} if cls == "MFRM" else {}))
        path = m.save(tmp_path / "renamed", script=True)
        back = rp.load(path)
    assert ITEM[1] in back.responses.columns
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(rp.__file__)))
    r = subprocess.run([sys.executable, str(tmp_path / "renamed.py")], capture_output=True, text=True, env=env,
                       cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-500:]


@pytest.mark.parametrize("cls", ["PCM", "MFRM"])
def test_rename_new_object(cls, tmp_path):
    """new_object=True: a renamed copy with its results, in self.derived; the original keeps its names and results.
    The copy equals the analysis run with the new names; save, load and replay keep both."""
    import subprocess, sys, os
    X, exo = _data(cls)
    a = _battery(_make(cls, X, exo), cls)
    before = a.item_stats.copy() if hasattr(a, "item_stats") else None
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        c = a.rename_item(*ITEM, new_object=True)
        c = c.rename_person(*PERSON)
        if cls == "MFRM":
            c = c.rename_facet_element(*RATER)
    assert not [x for x in w if "cleared" in str(x.message)]
    assert c is not a and a.derived == {"rename_item_1": c} and c.parent is a and c.derived_name == "rename_item_1"
    assert ITEM[0] in a.responses.columns and ITEM[1] not in a.responses.columns and "_pre_fit_attrs" in vars(a)
    if before is not None:
        pd.testing.assert_frame_equal(a.item_stats, before)
    assert [e["method"] for e in a.edits] == [] and len(c.edits) == (3 if cls == "MFRM" else 2)
    Xb, exob = _renamed(X, exo)
    b = _battery(_make(cls, Xb, exob), cls)
    out = []
    for k in sorted(set(vars(c)) | set(vars(b))):
        if k in SKIP or k.startswith("_call") or k in ("edits",):
            continue
        if k not in vars(c) or k not in vars(b):
            out.append(f"{k}: only in {'copy' if k in vars(c) else 'fresh'}"); continue
        _cmp(vars(c)[k], vars(b)[k], k, out)
    assert not out, "\n".join(out[:40])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        back = rp.load(a.save(tmp_path / "chain", script=True))
    assert ITEM[1] in back.derived["rename_item_1"].responses.columns and ITEM[0] in back.responses.columns
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(rp.__file__)))
    r = subprocess.run([sys.executable, str(tmp_path / "chain.py")], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-500:]
