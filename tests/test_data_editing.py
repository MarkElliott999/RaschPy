"""v2.1.0 data editing: drop_items(), drop_persons(), drop_facet_elements(), resolve_dif(), the undo methods,
original_data / keep_original_data, the derived tree, and dif_test(missing=)."""
import warnings

import numpy as np
import pandas as pd
import pytest

import raschpy as rp
from raschpy import simulation as S


def _pcm(keep=True, seed=1):
    sim = S.PCM_Sim(8, 300, [3] * 4 + [2] * 4, seed=seed)
    ex = pd.DataFrame({"sex": (["F", "M", None] * 100)}, index=sim.responses.index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rp.PCM(sim, exogenous=ex, keep_original_data=keep)


def _quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


def test_original_data_and_cleaning_in_place():
    m = _pcm()
    assert m.original_data.shape == (300, 8) and m.dropped_items == []
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # cleaning before analysis is silent
        out = m.drop_items(["Item_8"])
    assert out is m and list(m.item_names) == [f"Item_{i}" for i in range(1, 8)]
    assert list(m.max_score_vector) == [3, 3, 3, 3, 2, 2, 2] and m.dropped_items == ["Item_8"]
    assert m.original_data.shape == (300, 8)  # unchanged


def test_in_place_after_calibration_warns_and_clears():
    m = _pcm()
    _quiet(m.calibrate)
    with pytest.warns(UserWarning, match="rebuilt the object in place"):
        m.drop_persons("Person_1")
    assert not hasattr(m, "items") and "Person_1" not in m.person_names and m.dropped_persons == ["Person_1"]


def test_new_object_after_calibration_keeps_the_parent():
    m = _pcm()
    _quiet(m.calibrate)
    items = m.items.copy()
    c = m.drop_items("Item_2", new_object=True, name="no_q2")
    assert c is not m and m.derived == {"no_q2": c} and c.parent is m and c.derived_name == "no_q2"
    assert c.derivation == [dict(method="drop_items", items=["Item_2"])]
    pd.testing.assert_series_equal(m.items, items)
    assert "Item_2" in m.item_names and "Item_2" not in c.item_names
    with pytest.raises(ValueError, match="already has an object named"):
        m.drop_items("Item_3", new_object=True, name="no_q2")


def test_new_object_is_inert_until_calibrated():
    m = _pcm()
    assert m.drop_items("Item_8", new_object=True) is m and not hasattr(m, "derived")
    _quiet(m.calibrate)
    c = m.drop_items("Item_7", new_object=True)
    # further edits to the uncalibrated child accumulate in it
    assert c.drop_persons(["Person_1"], new_object=True) is c
    assert [d["method"] for d in c.derivation] == ["drop_items", "drop_persons"]
    _quiet(c.calibrate)
    g = c.drop_items("Item_6", new_object=True)
    assert g is not c and c.derived == {"drop_items_1": g}


def test_resolve_dif_splits_items_by_group():
    m = _pcm()
    _quiet(m.calibrate)
    c = _quiet(m.resolve_dif, ["Item_1", "Item_5"], "sex", new_object=True)
    assert [n for n in c.item_names if n.startswith("Item_1")] == ["Item_1 [F]", "Item_1 [M]", "Item_1 [missing]"]
    ms = c.max_score_vector
    assert ms["Item_1 [missing]"] == 3 and ms["Item_5 [F]"] == 2
    src = m.responses["Item_1"]
    sex = m.exogenous["sex"]
    pd.testing.assert_series_equal(c.responses["Item_1 [F]"].dropna(), src[sex == "F"].dropna(), check_names=False,
                                   check_dtype=False)
    assert c.responses["Item_1 [missing]"].notna().sum() == src[sex.isna()].notna().sum()
    assert c.resolved_items["Item_5"]["copies"] == ["Item_5 [F]", "Item_5 [M]", "Item_5 [missing]"]
    _quiet(c.calibrate)
    with pytest.warns(UserWarning, match="split by resolve_dif"):
        c.dif_test("sex")
    assert not any(str(i).startswith(("Item_1 [", "Item_5 [")) for i in c.dif_table.index)
    assert c.dif_resolved_items == ["Item_1", "Item_5"]


def test_resolve_dif_label_clash_and_thin_copies():
    m = _pcm()
    with pytest.raises(ValueError, match="already has a value 'missing'"):
        ex = m._init_kwargs["exogenous"].copy()
        ex.loc["Person_1", "sex"] = "missing"
        m._init_kwargs["exogenous"] = ex
        m.resolve_dif("Item_1", "sex")
    m = _pcm()
    with pytest.warns(UserWarning, match="fewer than 150 responses"):
        m.resolve_dif("Item_1", "sex", min_responses=150)


def test_undo_edits_and_undo_drops():
    m = _pcm()
    m.drop_items(["Item_7", "Item_8"])
    m.delete_responses([("Person_1", "Item_1"), ("Person_2", "Item_2")])
    _quiet(m.resolve_dif, "Item_1", "sex")
    m.reverse_score("Item_3")
    assert [e["method"] for e in m.edits] == ["drop_items", "delete_responses", "resolve_dif", "reverse_score"]
    m.undo_drop_items("Item_7")
    assert "Item_7" in m.item_names and m.dropped_items == ["Item_8"]
    m.undo_delete_responses(("Person_2", "Item_2"))
    assert m.deleted_responses == [("Person_1", "Item_1 [F]")] or m.deleted_responses == [("Person_1", "Item_1")]
    m.undo_edits(1)
    assert m.reversed_items == [] and [e["method"] for e in m.edits][-1] == "resolve_dif"
    m.undo_edits("all")
    assert m.edits == [] and m.no_of_items == 8 and m.dropped_items == [] and m.resolved_items == {}
    assert list(m.max_score_vector) == [3] * 4 + [2] * 4
    pd.testing.assert_frame_equal(m.responses, m.original_data.loc[m.responses.index], check_dtype=False)
    with pytest.raises(ValueError, match="not removed by an edit"):
        m.undo_drop_items("Item_1")
    n = _pcm(keep=False)
    n.drop_items("Item_8")
    with pytest.raises(ValueError, match="keep_original_data=False"):
        n.undo_edits()


def test_renames_are_edits_and_keep_the_object_consistent():
    m = _pcm()
    m.rename_item("Item_1", "Q1")
    m.rename_person("Person_1", "P1")
    assert list(m.item_names)[0] == "Q1" and m.max_score_vector.index[0] == "Q1"
    assert "P1" in m.person_names and "P1" in m.exogenous.index
    _quiet(m.calibrate)
    assert "Q1" in m.items.index
    m.undo_edits(2)
    assert list(m.item_names)[0] == "Item_1" and "Person_1" in m.exogenous.index


def test_scoring_edits():
    m = _pcm()
    orig = m.responses["Item_3"].copy()
    m.reverse_score("Item_3")
    pd.testing.assert_series_equal(m.responses["Item_3"], 3 - orig, check_dtype=False)
    m.collapse_categories("Item_1", (1, 2))
    assert m.max_score_vector["Item_1"] == 2 and set(m.responses["Item_1"].dropna()) <= {0, 1, 2}
    with pytest.raises(ValueError, match="keep the order"):
        m.rescore("Item_2", {0: 1, 1: 0, 2: 1, 3: 2})
    with pytest.raises(ValueError, match="no gaps"):
        m.rescore("Item_2", {0: 0, 1: 2, 2: 2, 3: 3})
    # mappings are checked against each item's maximum score, not only its observed scores
    with pytest.raises(ValueError, match="above its maximum score 2"):
        m.rescore(["Item_1", "Item_2"], {0: 0, 1: 0, 2: 1, 3: 1})
    with pytest.raises(ValueError, match=r"maximum score 3\) leaves scores unmapped: \[3\]"):
        m.rescore("Item_2", {0: 0, 1: 0, 2: 1})
    lo = rp.PCM(pd.DataFrame(np.random.default_rng(1).integers(1, 5, (200, 5)), columns=[f"Item_{k}" for k in range(1, 6)]))
    # data scored 1-4: score 0 unobserved, may be left out
    lo.rescore(mapping={1: 0, 2: 1, 3: 2, 4: 3})
    assert set(lo.max_score_vector) == {3}
    m.rescore(mapping={"Item_1": {0: 0, 1: 0, 2: 1}, "Item_2": {0: 0, 1: 0, 2: 1, 3: 1}})
    assert m.max_score_vector["Item_1"] == 1 and m.max_score_vector["Item_2"] == 1
    r = rp.RSM(S.RSM_Sim(6, 200, 3, seed=3), validate=False)
    # RSM (and MFRM) have one rating scale: no items= or groups=, and no per-item {item: {old: new}} mapping
    with pytest.raises(TypeError):
        r.rescore(items="Item_1", mapping={0: 0, 1: 1, 2: 1, 3: 2})
    with pytest.raises(ValueError, match="give one mapping"):
        r.rescore({c: {0: 0, 1: 1, 2: 1, 3: 2} for c in r.responses.columns})  # no per-item form, even if identical
    r.rescore({0: 0, 1: 1, 2: 1, 3: 2})
    assert r.max_score == 2
    r.collapse_categories((1, 2))
    assert r.max_score == 1
    mf = rp.MFRM(S.MFRM_Sim(no_of_items=4, no_of_persons=100, no_of_facet_elements=3, max_score=4, seed=1).responses,
                 max_score=4, validate=False)
    with pytest.raises(TypeError):
        mf.collapse_categories(items="Item_1", categories=(1, 2))
    mf.collapse_categories((1, 2))
    assert mf.max_score == 3
    s = rp.SLM(S.SLM_Sim(6, 100, seed=1), validate=False)
    with pytest.raises(ValueError, match="dichotomous"):
        s.rescore(mapping={0: 0, 1: 1})


def test_combine_items():
    s = rp.SLM(S.SLM_Sim(10, 300, seed=2), validate=False)
    c = s.combine_items({"T1": ["Item_1", "Item_2", "Item_3"]})
    assert type(c) is rp.PCM and c is not s and s.derived == {"combine_items_1": c}
    assert list(c.item_names)[0] == "T1" and c.max_score_vector["T1"] == 3
    total = s.responses[["Item_1", "Item_2", "Item_3"]].sum(axis=1)
    pd.testing.assert_series_equal(c.responses["T1"], total, check_names=False, check_dtype=False)
    p = _pcm()
    out = p.combine_items({"T": ["Item_1", "Item_5"]})
    assert out is p and p.max_score_vector["T"] == 5 and p.combined_items == {"T": ["Item_1", "Item_5"]}
    with pytest.raises(ValueError, match="not available for MFRM"):
        rp.MFRM(S.MFRM_Sim(4, 60, 3, 2, model="global", seed=1), max_score=2, validate=False).combine_items(
            {"T": ["Item_1", "Item_2"]})


def test_combine_items_missing():
    d = S.SLM_Sim(10, 300, seed=2).responses.astype(float)
    d.iloc[0, 0] = np.nan
    d.iloc[1, [0, 1, 2]] = np.nan
    s = rp.SLM(d, validate=False)
    g = {"T1": ["Item_1", "Item_2", "Item_3"]}
    t_any = s.combine_items(g).responses["T1"]
    t_all = s.combine_items(g, missing="all").responses["T1"]
    assert np.isnan(t_any.iloc[0]) and t_all.iloc[0] == d.iloc[0, 1:3].sum()
    assert np.isnan(t_any.iloc[1]) and np.isnan(t_all.iloc[1])
    pd.testing.assert_series_equal(t_any.iloc[2:], t_all.iloc[2:])
    with pytest.raises(ValueError, match="'any' or 'all'"):
        s.combine_items(g, missing="some")


def test_set_exogenous_and_boolean_selection():
    m = _pcm()
    _quiet(m.calibrate)
    m.set_exogenous(pd.DataFrame({"country": ["UK", "FR"] * 150}, index=m.person_names))
    assert hasattr(m, "items") and set(m.exogenous.columns) == {"sex", "country"}
    c = m.drop_persons(m.exogenous["country"] != "UK", new_object=True)
    assert c.no_of_persons == 150 and set(c.exogenous["country"]) == {"UK"}


def test_mfrm_drops_and_split():
    sim = S.MFRM_Sim(5, 200, 6, 3, model="global", seed=2)
    ex = pd.DataFrame({"sex": (["F", "M"] * 100)[: len(sim.persons)]}, index=sim.persons.index)
    m = _quiet(rp.MFRM, sim, max_score=3, validate=False, exogenous=ex)
    m.drop_raters(["Rater_6"])
    _quiet(m.calibrate)
    c = m.drop_raters(["Rater_5"], new_object=True)
    assert c.undo_drop_raters(["Rater_6"]) is c and "Rater_6" in c.facet_names
    assert "Rater_5" in m.facet_names and "Rater_5" not in c.facet_names
    assert c.dropped_facet_elements == ["Rater_5"] and c.dropped_raters == c.dropped_facet_elements
    g = c.drop_persons(list(c.person_names[:2]))
    assert g is c and c.no_of_persons == len(m.person_names) - 2
    s = c.resolve_dif("Item_1", "sex")
    assert "Item_1 [F]" in s.responses.columns and s.max_score == 3


@pytest.mark.parametrize("cls", ["SLM", "PCM", "RSM"])
def test_dif_test_missing_group(cls):
    sim = {"SLM": lambda: S.SLM_Sim(6, 450, seed=3), "PCM": lambda: S.PCM_Sim(6, 450, [2] * 6, seed=3),
           "RSM": lambda: S.RSM_Sim(6, 450, 2, seed=3)}[cls]()
    ex = pd.DataFrame({"sex": (["F", "M", None] * 150)}, index=sim.responses.index)
    m = _quiet(getattr(rp, cls), sim, exogenous=ex)
    _quiet(m.calibrate)
    with pytest.warns(UserWarning, match="missing='group'"):
        m.dif_test("sex")
    n_exclude = len(m.dif_table)
    _quiet(m.dif_test, "sex", missing="group")
    assert len(m.dif_table) == 2 * n_exclude  # a second focal group, 'missing'
    assert "missing" in set(map(str, m.dif_table["Group"])) if "Group" in m.dif_table else True
    with pytest.raises(ValueError, match="missing must be"):
        m.dif_test("sex", missing="drop")


def test_edited_tree_round_trips(tmp_path):
    m = _pcm()
    _quiet(m.calibrate)
    c = _quiet(m.resolve_dif, "Item_1", "sex", new_object=True)
    _quiet(c.calibrate)
    new = rp.load(c.save(tmp_path / "child"))
    assert new.parent.derived[new.derived_name] is new
    pd.testing.assert_series_equal(new.items, c.items)
    pd.testing.assert_series_equal(new.parent.items, m.items)
