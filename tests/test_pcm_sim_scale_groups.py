"""PCM_Sim(scale_groups=) (v2.1.0): grouped rating scales in the simulation, stored for calibrate()."""
import warnings

import numpy as np
import pandas as pd
import pytest

import raschpy as rp

MS = [3] * 8 + [4] * 2


def _sim(**kw):
    args = dict(no_of_items=10, no_of_persons=300, max_score_vector=MS, seed=7)
    args.update(kw)
    return rp.PCM_Sim(**args)


def test_without_groups_unchanged():
    a, b = _sim(), _sim(scale_groups=None)
    assert a.responses.equals(b.responses) and a.thresholds.equals(b.thresholds)
    assert a.scale_groups is None and a.scale_group_thresholds is None


@pytest.mark.parametrize(
    "groups",
    [
        {"A": ["Item_1", "Item_2", "Item_3", "Item_4"], "B": range(4, 8)},
        {"A": slice(0, 4), "B": ["Item_5", range(5, 8)]},
        pd.Series({**{f"Item_{i}": "A" for i in range(1, 5)}, **{f"Item_{i}": "B" for i in range(5, 9)}}),
    ],
)
def test_groups_share_random_thresholds(groups):
    s = _sim(scale_groups=groups)
    assert s.scale_groups == {"A": [f"Item_{i}" for i in range(1, 5)], "B": [f"Item_{i}" for i in range(5, 9)]}
    for g, items in s.scale_groups.items():
        block = s.thresholds.loc[items].dropna(axis=1)
        assert np.allclose(block.to_numpy(), block.iloc[[0]].to_numpy())
        assert np.allclose(s.scale_group_thresholds.loc[g].dropna(), block.iloc[0])
    assert not np.allclose(s.thresholds.loc["Item_1"].dropna(), s.thresholds.loc["Item_5"].dropna())
    assert not np.allclose(s.thresholds.loc["Item_9"], s.thresholds.loc["Item_10"])


def test_max_score_groups():
    s = _sim(scale_groups="max_score")
    assert list(s.scale_groups) == ["Max score 3", "Max score 4"]
    assert list(s.scale_group_thresholds.columns) == [0, 1, 2, 3]


def test_manual_thresholds_dict_and_list():
    kw = dict(no_of_items=4, max_score_vector=[3] * 4, scale_groups={"A": ["Item_1", "Item_2"]})
    d = _sim(manual_thresholds={"A": [-1, 0, 1], "Item_3": [-2, 0, 2], "Item_4": [-0.5, 0, 0.5]}, **kw)
    lst = _sim(manual_thresholds=[[-1, 0, 1], [-1, 0, 1], [-2, 0, 2], [-0.5, 0, 0.5]], **kw)
    assert d.thresholds.equals(lst.thresholds) and d.responses.equals(lst.responses)
    assert d.scale_group_thresholds.loc["A"].tolist() == [-1, 0, 1]
    with pytest.raises(ValueError, match="Item_2 differs from Item_1"):
        _sim(manual_thresholds=[[-1, 0, 1], [-2, 0, 2], [-2, 0, 2], [-0.5, 0, 0.5]], **kw)
    with pytest.raises(ValueError, match="missing: Item_3, Item_4"):
        _sim(manual_thresholds={"A": [-1, 0, 1]}, **kw)
    with pytest.raises(ValueError, match="not a group or an item in no group: Item_1"):
        _sim(manual_thresholds={"A": [-1, 0, 1], "Item_1": [-1, 0, 1], "Item_3": [-1, 0, 1],
                                "Item_4": [-1, 0, 1]}, **kw)


def test_manual_thresholds_dict_without_groups():
    s = _sim(no_of_items=2, max_score_vector=[2, 3],
             manual_thresholds={"Item_2": [-1, 0, 1], "Item_1": [-0.5, 0.5]})
    assert s.thresholds.loc["Item_1"].dropna().tolist() == [-0.5, 0.5]


def test_group_checks():
    with pytest.raises(ValueError, match="mixes maximum scores"):
        _sim(scale_groups={"A": ["Item_1", "Item_9"]})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s = _sim(scale_groups={"A": ["Item_1", "Item_2"], "B": ["Item_9"]})
    assert s.scale_groups == {"A": ["Item_1", "Item_2"]}
    assert any("simulated as in PCM" in str(x.message) for x in w)
    with pytest.raises(ValueError, match="simulate without scale_groups"):
        _sim(scale_groups={"B": ["Item_9"]})


def test_generating_groups_passed_to_calibrate():
    s = _sim(no_of_persons=600, scale_groups={"A": range(0, 4), "B": range(4, 8)})
    pcm = rp.PCM(s)
    assert pcm.generating.scale_groups == s.scale_groups
    pcm.calibrate()
    assert pcm.scale_groups is None  # not used by default
    pcm.calibrate(scale_groups=pcm.generating.scale_groups)
    assert dict(pcm.scale_groups) == s.scale_groups
    est = pcm.scale_group_thresholds.dropna(axis=1).to_numpy()
    assert np.max(np.abs(est - s.scale_group_thresholds.dropna(axis=1).to_numpy())) < 0.4


def test_rename_save_load(tmp_path):
    s = _sim(scale_groups={"A": range(0, 4), "B": slice(4, 8)})
    s.rename_item("Item_2", "Q2")
    assert s.scale_groups["A"] == ["Item_1", "Q2", "Item_3", "Item_4"]
    f = tmp_path / "g.rpyz"
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        s.save(f)
        t = rp.load(f)
    assert t.scale_groups == s.scale_groups and t.scale_group_thresholds.equals(s.scale_group_thresholds)
    assert t._call_log["calls"][0]["args"]["scale_groups"] == {"A": range(0, 4), "B": slice(4, 8)}
