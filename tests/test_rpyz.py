"""save() / load(): the .rpyz format (raschpy/_io.py)."""
import json
import warnings
import zipfile

import numpy as np
import pandas as pd
import pytest

import raschpy as rp
from raschpy import _io
from raschpy import simulation as S


def _fit(tmp_path, **kw):
    sim = S.PCM_Sim(6, 200, [3] * 6, seed=4)
    m = rp.PCM(sim, validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate(**kw)
        m.std_errors()
        m.person_estimates()
        m.fit_statistics()
        m.item_stats_df()
        m.threshold_stats_df()
    return m


def test_round_trip_is_exact(tmp_path):
    names = [f"Item_{i}" for i in range(1, 7)]
    m = _fit(tmp_path, scale_groups={"A": names[:3]})
    path = m.save(tmp_path / "fit")
    assert path.endswith(".rpyz")
    new = rp.load(path)
    assert type(new) is rp.PCM and set(vars(new)) == set(vars(m))
    pd.testing.assert_frame_equal(new.item_stats, m.item_stats)
    pd.testing.assert_frame_equal(new.threshold_stats, m.threshold_stats)
    pd.testing.assert_series_equal(new.persons, m.persons)
    assert type(new._calibrate_args["scale_groups"]) is type(m._calibrate_args["scale_groups"])
    assert type(new.isi_thresholds) is type(m.isi_thresholds)
    # methods on the loaded object give the saved results
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pd.testing.assert_frame_equal(new.item_stats_df(), m.item_stats_df())


def test_values_of_every_kind(tmp_path):
    m = _fit(tmp_path)
    mi = pd.MultiIndex.from_tuples([("a", 1), ("b", 2)], names=["g", "k"])
    m.extra = dict(
        nan=float("nan"), inf=-np.inf, f64=np.float64(1.5), i8=np.int8(3), b=np.bool_(True), t=(1, "x"),
        s={1, 2}, fs=frozenset({"a"}), keys={(1, 2): "pair", 3: None}, ns=__import__("types").SimpleNamespace(a=1),
        sl=slice(1, None, 2), arr=np.array([1.0, np.nan]), obj=np.array([None, "a", 1], dtype=object),
        df=pd.DataFrame({"x": [1.0, np.nan], "y": ["a", "b"], "z": pd.Categorical(["u", "v"]),
                         "w": pd.array([1, None], dtype="Int64"), "o": pd.Series(["p", "q"], dtype=object)},
                        index=mi),
        ser=pd.Series([True, False], index=pd.Index(["r", "s"], name="n"), name="flag"),
        rng=np.random.default_rng(7),
    )
    new = rp.load(m.save(tmp_path / "kinds"))
    a, b = m.extra, new.extra
    assert np.isnan(b["nan"]) and b["inf"] == -np.inf
    assert type(b["f64"]) is np.float64 and type(b["i8"]) is np.int8 and type(b["b"]) is np.bool_
    assert b["t"] == (1, "x") and b["s"] == {1, 2} and b["fs"] == frozenset({"a"}) and type(b["fs"]) is frozenset
    assert b["keys"] == {(1, 2): "pair", 3: None} and b["ns"].a == 1 and b["sl"] == slice(1, None, 2)
    np.testing.assert_array_equal(b["arr"], a["arr"])
    assert b["obj"].dtype == object and list(b["obj"]) == [None, "a", 1]
    pd.testing.assert_frame_equal(b["df"], a["df"])
    assert b["df"]["o"].dtype == object
    pd.testing.assert_series_equal(b["ser"], a["ser"])
    assert np.array_equal(b["rng"].normal(size=3), a["rng"].normal(size=3))


def test_methods_and_partials(tmp_path):
    sim = S.MFRM_Sim(4, 100, 3, 2, model="global", seed=2)
    m = rp.MFRM(sim, max_score=2, validate=False)
    new = rp.load(m.save(tmp_path / "mfrm"))
    assert new.drop_raters.__self__ is new and new.drop_raters.__func__ is m.drop_raters.__func__
    assert new.rater_stats_df_global.func.__self__ is new
    assert new.rater_stats_df_global.keywords == {"model": "global"}


def test_simulation_object(tmp_path):
    sim = S.RSM_Sim(5, 80, 2, seed=5)
    new = rp.load(sim.save(tmp_path / "sim"))
    pd.testing.assert_frame_equal(new.responses, sim.responses)
    assert np.array_equal(new._rng.normal(size=4), sim._rng.normal(size=4))


def test_unsupported_attribute_is_listed_and_reported(tmp_path):
    m = _fit(tmp_path)
    m.callback = lambda x: x
    path = m.save(tmp_path / "unsup")
    with zipfile.ZipFile(path) as zf:
        manifest = json.loads(zf.read("manifest.json"))
    assert manifest["unsupported"] == [{"path": "callback", "type": "builtins.function"}]
    with pytest.warns(UserWarning, match="1 attribute"):
        new = rp.load(path)
    assert not hasattr(new, "callback")


def _rewrite(path, edit):
    with zipfile.ZipFile(path) as zf:
        files = {n: zf.read(n) for n in zf.namelist()}
    manifest = json.loads(files["manifest.json"])
    edit(manifest)
    files["manifest.json"] = json.dumps(manifest).encode()
    with zipfile.ZipFile(path, "w") as zf:
        for n, d in files.items():
            zf.writestr(n, d)


def test_refuses_classes_outside_raschpy(tmp_path):
    path = _fit(tmp_path).save(tmp_path / "evil")
    _rewrite(path, lambda mf: mf["object"].update({"$obj": "os.system"}))
    with pytest.raises(ValueError, match="outside RaschPy"):
        rp.load(path)


def test_refuses_newer_format_and_migrates_older(tmp_path, monkeypatch):
    path = _fit(tmp_path).save(tmp_path / "ver")
    _rewrite(path, lambda mf: mf.update(format_version=_io.FORMAT_VERSION + 1))
    with pytest.raises(ValueError, match="newer than this RaschPy"):
        rp.load(path)
    _rewrite(path, lambda mf: mf.update(format_version=_io.FORMAT_VERSION - 1))

    def migrate(mf):
        mf["object"]["state"]["migrated"] = True
        return mf

    monkeypatch.setitem(_io.MIGRATIONS, _io.FORMAT_VERSION - 1, migrate)
    assert rp.load(path).migrated is True


def test_not_an_rpyz_file(tmp_path):
    p = tmp_path / "x.rpyz"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("manifest.json", json.dumps({"format": "other"}))
    with pytest.raises(ValueError, match="not a RaschPy .rpyz file"):
        rp.load(p)


# ------------------------------------------------------------------------------------------ the replay script
def _run_script(path):
    import pathlib

    script = pathlib.Path(path).with_suffix(".py")
    ns = {"__file__": str(script), "__name__": "__replay__"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(compile(script.read_text(), str(script), "exec"), ns)
    return script.read_text(), ns


def test_script_rebuilds_the_object_with_drawn_seeds(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    sim = S.RSM_Sim(6, 200, 2)  # seed=None: a seed is drawn and logged
    m = rp.RSM(sim, validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate()
        m.std_errors(method="bootstrap", no_of_samples=20)  # seed=None
        m.icc(m.item_names[0])  # a plot that stores nothing
        with pytest.raises(ValueError):
            m.dif_test("nope")
        m.item_stats_df()
    path = m.save(tmp_path / "fit", script=True)
    text, ns = _run_script(path)
    new = ns["rsm"]
    pd.testing.assert_frame_equal(new.item_stats, m.item_stats)
    pd.testing.assert_series_equal(new.item_se, m.item_se)
    assert "rsm_sim = rp.RSM_Sim(" in text and "seed drawn for seed=None" in text
    assert "icc(" not in text and "dif_test(" not in text  # tidy: no plot that stored nothing, no failed call
    m.save(tmp_path / "full", script=True, full=True)
    text, ns = _run_script(tmp_path / "full.rpyz")
    assert "rsm.icc(" in text and "# rsm.dif_test(" in text and "failed (ValueError" in text
    pd.testing.assert_series_equal(ns["rsm"].item_se, m.item_se)


def test_script_inputs_file_and_hash(tmp_path):
    rng = np.random.default_rng(1)
    df = pd.DataFrame((rng.random((150, 5)) < 0.5).astype(float), columns=list("abcde"))
    m = rp.SLM(df, validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate()
        m.calibrate_anchor(m.items.iloc[:2] + 0.1, plot=False, selection_method="none", min_anchors=2)
    df.iloc[0, 0] = 1 - df.iloc[0, 0]  # a later change to the user's own table is not in the log
    path = m.save(tmp_path / "slm", script=True)
    assert (tmp_path / "slm_inputs.rpyz").exists()
    text, ns = _run_script(path)
    assert 'inputs["slm_init_responses"]' in text and "sha256" in text
    pd.testing.assert_series_equal(ns["slm"].anchor_items, m.anchor_items)
    pd.testing.assert_frame_equal(ns["slm"].responses, m.responses)


def test_inner_and_cloned_calls_are_not_logged(tmp_path):
    m = _fit(tmp_path)
    methods = [r["method"] for r in m._call_log["calls"]]
    assert methods == ["__init__", "calibrate", "std_errors", "person_estimates", "fit_statistics", "item_stats_df",
                       "threshold_stats_df"]
    import copy

    clone = copy.copy(m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clone.test_stats_df()
    assert len(m._call_log["calls"]) == 7


def test_loaded_object_continues_its_log(tmp_path):
    m = _fit(tmp_path)
    new = rp.load(m.save(tmp_path / "a"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        new.test_stats_df()
    assert new._call_log["owner"] is new and new._call_log["calls"][-1]["method"] == "test_stats_df"
    text, ns = _run_script(new.save(tmp_path / "b", script=True))
    assert text.rstrip().splitlines()[-1].startswith("pcm.test_stats_df(")


def test_manifest_lists_the_calls(tmp_path):
    m = _fit(tmp_path)
    with zipfile.ZipFile(m.save(tmp_path / "c")) as zf:
        calls = json.loads(zf.read("manifest.json"))["calls"]
    assert [c["method"] for c in calls][:2] == ["__init__", "calibrate"]
    assert calls[0]["args"]["responses"] == "<PCM_Sim>" and calls[0]["cls"] == "PCM"


def test_no_script_without_a_log(tmp_path):
    m = _fit(tmp_path)
    del m._call_log
    with pytest.raises(ValueError, match="no call log"):
        m.save(tmp_path / "d", script=True)


def test_mfrm_drop_keeps_the_log_and_replays(tmp_path):
    sim = S.MFRM_Sim(4, 120, 3, 2, model="global", seed=6)
    m = rp.MFRM(sim, max_score=2, validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.drop_raters(["Rater_2"])
        m.calibrate()
    assert [r["method"] for r in m._call_log["calls"]] == ["__init__", "drop_facet_elements", "calibrate"]
    text, ns = _run_script(m.save(tmp_path / "drop", script=True))
    assert "mfrm.drop_facet_elements(which=['Rater_2'])" in text
    assert list(ns["mfrm"].facet_names) == list(m.facet_names)
    pd.testing.assert_series_equal(ns["mfrm"].facet_effects_global, m.facet_effects_global)


def test_dcf_table_rename_and_old_files(tmp_path):
    """dif_test()'s DCF table is dcf_table; threshold_dif_table is a deprecated alias (FutureWarning), and a file
    saved with the old attribute name loads into dcf_table."""
    sim = S.PCM_Sim(6, 400, [3] * 6, seed=4)
    exo = pd.DataFrame({"g": np.random.default_rng(1).choice(["a", "b"], 400)}, index=sim.responses.index)
    m = rp.PCM(sim.responses, max_score_vector=[3] * 6, validate=False, exogenous=exo)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.calibrate()
        m.dif_test("g")
    assert isinstance(m.dcf_table, pd.DataFrame) and "threshold_dif_table" not in vars(m)
    with pytest.warns(FutureWarning, match="use dcf_table"):
        old = m.threshold_dif_table
    pd.testing.assert_frame_equal(old, m.dcf_table)
    # a file saved before the rename: the table stored under the old name
    m.__dict__["threshold_dif_table"] = m.__dict__.pop("dcf_table")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        new = rp.load(m.save(tmp_path / "old_name"))
    assert "threshold_dif_table" not in vars(new)
    pd.testing.assert_frame_equal(new.dcf_table, old)
