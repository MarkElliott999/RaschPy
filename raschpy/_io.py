"""
Saving and loading RaschPy objects as .rpyz files (save(), load()), in place of pickle.

A .rpyz file is a zip archive holding manifest.json and the object's arrays as .npy files (read with
allow_pickle=False). manifest.json records the format and its version, the RaschPy, numpy and pandas versions, the
object's class and its attributes as a tree of JSON values, in which anything JSON cannot hold directly is a tagged
object:

    {"$f": "nan" | "inf" | "-inf"}                       a non-finite float
    {"$np": dtype, "v": value}                           a numpy scalar
    {"$arr": "arrays/000001.npy"}                        a numeric, boolean, string or datetime array
    {"$objarr": shape, "items": [...]}                   an object array, element by element
    {"$tuple": [...]}, {"$set": [...]}, {"$frozenset": [...]}   tuples and sets (lists are JSON arrays)
    {"$dict": [[key, value], ...]}                       a dict with keys other than strings
    {"$index": ...}, {"$range": ...}, {"$mindex": ...}   pandas indexes
    {"$series": ...}, {"$df": ...}                       pandas Series and DataFrames
    {"$col": dtype, "items": [...]}                      a column of a non-numeric dtype
    {"$cat": {"codes", "categories", "ordered"}}         a categorical column
    {"$na": true}, {"$datetime": iso}                    pandas' missing value; a datetime
    {"$ns": {...}}                                       a types.SimpleNamespace
    {"$slice": [start, stop, step]}, {"$pyrange": [start, stop, step]}   a slice; a built-in range
    {"$sparse": {...}}                                   a scipy sparse matrix
    {"$obj": "module.Class", "state": {...}, "id": n}    a RaschPy object (a model, sub-model or helper)
    {"$ref": n}                                          a RaschPy object already stored (shared references)
    {"$dictsub": "module.Class", "items": ..., "state": ...}   a RaschPy dict subclass
    {"$rng": state}                                      a numpy random Generator (its bit generator's state)
    {"$method": name, "self": ...}                       a method bound to a RaschPy object
    {"$partial": func, "args": [...], "kwargs": {...}}   functools.partial of a storable function

Loading recreates each RaschPy object without running its constructor and restores its attributes, and only classes
from the raschpy package are recreated, so loading a file runs no code from it. Attributes that cannot be stored
(other callables, figures and the like) are listed in the manifest, left out of the loaded object and
reported once with a UserWarning; RaschPy recomputes such things when they are next needed.
"""

import datetime
import functools
import importlib
import io
import json
import math
import types
import warnings
import zipfile

import numpy as np
import pandas as pd

FORMAT = "rpyz"
FORMAT_VERSION = 1
# loading a file of an older format version applies these in turn: {version: function(manifest) -> manifest}
MIGRATIONS = {}


class _Unsupported(Exception):
    pass


class _Writer:
    def __init__(self):
        self.arrays = {}
        self.unsupported = []
        self._ids = {}

    # ------------------------------------------------------------------ values
    def enc(self, v, path):
        if v is None or isinstance(v, (bool, str)):
            return v
        if v is pd.NA:
            return {"$na": True}
        if isinstance(v, np.generic):  # before float: np.float64 is a float subclass
            return self._np_scalar(v)
        if type(v) is int:
            return v
        if type(v) is float:
            return (
                v
                if math.isfinite(v)
                else {"$f": "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf")}
            )
        if isinstance(v, np.ndarray):
            return self._array(v, path)
        if isinstance(v, pd.DataFrame):
            return self._df(v, path)
        if isinstance(v, pd.Series):
            return {
                "$series": {
                    "values": self._col(v, path),
                    "index": self._index(v.index, path),
                    "name": self.enc(v.name, path + ".name"),
                }
            }
        if isinstance(v, pd.Index):
            return self._index(v, path)
        if isinstance(v, list):
            return [self.enc(x, f"{path}[{i}]") for i, x in enumerate(v)]
        if isinstance(v, tuple):
            return {"$tuple": [self.enc(x, f"{path}[{i}]") for i, x in enumerate(v)]}
        if type(v) in (set, frozenset):
            tag = "$set" if type(v) is set else "$frozenset"
            return {tag: [self.enc(x, f"{path}{{}}") for x in sorted(v, key=repr)]}
        if isinstance(v, dict) and type(v) is not dict:
            if not _is_raschpy(type(v)):
                raise _Unsupported(path)
            # a RaschPy dict subclass: its class, items and any attributes
            return {
                "$dictsub": _type_name(v),
                "items": self.enc(dict(v), path),
                "state": self.enc(dict(vars(v)), path),
            }
        if isinstance(v, dict):
            if all(isinstance(k, str) and not k.startswith("$") for k in v):
                out = {}
                for k, x in v.items():
                    try:
                        out[k] = self.enc(x, f"{path}.{k}")
                    except _Unsupported:
                        self.unsupported.append(
                            dict(path=f"{path}.{k}", type=_type_name(x))
                        )
                return out
            items = []
            for k, x in v.items():
                try:
                    items.append(
                        [self.enc(k, f"{path}[key]"), self.enc(x, f"{path}[{k!r}]")]
                    )
                except _Unsupported:
                    self.unsupported.append(
                        dict(path=f"{path}[{k!r}]", type=_type_name(x))
                    )
            return {"$dict": items}
        if isinstance(v, types.SimpleNamespace):
            return {"$ns": self.enc(vars(v), path)}
        if isinstance(v, slice):
            return {
                "$slice": [
                    self.enc(v.start, path),
                    self.enc(v.stop, path),
                    self.enc(v.step, path),
                ]
            }
        if (
            type(v) is range
        ):  # e.g. positions in scale_groups= (a pandas RangeIndex is "$range")
            return {"$pyrange": [v.start, v.stop, v.step]}
        if isinstance(v, datetime.datetime):
            return {"$datetime": v.isoformat()}
        if isinstance(v, np.random.Generator):
            # a numpy generator: its bit generator's name and state, so a loaded object continues the same stream
            st = v.bit_generator.state
            if st.get("bit_generator") not in _BIT_GENERATORS:
                raise _Unsupported(path)
            return {"$rng": self.enc(st, path)}
        if isinstance(v, types.MethodType) and _is_raschpy(type(v.__self__)):
            # a method bound to a RaschPy object (e.g. a model's drop_raters): the object and the method's name
            return {"$method": v.__func__.__name__, "self": self.enc(v.__self__, path)}
        if isinstance(v, functools.partial):
            return {
                "$partial": self.enc(v.func, path),
                "args": self.enc(list(v.args), path),
                "kwargs": self.enc(dict(v.keywords), path),
            }
        try:
            import scipy.sparse as sp

            if sp.issparse(v):
                m = sp.csr_matrix(v)
                return {
                    "$sparse": {
                        "data": self._array(m.data, path),
                        "indices": self._array(m.indices, path),
                        "indptr": self._array(m.indptr, path),
                        "shape": list(m.shape),
                    }
                }
        except ImportError:  # pragma: no cover
            pass
        if _is_raschpy(type(v)) and hasattr(v, "__dict__") and not callable(v):
            return self.obj(v, path)
        raise _Unsupported(path)

    def obj(self, v, path):
        if id(v) in self._ids:
            return {"$ref": self._ids[id(v)]}
        n = len(self._ids) + 1
        self._ids[id(v)] = n
        cls = type(v)
        state = {}
        for k, x in vars(v).items():
            try:
                state[k] = self.enc(x, f"{path}.{k}" if path else k)
            except _Unsupported:
                self.unsupported.append(
                    dict(path=f"{path}.{k}" if path else k, type=_type_name(x))
                )
        return {"$obj": f"{cls.__module__}.{cls.__qualname__}", "state": state, "id": n}

    def _np_scalar(self, v):
        if isinstance(v, np.floating) and not np.isfinite(v):
            return {"$np": str(v.dtype), "v": self.enc(float(v), "")}
        return {
            "$np": str(v.dtype),
            "v": (
                v.item()
                if not isinstance(v, (np.datetime64, np.timedelta64))
                else str(v)
            ),
        }

    def _array(self, a, path):
        if a.dtype == object:
            return {
                "$objarr": list(a.shape),
                "items": [self.enc(x, f"{path}[{i}]") for i, x in enumerate(a.ravel())],
            }
        if a.dtype.kind not in "biufcUSMm":
            raise _Unsupported(path)
        name = f"arrays/{len(self.arrays) + 1:06d}.npy"
        buf = io.BytesIO()
        np.save(
            buf, a, allow_pickle=False
        )  # keeps Fortran order (later sums then run in the same order)
        self.arrays[name] = buf.getvalue()
        return {"$arr": name}

    def _col(self, s, path):
        """A Series' values: a .npy array for numpy numeric, boolean and datetime dtypes, else element by element
        with the dtype's name (string, categorical, nullable and object columns)."""
        dt = s.dtype
        if isinstance(dt, np.dtype) and dt.kind in "biufcMm":
            return self._array(s.to_numpy(), path)
        if isinstance(dt, pd.CategoricalDtype):
            return {
                "$cat": {
                    "codes": self._array(s.cat.codes.to_numpy(), path),
                    "categories": self._index(dt.categories, path),
                    "ordered": bool(dt.ordered),
                }
            }
        return {
            "$col": str(dt),
            "items": [
                self.enc(_py(x), f"{path}[{i}]") for i, x in enumerate(s.tolist())
            ],
        }

    def _index(self, ix, path):
        if isinstance(ix, pd.RangeIndex):
            return {
                "$range": [int(ix.start), int(ix.stop), int(ix.step)],
                "name": self.enc(ix.name, path),
            }
        if isinstance(ix, pd.MultiIndex):
            return {
                "$mindex": {
                    "levels": [self._index(lv, path) for lv in ix.levels],
                    "codes": [self._array(np.asarray(c), path) for c in ix.codes],
                    "names": [self.enc(n, path) for n in ix.names],
                }
            }
        return {
            "$index": {
                "values": self._col(pd.Series(ix, copy=False), path),
                "name": self.enc(ix.name, path),
            }
        }

    def _df(self, df, path):
        dts = set(df.dtypes)
        if (
            df.shape[1] > 1
            and len(dts) == 1
            and isinstance(df.dtypes.iloc[0], np.dtype)
            and df.dtypes.iloc[0].kind in "biufc"
            and getattr(df._mgr, "nblocks", 0) == 1
        ):
            # one block of one numeric dtype: stored whole with its memory layout, so that row and column sums on
            # the loaded table run in the same order and give the same last digits
            return {
                "$df": {
                    "columns": self._index(df.columns, path + ".columns"),
                    "index": self._index(df.index, path + ".index"),
                    "values": self._array(df.to_numpy(copy=False), path),
                }
            }
        return {
            "$df": {
                "columns": self._index(df.columns, path + ".columns"),
                "index": self._index(df.index, path + ".index"),
                "data": [
                    self._col(df.iloc[:, j], f"{path}[{j}]") for j in range(df.shape[1])
                ],
            }
        }


def _py(x):
    """A numpy scalar as a plain Python value where it has one (datetimes kept)."""
    if isinstance(x, np.generic):
        return x.item() if not isinstance(x, (np.datetime64, np.timedelta64)) else x
    return x


_BIT_GENERATORS = ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64")


def _is_raschpy(cls):
    return cls.__module__.split(".")[0] == "raschpy"


def _type_name(x):
    t = type(x)
    return f"{t.__module__}.{t.__qualname__}"


class _Reader:
    def __init__(self, zf):
        self.zf = zf
        self._objs = {}

    def dec(self, v):
        if v is None or isinstance(v, (bool, int, float, str)):
            return v
        if isinstance(v, list):
            return [self.dec(x) for x in v]
        if not isinstance(v, dict):
            raise ValueError(f"unexpected value in a .rpyz file: {v!r}")
        if not v or not next(iter(v)).startswith("$"):
            return {k: self.dec(x) for k, x in v.items()}
        tag = next(iter(v))
        if tag == "$f":
            return float(v["$f"])
        if tag == "$np":
            val = self.dec(v["v"])
            return np.array(val, dtype=v["$np"])[()]
        if tag == "$arr":
            with self.zf.open(v["$arr"]) as f:
                return np.load(io.BytesIO(f.read()), allow_pickle=False)
        if tag == "$objarr":
            a = np.empty(len(v["items"]), dtype=object)
            for i, x in enumerate(v["items"]):
                a[i] = self.dec(x)
            return a.reshape(v["$objarr"])
        if tag == "$tuple":
            return tuple(self.dec(x) for x in v["$tuple"])
        if tag == "$set":
            return {self.dec(x) for x in v["$set"]}
        if tag == "$frozenset":
            return frozenset(self.dec(x) for x in v["$frozenset"])
        if tag == "$dictsub":
            cls = _raschpy_class(v["$dictsub"])
            if not issubclass(cls, dict):
                raise ValueError(
                    f"{v['$dictsub']!r} in the .rpyz file is not a dict class; it was not loaded."
                )
            d = cls(self.dec(v["items"]))
            d.__dict__.update(self.dec(v["state"]))
            return d
        if tag == "$rng":
            st = self.dec(v["$rng"])
            if st.get("bit_generator") not in _BIT_GENERATORS:
                raise ValueError(
                    f"unknown bit generator {st.get('bit_generator')!r} in a .rpyz file"
                )
            bg = getattr(np.random, st["bit_generator"])()
            bg.state = st
            return np.random.Generator(bg)
        if tag == "$method":
            owner = self.dec(v["self"])
            m = getattr(type(owner), v["$method"], None)
            if not callable(m):
                raise ValueError(
                    f"{type(owner).__name__} has no method {v['$method']!r}"
                )
            return getattr(owner, v["$method"])
        if tag == "$partial":
            func = self.dec(v["$partial"])
            return functools.partial(
                func, *self.dec(v["args"]), **self.dec(v["kwargs"])
            )
        if tag == "$dict":
            return {_hashable(self.dec(k)): self.dec(x) for k, x in v["$dict"]}
        if tag == "$ns":
            return types.SimpleNamespace(**self.dec(v["$ns"]))
        if tag == "$slice":
            return slice(*[self.dec(x) for x in v["$slice"]])
        if tag == "$pyrange":
            return range(*[int(x) for x in v["$pyrange"]])
        if tag == "$datetime":
            return datetime.datetime.fromisoformat(v["$datetime"])
        if tag == "$na":
            return pd.NA
        if tag == "$sparse":
            import scipy.sparse as sp

            d = v["$sparse"]
            return sp.csr_matrix(
                (self.dec(d["data"]), self.dec(d["indices"]), self.dec(d["indptr"])),
                shape=tuple(d["shape"]),
            )
        if tag in ("$index", "$range", "$mindex"):
            return self._index(v)
        if tag == "$series":
            d = v["$series"]
            vals = d["values"]
            obj = isinstance(vals, dict) and vals.get("$col") == "object"
            return pd.Series(
                self._col(vals),
                index=self._index(d["index"]),
                name=self.dec(d["name"]),
                **({"dtype": object} if obj else {}),
            )
        if tag == "$df":
            d = v["$df"]
            cols = self._index(d["columns"])
            if "values" in d:
                return pd.DataFrame(
                    self.dec(d["values"]),
                    index=self._index(d["index"]),
                    columns=cols,
                    copy=False,
                )
            # object columns stay object (pandas 3 would otherwise infer a str dtype from strings)
            index = self._index(d["index"])
            data = {
                j: (
                    self._col(c)
                    if not (isinstance(c, dict) and c.get("$col") == "object")
                    else pd.Series(self._col(c), index=index, dtype=object, copy=False)
                )
                for j, c in enumerate(d["data"])
            }
            df = pd.DataFrame(data, index=index)
            df.columns = cols
            return df
        if tag == "$obj":
            return self.obj(v)
        if tag == "$ref":
            return self._objs[v["$ref"]]
        if tag in ("$col", "$cat"):
            return self._col(v)
        raise ValueError(f"unknown tag {tag!r} in a .rpyz file")

    def obj(self, v):
        cls = _raschpy_class(v["$obj"])
        o = cls.__new__(cls)
        self._objs[v["id"]] = o
        o.__dict__.update(self.dec(v["state"]))
        if (
            "threshold_dif_table" in o.__dict__
        ):  # saved before v2.1.0's rename to dcf_table
            o.__dict__.setdefault("dcf_table", o.__dict__.pop("threshold_dif_table"))
        return o

    def _col(self, c):
        if isinstance(c, dict) and "$col" in c:
            items = [self.dec(x) for x in c["items"]]
            try:
                return (
                    pd.array(items, dtype=c["$col"])
                    if c["$col"] != "object"
                    else _object_array(items)
                )
            except (TypeError, ValueError):
                return _object_array(items)
        if isinstance(c, dict) and "$cat" in c:
            d = c["$cat"]
            return pd.Categorical.from_codes(
                self.dec(d["codes"]),
                categories=self._index(d["categories"]),
                ordered=d["ordered"],
            )
        return self.dec(c)

    def _index(self, v):
        if "$range" in v:
            start, stop, step = v["$range"]
            return pd.RangeIndex(start, stop, step, name=self.dec(v["name"]))
        if "$mindex" in v:
            d = v["$mindex"]
            return pd.MultiIndex(
                levels=[self._index(lv) for lv in d["levels"]],
                codes=[self.dec(c) for c in d["codes"]],
                names=[self.dec(n) for n in d["names"]],
            )
        d = v["$index"]
        obj = isinstance(d["values"], dict) and d["values"].get("$col") == "object"
        return pd.Index(
            self._col(d["values"]),
            name=self.dec(d["name"]),
            **({"dtype": object} if obj else {}),
        )


def _object_array(items):
    a = np.empty(len(items), dtype=object)
    a[:] = items
    return a


def _hashable(k):
    return tuple(_hashable(x) for x in k) if isinstance(k, list) else k


def _raschpy_class(qualified):
    """The class named in a .rpyz file, only from the raschpy package (loading runs no other code)."""
    module, _, name = qualified.rpartition(".")
    if module.split(".")[0] != "raschpy":
        raise ValueError(
            f"the .rpyz file names a class outside RaschPy ({qualified!r}); it was not loaded."
        )
    obj = importlib.import_module(module)
    for part in name.split("."):
        obj = getattr(obj, part)
    if not isinstance(obj, type):
        raise ValueError(
            f"{qualified!r} in the .rpyz file is not a class; it was not loaded."
        )
    return obj


def save(obj, path, script=False, full=False):
    """Write a RaschPy object to path (a .rpyz file; the suffix is added if missing). script=True also writes the
    replay script beside it (raschpy/_replay.py; full: every call rather than the tidy script). Returns the path
    written."""
    from raschpy import _replay

    path = str(path)
    if not path.endswith(".rpyz"):
        path += ".rpyz"
    w = _Writer()
    tree = w.obj(obj, "")
    _write(path, tree, w, cls=tree["$obj"], calls=_replay.summary(obj))
    if script:
        _replay.build(obj, path, full=full)
    return path


def save_value(value, path):
    """Write any storable value (e.g. a dict of tables: a replay script's inputs) to a .rpyz file."""
    w = _Writer()
    _write(str(path), w.enc(value, ""), w, cls=None, calls=None)
    return str(path)


def _write(path, tree, w, cls, calls):
    import raschpy

    manifest = dict(
        format=FORMAT,
        format_version=FORMAT_VERSION,
        raschpy_version=getattr(raschpy, "__version__", None),
        numpy_version=np.__version__,
        pandas_version=pd.__version__,
        saved=datetime.datetime.now().isoformat(timespec="seconds"),
        cls=cls,
        unsupported=w.unsupported,
        calls=calls,
        object=tree,
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, allow_nan=False))
        for name, data in w.arrays.items():
            zf.writestr(name, data)


def load(path):
    """Read a RaschPy object (or a value written by save_value()) from a .rpyz file."""
    with zipfile.ZipFile(str(path)) as zf:
        manifest = json.loads(zf.read("manifest.json"))
        if manifest.get("format") != FORMAT:
            raise ValueError(f"{path} is not a RaschPy .rpyz file.")
        version = int(manifest.get("format_version", 0))
        if version > FORMAT_VERSION:
            raise ValueError(
                f"{path} was written in .rpyz format version {version}, newer than this RaschPy "
                f"reads ({FORMAT_VERSION}); update RaschPy to load it."
            )
        while version < FORMAT_VERSION:
            manifest = MIGRATIONS[version](manifest)
            version += 1
        obj = _Reader(zf).dec(manifest["object"])
    skipped = manifest.get("unsupported") or []
    if skipped:
        shown = ", ".join(f"{s['path']} ({s['type']})" for s in skipped[:10])
        warnings.warn(
            f"{len(skipped)} attribute(s) could not be saved and were left out: {shown}"
            f"{' ...' if len(skipped) > 10 else ''}. RaschPy recomputes such results when next needed.",
            UserWarning,
            stacklevel=2,
        )
    return obj
