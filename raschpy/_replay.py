"""
The call log behind save(script=True): every call a user makes on a RaschPy object (constructor and public
methods) is recorded with its arguments, so that a script replaying the calls rebuilds the object.

Only calls made from outside RaschPy are recorded: a method that another RaschPy method calls (an implicit
calibrate(), a refit of a sub-model) is part of the outer call. When a method takes a seed and the user passes
seed=None, a seed is drawn, used and recorded, so the replay draws the same random numbers. Arguments that are
tables or arrays are copied when recorded, so later changes to the user's own objects do not alter the log.
Changes made to attributes by hand are not calls and cannot be recorded.

Each object's log is self._call_log = {"owner": self, "calls": [record, ...]}; a copy of the object made inside
RaschPy (copy.copy) shares the dict but is not its owner, so its calls are not recorded. A record is a dict:
time (ns, increasing), method ('__init__' for the constructor), args (the arguments as passed, by name), seed (the
seed drawn for seed=None, else None), ok (False if the call raised; error then holds its message) and added (the
attributes the call created).
"""

import copy
import datetime
import functools
import hashlib
import inspect
import math
import pathlib
import threading
import time
import warnings

import numpy as np
import pandas as pd

_state = threading.local()
_last_time = [0]

# calls that only draw or write files; a tidy script leaves them out unless they also stored results
OUTPUT_PREFIXES = (
    "icc",
    "iic",
    "tcc",
    "crcs",
    "threshold_ccs",
    "wright_map",
    "std_residuals_hist",
    "std_residuals_plot",
    "plot_",
    "save_stats",
    "save_residuals",
)
_NOT_LOGGED = {"save"}


def _now():
    t = max(time.time_ns(), _last_time[0] + 1)
    _last_time[0] = t
    return t


def _depth():
    return getattr(_state, "depth", 0)


def _copy_arg(v):
    if isinstance(v, (pd.DataFrame, pd.Series, pd.Index, np.ndarray)):
        return v.copy()
    if isinstance(v, (list, tuple, dict, set)) and not _is_raschpy(v):
        try:
            return copy.deepcopy(v)
        except Exception:
            return v
    return v


class _OwnData:
    """Stands for the constructor's data in the log of an object made with keep_original_data=False: the replay
    script then starts from the object's own data."""


def _is_raschpy(v):
    return type(v).__module__.split(".")[0] == "raschpy"


def _logged(f, name):
    sig = inspect.signature(f)
    takes_seed = "seed" in sig.parameters

    @functools.wraps(f)
    def method(self, *args, **kwargs):
        if _depth() or name in _NOT_LOGGED:
            return f(self, *args, **kwargs)
        log = self.__dict__.get("_call_log")
        if name != "__init__" and (log is None or log.get("owner") is not self):
            return f(self, *args, **kwargs)
        bound = sig.bind(self, *args, **kwargs)
        passed = dict(bound.arguments)
        passed.pop(next(iter(sig.parameters)))  # self
        seed = None
        if takes_seed and passed.get("seed", sig.parameters["seed"].default) is None:
            seed = int(np.random.SeedSequence().generate_state(1, np.uint32)[0] >> 1)
            bound.arguments["seed"] = seed
            passed["seed"] = seed
            order = list(sig.parameters)
            passed = dict(sorted(passed.items(), key=lambda kv: order.index(kv[0])))
        # *args / **kwargs parameters keep their own names (a tuple and a dict)
        # the constructor's data are not copied here: the object's original_data serves (below)
        record = dict(
            time=_now(),
            method=name,
            seed=seed,
            ok=True,
            error=None,
            added=[],
            args={
                k: (v if name == "__init__" and k == "responses" else _copy_arg(v))
                for k, v in passed.items()
            },
        )
        before = set(vars(self))
        _state.depth = 1
        caught = []
        try:
            # warnings raised inside are re-issued below against the caller's line, not this wrapper's
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out = f(*bound.args, **bound.kwargs)
        except BaseException as e:
            record.update(ok=False, error=f"{type(e).__name__}: {e}"[:500])
            raise
        finally:
            _state.depth = 0
            for w in caught:
                warnings.warn(w.message, w.category, stacklevel=2)
            if name == "__init__":
                if record["ok"]:
                    self._call_log = {"owner": self, "calls": []}
                    log = self._call_log
                    if isinstance(record["args"].get("responses"), pd.DataFrame):
                        # one copy of the data: original_data, or none (keep_original_data=False)
                        orig = self.__dict__.get("original_data")
                        record["args"]["responses"] = (
                            orig if orig is not None else _OwnData()
                        )
            if log is not None and log.get("owner") is self:
                record["added"] = sorted(set(vars(self)) - before - {"_call_log"})
                log["calls"].append(record)
        # an object returned by the call and made inside it (e.g. drop_items(new_object=True)) starts its own log
        if (
            out is not None
            and out is not self
            and _is_raschpy(out)
            and hasattr(out, "__dict__")
            and getattr(type(out).__init__, "_rp_logged", False)
            and "_call_log" not in out.__dict__
            and log is not None
            and log.get("owner") is self
        ):
            out._call_log = {"owner": out, "calls": []}
            record["returned"] = out
        return out

    method._rp_logged = True
    return method


def install(cls):
    """Wrap cls's constructor and public methods (its own and inherited) with the call logger."""
    for name in ["__init__"] + [n for n in dir(cls) if not n.startswith("_")]:
        raw = inspect.getattr_static(cls, name, None)
        if not inspect.isfunction(raw) or getattr(raw, "_rp_logged", False):
            continue
        setattr(cls, name, _logged(raw, name))


# ---------------------------------------------------------------------------------------------- the script
def _literal(v):
    """Python source for v if it is a plain literal (recursively), else None."""
    if v is None or isinstance(v, (bool, str)) or type(v) is int:
        return repr(v)
    if type(v) is float:
        return repr(v) if math.isfinite(v) else f'float("{v}")'
    if isinstance(v, np.generic) and v.dtype.kind in "biuf":
        return _literal(v.item())
    if type(v) in (list, tuple):
        parts = [_literal(x) for x in v]
        if any(p is None for p in parts):
            return None
        body = ", ".join(parts)
        return (
            f"[{body}]"
            if type(v) is list
            else (f"({body},)" if len(parts) == 1 else f"({body})")
        )
    if type(v) is dict:
        keys = [_literal(k) for k in v]
        vals = [_literal(x) for x in v.values()]
        if any(p is None for p in keys + vals):
            return None
        return "{" + ", ".join(f"{k}: {x}" for k, x in zip(keys, vals)) + "}"
    if type(v) is range:
        return repr(v)
    if type(v) is slice:
        return f"slice({_literal(v.start)}, {_literal(v.stop)}, {_literal(v.step)})"
    return None


def _owns_log(v):
    log = v.__dict__.get("_call_log") if hasattr(v, "__dict__") else None
    return log is not None and log.get("owner") is v


def _public_name(cls):
    import raschpy
    from raschpy import simulation

    if getattr(raschpy, cls.__name__, None) is cls:
        return f"rp.{cls.__name__}"
    if getattr(simulation, cls.__name__, None) is cls:
        return f"rp.simulation.{cls.__name__}"
    return f"{cls.__module__}.{cls.__qualname__}"


def _is_output(name):
    return name.startswith(OUTPUT_PREFIXES)


def build(obj, path, full=False):
    """Write the replay script for obj beside path (x.rpyz -> x.py, and x_inputs.rpyz for its tables and
    arrays). full=False (tidy): the successful calls that rebuild the object, leaving out calls that only plot or
    write files and stored nothing; full=True: every call in order, failed ones as comments (an audit trail).
    Returns the script's path."""
    import raschpy
    from raschpy import _io

    if not _owns_log(obj):
        raise ValueError(
            "save(script=True): this object has no call log (it was not made by a call to a RaschPy "
            "class, e.g. it was made inside RaschPy or loaded from a file saved before v2.1.0)."
        )
    path = pathlib.Path(path)
    stem = path.with_suffix("")
    script, inputs_file = stem.with_suffix(".py"), pathlib.Path(f"{stem}_inputs.rpyz")

    names, objects, inputs, lines = {}, [], {}, []

    def var(o):
        if id(o) not in names:
            base = type(o).__name__.lower()
            same = [
                v
                for v in names.values()
                if v == base
                or (v.startswith(base + "_") and v[len(base) + 1 :].isdigit())
            ]
            n = base if not same else f"{base}_{len(same) + 1}"
            names[id(o)] = n
            objects.append(o)
        return names[id(o)]

    def src(v, label):
        lit = _literal(v)
        if lit is not None:
            return lit
        if _is_raschpy(v) and _owns_log(v):
            return var(v)
        key = label
        k = 2
        while key in inputs:
            key, k = f"{label}_{k}", k + 1
        inputs[key] = v
        return f'inputs["{key}"]'

    # the tree: the top of obj's chain of parents (objects made by drop_items(new_object=True) and the like) and
    # every object made from it, so a saved child is rebuilt with what it was made from; plus any RaschPy objects
    # the calls were given (e.g. a simulation); their calls in time order
    root = obj
    while _owns_log(root.__dict__.get("parent")):
        root = root.__dict__["parent"]
    var(root)
    tree = {id(root)}
    calls, own_data = [], []
    i = 0
    while i < len(objects):
        o = objects[i]
        recs = _own_data_records(o) if _uses_own_data(o) else o._call_log["calls"]
        if recs is not o._call_log["calls"]:
            own_data.append(names[id(o)])
        for rec in recs:
            calls.append((rec["time"], o, rec))
            r = rec.get("returned")
            if r is not None and _owns_log(r):
                var(r)
                tree.add(id(r))
            for v in rec["args"].values():
                if _is_raschpy(v) and _owns_log(v):
                    var(v)
        i += 1
    calls.sort(key=lambda t: t[0])
    if not full:
        # another object's calls matter only up to the last call that uses it
        last_use = {}
        for t, o, rec in calls:
            for v in rec["args"].values():
                if _is_raschpy(v) and _owns_log(v):
                    last_use[id(v)] = t
        calls = [
            (t, o, rec)
            for t, o, rec in calls
            if rec["ok"]
            and (id(o) in tree or t < last_use.get(id(o), 0))
            and not (_is_output(rec["method"]) and not rec["added"])
        ]

    for t, o, rec in calls:
        args = []
        for k, v in rec["args"].items():
            label = f"{names[id(o)]}_{rec['method'].strip('_')}_{k}"
            if k in _var_kinds(o, rec["method"]):
                kind = _var_kinds(o, rec["method"])[k]
                if kind == "*":
                    args += [src(x, f"{label}{j}") for j, x in enumerate(v)]
                    continue
                args += [f"{kk}={src(x, f'{label}_{kk}')}" for kk, x in v.items()]
                continue
            args.append(f"{k}={src(v, label)}")
        call = (
            f"{names[id(o)]} = {_public_name(type(o))}({', '.join(args)})"
            if rec["method"] == "__init__"
            else f"{names[id(o)]}.{rec['method']}({', '.join(args)})"
        )
        r = rec.get("returned")
        if r is not None and id(r) in names:
            call = f"{names[id(r)]} = {call}"
        when = datetime.datetime.fromtimestamp(t / 1e9).isoformat(timespec="seconds")
        note = "  # seed drawn for seed=None" if rec["seed"] is not None else ""
        if not rec["ok"]:
            lines.append(f"# {when} failed ({rec['error']}):")
            lines.append("# " + call)
        else:
            if full:
                lines.append(f"# {when}")
            lines.append(call + note)

    digest = None
    if inputs:
        _io.save_value(inputs, inputs_file)
        digest = hashlib.sha256(inputs_file.read_bytes()).hexdigest()
    versions = (
        f"RaschPy {raschpy.__version__}, numpy {np.__version__}, pandas {pd.__version__}"
        + _scipy_version()
    )
    head = [
        '"""',
        f"Replays the RaschPy calls that built {path.name} ({'every call, in order' if full else 'tidy'}).",
        f"Written {datetime.datetime.now().isoformat(timespec='seconds')} by {versions}.",
        "It reproduces calls made through RaschPy's classes and methods only: attributes changed by hand are not",
        "recorded. Seeds drawn for seed=None are written out, so the replay draws the same random numbers.",
    ]
    if inputs:
        head += [
            f"Tables, arrays and other inputs are read from {inputs_file.name} (sha256 {digest}).",
        ]
    if own_data:
        head += [
            f"{', '.join(own_data)}: made with keep_original_data=False, so the script starts from that object's",
            "data as it is now (after validation and its last in-place edit), not from the data first passed.",
        ]
    if obj is not root:
        head += [f"The saved object is {names[id(obj)]}, made from {names[id(root)]}."]
    head += [
        '"""',
        "import hashlib",
        "import pathlib",
        "import warnings",
        "",
        "import raschpy as rp",
        "",
    ]
    head += [
        f'if rp.__version__ != "{raschpy.__version__}":',
        f'    warnings.warn(f"written by RaschPy {raschpy.__version__}; running {{rp.__version__}}, so results '
        f'may differ")',
    ]
    if inputs:
        head += [
            f'_inputs = pathlib.Path(__file__).with_name("{inputs_file.name}")',
            f'if hashlib.sha256(_inputs.read_bytes()).hexdigest() != "{digest}":',
            f'    warnings.warn("{inputs_file.name} has changed since this script was written")',
            "inputs = rp.load(_inputs)",
        ]
    head.append("")
    script.write_text("\n".join(head + lines) + "\n")
    return str(script)


_EDITS = {
    "drop_items",
    "drop_persons",
    "drop_facet_elements",
    "resolve_dif",
    "delete_responses",
    "reverse_score",
    "rescore",
    "collapse_categories",
    "combine_items",
    "undo_edits",
    "undo_drop_items",
    "undo_drop_persons",
    "undo_drop_facet_elements",
    "undo_delete_responses",
    "rename_item",
    "rename_items_all",
    "rename_person",
    "rename_persons_all",
    "rename_facet_element",
    "rename_facet_elements_all",
}


def _uses_own_data(o):
    init = [r for r in o._call_log["calls"] if r["method"] == "__init__"]
    return bool(init) and isinstance(init[0]["args"].get("responses"), _OwnData)


def _own_data_records(o):
    """The calls to replay for an object made with keep_original_data=False: a constructor on its own current
    data (after its last in-place edit) and the calls after that edit."""
    calls = o._call_log["calls"]
    last = max(
        [
            i
            for i, r in enumerate(calls)
            if r["ok"] and r["method"] in _EDITS and r.get("returned") is None
        ],
        default=0,
    )
    early = [r for r in calls[: last + 1] if r.get("returned") is not None]
    if early and last:
        raise ValueError(
            "save(script=True): this object was made with keep_original_data=False and edited in place after "
            "objects were made from it, so the script cannot rebuild those objects; create it with "
            "keep_original_data=True to get a script."
        )
    data = o._edit_source()
    args = {"responses": data}
    args.update(o._state_kwargs(o._state_now(), type(o)))
    args["keep_original_data"] = False
    first = dict(calls[0], args=args, added=[])
    return [first] + list(calls[last + 1 :])


@functools.lru_cache(maxsize=None)
def _signature(cls, method):
    f = inspect.unwrap(getattr(cls, method))
    return inspect.signature(f)


def _var_kinds(o, method):
    """{name: '*' or '**'} for the method's *args / **kwargs parameters."""
    sig = _signature(type(o), method)
    return {
        n: ("*" if p.kind is p.VAR_POSITIONAL else "**")
        for n, p in sig.parameters.items()
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    }


def _scipy_version():
    try:
        import scipy

        return f", scipy {scipy.__version__}"
    except ImportError:  # pragma: no cover
        return ""


def summary(obj):
    """A JSON-ready summary of obj's call log for the .rpyz manifest (searchable without loading the object):
    time, class, method, arguments (literals as Python source, others by type and shape), seed, ok, error.
    """
    if not _owns_log(obj):
        return None
    out = []
    for rec in obj._call_log["calls"]:
        args = {}
        for k, v in rec["args"].items():
            lit = _literal(v)
            args[k] = lit if lit is not None else _describe(v)
        out.append(
            dict(
                time=datetime.datetime.fromtimestamp(rec["time"] / 1e9).isoformat(
                    timespec="seconds"
                ),
                cls=type(obj).__name__,
                method=rec["method"],
                args=args,
                seed=rec["seed"],
                ok=rec["ok"],
                error=rec["error"],
            )
        )
    return out


def _describe(v):
    shape = getattr(v, "shape", None)
    return f"<{type(v).__name__}{' ' + 'x'.join(map(str, shape)) if shape is not None else ''}>"
