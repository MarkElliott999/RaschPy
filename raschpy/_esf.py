"""
Conditional (elementary symmetric function, ESF) log-likelihood for SLM, PCM and RSM, with its exact
gradient and Hessian.

Each item i has thresholds b[i, h] (h = 1..K_i): P(X_i = k) is proportional to
exp(k theta - sum_{h <= k} b[i, h]). Given a person's total r over the items they responded to, theta cancels:

    P(x | r) = prod_i eps[i, x_i] / gamma_r,    log eps[i, k] = -sum_{h <= k} b[i, h],  log eps[i, 0] = 0,

where gamma_r is the ESF of order r: the coefficient of z^r in prod_i sum_k eps[i, k] z^k. Items may have
different numbers of categories. Persons with a single response or an extreme total contribute nothing.

Computation (exact, in log space, no subtractions):
- Persons are grouped by which items they responded to (bit-packed rows hashed), and each group's persons are
  counted by total ("cells": group x total). Groups with the same number of items are processed together in
  vectorised batches; each batch is limited by memory and by the spread of its groups' totals.
- gamma for each group from prefix and suffix products of the items' generating polynomials (log-space
  convolutions).
- Per-cell category probabilities P(X_i = k | r) = eps[i, k] gamma^(-i)_{r-k} / gamma_r from prefix (*) suffix,
  computed only at the totals the group's cells need.
- Gradient and Hessian need only sums over totals weighted by u_r = n_r / gamma_r (n_r persons with total r).
  These weights are pushed back through the items once per group, Q_b(q) = sum_t suffix_{b+1}[t] u_{q+t}, with
  Q_b(q) = sum_j eps[b+1, j] Q_{b+1}(q + j), so that

      sum_r n_r P(X_a = k | r) = eps[a, k] sum_s prefix_a[s] Q_a(s + k)
      sum_r n_r P(X_a = k, X_b = l | r) = eps[a, k] eps[b, l] sum_s M_ab[s] Q_b(s + k + l)

  with M_ab the running product of the items before b except a. Each item pair then costs a few inner products
  instead of a full leave-two-out convolution.
- Derivatives are taken with respect to log eps and mapped to b by d log eps[i, k] / d b[i, h] = -1{h <= k}
  (reversed cumulative sums).

The Hessian is minus the summed conditional covariance of the category indicators.
"""

from raschpy import _progress
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

NEG = -np.inf
BUDGET = 1.5e8  # target size (floats) of the largest temporary array; batches are split to stay near it
MIN_BATCH = 16  # groups per batch below which batches are not split by total (Python overhead dominates)


def _lse(v, axis=-1):
    """log-sum-exp along axis (all -inf gives -inf)."""
    m = v.max(axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.log(np.exp(v - m).sum(axis=axis)) + np.squeeze(m, axis)


def _logconv_small(g, h):
    """log(exp g (*) exp h) along the last axis, h short (one item's categories); leading axes broadcast."""
    a, b = g.shape[-1], h.shape[-1]
    lead = np.broadcast_shapes(g.shape[:-1], h.shape[:-1])
    out = np.full(lead + (a + b - 1,), NEG)
    with np.errstate(invalid="ignore"):
        for k in range(b):
            seg = out[..., k : k + a]
            np.logaddexp(seg, g + h[..., k : k + 1], out=seg)
    return out


def _selconv_range(P, S, lo, m):
    """Rows of log(exp P (*) exp S) at totals lo + 0..m-1 (P (R, a), S (R, c), lo (R,)) -> (R, m)."""
    if P.shape[1] > S.shape[1]:
        P, S = S, P
    R, a = P.shape
    c = S.shape[1]
    t = lo[:, None] + np.arange(m)[None, :]
    si = t[:, :, None] - np.arange(a)[None, None, :]
    ok = (si >= 0) & (si < c)
    Sg = np.take_along_axis(
        S[:, None, :], np.clip(si, 0, c - 1).reshape(R, 1, -1), axis=2
    ).reshape(R, m, a)
    return _lse(np.where(ok, P[:, None, :] + Sg, NEG), axis=2)


def _patterns(obs):
    """Unique rows of a boolean matrix by hashing bit-packed rows: (unique rows, inverse index)."""
    pk = np.ascontiguousarray(np.packbits(obs, axis=1))
    v = pk.view(np.dtype((np.void, pk.shape[1]))).ravel()
    _, first, inv = np.unique(v, return_index=True, return_inverse=True)
    return obs[first], inv.ravel()


def _as_threshold_list(thresholds):
    """List of 1-d threshold arrays from a list/tuple of arrays or a 2-d array (NaN-padded rows)."""
    if isinstance(thresholds, np.ndarray) and thresholds.ndim == 2:
        return [row[~np.isnan(row)].astype(float) for row in thresholds]
    return [np.atleast_1d(np.asarray(x, float)) for x in thresholds]


def log_category_weights(b):
    """
    Log category weights of an item, 0 and -(b_1 + ... + b_x) for x = 1..K, from its thresholds b (as
    cond_loglik takes them). A category with zero probability (unused, unused_categories='null') is marked
    by an infinite threshold: b_x = +inf for an unused category x >= 1, the next finite threshold then
    being the sum of the thresholds either side of it (the only combination the data identify); a run of
    leading b_1..b_m = -inf for unused categories 0..m-1, category m then being the reference (weight 0).
    Unused categories get weight -inf. Finite thresholds give the plain cumulative sum.
    """
    b = np.asarray(b, float)
    if np.all(np.isfinite(b)):
        return np.concatenate([[0.0], -np.cumsum(b)])
    out = np.empty(len(b) + 1)
    lead = 0
    while lead < len(b) and b[lead] == -np.inf:
        lead += 1
    out[:lead] = NEG
    out[lead] = 0.0
    s = 0.0
    for x in range(lead + 1, len(b) + 1):
        v = b[x - 1]
        if v == np.inf:
            out[x] = NEG
        else:
            s += v
            out[x] = -s
    return out


def unused_category_offset(K, used):
    """
    Threshold markers for an item with categories 0..K of which `used` (a boolean array of length K + 1, at
    least two True) occur: an offset of length K with -inf for the thresholds below the lowest used
    category, +inf for the threshold of each unused category above it, and 0 elsewhere (the free
    thresholds; log_category_weights reads the markers). The item has used.sum() - 1 free thresholds.
    """
    used = np.asarray(used, bool)
    lo = int(np.argmax(used))
    off = np.zeros(K)
    off[:lo] = -np.inf
    for x in range(lo + 1, K + 1):
        if not used[x]:
            off[x - 1] = np.inf
    return off


def prepare(X, Ks, budget=BUDGET):
    """
    The parts of cond_loglik that depend only on the data (responses X and each item's number of
    thresholds Ks): validation, the persons who contribute, the observed category counts, the
    missingness groups and their cells (group x total), and the batches. Computed once per fit and
    passed to cond_loglik(prepared=...), so that each evaluation does only the parameter-dependent work.
    """
    from types import SimpleNamespace

    X = np.asarray(X, float)
    Ks = np.asarray(Ks, dtype=np.int64)
    I = len(Ks)
    if X.shape[1] != I:
        raise ValueError(f"X has {X.shape[1]} items but thresholds has {I}.")
    Kmax = int(Ks.max())
    K1 = Kmax + 1
    D = I * K1
    off = np.concatenate([[0], np.cumsum(Ks)])
    p = int(off[-1])
    bidx = np.full((I, Kmax), p)  # stacked index of b[i, h]; absent h -> dummy index p
    for i, K in enumerate(Ks):
        bidx[i, :K] = off[i] + np.arange(K)
    prep = SimpleNamespace(
        I=I, Ks=Ks, Kmax=Kmax, K1=K1, D=D, off=off, p=p, bidx=bidx, empty=False
    )
    obs = ~np.isnan(X)
    Xi = np.where(obs, X, 0).astype(np.int64)
    if np.any(Xi < 0) or np.any(Xi > Ks[None, :]):
        raise ValueError(
            "Responses must be integers from 0 to each item's number of thresholds."
        )
    r_all = Xi.sum(1)
    maxr = (obs * Ks[None, :]).sum(1)
    keep = (obs.sum(1) >= 2) & (r_all > 0) & (r_all < maxr)
    obs, Xi, r_all = obs[keep], Xi[keep], r_all[keep]
    prep.keep, prep.n_persons = keep, len(keep)
    if not keep.any():
        prep.empty = True
        return prep

    pr, pc = np.nonzero(obs)
    prep.pc, prep.xv = pc, Xi[pr, pc]
    prep.gle_obs = np.bincount(pc * K1 + prep.xv, minlength=D).astype(float)
    # cells (group x total), groups ordered by size, spread of totals, lowest total
    keys, inv = _patterns(obs)
    G = len(keys)
    S = int(Ks.sum())
    ck, cw = np.unique(inv.astype(np.int64) * (S + 1) + r_all, return_counts=True)
    cg, cr = ck // (S + 1), ck % (S + 1)
    top = np.zeros(G, np.int64)
    np.maximum.at(top, cg, cr)
    low = np.full(G, S + 1)
    np.minimum.at(low, cg, cr)
    span = top - low
    order = np.lexsort((low, span, keys.sum(1)))
    rank = np.empty_like(order)
    rank[order] = np.arange(G)
    keys, span, top = keys[order], span[order], top[order]
    key2 = rank[cg] * (S + 1) + cr
    o2 = np.argsort(key2)
    cg, cr, cw = key2[o2] // (S + 1), key2[o2] % (S + 1), cw[o2].astype(float)
    nobs_g = keys.sum(1)
    # each contributing person's cell (index into the sorted cells)
    prep.person_cell = np.searchsorted(key2[o2], rank[inv] * (S + 1) + r_all)
    prep.n_cells = len(cg)

    batches = []
    for n in np.unique(nobs_g):
        gs = np.nonzero(nobs_g == n)[0]
        nb = max(1, int(budget / (2 * (n + 1) * (n * Kmax + 1))))
        # batches: at most nb groups, a spread of totals at most about double the first group's, and a
        # highest total at most about 1.25x the first group's
        bounds, s0 = [], 0
        while s0 < len(gs):
            s1 = min(
                s0 + nb,
                s0
                + int(
                    np.searchsorted(
                        span[gs[s0 : s0 + nb]],
                        2 * span[gs[s0]] + 2 * Kmax + 1,
                        side="right",
                    )
                ),
            )
            tl = np.maximum.accumulate(top[gs[s0:s1]])
            s1t = s0 + int(
                np.searchsorted(tl, 1.25 * top[gs[s0]] + 2 * Kmax + 1, side="right")
            )
            s1 = max(
                min(s1, s0 + MIN_BATCH), s1t, s0 + 1
            )  # split by total only beyond MIN_BATCH groups
            bounds.append((s0, s1))
            s0 = s1
        for s0, s1 in bounds:
            gb = gs[s0:s1]
            Gb = len(gb)
            item_idx = np.nonzero(keys[gb])[1].reshape(Gb, n)
            c0, c1 = np.searchsorted(cg, gb[0]), np.searchsorted(
                cg, gb[-1], side="right"
            )
            lp = np.searchsorted(gb, cg[c0:c1])  # local group of each cell
            r, w = cr[c0:c1], cw[c0:c1]
            starts = np.concatenate([[0], np.nonzero(np.diff(lp))[0] + 1])
            rmin = np.minimum.reduceat(r, starts)
            rmax = np.maximum.reduceat(r, starts)
            batches.append(
                SimpleNamespace(
                    n=int(n),
                    c0=int(c0),
                    Gb=Gb,
                    item_idx=item_idx,
                    lp=lp,
                    r=r,
                    w=w,
                    starts=starts,
                    rmin=rmin,
                    rmax=rmax,
                )
            )
    prep.batches = batches
    return prep


def cond_loglik(X, thresholds, hessian=False, budget=BUDGET, prepared=None):
    """
    Conditional log-likelihood of responses X given each person's total over the items they responded to.

    Parameters
    ----------
    X : array (n_persons, n_items)
        Integer responses 0..K_i, NaN = no response.
    thresholds : list of 1-d arrays, or 2-d array with NaN padding
        b[i, h], h = 1..K_i, for each item (uncentred: item location plus centred threshold).
    hessian : bool
        Also return the Hessian.
    budget : float
        Target size (floats) of the largest temporary array.
    prepared : namespace or None
        prepare(X, Ks)'s result for these data (re-used across evaluations in a fit); None computes it.

    Returns
    -------
    ll : float
    grad : array (p,)
        Gradient with respect to the thresholds stacked item by item (p = sum_i K_i).
    hess : array (p, p) or None
    """
    b_list = _as_threshold_list(thresholds)
    Ks = np.array([len(x) for x in b_list])
    prep = prepare(X, Ks, budget) if prepared is None else prepared
    if len(prep.Ks) != len(Ks) or np.any(prep.Ks != Ks):
        raise ValueError(
            "prepared= was made for a different number of thresholds per item."
        )
    I, Kmax, K1, D, p, bidx = prep.I, prep.Kmax, prep.K1, prep.D, prep.p, prep.bidx
    if prep.empty:
        return 0.0, np.zeros(p), (np.zeros((p, p)) if hessian else None)
    LE = np.full((I, K1), NEG)
    for i, x in enumerate(b_list):
        LE[i, : Ks[i] + 1] = log_category_weights(x)
    ll = LE[prep.pc, prep.xv].sum()
    gle = prep.gle_obs.copy()

    Hflat = np.zeros((p + 1) * (p + 1)) if hessian else None
    acc_i, acc_w, acc_n = [], [], [0]

    def flush():
        if acc_i:
            Hflat[:] += np.bincount(
                np.concatenate(acc_i),
                weights=np.concatenate(acc_w),
                minlength=(p + 1) ** 2,
            )
            acc_i.clear()
            acc_w.clear()
            acc_n[0] = 0

    def scatter(ia, ib, C):
        """Add log-eps-space blocks C (B, K1, K1) for item pairs (ia, ib), mapped to b:
        B[h, j] = sum_{k > h, l > j} C[k, l]."""
        Bm = C[:, ::-1, ::-1].cumsum(1).cumsum(2)[:, ::-1, ::-1][:, 1:, 1:]
        ri = bidx[ia][:, :, None] * (p + 1) + bidx[ib][:, None, :]
        acc_i.append(ri.ravel())
        acc_w.append(Bm.ravel())
        acc_n[0] += ri.size
        if acc_n[0] > 3e7:
            flush()

    kk = np.arange(K1)
    km = kk[:, None] + kk[None, :]
    for bt in prep.batches:
        n, Gb, item_idx, lp, r, w = bt.n, bt.Gb, bt.item_idx, bt.lp, bt.r, bt.w
        starts, rmin, rmax = bt.starts, bt.rmin, bt.rmax
        le = LE[item_idx]  # (Gb, n, K1)
        pre = [np.zeros((Gb, 1))]
        for j in range(n):
            pre.append(_logconv_small(pre[-1], le[:, j, :]))
        lgc = pre[n][lp, r]  # log gamma_r per cell
        ll -= (w * lgc).sum()
        W = int(rmax.max()) + 1
        # weights pushed back through the items: Q[b](q) = sum_t suffix_{b+1}[t] u_{q+t}
        U = np.full((Gb, W), NEG)
        with np.errstate(divide="ignore"):
            U[lp, r] = np.log(w) - lgc
        Q = [None] * n
        Q[n - 1] = U
        padK = np.full((Gb, Kmax), NEG)
        for b in range(n - 2, -1, -1):
            Qp = np.concatenate([Q[b + 1], padK], axis=1)
            Q[b] = _lse(
                np.stack(
                    [Qp[:, j : j + W] + le[:, b + 1, j, None] for j in range(K1)], 0
                ),
                axis=0,
            )
        if not hessian:
            # expected category counts: eps[a, k] sum_s prefix_a[s] Q_a(s + k)
            for a in range(n):
                Mv = np.full((Gb, W), NEG)
                x = pre[a][:, :W]
                Mv[:, : x.shape[1]] = x
                Qa = sliding_window_view(
                    np.concatenate([Q[a], padK], 1), W, axis=1
                )  # (Gb, K1, W)
                with np.errstate(invalid="ignore"):
                    E = np.nan_to_num(
                        np.exp(le[:, a, :] + _lse(Mv[:, None, :] + Qa, axis=2))
                    )
                gle -= np.bincount(
                    (item_idx[:, a][:, None] * K1 + kk[None, :]).ravel(),
                    weights=E.ravel(),
                    minlength=D,
                )
            continue
        # per-cell probabilities P(X_j = k | r) (needed for the covariance's product term)
        suf = [np.zeros((Gb, 1))]
        for j in range(n - 1, -1, -1):
            suf.append(_logconv_small(suf[-1], le[:, j, :]))
        suf = suf[::-1]
        lo1 = rmin - Kmax
        m1 = int((rmax - lo1).max() + 1)
        P = np.empty((len(r), n, K1))
        for j in range(n):
            V = _selconv_range(pre[j], suf[j + 1], lo1, m1)
            v = V[lp[:, None], r[:, None] - kk[None, :] - lo1[lp][:, None]]
            with np.errstate(invalid="ignore"):
                P[:, j, :] = np.nan_to_num(np.exp(le[lp, j, :] + v - lgc[:, None]))
            gle -= np.bincount(
                (item_idx[lp, j][:, None] * K1 + kk[None, :]).ravel(),
                weights=(w[:, None] * P[:, j, :]).ravel(),
                minlength=D,
            )
        del suf
        Pw = P * w[:, None, None]
        pad2 = np.full((Gb, 2 * Kmax), NEG)
        Qw = [
            sliding_window_view(np.concatenate([q, pad2], 1), W, axis=1) for q in Q
        ]  # (Gb, 2K+1, W)
        for a in range(n):
            nb_ = n - a
            C = -np.add.reduceat(
                Pw[:, a, None, :, None] * P[:, a:, None, :], starts, axis=0
            )  # (Gb, nb_, K1, K1)
            C[:, 0] += np.add.reduceat(Pw[:, a, :], starts, axis=0)[
                :, :, None
            ] * np.eye(K1)
            if a < n - 1:
                Sab = np.empty((Gb, nb_ - 1, 2 * Kmax + 1))
                Mv = np.full((Gb, W), NEG)
                x = pre[a][:, :W]
                Mv[:, : x.shape[1]] = x
                for t_, b in enumerate(range(a + 1, n)):
                    Sab[:, t_, :] = _lse(Mv[:, None, :] + Qw[b], axis=2)
                    if b < n - 1:
                        Mv = _logconv_small(Mv, le[:, b, :])[:, :W]
                with np.errstate(invalid="ignore"):
                    C[:, 1:] += np.nan_to_num(
                        np.exp(
                            le[:, a, None, :, None]
                            + le[:, a + 1 :, None, :]
                            + Sab[:, :, km]
                        )
                    )
            scatter(
                np.repeat(item_idx[:, a], nb_),
                item_idx[:, a:].ravel(),
                -C.reshape(-1, K1, K1),
            )
            if a < n - 1:
                scatter(
                    item_idx[:, a + 1 :].ravel(),
                    np.repeat(item_idx[:, a], nb_ - 1),
                    -np.swapaxes(C[:, 1:], 2, 3).reshape(-1, K1, K1),
                )
    # gradient: map log-eps space to b (d log eps[i, k] / d b[i, h] = -1{h <= k})
    G2 = gle.reshape(I, K1)
    gpad = -G2[:, ::-1].cumsum(1)[:, ::-1][:, 1:]
    grad = np.concatenate([gpad[i, :K] for i, K in enumerate(Ks)])
    if not hessian:
        return float(ll), grad, None
    flush()
    return float(ll), grad, Hflat.reshape(p + 1, p + 1)[:p, :p]


NEWTON_MAX = (
    500  # largest number of free parameters fitted by Newton-Raphson; above it, L-BFGS
)


SOLVERS = (None, "newton", "chord", "lbfgs")


def fit_cml(*args, **kwargs):
    with _progress.Reporter("CML fit", unit="iterations") as rep:
        return _fit_cml(*args, rep=rep, **kwargs)


def _fit_cml(
    X,
    A,
    b0,
    Ks,
    tol=1e-7,
    max_iter=100,
    newton_max=NEWTON_MAX,
    fixed_hessian=None,
    solver=None,
    offset=None,
    penalty=None,
    rep=None,
):
    """
    Conditional maximum likelihood: maximise cond_loglik over thresholds b = offset + A @ theta (offset 0 by default), starting
    from b0; with penalty Q (q, q), maximise cond_loglik - theta' Q theta / 2 instead (a ridge on theta).

    A (p, q) maps the free parameters theta to the stacked thresholds (it carries the identification, e.g. a
    zero-sum basis). Every solver stops when the largest change in b is below tol, so all reach the same
    maximum; they differ in cost:

    - 'newton': Newton-Raphson on the exact Hessian at each step (step halved while the log-likelihood falls).
    - 'chord': one exact Hessian at the start, then Newton steps with it as a fixed matrix and the exact
      gradient at each step (no further Hessians). Falls back to 'newton' (q <= newton_max) or 'lbfgs' if
      it does not converge in max_iter steps.
    - 'lbfgs': L-BFGS-B with the exact gradient.
    - None: 'chord' (fastest, or within about 10% of the fastest, in timing tests from 30 to 1,000
      items, complete and missing data).

    offset (p,): fixed part of b, e.g. anchor values held fixed while the other parameters are estimated.

    fixed_hessian (p, p), e.g. the Hessian of a fit to data of the same design at nearby estimates: the
    chord method with this matrix, so no Hessian is computed at all.

    The chord method stops at tol / 100 (its convergence is linear) for a final gradient comparable to
    Newton-Raphson's.

    Returns a dict: b, theta, ll (the conditional log-likelihood, without the penalty), objective (ll minus
    the penalty), iterations, converged, solver (the one that finished), max_gradient (largest |gradient of
    the objective in theta| at the end), hessian ((p, p) Hessian of cond_loglik at b for 'newton', else None;
    the penalty is not included), hessians (the number of Hessians computed).
    """
    from scipy.linalg import cho_factor, cho_solve, LinAlgError
    from scipy.optimize import minimize

    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}.")

    def unstack(b):
        off = np.concatenate([[0], np.cumsum(Ks)])
        return [b[off[i] : off[i + 1]] for i in range(len(Ks))]

    Q = (
        np.zeros((A.shape[1], A.shape[1]))
        if penalty is None
        else np.asarray(penalty, float)
    )

    def pen(theta):
        return 0.5 * theta @ Q @ theta

    def result(theta, ll, g, it, converged, name, H, hessians):
        return dict(
            b=c + A @ theta,
            theta=theta,
            ll=ll,
            objective=ll - pen(theta),
            iterations=it,
            converged=converged,
            solver=name,
            max_gradient=(
                float(np.max(np.abs(A.T @ g - Q @ theta))) if A.shape[1] else 0.0
            ),
            hessian=H,
            hessians=hessians,
        )

    c = np.zeros(A.shape[0]) if offset is None else np.asarray(offset, float)
    fin = np.isfinite(c)  # infinite offsets mark unused categories, fixed
    theta = np.linalg.lstsq(A[fin], np.asarray(b0, float)[fin] - c[fin], rcond=None)[0]
    q = A.shape[1]
    prep = prepare(X, Ks)  # the data-only structure, once per fit
    hessians = 0
    H0 = None
    if fixed_hessian is not None and fixed_hessian.shape[0] == A.shape[0]:
        H0 = fixed_hessian
    elif solver in (None, "chord"):
        _, _, H0 = cond_loglik(X, unstack(c + A @ theta), hessian=True, prepared=prep)
        hessians += 1
    if H0 is not None:
        try:
            cf = cho_factor(-(A.T @ H0 @ A) + Q)
        except LinAlgError:
            cf = None
        if cf is not None:
            ll, g, _ = cond_loglik(X, unstack(c + A @ theta), prepared=prep)
            for it in range(1, max_iter + 1):
                step = cho_solve(cf, A.T @ g - Q @ theta)
                s = 1.0
                f = ll - pen(theta)
                while True:
                    th_new = theta + s * step
                    ll_new, g_new, _ = cond_loglik(
                        X, unstack(c + A @ th_new), prepared=prep
                    )
                    f_new = ll_new - pen(th_new)
                    if f_new >= f - 1e-12 * abs(f) or s < 1e-6:
                        break
                    s /= 2
                if not f_new >= f - 1e-12 * abs(f):
                    break  # no step along this direction increases the objective: not taken; fall back
                change = np.max(np.abs(A @ (th_new - theta)))
                theta, ll, g = th_new, ll_new, g_new
                if rep is not None:
                    rep.update(note=f"largest change {change:.2g}")
                # linear convergence: stop 100x tighter than Newton for a comparable final gradient
                if change < tol * 1e-2:
                    return result(theta, ll, g, it, True, "chord", None, hessians)
        solver = "fallback"  # chord did not converge (or the matrix was unusable)

    def newton(theta, hessians):
        """Newton-Raphson from theta: (theta, ll, g, H, iterations, converged, stalled, hessians); stalled when
        no step along the Newton direction increases the objective, which is then not taken. This happens when
        the likelihood is almost flat along some direction at the current values (e.g. starting thresholds so far
        out that one score has probability near 1), so that the Newton step along it is enormous.
        """
        ll, g, H = cond_loglik(X, unstack(c + A @ theta), hessian=True, prepared=prep)
        hessians += 1
        converged, it, stalled = False, 0, False
        while it < max_iter:
            gt, Ht = A.T @ g - Q @ theta, A.T @ H @ A - Q
            try:
                step = cho_solve(cho_factor(-Ht), gt)
            except LinAlgError:
                break  # not negative definite: the data do not identify every parameter
            s = 1.0
            f = ll - pen(theta)
            while True:
                th_new = theta + s * step
                ll_new, g_new, H_new = cond_loglik(
                    X, unstack(c + A @ th_new), hessian=True, prepared=prep
                )
                hessians += 1
                f_new = ll_new - pen(th_new)
                if f_new >= f - 1e-12 * abs(f) or s < 1e-6:
                    break
                s /= 2
            if not f_new >= f - 1e-12 * abs(f):
                stalled = True
                break
            it += 1
            change = np.max(np.abs(A @ (th_new - theta)))
            theta, ll, g, H = th_new, ll_new, g_new, H_new
            if rep is not None:
                rep.update(note=f"largest change {change:.2g}")
            if change < tol:
                converged = True
                break
        return theta, ll, g, H, it, converged, stalled, hessians

    stalled = False
    if solver == "newton" or (solver == "fallback" and q <= newton_max):
        theta, ll, g, H, it, converged, stalled, hessians = newton(theta, hessians)
        if not stalled:
            return result(theta, ll, g, it, converged, "newton", H, hessians)

    def neg(th):
        ll, g, _ = cond_loglik(X, unstack(c + A @ th), prepared=prep)
        return -(ll - pen(th)), -(A.T @ g - Q @ th)

    res = minimize(
        neg,
        theta,
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=50 * max_iter, maxcor=20, ftol=1e-15, gtol=1e-8),
        callback=(lambda xk: rep.update()) if rep is not None else None,
    )
    if stalled:
        # Newton-Raphson could not take a step: L-BFGS has brought theta near the maximum, where Newton-Raphson finishes it
        # (and judges convergence as usual)
        theta, ll, g, H, it2, converged, stalled2, hessians = newton(res.x, hessians)
        if not stalled2:
            return result(
                theta, ll, g, int(res.nit) + it2, converged, "lbfgs+newton", H, hessians
            )
    ll, g, _ = cond_loglik(X, unstack(c + A @ res.x), prepared=prep)
    return result(
        res.x, ll, g, int(res.nit), bool(res.success), "lbfgs", None, hessians
    )


def null_steps_flat(X, b, Ks, J, origin, tol=1e-6):
    """
    unused_categories='null', after a CML fit that did not converge: True if the conditional log-likelihood is flat
    at the stacked thresholds b (markers +/-inf) along some combination of the steps between the used categories,
    i.e. the CML estimates of those steps do not exist for these data. J (sum Ks, q) maps the q step coordinates to
    the stacked thresholds; origin (q,) is the change that only moves the persons' origin (each step moved by the
    number of categories it spans), left out. Flat: the smallest curvature along the rest below tol. In simulations
    (MFRM data with two adjacent categories unused), fits that converged had a smallest curvature of 9.5 or more,
    and those that did not had 4e-9 or less.
    """
    off = np.concatenate([[0], np.cumsum(Ks)])
    b = np.asarray(b, float)
    _, _, H = cond_loglik(
        X, [b[off[i] : off[i + 1]] for i in range(len(Ks))], hessian=True
    )
    info = -(J.T @ np.nan_to_num(H) @ J)
    origin = np.asarray(origin, float)
    if J.shape[1] < 2:
        return False
    B = np.linalg.svd(
        np.eye(len(origin)) - np.outer(origin, origin) / (origin @ origin)
    )[0][:, : len(origin) - 1]
    return bool(np.linalg.eigvalsh(B.T @ info @ B).min() < tol)


def person_scores(X, thresholds, prepared=None):
    """
    Each person's contribution to the gradient of cond_loglik with respect to the stacked thresholds,
    (n_persons, sum K_i): for threshold k of item i, P(X_i >= k | total) - 1[x_i >= k] (0 for items not
    responded to, and for persons whose total determines their responses). Summed over persons it is the
    gradient; its outer products give the meat of the sandwich covariance (cml_sandwich).
    """
    Ks = [len(t) for t in thresholds]
    P = conditional_moments(X, thresholds, prepared=prepared, probs=True)["P"]
    N = X.shape[0]
    out = np.zeros((N, sum(Ks)))
    col = 0
    for i, K in enumerate(Ks):
        Pi = P[:, i, : K + 1]
        ok = np.isfinite(Pi).all(axis=1) & ~np.isnan(X[:, i])
        tail = np.cumsum(Pi[:, ::-1], axis=1)[:, ::-1][:, 1:]  # P(X_i >= k), k = 1..K
        x = np.where(np.isnan(X[:, i]), -1, X[:, i])
        hit = (x[:, None] >= np.arange(1, K + 1)[None, :]).astype(float)
        out[:, col : col + K] = np.where(ok[:, None], tail - hit, 0.0)
        col += K
    return out


def cml_sandwich(
    X,
    A,
    b,
    Ks,
    hessian=None,
    prepared=None,
    penalty=None,
    small_sample=False,
    kc_scores=None,
    bread_inv=None,
):
    """
    Bread and meat of the sandwich covariance of CML estimates b = A @ theta, in theta's coordinates:
    (info, meat) with info = -A' H A (H the Hessian of cond_loglik at b, computed if not given) and meat =
    A' S' S A, S the persons' scores (person_scores, computed once per distinct response row). The covariance of theta is
    info^{-1} meat info^{-1}; under the model it agrees with info^{-1} (the Hessian covariance) in large
    samples, and it stays valid when the model does not hold for the persons' response patterns. With
    penalty Q (the ridge of fit_cml), info is -A' H A + Q (the meat is unchanged). small_sample=True applies the
    Kauermann-Carroll correction to the scores (kc_scores: Rasch._kc_scores), each person's bread being their
    own conditional information -A' H_n A, which depends only on their total and the items they responded to
    (cml_person_breads). bread_inv: the inverse of the bread for the leverages, where it is not info (a fit whose
    bread has further terms, e.g. MFRM's stretch models; a pseudo-inverse where info is singular).
    """
    off = np.concatenate([[0], np.cumsum(Ks)])
    thr = [np.asarray(b[off[i] : off[i + 1]], float) for i in range(len(Ks))]
    if prepared is None:
        prepared = prepare(X, Ks)
    if hessian is None:
        hessian = cond_loglik(X, thr, hessian=True, prepared=prepared)[2]
    # persons with the same responses have the same scores: compute them once per distinct row
    rows, counts = np.unique(np.where(np.isnan(X), -1.0, X), axis=0, return_counts=True)
    rows = np.where(rows < 0, np.nan, rows)
    U = person_scores(rows, thr) @ A
    info = -(A.T @ hessian @ A)
    if penalty is not None:
        info = info + penalty
    if small_sample:
        U = kc_scores(
            U,
            cml_person_breads(rows, thr, A),
            np.linalg.inv(info) if bread_inv is None else bread_inv,
        )
    return info, U.T @ (counts[:, None] * U)


def cml_person_breads(rows, thr, A):
    """
    For the Kauermann-Carroll correction of the CML sandwich: a function sl -> (n, q, q) array of the
    persons' (rows[sl]) own conditional information -A' H_n A, H_n the Hessian of their conditional
    log-likelihood at the thresholds thr. It depends only on the person's total and the items they responded
    to, so it is computed exactly once per such group (cond_loglik on one of its rows) and cached.
    """
    rows = np.asarray(rows, float)
    obs = ~np.isnan(rows)
    keys = np.concatenate([obs, np.nansum(rows, axis=1)[:, None]], axis=1)
    uk, first, group = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    group = np.asarray(group).ravel()
    cache = {}

    def bread(g):
        if g not in cache:
            H = cond_loglik(rows[first[g]][None, :], thr, hessian=True)[2]
            cache[g] = -(A.T @ H @ A)
        return cache[g]

    return lambda sl: np.stack([bread(g) for g in group[sl]])


def cml_covariance(
    X,
    A,
    b,
    Ks,
    hessian=None,
    sandwich=False,
    penalty=None,
    small_sample=False,
    kc_scores=None,
):
    """Covariance of the CML thresholds b = A @ theta: A (-A' H A)^{-1} A', H the Hessian of cond_loglik at b
    (computed if not given); with sandwich=True, A B^{-1} M B^{-1} A' with (B, M) from cml_sandwich()
    (small_sample=True: with the Kauermann-Carroll correction). With penalty Q (the ridge of fit_cml),
    -A' H A + Q replaces -A' H A in both.
    """
    if sandwich:
        info, meat = cml_sandwich(
            X,
            A,
            b,
            Ks,
            hessian=hessian,
            penalty=penalty,
            small_sample=small_sample,
            kc_scores=kc_scores,
        )
        Binv = np.linalg.inv(info)
        return A @ Binv @ meat @ Binv @ A.T
    if hessian is None:
        off = np.concatenate([[0], np.cumsum(Ks)])
        _, _, hessian = cond_loglik(
            X, [b[off[i] : off[i + 1]] for i in range(len(Ks))], hessian=True
        )
    info = -(A.T @ hessian @ A)
    if penalty is not None:
        info = info + penalty
    return A @ np.linalg.solve(info, A.T)


def screen_items(X, Ks, per_item_categories=True, keep_unused=False):
    """
    Items whose CML estimates exist, from responses X (n_persons, n_items; NaN = no response) with K_i
    thresholds each. Repeated until nothing changes (dropping an item changes which persons contribute):

    - among the persons who contribute (at least two responses, total neither 0 nor the maximum), an item with
      an unused category has no finite CML estimate for the thresholds next to it, and is dropped;
    - item i 'beats' item j if some person could move one score point from i to j with the same total
      (x_i >= 1 and x_j <= K_j - 1, both observed); CML estimates exist only within a strongly connected set
      of items, so items outside the largest such set are dropped.

    per_item_categories=False skips the first rule (RSM: the thresholds are shared, so an item may leave a
    category unused).

    keep_unused=True (unused_categories='null'): unused categories are kept with zero probability instead
    of the item being dropped, and the second rule uses each item's lowest and highest used categories
    (i can give a point if x_i is above its lowest used category, j can take one if x_j is below its
    highest); an item with fewer than two used categories is dropped ('one category used').

    Returns (keep, reasons): keep a boolean mask over items, reasons a dict {item index: reason} for the
    dropped items ('unused category k', 'one category used' or 'not connected'). With keep_unused=True,
    returns (keep, reasons, used): used a dict {item index: boolean array over categories 0..K_i} for the
    kept items, among the persons who contribute.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    X = np.asarray(X, float)
    Ks = np.asarray(Ks)
    keep = np.ones(X.shape[1], bool)
    reasons = {}
    while True:
        idx = np.nonzero(keep)[0]
        Xs = X[:, idx]
        obs = ~np.isnan(Xs)
        Xi = np.where(obs, Xs, 0).astype(np.int64)
        tot, mx = Xi.sum(1), (obs * Ks[idx][None, :]).sum(1)
        contrib = (obs.sum(1) >= 2) & (tot > 0) & (tot < mx)
        changed = False
        used = {}
        if keep_unused:
            for j, i in enumerate(idx):
                col = Xi[contrib & obs[:, j], j]
                used[int(i)] = np.bincount(col, minlength=Ks[i] + 1) > 0
                if used[int(i)].sum() < 2:
                    keep[i] = False
                    reasons[int(i)] = "one category used"
                    changed = True
        for j, i in enumerate(idx if per_item_categories and not keep_unused else []):
            col = Xi[contrib & obs[:, j], j]
            counts = np.bincount(col, minlength=Ks[i] + 1)
            if np.any(counts == 0):
                keep[i] = False
                reasons[int(i)] = (
                    f"unused category {int(np.nonzero(counts == 0)[0][0])}"
                )
                changed = True
        if changed:
            continue
        if keep_unused:
            lo = np.array([np.argmax(used[int(i)]) for i in idx])
            hi = np.array(
                [len(used[int(i)]) - 1 - np.argmax(used[int(i)][::-1]) for i in idx]
            )
            up = csr_matrix((obs & (Xi > lo[None, :])).astype(np.float64))
            down = csr_matrix((obs & (Xi < hi[None, :])).astype(np.float64))
        else:
            up = csr_matrix((obs & (Xi >= 1)).astype(np.float64))
            down = csr_matrix((obs & (Xi <= Ks[idx][None, :] - 1)).astype(np.float64))
        beats = (up.T @ down).tocsr()
        beats.setdiag(0)
        beats.eliminate_zeros()
        n_comp, labels = connected_components(beats, directed=True, connection="strong")
        if n_comp > 1:
            main = np.bincount(labels).argmax()
            for j, i in enumerate(idx):
                if labels[j] != main:
                    keep[i] = False
                    reasons[int(i)] = "not connected"
            continue
        if keep_unused:
            return keep, reasons, used
        return keep, reasons


_SAMPLER_CACHE_MAX = (
    1e7  # floats of suffix ESFs kept between sample_given_totals calls (~80 MB)
)
_sampler_cache = {}


def sample_given_totals(X, thresholds, rng):
    """
    Simulate responses from the Rasch model given each person's total over the items they responded to:
    the conditional distribution P(x | r) = prod_i eps[i, x_i] / gamma_r does not involve the person
    location, so it is sampled exactly, item by item, using the suffix ESFs of the person's items:
    P(x_j = k | items j.. sum to t) = eps[j, k] gamma^(j+1..)_{t-k} / gamma^(j..)_t (log space).
    The missingness pattern and every person's total are those of X. Returns an array like X.

    The suffix ESFs of all missingness patterns are built together, a missing item entering as an item
    whose only category is 0 (weight 1, which leaves the ESFs unchanged), and each item's score is then
    drawn for all persons at once; patterns are taken in batches to bound memory. The ESFs depend only on
    the thresholds and the missingness patterns, so the latest call's are kept (up to _SAMPLER_CACHE_MAX
    floats) and reused when both are the same, as in every resample of a parametric bootstrap.
    """
    b_list = _as_threshold_list(thresholds)
    X = np.asarray(X, float)
    I = len(b_list)
    Ks = np.array([len(x) for x in b_list])
    K1 = int(Ks.max()) + 1
    LE = np.full((I, K1), NEG)
    for i, x in enumerate(b_list):
        LE[i, : Ks[i] + 1] = log_category_weights(x)
    obs = ~np.isnan(X)
    out = np.full(X.shape, np.nan)
    keys, inv = _patterns(obs)
    totals = np.where(obs, X, 0).sum(1).astype(np.int64)
    T1 = int(Ks.sum()) + 1
    kk = np.arange(K1)
    absent = np.full(K1, NEG)
    absent[0] = 0.0
    step = max(1, int(2e7 // ((I + 1) * T1)))
    tag = (LE.shape, keys.shape, LE.tobytes(), np.packbits(keys).tobytes())
    cached = _sampler_cache.get("tables") if _sampler_cache.get("tag") == tag else None
    tables = []
    for b, lo in enumerate(range(0, len(keys), step)):
        key = keys[lo : lo + step]
        G = len(key)
        if cached is not None:
            le, suf = cached[b]
        else:
            le = np.where(key[:, :, None], LE[None], absent[None, None])  # (G, I, K1)
            suf = np.full((G, I + 1, T1), NEG)
            suf[:, I, 0] = 0.0
            with np.errstate(invalid="ignore"):
                for j in range(I - 1, -1, -1):
                    acc, nxt = suf[:, j], suf[:, j + 1]
                    for k in range(K1):
                        seg = acc[:, k:]
                        np.logaddexp(
                            seg, nxt[:, : T1 - k] + le[:, j, k : k + 1], out=seg
                        )
            tables.append((le, suf))
        rows = np.nonzero((inv >= lo) & (inv < lo + G))[0]
        g = inv[rows] - lo
        t = totals[rows].copy()
        for j in range(I):
            idx = t[:, None] - kk[None, :]  # remaining total after x_j = k
            ok = idx >= 0
            lp = np.where(
                ok, le[g, j] + suf[g[:, None], j + 1, np.clip(idx, 0, T1 - 1)], NEG
            )
            lp = lp - _lse(lp, axis=1)[:, None]
            with np.errstate(invalid="ignore"):
                p = np.nan_to_num(np.exp(lp))
            x = (p.cumsum(1) > rng.random((len(rows), 1))).argmax(1)
            out[rows, j] = x
            t = t - x
    if cached is None:
        _sampler_cache.clear()
        if len(keys) * (I + 1) * T1 <= _SAMPLER_CACHE_MAX:
            _sampler_cache.update(tag=tag, tables=tables)
    out[~obs] = np.nan
    return out


def _cell_probabilities(bt, LE, Kmax):
    """One batch's per-cell category probabilities P(X_j = k | r) (cells, n, Kmax + 1) for its groups' items."""
    n, Gb, lp, r = bt.n, bt.Gb, bt.lp, bt.r
    le = LE[bt.item_idx]
    kk = np.arange(Kmax + 1)
    pre = [np.zeros((Gb, 1))]
    for j in range(n):
        pre.append(_logconv_small(pre[-1], le[:, j, :]))
    suf = [np.zeros((Gb, 1))]
    for j in range(n - 1, -1, -1):
        suf.append(_logconv_small(suf[-1], le[:, j, :]))
    suf = suf[::-1]
    lgc = pre[n][lp, r]
    lo1 = bt.rmin - Kmax
    m1 = int((bt.rmax - lo1).max() + 1)
    P = np.empty((len(r), n, Kmax + 1))
    for j in range(n):
        V = _selconv_range(pre[j], suf[j + 1], lo1, m1)
        v = V[lp[:, None], r[:, None] - kk[None, :] - lo1[lp][:, None]]
        with np.errstate(invalid="ignore"):
            P[:, j, :] = np.nan_to_num(np.exp(le[lp, j, :] + v - lgc[:, None]))
    return P


def conditional_moments(X, thresholds, prepared=None, tables=False, probs=False):
    """
    Conditional moments of each item score given the person's total over the items they responded to:
    for every person and item, E[X_i | r], Var(X_i | r) and the fourth central moment, from
    P(X_i = k | r) = eps[i, k] gamma^(-i)_{r-k} / gamma_r (they do not involve the person location).
    Persons who contribute nothing (a single response, or an extreme total) and unobserved responses
    get NaN.

    tables=True also returns, for each item, the expected item-score x restscore table: entry (k, s) =
    sum over the persons who responded to the item of P(X_i = k | r), with s = r - k their restscore
    (rows k = 0..K_i, columns s = 0..largest restscore).

    probs=True also returns P (n_persons, n_items, Kmax + 1): P(X_i = k | r) for each contributing person's
    observed responses (NaN elsewhere).

    Returns a dict: E, V, M4 (n_persons, n_items) and, with tables=True, tables (list of arrays).
    """
    b_list = _as_threshold_list(thresholds)
    X = np.asarray(X, float)
    Ks = np.array([len(x) for x in b_list])
    prep = prepare(X, Ks) if prepared is None else prepared
    I, Kmax, K1 = prep.I, prep.Kmax, prep.K1
    LE = np.full((I, K1), NEG)
    for i, x in enumerate(b_list):
        LE[i, : Ks[i] + 1] = log_category_weights(x)
    out = {k: np.full(X.shape, np.nan) for k in ("E", "V", "M4")}
    if tables:
        smax = int(np.where(np.isnan(X), 0, Ks[None, :]).sum(1).max())
        sizes = (Ks + 1) * (smax + 1)
        t_off = np.concatenate([[0], np.cumsum(sizes)])
        flat = np.zeros(int(t_off[-1]))

        def unflatten():
            return [
                flat[t_off[i] : t_off[i + 1]].reshape(Ks[i] + 1, smax + 1)
                for i in range(I)
            ]

    if prep.empty:
        return dict(out, tables=unflatten()) if tables else out
    cellE = np.full((prep.n_cells, I), np.nan)
    cellV, cellM4 = cellE.copy(), cellE.copy()
    cellP = np.full((prep.n_cells, I, K1), np.nan) if probs else None
    kk = np.arange(K1)
    for bt in prep.batches:
        P = _cell_probabilities(bt, LE, Kmax)  # (cells, n, K1)
        rows = bt.c0 + np.arange(len(bt.r))
        E = (P * kk).sum(2)
        d = kk[None, None, :] - E[:, :, None]
        V = (P * d**2).sum(2)
        M4 = (P * d**4).sum(2)
        cols = bt.item_idx[bt.lp]  # (cells, n) item index of each position
        cellE[rows[:, None], cols] = E
        cellV[rows[:, None], cols] = V
        cellM4[rows[:, None], cols] = M4
        if probs:
            cellP[rows[:, None], cols] = P
        if tables:
            for j in range(bt.n):
                items = cols[:, j]
                for k in range(K1):
                    srest = bt.r - k
                    ok = (srest >= 0) & (k <= Ks[items])
                    np.add.at(
                        flat,
                        t_off[items[ok]] + k * (smax + 1) + srest[ok],
                        bt.w[ok] * P[ok, j, k],
                    )
    if tables:
        # persons who contribute nothing (single response, extreme total): their item score and
        # restscore are fixed by their total, so the observed cell is also the expected one
        rest_idx = np.nonzero(~prep.keep & (~np.isnan(X)).any(axis=1))[0]
        if len(rest_idx):
            Xr = X[rest_idx]
            ob = ~np.isnan(Xr)
            xr = np.where(ob, Xr, 0).astype(np.int64)
            tot = xr.sum(1)
            pp, ii = np.nonzero(ob)
            np.add.at(
                flat, t_off[ii] + xr[pp, ii] * (smax + 1) + (tot[pp] - xr[pp, ii]), 1.0
            )
    who = np.nonzero(prep.keep)[0]
    obs = ~np.isnan(X[who])
    for key, cell in (("E", cellE), ("V", cellV), ("M4", cellM4)):
        vals = cell[prep.person_cell]
        vals[~obs] = np.nan
        out[key][who] = vals
    if probs:
        Pfull = np.full(X.shape + (K1,), np.nan)
        vals = cellP[prep.person_cell]
        vals[~obs] = np.nan
        Pfull[who] = vals
        out["P"] = Pfull
    if tables:
        out["tables"] = unflatten()
    return out


def gk_gamma(table):
    """Goodman and Kruskal's gamma of a two-way table (ordered rows and columns) and its asymptotic
    standard error, as vcdExtra::GKgamma: C and D are the concordant and discordant pairs.
    """
    x = np.asarray(table, float)
    if x.sum() == 0:
        return np.nan, np.nan

    def below_left(a):
        # sum of a[k, l] over k < i, l < j
        c = a.cumsum(0).cumsum(1)
        out = np.zeros_like(a)
        out[1:, 1:] = c[:-1, :-1]
        return out

    ll = below_left(x)  # k < i, l < j
    gg = below_left(x[::-1, ::-1])[::-1, ::-1]  # k > i, l > j
    lg = below_left(x[:, ::-1])[:, ::-1]  # k < i, l > j
    gl = below_left(x[::-1, :])[::-1, :]  # k > i, l < j
    pc, pd_ = ll + gg, lg + gl
    C, D = (pc * x).sum() / 2, (pd_ * x).sum() / 2
    if C + D == 0:
        return np.nan, np.nan
    psi = 2 * (D * pc - C * pd_) / (C + D) ** 2
    sigma2 = (x * psi**2).sum() - (x * psi).sum() ** 2
    return (C - D) / (C + D), float(np.sqrt(max(sigma2, 0.0)))


def partial_gk_gamma(tables):
    """
    Partial Goodman and Kruskal's gamma over strata (tables of shape (strata, rows, columns), ordered rows
    and columns): (C - D) / (C + D) with C and D the concordant and discordant pairs within strata, summed
    over strata, and its asymptotic standard error with the strata sizes fixed (Davis 1967): the delta
    method with each cell's derivative 2 (D c - C d) / (C + D)^2 (c, d: the cell's concordant and discordant
    counts in its stratum), variance sum over strata of sum x psi^2 - (sum x psi)^2 / n. With one stratum it
    equals gk_gamma.
    """
    x = np.asarray(tables, float)
    if x.ndim == 2:
        x = x[None]

    def below_left(a):
        c = a.cumsum(1).cumsum(2)
        out = np.zeros_like(a)
        out[:, 1:, 1:] = c[:, :-1, :-1]
        return out

    ll = below_left(x)
    gg = below_left(x[:, ::-1, ::-1])[:, ::-1, ::-1]
    lg = below_left(x[:, :, ::-1])[:, :, ::-1]
    gl = below_left(x[:, ::-1, :])[:, ::-1, :]
    pc, pd_ = ll + gg, lg + gl
    C, D = (pc * x).sum() / 2, (pd_ * x).sum() / 2
    if C + D == 0:
        return np.nan, np.nan
    psi = 2 * (D * pc - C * pd_) / (C + D) ** 2
    n = x.sum(axis=(1, 2))
    keep = n > 0
    sx = (x * psi).sum(axis=(1, 2))
    sigma2 = (x * psi**2).sum() - (sx[keep] ** 2 / n[keep]).sum()
    return (C - D) / (C + D), float(np.sqrt(max(sigma2, 0.0)))


def partial_gk_gamma_batch(tables):
    """Partial gamma (as partial_gk_gamma, without the standard error) for a batch of stratified tables,
    shape (batch, strata, rows, columns); NaN where no pair is concordant or discordant.
    """
    x = np.asarray(tables, float)

    def below_left(a):
        c = a.cumsum(2).cumsum(3)
        out = np.zeros_like(a)
        out[:, :, 1:, 1:] = c[:, :, :-1, :-1]
        return out

    C = (below_left(x) * x).sum(axis=(1, 2, 3))  # each concordant pair counted once
    D = (below_left(x[:, :, :, ::-1]) * x[:, :, :, ::-1]).sum(axis=(1, 2, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(C + D > 0, (C - D) / (C + D), np.nan)


def restscore_gammas(Y, Ks, groups):
    """
    Item-restscore gamma for each group of columns of Y (persons x columns; NaN missing): the table of a
    column's score against the person's total over the other columns they responded to, summed over the
    group's columns, and its Goodman and Kruskal gamma. Ks: each column's maximum score; groups: an integer
    group label per column (-1: in no group). Returns an array of one gamma per group (NaN without
    concordant or discordant pairs).
    """
    Y = np.asarray(Y, float)
    groups = np.asarray(groups)
    obs = ~np.isnan(Y)
    Yi = np.where(obs, Y, 0).astype(np.int64)
    tot = Yi.sum(1)
    G, K1, T1 = int(groups.max()) + 1, int(max(Ks)) + 1, int(sum(Ks)) + 1
    T = np.zeros((G, K1, T1))
    rr, cc = np.nonzero(obs & (groups[None, :] >= 0))
    np.add.at(T, (groups[cc], Yi[rr, cc], tot[rr] - Yi[rr, cc]), 1.0)
    return partial_gk_gamma_batch(T[:, None])


def restscore_monte_carlo(X, thresholds, Ks, groups, samples, rng):
    """
    The item-restscore gammas (restscore_gammas) of samples datasets drawn from the Rasch model given each
    person's total over the items they responded to (sample_given_totals: exact, free of the person
    locations, at the given thresholds; no refit). Returns an array (samples, groups); with groups a list of
    groupings (e.g. MFRM's items and facet elements), a list of such arrays from the same draws.
    """
    many = isinstance(groups, (list, tuple))
    sets = list(groups) if many else [groups]
    out = [[] for _ in sets]
    for _ in range(samples):
        Y = sample_given_totals(X, thresholds, rng)
        for k, g in enumerate(sets):
            out[k].append(restscore_gammas(Y, Ks, g))
    out = [np.array(o).reshape(samples, -1) for o in out]
    return out if many else out[0]


def restscore_p(observed, sims, p_method="studentised"):
    """
    Two-sided p-values of observed item-restscore gammas against their conditional Monte Carlo draws sims
    (samples x groups): 'studentised', z = (observed - mean) / SD of the draws, normal p-value (not limited
    by the number of draws); 'monte-carlo', (1 + #{|draw - mean| >= |observed - mean|}) / (1 + draws).
    Returns (mean, sd, z, p).
    """
    from scipy.stats import norm

    sims = np.asarray(sims, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.nanmean(sims, 0)
        sd = np.nanstd(sims, 0, ddof=1)
        z = (np.asarray(observed, float) - mu) / sd
    if p_method == "studentised":
        p = np.where(np.isfinite(z), 2 * norm.sf(np.abs(z)), np.nan)
    else:
        n = np.isfinite(sims).sum(0)
        exceed = (
            np.abs(sims - mu) >= np.abs(np.asarray(observed, float) - mu) - 1e-12
        ).sum(0)
        p = np.where(np.isfinite(observed) & (n > 0), (1 + exceed) / (1 + n), np.nan)
    return mu, sd, z, p


def stratified_kendall_s(tables):
    """
    For stratified tables (strata, rows, columns; ordered rows and columns): S = C - D, the concordant
    minus discordant pairs of persons within strata summed over strata, and its exact variance under
    random permutation of the row variable within each stratum (Kendall's variance of S with ties in
    both variables, summed over the independent strata). Returns (C, D, variance).
    """
    x = np.asarray(tables, float)
    if x.ndim == 2:
        x = x[None]

    def below_left(a):
        c = a.cumsum(1).cumsum(2)
        out = np.zeros_like(a)
        out[:, 1:, 1:] = c[:, :-1, :-1]
        return out

    C = float((below_left(x) * x).sum())
    D = float((below_left(x[:, :, ::-1]) * x[:, :, ::-1]).sum())
    n, t, u = x.sum(axis=(1, 2)), x.sum(axis=2), x.sum(axis=1)

    def f(m):
        return m * (m - 1) * (2 * m + 5)

    v = (f(n) - f(t).sum(1) - f(u).sum(1)) / 18
    with np.errstate(invalid="ignore", divide="ignore"):
        v += np.where(
            n > 2,
            (t * (t - 1) * (t - 2)).sum(1)
            * (u * (u - 1) * (u - 2)).sum(1)
            / (9 * n * (n - 1) * (n - 2)),
            0.0,
        )
        v += np.where(
            n > 1, (t * (t - 1)).sum(1) * (u * (u - 1)).sum(1) / (2 * n * (n - 1)), 0.0
        )
    return C, D, float(np.where(n > 1, v, 0.0).sum())


def log_gamma(thresholds):
    """log gamma_r, r = 0..sum K_i: the elementary symmetric functions of a set of items (thresholds as for
    cond_loglik), by log-space convolution of the items' generating polynomials. P(R = r | theta) is
    proportional to exp(r theta + log gamma_r)."""
    g = np.zeros(1)
    for b in _as_threshold_list(thresholds):
        g = _logconv_small(g, log_category_weights(b))
    return g


def score_distribution(lg, theta):
    """P(R = r | theta) for log gamma lg (length m + 1) at each theta: shape (len(theta), m + 1)."""
    theta = np.atleast_1d(np.asarray(theta, float))
    a = theta[:, None] * np.arange(len(lg))[None, :] + np.asarray(lg)[None, :]
    return np.exp(a - _lse(a, axis=1)[:, None])


def score_moments(lg, theta):
    """E(R | theta), V(R | theta) (the test information) and the third central moment of R."""
    P = score_distribution(lg, theta)
    r = np.arange(P.shape[1])
    E = P @ r
    d = r[None, :] - E[:, None]
    return E, (P * d**2).sum(1), (P * d**3).sum(1)


def score_wle(lg):
    """Weighted likelihood estimates of theta for every total r = 0..m (Warm): the root of
    r - E(R | theta) + mu3(theta) / (2 V(R | theta)) = 0, finite for the extreme totals too (the lowest and
    highest possible ones). NaN for a total that cannot occur (log gamma -inf, unused_categories='null').
    """
    from scipy.optimize import brentq

    def f(t, r):
        E, V, M3 = score_moments(lg, [t])
        return r - E[0] + M3[0] / (2 * V[0])

    out = []
    for r in range(len(lg)):
        if not np.isfinite(lg[r]):
            out.append(np.nan)
            continue
        lo, hi = -5.0, 5.0
        while f(lo, r) < 0:
            lo -= 5.0
        while f(hi, r) > 0:
            hi += 5.0
        out.append(brentq(f, lo, hi, args=(r,), xtol=1e-12))
    return np.array(out)


def fit_normal_population(lg_list, counts, start=(0.0, 1.0), nodes=81):
    """
    Normal latent distribution fitted to observed totals: maximise sum_p sum_r n_pr log int P_p(r | theta)
    phi(theta; mu, sigma) d theta over mu and sigma, with each group p's log gamma (lg_list) and counts
    (n_p, an array over its totals), the item parameters fixed; Gauss-Hermite quadrature. Returns (mu,
    sigma).
    """
    from scipy.optimize import minimize

    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    w = w / w.sum()

    def nll(par):
        mu, sig = par[0], np.exp(par[1])
        th = mu + sig * x
        tot = 0.0
        for lg, n in zip(lg_list, counts):
            P = score_distribution(lg, th)
            m = P.T @ w
            tot -= float(np.sum(n * np.log(np.maximum(m, 1e-300))))
        return tot

    res = minimize(
        nll,
        [start[0], np.log(start[1])],
        method="Nelder-Mead",
        options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000),
    )
    return float(res.x[0]), float(np.exp(res.x[1]))


def population_properties(lg, mu, sigma, estimates=None, grid=2000):
    """
    Measurement properties of a test (log gamma lg) for a normal population (mu, sigma), after Kreiner &
    Christensen (2013, ch. 4): the target (theta of maximum test information), the maximum information,
    the test difficulty (theta with expected score m / 2), the exact bias, SEM and RMSE of the person
    estimates by total (estimates; default the WLEs) and their population expectations E|Bias|, E(SEM),
    E(RMSE), the expected information E(I), and reliabilities rho1 = V(T) / V(R), rho2 = corr(R1, R2),
    rho3 = V(E(theta-hat | theta)) / V(theta-hat) (the estimate-scale analogue of rho1), rho4 = corr(theta-hat1, theta-hat2), rho5 = corr(theta, theta-hat)
    and rho6 = P(R1 < R2 | theta1 < theta2). Expectations use an equal-probability grid of normal quantiles.
    Returns a dict.
    """
    from scipy.optimize import brentq, minimize_scalar
    from scipy.stats import norm as _norm

    m = len(lg) - 1
    est = score_wle(lg) if estimates is None else np.asarray(estimates, float)
    possible = np.flatnonzero(np.isfinite(lg))  # totals that can occur
    est = np.where(np.isfinite(est), est, 0.0)  # impossible totals have probability 0
    th = mu + sigma * _norm.ppf(
        (np.arange(grid) + 0.5) / grid
    )  # equal weights 1 / grid
    P = score_distribution(lg, th)
    E, V, _ = score_moments(lg, th)
    tgt = minimize_scalar(
        lambda t: -score_moments(lg, [t])[1][0],
        bounds=(-15, 15),
        method="bounded",
        options=dict(xatol=1e-10),
    ).x
    info_max = float(score_moments(lg, [tgt])[1][0])
    half = (
        possible[0] + possible[-1]
    ) / 2  # m / 2 unless the lowest or highest total cannot occur
    diff = brentq(lambda t: score_moments(lg, [t])[0][0] - half, -30, 30, xtol=1e-12)
    mean_est = P @ est
    bias = mean_est - th
    sem = np.sqrt(np.maximum(P @ est**2 - mean_est**2, 0))
    rmse = np.sqrt((P * (est[None, :] - th[:, None]) ** 2).sum(1))
    pr = P.mean(0)  # marginal score distribution
    r = np.arange(m + 1)
    var_R = pr @ r**2 - (pr @ r) ** 2
    var_T = np.mean(E**2) - np.mean(E) ** 2
    joint = P.T @ P / grid  # P(R1 = r1, R2 = r2), conditionally independent given theta
    cov_R = r @ joint @ r - (pr @ r) ** 2
    var_est = pr @ est**2 - (pr @ est) ** 2
    cov_est = est @ joint @ est - (pr @ est) ** 2
    cov_th_est = np.mean(th * mean_est) - np.mean(th) * np.mean(mean_est)
    var_true_est = (
        np.mean(mean_est**2) - np.mean(mean_est) ** 2
    )  # V(E(theta-hat | theta))
    F = np.cumsum(P, axis=1)  # P(R <= r | theta)
    below = np.hstack([np.zeros((grid, 1)), F[:, :-1]])  # P(R < r | theta)
    Q = below @ P.T  # Q[a, b] = P(R_a < R_b | theta_a, theta_b)
    rho6 = 2 * np.triu(Q, 1).sum() / grid**2
    return dict(
        target=float(tgt),
        max_information=info_max,
        test_difficulty=float(diff),
        expected_information=float(np.mean(V)),
        expected_information_ratio=float(np.mean(V) / info_max),
        expected_abs_bias=float(np.mean(np.abs(bias))),
        expected_sem=float(np.mean(sem)),
        expected_rmse=float(np.mean(rmse)),
        rho1=float(var_T / var_R),
        rho2=float(cov_R / var_R),
        rho3=float(var_true_est / var_est),
        rho4=float(cov_est / var_est),
        rho5=float(cov_th_est / (sigma * np.sqrt(var_est))),
        rho6=float(rho6),
        estimates=est,
        marginal=pr,
    )


def person_pattern_pvalues(X, thresholds, samples=1000, rng=None, prepared=None):
    """
    Conditional person fit: for each person, the probability, given their total over the items they
    responded to, of a response pattern no more likely than theirs (the person location cancels). Pattern
    probabilities given the total are proportional to exp(sum_i log eps[i, y_i]), so patterns are compared
    on that sum; the p-value is estimated from `samples` patterns drawn exactly from the conditional
    distribution (item by item, from each group's suffix ESFs, computed once): (1 + #{simulated <=
    observed}) / (1 + samples). Persons who contribute nothing (a single response, or an extreme total)
    get NaN: their pattern is fixed by their total.
    """
    b_list = _as_threshold_list(thresholds)
    X = np.asarray(X, float)
    Ks = np.array([len(x) for x in b_list])
    prep = prepare(X, Ks) if prepared is None else prepared
    rng = np.random.default_rng(rng)
    out = np.full(X.shape[0], np.nan)
    if prep.empty:
        return out
    I, K1 = prep.I, prep.K1
    LE = np.full((I, K1), NEG)
    for i, x in enumerate(b_list):
        LE[i, : Ks[i] + 1] = log_category_weights(x)
    who = np.nonzero(prep.keep)[0]
    Xk = np.where(np.isnan(X[who]), 0, X[who]).astype(np.int64)
    kk = np.arange(K1)
    for bt in prep.batches:
        n = bt.n
        le = LE[bt.item_idx]  # (Gb, n, K1)
        suf = [None] * (n + 1)
        suf[n] = np.zeros((bt.Gb, 1))
        for j in range(n - 1, -1, -1):
            suf[j] = _logconv_small(suf[j + 1], le[:, j, :])
        cells = bt.c0 + np.arange(len(bt.r))
        pmask = np.isin(prep.person_cell, cells)
        persons = np.nonzero(pmask)[0]  # positions among the contributing persons
        lp = bt.lp[prep.person_cell[persons] - bt.c0]  # local group of each person
        items = bt.item_idx[lp]  # (P, n)
        x_obs = np.take_along_axis(Xk[persons], items, 1)
        s_obs = np.take_along_axis(le[lp], x_obs[:, :, None], 2)[:, :, 0].sum(1)
        tot = x_obs.sum(1)
        count = np.zeros(len(persons))
        for _ in _progress.track(
            range(samples), "Person-fit Monte Carlo p-values", unit="samples"
        ):
            t = tot.copy()
            s_sim = np.zeros(len(persons))
            for j in range(n):
                nxt = suf[j + 1]
                idx = t[:, None] - kk[None, :]
                ok = (idx >= 0) & (idx < nxt.shape[1])
                lpj = np.where(
                    ok,
                    le[lp, j, :] + nxt[lp[:, None], np.clip(idx, 0, nxt.shape[1] - 1)],
                    NEG,
                )
                lpj = lpj - _lse(lpj, axis=1)[:, None]
                with np.errstate(invalid="ignore"):
                    p = np.nan_to_num(np.exp(lpj))
                x = (p.cumsum(1) > rng.random((len(persons), 1))).argmax(1)
                s_sim += le[lp, j, x]
                t = t - x
            count += s_sim <= s_obs + 1e-12 * np.abs(s_obs)
        out[who[persons]] = (1 + count) / (1 + samples)
    return out


def conditional_fit_ms(X, thresholds, prepared=None):
    """Conditional item infit and outfit mean squares (Christensen & Kreiner) for responses X at the given
    thresholds: residuals x - E[X_i | r] over the persons who contribute (non-extreme total, at least two
    responses). Returns (infit, outfit), arrays over items."""
    X = np.asarray(X, float)
    mom = conditional_moments(X, thresholds, prepared=prepared)
    E, V = mom["E"], mom["V"]
    valid = np.isfinite(V) & (V > 0)
    r2 = np.where(valid, (X - E) ** 2, 0.0)
    Vv = np.where(valid, V, 0.0)
    n = valid.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        infit = r2.sum(0) / Vv.sum(0)
        outfit = np.where(valid, r2 / np.where(valid, V, 1.0), 0.0).sum(0) / n
    return infit, outfit


def studentise(obs, sim):
    """Centre and scale each statistic (column) by the mean and SD of its observed and simulated values together
    (obs (k,), sim (B, k)), so that the observed value is treated exactly as the simulated ones: with the observed
    value left out, a simulated value contributes to its own scale and the observed one does not, and the
    maximum over statistics in westfall_young() is then liberal. Returns (t_obs, t_sim); a statistic with no
    spread gets NaN."""
    sim = np.asarray(sim, float)
    both = np.vstack([np.asarray(obs, float)[None, :], sim])
    mu, sd = np.nanmean(both, 0), np.nanstd(both, 0, ddof=1)
    sd = np.where(sd > 0, sd, np.nan)
    return (obs - mu) / sd, (sim - mu) / sd


def westfall_young(t_obs, t_sim, two_sided=True):
    """Westfall-Young step-down (max-T) familywise p-values for observed statistics t_obs (k,) against
    simulated t_sim (B, k) under the null, two-sided (absolute values) or upper one-sided, with
    monotonicity enforced.
    """
    if two_sided:
        a, A = np.abs(t_obs), np.abs(t_sim)
    else:
        a, A = np.asarray(t_obs, float), np.asarray(t_sim, float)
    order = np.argsort(-a)  # most extreme first
    B = A.shape[0]
    p = np.empty(len(a))
    prev = 0.0
    for step, i in enumerate(order):
        rest = order[step:]  # this item and the less extreme ones
        mx = A[:, rest].max(axis=1)
        pi = (1 + np.sum(mx >= a[i])) / (B + 1)
        prev = max(prev, pi)
        p[i] = prev
    return p


def hdi(samples, width=0.95):
    """Highest-density interval of 1-d samples: the shortest interval containing ceil(width * n) values."""
    x = np.sort(np.asarray(samples, float))
    x = x[np.isfinite(x)]
    n = len(x)
    m = int(np.ceil(width * n))
    if m < 1 or n == 0:
        return np.nan, np.nan
    if m >= n:
        return x[0], x[-1]
    spans = x[m - 1 :] - x[: n - m + 1]
    j = int(np.argmin(spans))
    return x[j], x[j + m - 1]


fit_cml.__doc__ = _fit_cml.__doc__
