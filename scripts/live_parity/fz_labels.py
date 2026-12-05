"""Class labels by response type: NNS.reg, NNS.stack and NNS.boost against R 14.2.

Each classifier gets the same response as numeric labels (0/1, 1/2, -1/1 and
3/5/7), a factor, a character vector and a logical vector. Numeric labels come
back on their own scale, factor and character responses as one-based codes with
``class.levels``, and logical responses as logical values. The whole result is
compared with R's, and wherever R returns a logical vector the port must return
a boolean array.
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
from harness import fmt_res, out_dir, run_r, tree_close

import nns

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 11)
n = 80
X = rng.normal(size=(n, 2))
Xt = rng.normal(size=(6, 2))
score = X[:, 0] - X[:, 1] + rng.normal(size=n) * 0.3
two = score > 0
three = np.digitize(score, [-0.6, 0.6])

# name: (R expression for the response from s and t, Python response)
TARGETS = {
    "num01": ("as.numeric(s)", two.astype(float)),
    "num12": ("as.numeric(s) + 1", two.astype(float) + 1),
    "numneg": ("ifelse(s, 1, -1)", np.where(two, 1.0, -1.0)),
    "num357": ("c(3, 5, 7)[t + 1]", np.array([3.0, 5.0, 7.0])[three]),
    "factor": (
        "factor(ifelse(s, 'up', 'down'), levels = c('up', 'down'))",
        pd.Categorical(np.where(two, "up", "down"), categories=["up", "down"]),
    ),
    "char": ("ifelse(s, 'up', 'down')", np.where(two, "up", "down").astype(object)),
    "lgl": ("s", two),
}

# name: (R call on X, Xt, Y; Python call)
CALLS = {
    "reg_uni": (
        "NNS.reg(X[, 1], Y, type = 'CLASS', point.est = Xt[, 1], plot = FALSE)",
        lambda Y: nns.nns_reg(X[:, 0], Y, type="CLASS", point_est=Xt[:, 0]),
    ),
    "reg_multi": (
        "NNS.reg(X, Y, type = 'CLASS', point.est = Xt, plot = FALSE)",
        lambda Y: nns.nns_reg(X, Y, type="CLASS", point_est=Xt),
    ),
    "reg_auto": (
        "NNS.reg(X, Y, point.est = Xt, plot = FALSE)",
        lambda Y: nns.nns_reg(X, Y, point_est=Xt),
    ),
    "stack": (
        "NNS.stack(X, Y, IVs.test = Xt, type = 'CLASS', folds = 1, pred.int = 0.9, seed = 3L, status = FALSE, ncores = 1)",
        lambda Y: nns.nns_stack(X, Y, Xt, type="CLASS", folds=1, pred_int=0.9, seed=3, ncores=1),
    ),
    "stack_auto": (
        "NNS.stack(X, Y, IVs.test = Xt, folds = 1, seed = 5L, status = FALSE, ncores = 1)",
        lambda Y: nns.nns_stack(X, Y, Xt, folds=1, seed=5, ncores=1),
    ),
    "boost": (
        "NNS.boost(X, Y, IVs.test = Xt, type = 'CLASS', learner.trials = 5, epochs = 3, pred.int = 0.9, seed = 3L, status = FALSE, feature.importance = FALSE)",
        lambda Y: nns.nns_boost(
            X, Y, Xt, type="CLASS", learner_trials=5, epochs=3, pred_int=0.9, seed=3
        ),
    ),
}


def logical_leaves(r, path=()):
    """Key paths of R's logical vectors in a decoded result."""
    if isinstance(r, dict) and (r.get("__rlist__") or r.get("__df__")):
        for name, value in zip(r["names"], r["values"], strict=True):
            yield from logical_leaves(value, (*path, name))
    elif isinstance(r, list):
        for i, value in enumerate(r):
            yield from logical_leaves(value, (*path, i))
    elif isinstance(r, dict) and r.get("__vec__") and r.get("t") == "lgl":
        yield path


def py_at(py, path):
    """The Python value at a key path."""
    node = py
    for key in path:
        node = node[key]
    return node


cases, pycalls = [], {}
for tname, (rexpr, response) in TARGETS.items():
    for cname, (rcall, pf) in CALLS.items():
        cid = f"{cname}|{tname}"
        cases.append(
            {
                "id": cid,
                "expr": f"s <- as.logical(s); Y <- {rexpr}; {rcall}",
                "data": {
                    "X": X.tolist(),
                    "Xt": Xt.tolist(),
                    "s": two.tolist(),
                    "t": three.tolist(),
                },
            }
        )
        pycalls[cid] = lambda pf=pf, response=response: pf(response)

print("cases", len(cases), flush=True)
R = run_r(cases)
problems = {}
for c in cases:
    cid = c["id"]
    r = R[cid]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            py = pycalls[cid]()
        perr = None
    except Exception as exc:
        py, perr = None, f"{type(exc).__name__}: {exc}"
    msgs = []
    if not r["ok"]:
        if perr is None:
            msgs.append(f"R error but py ok: R={r['error'][:150]}")
    elif perr is not None:
        msgs.append(f"py error but R ok: {perr[:200]}")
    else:
        msgs += tree_close(
            py,
            r["value"],
            rtol=float(os.environ.get("RTOL", "0")),
            atol=float(os.environ.get("ATOL", "0")),
        )
        for path in logical_leaves(r["value"]):
            label = "".join(f"[{k}]" if isinstance(k, int) else f".{k}" for k in path)
            try:
                kind = np.asarray(py_at(py, path)).dtype.kind
            except (KeyError, IndexError, TypeError):
                msgs.append(f"{label}: R returns logical values, missing in py")
                continue
            if kind != "b":
                msgs.append(f"{label}: R returns logical values, py dtype kind {kind!r}")
    problems[cid] = msgs
print(fmt_res("class labels", problems, len(cases)))
bad = {k: v for k, v in problems.items() if v}
if bad:
    import json

    json.dump(bad, open(f"{out_dir()}/fz_labels.json", "w"), indent=1)
