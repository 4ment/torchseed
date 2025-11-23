"""Root-to-tip regression with optimal-root search.

Given a Newick tree and tip dates, search every edge for the rooting that
optimises a regression-fit criterion (max r² or min sum of squared
residuals), then return the per-tip distances + regression statistics.
"""
from __future__ import annotations

import io
from typing import Literal, TypedDict

import numpy as np
import treezy
from scipy.optimize import minimize_scalar


Criterion = Literal["r2", "ssr"]


class RootToTipResult(TypedDict):
    leaf_names:   list[str]
    dates:        list[float]
    root_to_tip:  list[float]
    slope:        float
    intercept:    float
    r2:           float
    r:            float
    tmrca:        float | None
    n:            int
    criterion:    Criterion


def _parse_newick(newick: str) -> treezy.Tree:
    with treezy.NewickReader(io.StringIO(newick)) as reader:
        for tree in reader.parse():
            return tree
    raise ValueError("Failed to parse Newick string.")


def _dist_from_node(
    start:         treezy.Node,
    skip_neighbor: treezy.Node,
) -> dict[int, float]:
    """BFS from `start`, treating the tree as unrooted, never crossing the
    edge to `skip_neighbor`.  Returns {node.id: distance} for reachable nodes.
    """
    dists: dict[int, float] = {start.id: 0.0}
    stack: list[tuple[treezy.Node, float]] = [(start, 0.0)]
    while stack:
        node, d = stack.pop()
        # children
        for child in node.children:
            if child is skip_neighbor or child.id in dists:
                continue
            nd = d + (child.distance or 0.0)
            dists[child.id] = nd
            stack.append((child, nd))
        # parent
        parent = node.parent
        if parent is not None and parent is not skip_neighbor and parent.id not in dists:
            nd = d + (node.distance or 0.0)
            dists[parent.id] = nd
            stack.append((parent, nd))
    return dists


def _fit_stats(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Return (slope, intercept, sum-of-squared-residuals) for OLS y ~ x."""
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ssr  = float(np.sum((y - pred) ** 2))
    return float(slope), float(intercept), ssr


def root_to_tip(
    newick:    str,
    dates:     dict[str, float],
    criterion: Criterion = "r2",
) -> RootToTipResult:
    """Search every edge for the optimal root and return regression stats.

    `dates` maps taxon name to sampling time (raw; sign convention preserved).
    Tips whose names aren't in `dates` are silently dropped from the fit.
    """
    tree = _parse_newick(newick)

    # Collect leaves that have a date.
    leaves: list[treezy.Node] = []
    leaf_dates_list: list[float] = []
    for node in tree.preorder():
        if node.is_leaf and node.name and node.name in dates:
            leaves.append(node)
            leaf_dates_list.append(float(dates[node.name]))
    if len(leaves) < 3:
        raise ValueError(
            f"Need at least 3 dated tips for a regression; got {len(leaves)}."
        )
    leaf_dates = np.asarray(leaf_dates_list, dtype=float)

    def y_for_edge(
        L:       float,
        d_head:  dict[int, float],
        d_tail:  dict[int, float],
        below:   np.ndarray,
        t:       float,
    ) -> np.ndarray:
        # Each leaf lives on exactly one side of the edge — the other side's
        # entry is unused because np.where picks the correct branch via `below`.
        head_dists = np.array([d_head.get(lf.id, 0.0) for lf in leaves])
        tail_dists = np.array([d_tail.get(lf.id, 0.0) for lf in leaves])
        return np.where(below, t + head_dists, (L - t) + tail_dists)

    best: dict | None = None
    # Every non-root node defines an edge: (node, node.parent), length = node.distance.
    for node in tree.preorder():
        parent = node.parent
        if parent is None:
            continue
        L = node.distance
        if L is None or L <= 0:
            continue

        d_head = _dist_from_node(node,   skip_neighbor=parent)
        d_tail = _dist_from_node(parent, skip_neighbor=node)
        below  = np.array([lf.id in d_head for lf in leaves], dtype=bool)
        # Sanity: every leaf must live on exactly one side.
        if not np.all(below | np.array([lf.id in d_tail for lf in leaves])):
            continue

        def objective(t: float, _L=L, _h=d_head, _t=d_tail, _b=below):
            yv = y_for_edge(_L, _h, _t, _b, t)
            _, _, ssr = _fit_stats(leaf_dates, yv)
            if criterion == "ssr":
                return ssr
            ss_tot = float(np.sum((yv - yv.mean()) ** 2))
            if ss_tot <= 0:
                return 0.0
            r2 = 1.0 - ssr / ss_tot
            return -r2     # we minimise

        if L < 1e-12:
            score  = objective(0.0)
            best_t = 0.0
        else:
            res = minimize_scalar(
                objective, bounds=(0.0, L), method="bounded",
                options={"xatol": L * 1e-6},
            )
            score  = float(res.fun)
            best_t = float(res.x)

        if best is None or score < best["score"]:
            best = {
                "L": L, "t": best_t, "score": score,
                "d_head": d_head, "d_tail": d_tail, "below": below,
            }

    if best is None:
        raise ValueError("No usable edges found in the tree.")

    rt = y_for_edge(
        best["L"], best["d_head"], best["d_tail"], best["below"], best["t"],
    )
    slope, intercept, ssr = _fit_stats(leaf_dates, rt)
    ss_tot = float(np.sum((rt - rt.mean()) ** 2))
    r2     = 1.0 - ssr / ss_tot if ss_tot > 0 else 0.0
    r2     = max(0.0, min(1.0, r2))
    r      = float(np.sign(slope) * np.sqrt(r2))
    tmrca  = float(-intercept / slope) if slope != 0 else None

    return RootToTipResult(
        leaf_names  = [lf.name for lf in leaves],
        dates       = leaf_dates.tolist(),
        root_to_tip = rt.tolist(),
        slope       = slope,
        intercept   = intercept,
        r2          = r2,
        r           = r,
        tmrca       = tmrca,
        n           = len(leaves),
        criterion   = criterion,
    )
