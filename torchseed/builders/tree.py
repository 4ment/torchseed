"""Build tree model JSON dicts."""
from __future__ import annotations


def compute_offset(dates: dict[str, float]) -> float:
    """Minimum lower bound for root_height: span of sampling times."""
    vals = list(dates.values())
    return max(vals) - min(vals)


def build_unrooted_tree_json(newick: str, blens: dict) -> dict:
    """blens is a pre-built Parameter dict from spec_to_param_json."""
    return {
        "id": "tree",
        "type": "UnRootedTreeModel",
        "newick": newick,
        "taxa": "taxa",
        "branch_lengths": blens,
    }


def build_time_tree_json(newick: str, ratios: dict, root_height: dict) -> dict:
    """ratios and root_height are pre-built Parameter dicts from spec_to_param_json."""
    return {
        "id": "tree",
        "type": "ReparameterizedTimeTreeModel",
        "newick": newick,
        "taxa": "taxa",
        "ratios": ratios,
        "root_height": root_height,
    }
