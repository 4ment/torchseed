"""Build branch (clock) model JSON dicts."""
from __future__ import annotations


def build_branch_model_json(
    tree_type:  str,
    clock_type: str,
    rate:       dict | None = None,
    rates:      dict | None = None,
) -> dict | None:
    """Accepts pre-built Parameter dicts from the registry.

    Returns None for unrooted trees.
    """
    if tree_type != "Time tree":
        return None

    if clock_type == "strict":
        return {
            "id": "branchmodel",
            "type": "StrictClockModel",
            "tree_model": "tree",
            "rate": rate,
        }

    if clock_type == "unrestricted":
        return {
            "id": "branchmodel",
            "type": "SimpleClockModel",
            "tree_model": "tree",
            "rate": rates,
        }

    raise ValueError(f"Unknown clock type: {clock_type}")
