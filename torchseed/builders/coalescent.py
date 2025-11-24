"""Build coalescent model JSON dicts (time trees only)."""
from __future__ import annotations


def build_coalescent_json(
    coal:            str,
    tree_type:       str,
    theta:           dict | None = None,
    theta_log:       dict | None = None,
    growth:          dict | None = None,
    precision:       dict | None = None,
    skygrid_cutoff:  float       = 10.0,
    gmrf_integrated: bool        = False,
) -> list[dict]:
    """Return list of component dicts to append to the config.

    All Parameter dicts are pre-built by spec_to_param_json in the assembler.
    Returns [] for unrooted trees or coal == "none".
    """
    if tree_type != "Time tree" or coal == "none":
        return []

    components: list[dict] = []

    if coal == "constant":
        components.append({
            "id": "coalescent",
            "type": "ConstantCoalescentModel",
            "theta": theta,
            "tree_model": "tree",
        })

    elif coal == "exponential":
        components.append({
            "id": "coalescent",
            "type": "ExponentialCoalescentModel",
            "theta": theta,
            "growth": growth,
            "tree_model": "tree",
        })

    elif coal in ("skyglide", "skygrid", "skyride"):
        # theta_log is the raw unconstrained parameter; theta wraps it with ExpTransform
        theta_transformed = {
            "id": "coalescent.theta",
            "type": "TransformedParameter",
            "transform": "torch.distributions.ExpTransform",
            "x": theta_log,
        }

        if coal == "skygrid":
            components.append({
                "id": "coalescent",
                "type": "PiecewiseConstantCoalescentGridModel",
                "theta": theta_transformed,
                "tree_model": "tree",
                "cutoff": float(skygrid_cutoff),
            })
        elif coal == "skyglide":
            components.append({
                "id": "coalescent",
                "type": "PiecewiseLinearCoalescentGridModel",
                "theta": theta_transformed,
                "tree_model": "tree",
                "cutoff": float(skygrid_cutoff),
            })
        else:
            components.append({
                "id": "coalescent",
                "type": "PiecewiseConstantCoalescentModel",
                "theta": theta_transformed,
                "tree_model": "tree",
            })

        if gmrf_integrated:
            components.append({
                "id": "gmrf",
                "type": "GMRFGammaIntegrated",
                "x": "coalescent.theta.log",
                "shape": 0.001,
                "rate": 0.001,
            })
        else:
            gmrf: dict = {
                "id": "gmrf",
                "type": "GMRF",
                "x": "coalescent.theta.log",
                "precision": precision,
            }
            if coal == "skyride":
                gmrf["tree_model"] = "tree"
            components.append(gmrf)

    return components
