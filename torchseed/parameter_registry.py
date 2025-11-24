"""Central parameter registry for the torchtree GUI.

Every estimated parameter in the analysis is represented by a ParameterSpec.
The registry (a list of ParameterSpec) is the single source of truth consumed by:
  - Site-model / Clock / Priors / Algorithm tabs  (read + write)
  - builders/assemble.py                           (read only → JSON)
"""
from __future__ import annotations

from typing import TypedDict

from torchtree import Parameter
from torchtree.cli.utils import CONSTRAINT


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

class ParameterSpec(TypedDict):
    # ── identity ──────────────────────────────────────────────────────────
    id:         str            # torchtree registry name, e.g. "substmodel.kappa"
    dim:        int            # number of scalar elements
    estimate:   bool           # if False the parameter is fixed during inference

    transform_from: str | None # original constrained parameter this was transformed from, or None if not transformed

    # ── original parameter ────────────────────────────────────────────────
    init:       list[float]    # initial values; len==1 means a fill-value for dim>1
    constraint: str            # "positive" | "unit_interval" | "simplex"
                               # | "real" | "positive_shifted"
    lower:      float | None   # @lower annotation (or None)
    upper:      float | None   # @upper annotation (or None)
    need_prior: bool           # False for tree reparam params (prior = coalescent)

    # ── prior (Priors tab) ────────────────────────────────────────────────
    prior_distribution: str    # torch dist class string, or "OneOnX"/"CTMCScale"/"GMRF"/"None"
    prior_params:       dict   # hyperparameter values

    # ── variational (Algorithm tab) ───────────────────────────────────────
    vi_family:  str            # key from assemble.VI_FAMILIES
    vi_params:  dict           # {"loc": 0.0, "scale": 1.0} etc.


# ---------------------------------------------------------------------------
# Convert a ParameterSpec → torchtree Parameter JSON dict
# ---------------------------------------------------------------------------

def spec_to_param_json(spec: ParameterSpec) -> dict:
    """Return a Parameter dict (with constraint annotations) from a ParameterSpec.

    For vector parameters, if len(init)==1 the value is used as a fill scalar
    with `full=[dim]`.  Otherwise the init list is used directly as `tensor`.
    """
    pid   = spec["id"]
    dim   = spec["dim"]
    init  = spec["init"]

    if dim > 1 and len(init) == 1:
        param = Parameter.json_factory(pid, **{"tensor": init[0], "full": [dim]})
    else:
        param = Parameter.json_factory(pid, **{"tensor": init})

    if not spec["estimate"]:
        param["requires_grad"] = False
        return param

    ct = spec["constraint"]
    if ct in ("positive", "positive_shifted"):
        if spec["lower"] is not None:
            param[CONSTRAINT.LOWER.value] = spec["lower"]
    elif ct == "unit_interval":
        param[CONSTRAINT.LOWER.value] = 0.0
        param[CONSTRAINT.UPPER.value] = 1.0
    elif ct == "simplex":
        param[CONSTRAINT.SIMPLEX.value] = True
    # "real": no constraint annotations

    param["@need_prior"] = spec["need_prior"]
    return param


# ---------------------------------------------------------------------------
# Default specs per model block
# ---------------------------------------------------------------------------

def _spec(
    id_: str, dim: int, init: list[float],
    constraint: str, lower, upper,
    need_prior: bool,
    prior_dist: str, prior_params: dict,
    vi_family: str, vi_params: dict,
    estimate: bool = True,
    transform_from: str | None = None,
) -> ParameterSpec:
    return ParameterSpec(
        id=id_, dim=dim, estimate=estimate, init=init,
        constraint=constraint, lower=lower, upper=upper,
        need_prior=need_prior,
        prior_distribution=prior_dist, prior_params=prior_params,
        vi_family=vi_family, vi_params=vi_params,
        transform_from=transform_from
    )

def _trans(id_, dim, init,
         constraint: str, lower, upper,
         prior_dist, prior_params,
         vi_family: str, vi_params: dict,
         transform_from: str | None = None,
         need_prior=True) -> ParameterSpec:
    return _spec(id_, dim, init, constraint, lower, upper, need_prior,
                 prior_dist, prior_params, vi_family=vi_family, vi_params=vi_params,
                 transform_from=transform_from)
    
def _pos(id_, dim, init, prior_dist, prior_params,
         need_prior=True,
         vi_family="lognormal_direct") -> ParameterSpec:
    return _spec(id_, dim, init, "positive", 0.0, None, need_prior,
                 prior_dist, prior_params, vi_family, {"loc": 0.0, "scale": 1.0})


def _unit(id_, prior_dist, prior_params) -> ParameterSpec:
    return _spec(id_, 1, [0.05], "unit_interval", 0.0, 1.0, True,
                 prior_dist, prior_params, "normal_logit", {"loc": 0.0, "scale": 1.0})


def _simplex(id_, dim, init, prior_params) -> ParameterSpec:
    return _spec(id_, dim, init, "simplex", None, None, True,
                 "torch.distributions.Dirichlet", prior_params,
                 "normal_stickbreaking", {"loc": 0.0, "scale": 1.0})


def _real(id_, dim, init, prior_dist, prior_params) -> ParameterSpec:
    return _spec(id_, dim, init, "real", None, None, True,
                 prior_dist, prior_params, "normal", {"loc": 0.0, "scale": 1.0})


# ---------------------------------------------------------------------------
# build_default_registry
# ---------------------------------------------------------------------------

def build_default_registry(state: dict) -> list[ParameterSpec]:
    """Return a full registry of ParameterSpec with hardcoded defaults.

    Called every render; user edits are preserved by merge_registry.
    """
    specs: list[ParameterSpec] = []
    n          = len(state.get("taxa_names", []))
    tree_type  = state.get("tree_type", "Unrooted")
    subst      = state.get("subst_model", "JC69")
    rate_het   = state.get("rate_heterogeneity", False)
    inv        = state.get("invariant", False)
    clock_type = state.get("clock_type", "strict")
    coal       = state.get("coalescent", "none") if tree_type == "Time tree" else "none"
    skygrid_n  = state.get("skygrid_n", 10)
    gmrf_int   = state.get("gmrf_integrated", False)

    # ── Tree parameters ───────────────────────────────────────────────────
    if tree_type == "Unrooted":
        n_branches = max(2 * n - 3, 1)
        specs.append(_pos(
            "tree.blens", n_branches, [0.1],
            "torch.distributions.Exponential", {"rate": 10.0},
        ))

    else:  # Time tree — proportions reparameterisation
        from .builders.tree import compute_offset
        dates = state.get("dates") or {}
        offset = compute_offset(dates) if dates else 1.0
        root_init = state.get("tree_root_height_offset_init") or offset + 1.0

        if n >= 4:
            specs.append(_spec(
                "tree.ratios", n - 2, [0.1],
                "unit_interval", 0.0, 1.0,
                False,               # no separate prior: tree prior = coalescent
                "None", {},
                "normal_logit", {"loc": 0.0, "scale": 1.0},
            ))
        specs.append(_spec(
            "tree.root_height", 1, [float(root_init)],
            "positive_shifted", float(offset), None,
            False,
            "None", {},
            "normal_affine_log", {"loc": 0.0, "scale": 1.0},
        ))

    # ── Substitution model ────────────────────────────────────────────────
    if subst in ("HKY", "K80"):
        specs.append(_pos(
            "substmodel.kappa", 1, [3.0],
            "torch.distributions.LogNormal", {"loc": 1.0, "scale": 1.25},
        ))
        if subst == "HKY":
            specs.append(_simplex(
                "substmodel.frequencies", 4, [0.25, 0.25, 0.25, 0.25],
                {"concentration": [1.0, 1.0, 1.0, 1.0]},
            ))

    elif subst == "GTR":
        specs.append(_simplex(
            "substmodel.rates", 6,
            [1/6, 1/6, 1/6, 1/6, 1/6, 1/6],
            {"concentration": [1.0] * 6},
        ))
        specs.append(_simplex(
            "substmodel.frequencies", 4, [0.25, 0.25, 0.25, 0.25],
            {"concentration": [1.0, 1.0, 1.0, 1.0]},
        ))
    # WAG / LG / JC69 / Custom: no free parameters

    # ── Site model ────────────────────────────────────────────────────────
    if rate_het:
        specs.append(_pos(
            "sitemodel.shape", 1, [1.0],
            "torch.distributions.Exponential", {"rate": 2.0},
        ))
    if inv:
        specs.append(_unit(
            "sitemodel.pinv",
            "torch.distributions.Beta", {"concentration1": 1.0, "concentration0": 1.0},
        ))

    # ── Clock model (time tree only) ──────────────────────────────────────
    if tree_type == "Time tree":
        if clock_type == "strict":
            specs.append(_pos(
                "branchmodel.rate", 1, [0.001],
                "CTMCScale", {},
            ))
        elif clock_type == "unrestricted":
            nb = max(2 * n - 2, 1)
            specs.append(_pos(
                "branchmodel.rates", nb, [0.001],
                # "LogNormal(mean,stdev)", {"mean": "branchmodel.rates.lognormal.mean", "stdev": "branchmodel.rates.lognormal.stdev"},
                "LogNormal(mean,stdev)", {"mean": 0.001, "stdev": 0.1},
            ))
            # specs.append(_pos(
            #     "branchmodel.rates.lognormal.mean", 1, [0.001],
            #     "torch.distributions.Exponential",
            #     {"rate": 1.0},
            # ))
            # specs.append(_pos(
            #     "branchmodel.rates.lognormal.stdev", 1, [0.1],
            #     "torch.distributions.Exponential",
            #     {"rate": 1.0},
            # ))

        # ── Coalescent ────────────────────────────────────────────────────
        if coal == "constant":
            specs.append(_pos(
                "coalescent.theta", 1, [100.0], "OneOnX", {},
            ))

        elif coal == "exponential":
            specs.append(_pos("coalescent.theta", 1, [100.0], "OneOnX", {}))
            specs.append(_real(
                "coalescent.growth", 1, [0.01],
                "torch.distributions.Laplace", {"loc": 0.0, "scale": 1.0},
            ))

        elif coal in ("skyglide", "skygrid", "skyride"):
            n_theta = skygrid_n if coal in ("skyglide", "skygrid") else max(n - 1, 1)
            specs.append(_spec(
                "coalescent.theta.log", n_theta, [3.0],
                "real", None, None,
                True,           # prior = GMRF (structural)
                "GMRF", {"precision": "gmrf.precision"},
                "normal", {"loc": 0.0, "scale": 1.0},
            ))

            specs.append(_trans("coalescent.theta", n_theta, [100.0], "positive", 0.0, None, None, {},
                                vi_family=None, vi_params=None,
                                transform_from="coalescent.theta.log", need_prior=False))

            if not gmrf_int:
                specs.append(_pos(
                    "gmrf.precision", 1, [0.1],
                    "torch.distributions.Gamma",
                    {"concentration": 0.001, "rate": 0.001},
                ))

    return specs


# ---------------------------------------------------------------------------
# merge_registry
# ---------------------------------------------------------------------------

# Fields the user can edit in the tabs (preserved across model changes)
_USER_FIELDS = ("init", "estimate",
                "prior_distribution", "prior_params",
                "vi_family", "vi_params")

# Fields that are structurally determined by model choice (always reset)
_STRUCTURAL_FIELDS = ("dim", "constraint", "lower", "upper", "need_prior")


def merge_registry(
    old: list[ParameterSpec],
    new_default: list[ParameterSpec],
) -> list[ParameterSpec]:
    """Return new_default with user-edited fields from old preserved by ID.

    Structural fields (dim, constraint, lower, upper, need_prior) are always
    taken from new_default.  User-editable fields (init, estimate, prior_*,
    vi_*) are preserved from old when the parameter ID still exists.

    User-added specs in `old` whose IDs are referenced as hyperparameter values
    (string-typed) by any kept spec's `prior_params` are also retained, so that
    priors-on-hyperparameters added via the UI survive across rerenders.
    """
    old_by_id = {s["id"]: s for s in old}
    result: list[ParameterSpec] = []
    for spec in new_default:
        if spec["id"] in old_by_id:
            old_s = old_by_id[spec["id"]]
            merged = dict(spec)          # start with new structural defaults
            for f in _USER_FIELDS:
                merged[f] = old_s[f]     # overlay user edits
            result.append(ParameterSpec(**merged))
        else:
            result.append(spec)

    result_ids = {s["id"] for s in result}
    changed = True
    while changed:
        changed = False
        for s in list(result):
            for v in s["prior_params"].values():
                if isinstance(v, str) and v in old_by_id and v not in result_ids:
                    result.append(old_by_id[v])
                    result_ids.add(v)
                    changed = True
    return result


# ---------------------------------------------------------------------------
# Registry helpers
# ---------------------------------------------------------------------------

def get_spec(registry: list[ParameterSpec], param_id: str) -> ParameterSpec | None:
    for s in registry:
        if s["id"] == param_id:
            return s
    return None


def set_spec_field(
    registry: list[ParameterSpec], param_id: str, **kwargs
) -> list[ParameterSpec]:
    """Return a new registry with the given fields updated on param_id's spec."""
    return [
        ParameterSpec(**{**s, **kwargs}) if s["id"] == param_id else s
        for s in registry
    ]
