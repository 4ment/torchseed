"""Assemble the full torchtree JSON config from the parameter registry + state."""
from __future__ import annotations

import copy
import math

from torchtree import Parameter
from torchtree.cli.advi import (
    apply_affine_transform,
    apply_exp_transform,
    apply_sigmoid_transformed,
    apply_simplex_transform,
    create_gamma_distribution,
    create_normal_distribution,
)
from torchtree.cli.priors import create_one_on_x_prior
from torchtree.cli.utils import CONSTRAINT
from torchtree.distributions import Distribution
from torchtree.distributions.ctmc_scale import CTMCScale

from torchseed.parameter_registry import (
    ParameterSpec,
    build_default_registry,
    merge_registry,
    spec_to_param_json,
)
from torchseed.builders.alignment import build_alignment_json, build_taxa_json
from torchseed.builders.clock import build_branch_model_json
from torchseed.builders.coalescent import build_coalescent_json
from torchseed.builders.site_model import build_site_model_json, build_subst_model_json
from torchseed.builders.tree import build_time_tree_json, build_unrooted_tree_json

# Parameter IDs whose prior is handled structurally (e.g. GMRF).
_STRUCTURAL_PRIOR_IDS = {"coalescent.theta.log", "coalescent.theta"}

# Parameter IDs handled in the Algorithm tab tree-reparam section.
TREE_REPARAM_IDS = {"tree.root_height", "tree.ratios"}


# ---------------------------------------------------------------------------
# Registry access
# ---------------------------------------------------------------------------

def get_registry(state: dict) -> list[ParameterSpec]:
    """Return a fresh merged registry from state, storing it back."""
    new_default = build_default_registry(state)
    old = state.get("parameter_registry") or []
    merged = merge_registry(old, new_default)
    state["parameter_registry"] = merged
    return merged


# ---------------------------------------------------------------------------
# Component list
# ---------------------------------------------------------------------------

def build_component_list(state: dict) -> tuple[list[dict] | None, str | None]:
    """Build all model component dicts (no variational / optimizer)."""
    if not state.alignments[0].get("taxa_names"):
        return None, "No alignment loaded."
    if not state.get("tree_text"):
        return None, "No tree loaded."

    registry = get_registry(state)
    by_id = {s["id"]: s for s in registry}

    taxa_names: list[str] = state["taxa_names"]
    tree_type  = state["tree_type"]
    subst      = state.get("subst_model", "JC69")
    coal       = state.get("coalescent", "none") if tree_type == "Time tree" else "none"
    components: list[dict] = []

    # 1. Dates check
    dates = state.get("dates") if state.get("use_dates") else None
    if tree_type == "Time tree" and not dates:
        return None, "Dates are required for a time tree."

    # 2. Taxa
    components.append(build_taxa_json(taxa_names, dates))

    # 3. Alignment + DataType + SitePattern
    if state.alignments[0].get("sequences"):
        dt, alignment, site_pattern = build_alignment_json(state["alignments"][0])
        components.extend([dt, alignment, site_pattern])

    # 4. Tree model
    newick = state["tree_text"].strip()
    if tree_type == "Unrooted":
        blens = spec_to_param_json(by_id["tree.blens"])
        components.append(build_unrooted_tree_json(newick, blens))
    else:
        rh_spec   = by_id.get("tree.root_height")
        rat_spec  = by_id.get("tree.ratios")
        rh_json   = spec_to_param_json(rh_spec)   if rh_spec  else None
        rat_json  = spec_to_param_json(rat_spec)  if rat_spec else None
        components.append(build_time_tree_json(newick, rat_json, rh_json))

    # 5. Branch / clock model
    if tree_type == "Time tree":
        clock = state.get("clock_type", "strict")
        rate_j  = spec_to_param_json(by_id["branchmodel.rate"])  if "branchmodel.rate"  in by_id else None
        rates_j = spec_to_param_json(by_id["branchmodel.rates"]) if "branchmodel.rates" in by_id else None
        branch = build_branch_model_json(tree_type, clock, rate=rate_j, rates=rates_j)
        if branch:
            components.append(branch)
    else:
        branch = None

    # 6. Substitution model
    kappa_j = spec_to_param_json(by_id["substmodel.kappa"])       if "substmodel.kappa"       in by_id else None
    freqs_j = spec_to_param_json(by_id["substmodel.frequencies"]) if "substmodel.frequencies" in by_id else None
    rates_j = spec_to_param_json(by_id["substmodel.rates"])       if "substmodel.rates"       in by_id else None
    components.append(build_subst_model_json(
        subst, kappa=kappa_j, frequencies=freqs_j, rates=rates_j,
        custom_str=state.get("custom_model_str", ""),
    ))

    # 7. Site model
    shape_j = spec_to_param_json(by_id["sitemodel.shape"]) if "sitemodel.shape" in by_id else None
    pinv_j  = spec_to_param_json(by_id["sitemodel.pinv"])  if "sitemodel.pinv"  in by_id else None
    components.append(build_site_model_json(
        rate_het=state.get("rate_heterogeneity", False),
        categories=int(state.get("weibull_categories", 4)),
        shape=shape_j, pinv=pinv_j,
    ))

    # 8. Tree likelihood
    like: dict = {
        "id": "like",
        "type": "TreeLikelihoodModel",
        "tree_model": "tree",
        "site_model": "sitemodel",
        "substitution_model": "substmodel",
        "site_pattern": site_pattern["id"],
    }
    if branch:
        like["branch_model"] = "branchmodel"
    components.append(like)

    # 9. Coalescent
    theta_j    = spec_to_param_json(by_id["coalescent.theta"])     if "coalescent.theta"     in by_id else None
    theta_log_j= spec_to_param_json(by_id["coalescent.theta.log"]) if "coalescent.theta.log" in by_id else None
    growth_j   = spec_to_param_json(by_id["coalescent.growth"])    if "coalescent.growth"    in by_id else None
    prec_j     = spec_to_param_json(by_id["gmrf.precision"])       if "gmrf.precision"       in by_id else None
    components.extend(build_coalescent_json(
        coal, tree_type,
        theta=theta_j, theta_log=theta_log_j, growth=growth_j, precision=prec_j,
        skygrid_cutoff=float(state.get("skygrid_cutoff", 10.0)),
        gmrf_integrated=state.get("gmrf_integrated", False),
    ))

    return components, None


# ---------------------------------------------------------------------------
# Free-parameter discovery
# ---------------------------------------------------------------------------

def _walk_free_parameters(obj) -> list[dict]:
    """Return every ``type=="Parameter"`` dict in ``obj`` whose
    ``requires_grad`` is not False.  Walks lists and dicts recursively.
    """
    out: list[dict] = []
    def _walk(node):
        if isinstance(node, list):
            for v in node:
                _walk(v)
        elif isinstance(node, dict):
            if node.get("type") == "Parameter":
                if node.get("requires_grad") is not False:
                    out.append(node)
                return  # Parameter dicts are leaves
            for v in node.values():
                _walk(v)
    _walk(obj)
    return out


# ---------------------------------------------------------------------------
# Constraint-type helpers (shared by Priors + Algorithm tabs)
# ---------------------------------------------------------------------------

def get_constraint_type(param: dict) -> str:
    if param.get(CONSTRAINT.SIMPLEX.value, False):
        return "simplex"
    lower = param.get(CONSTRAINT.LOWER.value)
    upper = param.get(CONSTRAINT.UPPER.value)
    if lower is not None and upper is not None and lower != upper:
        return "unit_interval"
    if lower == 0.0 and upper is None:
        return "positive"
    if lower is not None and lower > 0 and upper is None:
        return "positive_shifted"
    return "real"


def constraint_badge(param: dict) -> str:
    ct = get_constraint_type(param)
    if ct == "simplex":        return "simplex"
    if ct == "unit_interval":  return "[0, 1]"
    if ct == "positive":       return "[0, ∞)"
    if ct == "positive_shifted":
        return f"[{param.get(CONSTRAINT.LOWER.value, '?')}, ∞)"
    return "ℝ (real)"


# ---------------------------------------------------------------------------
# Prior suggestion (also used as default when spec has no override)
# ---------------------------------------------------------------------------

_PRIOR_DISTRIBUTIONS = [
    "torch.distributions.Exponential",
    "torch.distributions.LogNormal",
    "torch.distributions.Normal",
    "torch.distributions.Gamma",
    "torch.distributions.Beta",
    "torch.distributions.Dirichlet",
    "torch.distributions.Laplace",
    "LogNormal(mean,stdev)",
    "OneOnX",
    "CTMCScale",
    "GMRF",
    "None",
]
PRIOR_DISTRIBUTIONS = _PRIOR_DISTRIBUTIONS


def suggest_prior(param: dict) -> tuple[str, dict]:
    pid = param.get("id", "")
    if pid in _STRUCTURAL_PRIOR_IDS or pid.endswith(".theta.log"):
        return "GMRF", {}
    ct = get_constraint_type(param)
    if ct == "simplex":
        t = param.get("tensor", [])
        n = len(t) if isinstance(t, list) else param.get("full", [4])[0]
        return "torch.distributions.Dirichlet", {"concentration": [1.0] * n}
    if ct == "unit_interval":
        return "torch.distributions.Beta", {"concentration1": 1.0, "concentration0": 1.0}
    if ct in ("positive", "positive_shifted"):
        if "kappa" in pid:
            return "torch.distributions.LogNormal", {"loc": 1.0, "scale": 1.25}
        if "theta" in pid:
            return "OneOnX", {}
        if "branchmodel.rate" in pid and "rates" not in pid:
            return "CTMCScale", {}
        if "shape" in pid:
            return "torch.distributions.Exponential", {"rate": 2.0}
        if "precision" in pid:
            return "torch.distributions.Gamma", {"concentration": 0.001, "rate": 0.001}
        if "blens" in pid:
            return "torch.distributions.Exponential", {"rate": 10.0}
        return "torch.distributions.Exponential", {"rate": 1.0}
    if "growth" in pid:
        return "torch.distributions.Laplace", {"loc": 0.0, "scale": 1.0}
    return "torch.distributions.Normal", {"loc": 0.0, "scale": 1.0}


# ---------------------------------------------------------------------------
# Prior building — reads from registry specs
# ---------------------------------------------------------------------------

def build_prior_distributions(registry: list[ParameterSpec]) -> list[dict]:
    """Build prior Distribution objects for all estimated parameters."""
    priors: list[dict] = []
    for spec in registry:
        if not spec["estimate"]:
            continue
        if not spec["need_prior"]:
            continue

        pid       = spec["id"]
        dist_type = spec["prior_distribution"]
        params    = spec["prior_params"]
        prior_id  = f"{pid}.prior"

        if dist_type in ("None", "GMRF"):
            continue
        if dist_type == "OneOnX":
            priors.append(create_one_on_x_prior(prior_id, pid))
        elif dist_type == "CTMCScale":
            priors.append(CTMCScale.json_factory(prior_id, pid, "tree"))
        else:
            priors.append(
                Distribution.json_factory(prior_id, dist_type, pid,
                                          params if params else None)
            )
    return priors


# ---------------------------------------------------------------------------
# VI family table + per-parameter info
# ---------------------------------------------------------------------------

VI_FAMILIES: dict[str, list[tuple[str, str]]] = {
    "positive": [
        ("lognormal_direct", "LogNormal"),
        ("gamma_direct",     "Gamma"),
        ("normal_log",       "Normal (log transform)"),
    ],
    "positive_shifted": [
        ("normal_affine_log", "Normal (affine + log transform)"),
    ],
    "unit_interval": [
        ("normal_logit", "Normal (logit transform)"),
        ("beta_direct",  "Beta"),
    ],
    "simplex": [
        ("normal_stickbreaking", "Normal (stick-breaking transform)"),
    ],
    "real": [
        ("normal", "Normal"),
    ],
}


def suggest_vi(param: dict) -> tuple[str, str]:
    ct = get_constraint_type(param)
    return VI_FAMILIES[ct][0]


def _param_dim(param: dict) -> int:
    t = param.get("tensor")
    if isinstance(t, list):
        return len(t)
    f = param.get("full")
    if f is not None:
        return f[0] if isinstance(f, list) else int(f)
    return 1


def compute_vi_info(param: dict, family_key: str) -> dict:
    """Pure function — derives display metadata for a VI family choice."""
    pid  = param["id"]
    vp   = f"variational.{pid}"
    dim  = _param_dim(param)

    def _r(d: int) -> str:
        return "ℝ" if d == 1 else f"ℝ^{d}"

    if family_key == "lognormal_direct":
        return {"transform": None, "transformed_id": None, "unconstrained_space": None,
                "vi_distribution": "torch.distributions.LogNormal", "vi_applied_to": pid,
                "vi_param_names": {"loc": f"{vp}.loc", "scale": f"{vp}.scale"}}

    if family_key == "gamma_direct":
        return {"transform": None, "transformed_id": None, "unconstrained_space": None,
                "vi_distribution": "torch.distributions.Gamma", "vi_applied_to": pid,
                "vi_param_names": {"concentration": f"{vp}.concentration", "rate": f"{vp}.rate"}}

    if family_key == "beta_direct":
        return {"transform": None, "transformed_id": None, "unconstrained_space": None,
                "vi_distribution": "torch.distributions.Beta", "vi_applied_to": pid,
                "vi_param_names": {"concentration1": f"{vp}.concentration1",
                                   "concentration0": f"{vp}.concentration0"}}

    if family_key == "normal_log":
        u = f"{pid}.unres"
        return {"transform": "log", "transformed_id": u, "unconstrained_space": _r(dim),
                "vi_distribution": "torch.distributions.Normal", "vi_applied_to": u,
                "vi_param_names": {"loc": f"variational.{u}.loc",
                                   "scale": f"variational.{u}.scale"}}

    if family_key == "normal_affine_log":
        lower = param.get(CONSTRAINT.LOWER.value, 0.0)
        u = f"{pid}.unshifted.unres"
        return {"transform": f"affine(offset={lower:.6g}) + log", "transformed_id": u,
                "unconstrained_space": _r(dim),
                "vi_distribution": "torch.distributions.Normal", "vi_applied_to": u,
                "vi_param_names": {"loc": f"variational.{u}.loc",
                                   "scale": f"variational.{u}.scale"}}

    if family_key == "normal_logit":
        u = f"{pid}.unres"
        return {"transform": "logit", "transformed_id": u, "unconstrained_space": _r(dim),
                "vi_distribution": "torch.distributions.Normal", "vi_applied_to": u,
                "vi_param_names": {"loc": f"variational.{u}.loc",
                                   "scale": f"variational.{u}.scale"}}

    if family_key == "normal_stickbreaking":
        u = f"{pid}.unres"
        return {"transform": "stick-breaking", "transformed_id": u,
                "unconstrained_space": _r(max(dim - 1, 1)),
                "vi_distribution": "torch.distributions.Normal", "vi_applied_to": u,
                "vi_param_names": {"loc": f"variational.{u}.loc",
                                   "scale": f"variational.{u}.scale"}}

    if family_key == "normal":
        return {"transform": None, "transformed_id": None, "unconstrained_space": None,
                "vi_distribution": "torch.distributions.Normal", "vi_applied_to": pid,
                "vi_param_names": {"loc": f"{vp}.loc", "scale": f"{vp}.scale"}}

    return {}


# ---------------------------------------------------------------------------
# VI builder — reads family + params from registry spec
# ---------------------------------------------------------------------------

def _build_vi_for_param(param: dict, spec: ParameterSpec) -> tuple[list[dict], list[str]]:
    """Build VI distribution for one parameter, mutating it in-place."""
    pid        = param["id"]
    var_id     = "variational"
    vp         = f"{var_id}.{pid}"
    family_key = spec["vi_family"]
    vi_params  = spec["vi_params"]

    loc       = vi_params.get("loc", 0.0)
    log_scale = math.log(max(float(vi_params.get("scale", 1.0)), 1e-8))

    def _pos_scale(sid: str, ls: float, like: str) -> dict:
        return {
            "id": sid,
            "type": "TransformedParameter",
            "transform": "torch.distributions.ExpTransform",
            "x": Parameter.json_factory(f"{sid}.unres", **{"full_like": like, "tensor": ls}),
        }

    if family_key == "lognormal_direct":
        lp = Parameter.json_factory(f"{vp}.loc", **{"full_like": pid, "tensor": loc})
        sp = _pos_scale(f"{vp}.scale", log_scale, pid)
        d = Distribution.json_factory(vp, "torch.distributions.LogNormal", pid,
                                       {"loc": lp, "scale": sp})
        return [d], [f"{vp}.loc", f"{vp}.scale.unres"]

    if family_key == "gamma_direct":
        lc = math.log(max(float(vi_params.get("concentration", 1.0)), 1e-8))
        lr = math.log(max(float(vi_params.get("rate",          1.0)), 1e-8))
        d, cp, rp = create_gamma_distribution(var_id, pid, param, lc, lr)
        return [d], [cp["x"]["id"], rp["x"]["id"]]

    if family_key == "beta_direct":
        c1 = float(vi_params.get("concentration1", 1.0))
        c0 = float(vi_params.get("concentration0", 1.0))
        def _lep(name: str, val: float) -> dict:
            return {"id": f"{vp}.{name}", "type": "TransformedParameter",
                    "transform": "torch.distributions.ExpTransform",
                    "x": Parameter.json_factory(f"{vp}.{name}.unres",
                                                **{"tensor": [math.log(max(val, 1e-8))]})}
        d = Distribution.json_factory(vp, "torch.distributions.Beta", pid,
                                       {"concentration1": _lep("concentration1", c1),
                                        "concentration0": _lep("concentration0", c0)})
        return [d], [f"{vp}.concentration1.unres", f"{vp}.concentration0.unres"]

    if family_key == "normal_log":
        u = apply_exp_transform(param)
        d, lp, sp = create_normal_distribution(var_id, u, param, loc, log_scale)
        return [d], [lp["id"], sp["x"]["id"]]

    if family_key == "normal_affine_log":
        lower = param.get(CONSTRAINT.LOWER.value, 0.0)
        apply_affine_transform(param, lower, 1.0)
        us = param["x"]
        u  = apply_exp_transform(us)
        d, lp, sp = create_normal_distribution(var_id, u, us, loc, log_scale)
        return [d], [lp["id"], sp["x"]["id"]]

    if family_key == "normal_logit":
        u = apply_sigmoid_transformed(param)
        d, lp, sp = create_normal_distribution(var_id, u, param, loc, log_scale)
        return [d], [lp["id"], sp["x"]["id"]]

    if family_key == "normal_stickbreaking":
        u = apply_simplex_transform(param)
        d, lp, sp = create_normal_distribution(var_id, u, param, loc, log_scale)
        return [d], [lp["id"], sp["x"]["id"]]

    if family_key == "normal":
        d, lp, sp = create_normal_distribution(var_id, pid, param, loc, log_scale)
        return [d], [lp["id"], sp["x"]["id"]]

    raise ValueError(f"Unknown VI family key: {family_key!r}")


def _jacobian_id_for_family(pid: str, family_key: str) -> str | None:
    """Return the TransformedParameter id whose log|det J| should enter the
    Jacobian distribution, or None for families that apply no non-trivial
    transform on the model parameter.

    Affine transforms (``normal_affine_log``) contribute log|det J| = 0, so
    they are skipped — only the *inner* exp wrapper at ``<pid>.unshifted`` is
    reported.
    """
    if family_key in ("normal_log", "normal_logit", "normal_stickbreaking"):
        return pid
    if family_key == "normal_affine_log":
        return f"{pid}.unshifted"
    # lognormal_direct / gamma_direct / beta_direct / normal: no constraint
    # transform applied to the model parameter.
    return None


def assemble_variational_per_param(
    working: list[dict], registry: list[ParameterSpec]
) -> tuple[list[dict], list[str], list[str]]:
    """Build mean-field VI distributions driven by registry specs.

    Returns (var_dists, var_params, jacobian_ids) where ``jacobian_ids`` lists
    the TransformedParameter ids that should appear inside the
    ``joint.jacobian`` JacobianDistributionModel.
    """
    by_id = {s["id"]: s for s in registry}
    free_params = _walk_free_parameters(working)

    all_dists:  list[dict] = []
    all_params: list[str]  = []
    jac_ids:    list[str]  = []
    for param in free_params:
        pid  = param["id"]
        spec = by_id.get(pid)
        if spec is None:
            continue
        dists, params = _build_vi_for_param(param, spec)
        all_dists.extend(dists)
        all_params.extend(params)
        jid = _jacobian_id_for_family(pid, spec["vi_family"])
        if jid is not None:
            jac_ids.append(jid)
    return all_dists, all_params, jac_ids


# ---------------------------------------------------------------------------
# Full config assembly
# ---------------------------------------------------------------------------

def assemble_config(state: dict) -> tuple[list[dict] | None, str | None]:
    """Assemble and return the complete torchtree JSON list."""
    component_list, err = build_component_list(state)
    if err:
        return None, err

    registry = state["parameter_registry"]   # already built by build_component_list

    # Emit standalone Parameter dicts for any estimated spec not already
    # embedded in component_list — e.g. hyperparameters of priors that are
    # referenced by string ID (`branchmodel.rates.lognormal.mean`, or any
    # `loc`/`scale` the user promoted via the Priors tab).
    #
    # Dedupe against *every* `id` present in the tree, not just those from
    # ``gather_parameters`` (which skips non-``Parameter`` dicts like the
    # ``TransformedParameter`` that wraps ``coalescent.theta`` for skygrid /
    # skyride).
    def _collect_ids(obj, out: set) -> None:
        if isinstance(obj, dict):
            if isinstance(obj.get("id"), str):
                out.add(obj["id"])
            for v in obj.values():
                _collect_ids(v, out)
        elif isinstance(obj, list):
            for v in obj:
                _collect_ids(v, out)

    embedded_ids: set[str] = set()
    _collect_ids(component_list, embedded_ids)
    for spec in registry:
        if not spec["estimate"]:
            continue
        if spec["id"] in embedded_ids:
            continue
        component_list.append(spec_to_param_json(spec))
        embedded_ids.add(spec["id"])

    prior_list = build_prior_distributions(registry)

    coal = state.get("coalescent", "none") if state["tree_type"] == "Time tree" else "none"
    is_piecewise = coal in ("skyglide", "skygrid", "skyride")

    prior_model: dict = {
        "id": "prior", "type": "JointDistributionModel", "distributions": prior_list
    }
    joint_dists: list = ["like"]
    if coal != "none":
        joint_dists.append("coalescent")
        if is_piecewise and not state.get("gmrf_integrated", False):
            joint_dists.append("gmrf")
    joint_dists.append(prior_model)

    joint: dict = {"id": "joint", "type": "JointDistributionModel",
                   "distributions": joint_dists}
    joint_jac: dict = {"id": "joint.jacobian", "type": "JacobianDistributionModel",
                       "distributions": ["joint"]}

    working: list[dict] = copy.deepcopy(component_list + [joint, joint_jac])
    var_dists, var_params, jac_ids = assemble_variational_per_param(working, registry)
    # Add the transformed-parameter ids whose Jacobians should be applied.
    # (Affine-only transforms are skipped — log|det J|_affine = 0.)
    #
    # For a time tree using the *ratios* node-height reparameterisation, the
    # ReparameterizedTimeTreeModel ("tree") itself contributes a Jacobian;
    # for shifts (or for unrooted trees) it does not.
    jac_extra: list[str] = list(jac_ids)
    if (state["tree_type"] == "Time tree"
            and state.get("tree_reparam", "proportions") == "proportions"):
        jac_extra.append("tree")
    for jid in jac_extra:
        # Mutate the in-place copy of joint.jacobian that lives in `working`.
        for entry in working:
            if entry.get("id") == "joint.jacobian":
                entry["distributions"].append(jid)
                break

    variational: dict = {"id": "variational", "type": "JointDistributionModel",
                         "distributions": var_dists}

    stem = state.get("output_stem", "samples") or "samples"
    vi_objective = state.get("vi_objective", "ELBO")

    optimizer: dict = {
        "id": "advi", "type": "Optimizer",
        "algorithm": state.get("optimizer", "torch.optim.Adam"),
        "options": {"lr": float(state.get("lr", 0.1))},
        "maximize": True,
        "checkpoint": f"{stem}-checkpoint.json",
        "iterations": int(state.get("iterations", 100000)),
        "loss": {
            "id": vi_objective.lower(), "type": vi_objective,
            "samples": int(state.get("grad_samples", 1)),
            "joint": "joint.jacobian", "variational": "variational",
        },
        "parameters": var_params,
        "convergence": {
            "type": "StanVariationalConvergence",
            "max_iterations": int(state.get("iterations", 100000)),
            "loss": "elbo",
            "every": int(state.get("convergence_every", 100)),
            "samples": int(state.get("elbo_samples", 100)),
            "tol_rel_obj": float(state.get("tol_rel_obj", 0.01)),
        },
        "scheduler": {
            "type": "torch.optim.lr_scheduler.StepLR",
            "step_size": 1000, "gamma": 0.1,
        },
    }

    estimated_ids = [s["id"] for s in registry if s["estimate"]]
    log_params = (
        ["joint.jacobian", "joint", "like", "prior", "variational"]
        + [i for i in estimated_ids if i != "tree.ratios" and i != "coalescent.theta.log"]
    )
    if coal != "none":
        log_params.append("coalescent")

    loggers: list[dict] = [{
        "id": "logger", "type": "Logger",
        "file_name": f"{stem}.csv",
        "parameters": log_params, "delimiter": "\t",
    }]
    if state["tree_type"] == "Time tree":
        loggers.append({
            "id": "tree_logger", "type": "TreeLogger",
            "file_name": f"{stem}.trees", "tree_model": "tree",
        })

    sampler: dict = {
        "id": "sampler", "type": "Sampler", "model": "variational",
        "samples": int(state.get("n_samples", 1000)), "loggers": loggers,
    }

    return working + [variational, optimizer, sampler], None
