"""Tab 6 – Priors.

Prior distribution and hyperparameters are read from and written to the
parameter registry.  The coalescent structural settings remain as plain
session-state keys.
"""
from __future__ import annotations

import streamlit as st

from torchseed.builders.assemble import PRIOR_DISTRIBUTIONS
from torchseed.parameter_registry import ParameterSpec, set_spec_field
from torchseed.state import get_registry, has_alignment, has_tree, init_state, is_time_tree

# ── Distribution hyperparameter schemas ──────────────────────────────────────
_DIST_PARAMS: dict[str, list[tuple[str, float, float]]] = {
    "torch.distributions.Exponential": [("rate",          0.0001, 1000.0)],
    "torch.distributions.LogNormal":   [("loc", -10.0, 10.0), ("scale", 0.001, 10.0)],
    "LogNormal(mean,stdev)":           [("mean", 0.0, 10.0), ("stdev", 0.001, 10.0)],
    "torch.distributions.Normal":      [("loc", -100.0, 100.0), ("scale", 0.001, 100.0)],
    "torch.distributions.Gamma":       [("concentration", 0.0001, 100.0), ("rate", 0.0001, 100.0)],
    "torch.distributions.Beta":        [("concentration1", 0.001, 100.0), ("concentration0", 0.001, 100.0)],
    "torch.distributions.Laplace":     [("loc", -100.0, 100.0), ("scale", 0.001, 100.0)],
    "torch.distributions.Dirichlet":   [],   # handled specially
    "OneOnX": [], "CTMCScale": [], "GMRF": [("precision", 0.0, 100.0)], "None": [],
}
_DISPLAY = {k: k.split(".")[-1] for k in _DIST_PARAMS}
_DISPLAY.update({"OneOnX": "OneOnX", "CTMCScale": "CTMCScale",
                  "None": "None"})

# Distributions whose hyperparameters can be promoted to estimated parameters
# (i.e. given their own prior).  Structurally-linked ones (GMRF,
# LogNormal(mean,stdev)) and list-valued ones (Dirichlet) are excluded.
_HYPERPRIOR_DISTS: set[str] = {
    "torch.distributions.Exponential",
    "torch.distributions.LogNormal",
    "torch.distributions.Normal",
    "torch.distributions.Gamma",
    "torch.distributions.Beta",
    "torch.distributions.Laplace",
    "LogNormal(mean,stdev)",
}

# Default prior + constraint for a new hyperparameter spec, by name.
def _default_for_hyper(name: str, current_val: float) -> dict:
    if name == "loc":
        return {
            "constraint": "real", "lower": None, "upper": None,
            "init": [float(current_val)],
            "prior_distribution": "torch.distributions.Normal",
            "prior_params": {"loc": 0.0, "scale": 1.0},
            "vi_family": "normal",
        }
    # everything else is positive
    init_val = float(current_val) if current_val > 0 else 1.0
    return {
        "constraint": "positive", "lower": 0.0, "upper": None,
        "init": [init_val],
        "prior_distribution": "torch.distributions.Exponential",
        "prior_params": {"rate": 1.0},
        "vi_family": "lognormal_direct",
    }


def _short_dist(dist: str) -> str:
    """Short name used in user-added hyperparameter spec IDs."""
    return dist.split(".")[-1].lower().split("(")[0]


def _add_hyperparam_prior(parent_pid: str, hyper_name: str) -> None:
    """Promote a numeric hyperparameter to its own estimated ParameterSpec."""
    registry = list(st.session_state["parameter_registry"])
    parent = next((s for s in registry if s["id"] == parent_pid), None)
    if parent is None:
        return

    new_id = f"{parent_pid}.{_short_dist(parent['prior_distribution'])}.{hyper_name}"
    if any(s["id"] == new_id for s in registry):
        return

    current_val = parent["prior_params"].get(hyper_name, 1.0)
    if not isinstance(current_val, (int, float)):
        return  # already linked

    defaults = _default_for_hyper(hyper_name, float(current_val))
    new_spec = ParameterSpec(
        id=new_id, dim=1, estimate=True,
        init=defaults["init"],
        constraint=defaults["constraint"],
        lower=defaults["lower"], upper=defaults["upper"],
        need_prior=True,
        prior_distribution=defaults["prior_distribution"],
        prior_params=defaults["prior_params"],
        vi_family=defaults["vi_family"],
        vi_params={"loc": 0.0, "scale": 1.0},
        transform_from=None,
    )

    new_parent_params = dict(parent["prior_params"])
    new_parent_params[hyper_name] = new_id

    updated: list[ParameterSpec] = []
    for s in registry:
        if s["id"] == parent_pid:
            updated.append(ParameterSpec(**{**s, "prior_params": new_parent_params}))
        else:
            updated.append(s)
    updated.append(new_spec)
    st.session_state["parameter_registry"] = updated


def _unlink_hyperparam(parent_pid: str, hyper_name: str) -> None:
    """Revert a linked hyperparameter to a numeric value, dropping the child spec."""
    registry = list(st.session_state["parameter_registry"])
    parent = next((s for s in registry if s["id"] == parent_pid), None)
    if parent is None:
        return
    linked_id = parent["prior_params"].get(hyper_name)
    if not isinstance(linked_id, str):
        return

    child = next((s for s in registry if s["id"] == linked_id), None)
    fallback_val = float(child["init"][0]) if child else 1.0

    new_parent_params = dict(parent["prior_params"])
    new_parent_params[hyper_name] = fallback_val

    still_used = any(
        other["id"] != parent_pid
        and any(v == linked_id for v in other["prior_params"].values())
        for other in registry
    )

    updated: list[ParameterSpec] = []
    for s in registry:
        if s["id"] == parent_pid:
            updated.append(ParameterSpec(**{**s, "prior_params": new_parent_params}))
        elif s["id"] == linked_id and not still_used:
            continue   # drop orphan
        else:
            updated.append(s)
    st.session_state["parameter_registry"] = updated


def _remove_prior(pid: str) -> None:
    """Set a parameter's prior to None (and clear hyperparameters)."""
    st.session_state["parameter_registry"] = set_spec_field(
        st.session_state["parameter_registry"], pid,
        prior_distribution="None", prior_params={},
    )
    # Sync the cached selectbox widget value so the next render doesn't
    # immediately overwrite our change with the stale selection.
    st.session_state[f"pr_sel_{pid.replace('.', '_')}"] = _DISPLAY["None"]


def _param_row(spec: dict, registry_key: str = "parameter_registry") -> None:
    """Render registry name | init value(s) | estimate checkbox for one spec."""
    pid        = spec["id"]
    constraint = spec["constraint"]
    uid        = pid.replace(".", "_")

    c_name, c_val, c_est = st.columns([3, 3, 1])
    with c_name:
        st.markdown(f"`{pid}` _dim={spec['dim']}_")

    with c_val:
        new_val = st.number_input(
            "init",
            value=float(spec["init"][0]),
            min_value=0.0 if constraint in ("positive", "positive_shifted", "unit_interval") else -1e9,
            max_value=1.0 if constraint == "unit_interval" else None,
            format="%.6g", step=0.01,
            label_visibility="collapsed", key=f"si_{uid}",
        )
        new_init = [new_val]

    with c_est:
        new_est = st.checkbox(
            "Est.", value=spec["estimate"], key=f"se_{uid}",
        )

    # Write back if changed
    if new_init != spec["init"] or new_est != spec["estimate"]:
        st.session_state[registry_key] = set_spec_field(
            st.session_state[registry_key], pid, init=new_init, estimate=new_est
        )

def _constraint_badge(spec: dict) -> str:
    ct = spec["constraint"]
    if ct == "simplex":         return "simplex"
    if ct == "unit_interval":   return "[0, 1]"
    if ct == "positive":        return "[0, ∞)"
    if ct == "positive_shifted":
        return f"[{spec['lower']:.4g}, ∞)"
    return "ℝ"


def _render_prior_expander(spec: dict) -> None:
    """Render prior distribution selector + hyperparameter inputs for one spec.
    Writes changes back to the registry in session state.
    """
    pid        = spec["id"]
    uid        = pid.replace(".", "_")
    badge      = _constraint_badge(spec)
    dist_type  = spec["prior_distribution"]
    dist_params= spec["prior_params"]

    dist_options  = PRIOR_DISTRIBUTIONS
    disp_options  = [_DISPLAY.get(d, d) for d in dist_options]
    try:
        cur_idx = dist_options.index(dist_type)
    except ValueError:
        cur_idx = 0

    registry = get_registry()
    reg_ids  = {s["id"] for s in registry}

    with st.expander(f"`{pid}`  —  *{badge}*", expanded=True):
        sel_col, rm_col = st.columns([5, 1])
        with sel_col:
            chosen_disp = st.selectbox(
                "Distribution", disp_options, index=cur_idx, key=f"pr_sel_{uid}",
            )
            chosen_dist = dist_options[disp_options.index(chosen_disp)]
        with rm_col:
            st.markdown("&nbsp;", unsafe_allow_html=True)   # align with selectbox
            st.button(
                "🗑 Remove", key=f"rm_{uid}",
                disabled=(chosen_dist == "None"),
                help="Remove this prior (set to None)",
                on_click=_remove_prior, args=(pid,),
            )

        new_params: dict = {}
        if chosen_dist in ("None", "OneOnX", "CTMCScale"):
            msgs = {"GMRF": "Prior handled by GMRF structural component.",
                    "CTMCScale": "CTMC Scale prior (uses tree length as reference).",
                    "OneOnX": "Jeffreys 1/x prior (scale-invariant)."}
            if chosen_dist in msgs:
                st.caption(msgs[chosen_dist])
        elif chosen_dist == "torch.distributions.Dirichlet":
            n   = spec["dim"]
            cur = dist_params.get("concentration", [1.0] * n)
            if not isinstance(cur, list):
                cur = [1.0] * n
            raw = st.text_input(
                "concentration (comma-separated)",
                value=",".join(f"{v:.4g}" for v in cur),
                key=f"pp_{uid}_conc",
            )
            try:
                new_params = {"concentration": [float(x.strip()) for x in raw.split(",")]}
            except ValueError:
                new_params = {"concentration": cur}
        else:
            schema       = _DIST_PARAMS.get(chosen_dist, [])
            cols         = st.columns(len(schema)) if schema else []
            can_add      = chosen_dist in _HYPERPRIOR_DISTS

            for col, (name, lo, hi) in zip(cols, schema):
                existing_val = spec["prior_params"].get(name, None)
                is_linked    = isinstance(existing_val, str) and existing_val in reg_ids

                with col:
                    if is_linked:
                        linked_id   = existing_val
                        linked_spec = next(s for s in registry if s["id"] == linked_id)
                        ct          = linked_spec["constraint"]
                        if ct == "positive":
                            lo_b, hi_b = 0.0, None
                        elif ct == "positive_shifted":
                            lo_b, hi_b = float(linked_spec["lower"] or 0.0), None
                        elif ct == "unit_interval":
                            lo_b, hi_b = 0.0, 1.0
                        else:  # real
                            lo_b, hi_b = None, None

                        # st.markdown(f"**`{name}`** → linked to `{linked_id}`")
                        if can_add and st.button(
                            "Unlink", key=f"unlink_{uid}_{name}",
                            help="Revert to a fixed numeric value",
                        ):
                            _unlink_hyperparam(pid, name)
                            st.rerun()
                        st.markdown(f"{name} → linked to `{linked_id}`")
                        new_init = st.number_input(
                            name,
                            value=float(linked_spec["init"][0]),
                            min_value=lo_b, max_value=hi_b, format="%.6g",
                            key=f"pp_{uid}_{name}",
                            label_visibility="collapsed",
                        )
                        if [new_init] != linked_spec["init"]:
                            st.session_state["parameter_registry"] = set_spec_field(
                                st.session_state["parameter_registry"], linked_id,
                                init=[new_init],
                            )
                        new_params[name] = linked_id   # preserve the string ID
                    else:
                        if can_add and st.button(
                            f"➕ add prior on `{name}`",
                            key=f"addprior_{uid}_{name}",
                            help=f"Promote `{name}` to an estimated parameter with its own prior",
                        ):
                            _add_hyperparam_prior(pid, name)
                            st.rerun()
                        new_params[name] = st.number_input(
                            name,
                            value=float(existing_val if existing_val is not None else (lo + hi) / 2),
                            min_value=lo, max_value=hi, format="%.6g",
                            key=f"pp_{uid}_{name}",
                        )

        # Write back if changed
        if chosen_dist != dist_type or new_params != dist_params:
            st.session_state["parameter_registry"] = set_spec_field(
                st.session_state["parameter_registry"], pid,
                prior_distribution=chosen_dist, prior_params=new_params,
            )


def render() -> None:
    init_state()
    st.header("Priors")

    if not has_alignment() or not has_tree():
        st.info("Load an alignment (Tab 1) and a tree (Tab 3) first.")
        return

    # ── Coalescent model selector (time trees only) ───────────────────────
    if is_time_tree():
        coal_options = ["none", "constant", "exponential", "skyglide", "skygrid", "skyride"]
        coal_labels  = {
            "none":        "None (improper uniform on tree)",
            "constant":    "Constant population size",
            "exponential": "Exponential growth",
            "skyglide":    "Skyglide (piecewise-linear, fixed grid)",
            "skygrid":     "Skygrid (piecewise-constant, fixed grid)",
            "skyride":     "Skyride (piecewise-constant, internal nodes)",
        }
        current_coal = st.session_state["coalescent"]
        with st.expander("`tree`", expanded=True):
            coal = st.selectbox(
                "Coalescent model", coal_options,
                index=coal_options.index(current_coal),
                format_func=lambda k: coal_labels[k],
                key="coalescent",
            )

            if coal in ("skygrid", "skyglide"):
                c1, c2 = st.columns(2)
                with c1:
                        int(st.number_input(
                            "Number of epochs (fixed)", min_value=2, max_value=500,
                            value=int(st.session_state["skygrid_n"]), step=1,
                            key="skygrid_n",
                        ))
                with c2:
                    st.number_input(
                        "Cutoff time (fixed)",
                        value=float(st.session_state["skygrid_cutoff"]),
                        min_value=0.001, format="%.4f",
                        key="skygrid_cutoff",
                    )
            
            # if coal in ("skygrid", "skyglide", "skyride"):
            #     st.checkbox(
            #         "Integrate out GMRF precision",
            #         value=st.session_state["gmrf_integrated"],
            #         key="gmrf_integrated",
            #     )
            
            registry = get_registry()
            reg_ids  = {s["id"] for s in registry}
            if "coalescent.theta" in reg_ids:
                _param_row(next(s for s in registry if s["id"] == "coalescent.theta"))

            if "coalescent.growth" in reg_ids:
                _param_row(next(s for s in registry if s["id"] == "coalescent.growth"))

    # ── Per-parameter prior table ─────────────────────────────────────────
    st.subheader("Parameter priors")
    st.caption(
        "Select a prior distribution and hyperparameters for each estimated "
        "parameter. Use ➕ next to a hyperparameter name (e.g. `loc`) to give "
        "it its own prior, or 🗑 to remove the prior on a parameter."
    )

    registry = get_registry()
    for spec in registry:
        if not spec["estimate"]:
            continue
        if not spec["need_prior"]:
            continue
        _render_prior_expander(spec)
