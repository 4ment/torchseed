"""Tab 6 – Priors.

Prior distribution and hyperparameters are read from and written to the
parameter registry.  The coalescent structural settings remain as plain
session-state keys.
"""
from __future__ import annotations

import streamlit as st

from torchseed.builders.assemble import PRIOR_DISTRIBUTIONS
from torchseed.parameter_registry import set_spec_field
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
                #   "GMRF": "GMRF (structural)",
                  "None": "None"})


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
        chosen_disp = st.selectbox(
            "Distribution", disp_options, index=cur_idx, key=f"pr_sel_{uid}",
        )
        chosen_dist = dist_options[disp_options.index(chosen_disp)]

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
            schema = _DIST_PARAMS.get(chosen_dist, [])
            cols   = st.columns(len(schema)) if schema else []

            for col, (name, lo, hi) in zip(cols, schema):
                param = spec["prior_params"].get(name, None)
                if param in reg_ids:
                    p = next(s for s in registry if s["id"] == param)
                    value = p["init"][0]
                    label = f"{name} (linked to `{param}`)"
                else:
                    value = float(dist_params.get(name, (lo + hi) / 2))
                    label = name
                with col:
                    new_params[name] = st.number_input(
                        label,
                        value=value,
                        min_value=lo, max_value=hi, format="%.6g",
                        key=f"pp_{uid}_{name}",
                    )
            # if chosen_dist == "GMRF":
            #     registry = get_registry()
            #     reg_ids  = {s["id"] for s in registry}
            #     if "gmrf.precision" in reg_ids:
            #         _param_row(next(s for s in registry if s["id"] == "gmrf.precision"))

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
        coal_options = ["none", "constant", "exponential", "skygrid", "skyride"]
        coal_labels  = {
            "none":        "None (improper uniform on tree)",
            "constant":    "Constant population size",
            "exponential": "Exponential growth",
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
        
            if coal in ("skygrid", "skyride"):
                c1, c2 = st.columns(2)
                with c1:
                    if coal == "skygrid":
                        st.session_state["skygrid_n"] = int(st.number_input(
                            "Number of epochs (fixed)", min_value=2, max_value=500,
                            value=int(st.session_state["skygrid_n"]), step=1,
                        ))
                        st.session_state["skygrid_cutoff"] = st.number_input(
                            "Cutoff time (fixed)",
                            value=float(st.session_state["skygrid_cutoff"]),
                            min_value=0.001, format="%.4f",
                        )
                with c2:
                    st.session_state["gmrf_integrated"] = st.checkbox(
                        "Integrate out GMRF precision",
                        value=st.session_state["gmrf_integrated"],
                    )
            
            registry = get_registry()
            reg_ids  = {s["id"] for s in registry}
            if "coalescent.theta" in reg_ids:
                _param_row(next(s for s in registry if s["id"] == "coalescent.theta"))

            if "coalescent.growth" in reg_ids:
                _param_row(next(s for s in registry if s["id"] == "coalescent.growth"))

                # st.info(
                #     "GMRF acts as structural prior on `coalescent.theta.log`. "
                #     "`gmrf.precision` appears in the table below."
                # )

    # ── Per-parameter prior table ─────────────────────────────────────────
    st.subheader("Parameter priors")
    st.caption("Select a prior distribution and hyperparameters for each estimated parameter.")

    registry = get_registry()
    for spec in registry:
        if not spec["estimate"]:
            continue
        if not spec["need_prior"]:
            continue
        _render_prior_expander(spec)
