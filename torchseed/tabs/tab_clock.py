"""Tab 5 – Clock Model."""
from __future__ import annotations

import streamlit as st
from torchseed.parameter_registry import set_spec_field
from torchseed.state import get_registry, has_alignment, has_tree, init_state, is_time_tree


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

def render() -> None:
    init_state()
    st.header("Clock Model")

    if not has_alignment() or not has_tree():
        st.info("Load an alignment (Tab 1) and a tree (Tab 3) first.")
        return

    if not is_time_tree():
        st.info(
            "Clock models apply only to **time trees**. "
            "Select 'Use tip dates' in the Dates tab to enable this section."
        )
        return

    st.subheader("Clock type")
    clock_options = ["strict", "unrestricted"]
    clock_labels = {
        "strict": "Strict clock — one rate for all branches",
        "unrestricted": "One rate per branch",
    }
    current = st.session_state["clock_type"]
    if current not in clock_options:
        current = "strict"

    clock = st.radio(
        "Clock model",
        clock_options,
        index=clock_options.index(current),
        format_func=lambda k: clock_labels[k],
        key="clock_type",
    )

    # ── Rate parameter ──────────────────────────────────────────────────────
    st.subheader("Rate parameter")

    registry = get_registry()
    reg_ids  = {s["id"] for s in registry}
    if "branchmodel.rate" in reg_ids:
        _param_row(next(s for s in registry if s["id"] == "branchmodel.rate"))
    
    if "branchmodel.rates" in reg_ids:
        _param_row(next(s for s in registry if s["id"] == "branchmodel.rates"))

