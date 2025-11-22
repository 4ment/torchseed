"""Tab 7 – Algorithm (Variational Inference).

VI family and hyperparameters are read from and written to the parameter
registry.  The tree-reparam section also edits the registry directly.
"""
from __future__ import annotations

import streamlit as st

from torchseed.builders.assemble import (
    TREE_REPARAM_IDS,
    VI_FAMILIES,
    compute_vi_info,
    constraint_badge,
    get_constraint_type,
)
from ..builders.tree import compute_offset
from ..parameter_registry import set_spec_field
from ..state import get_registry, has_alignment, has_tree, init_state, is_time_tree

# Per-family editable hyperparameter schema: (name, min, max, default)
_VI_DIST_PARAMS: dict[str, list[tuple[str, float, float, float]]] = {
    "lognormal_direct":     [("loc", -20.0, 20.0, 0.0), ("scale", 0.001, 10.0, 1.0)],
    "gamma_direct":         [("concentration", 0.001, 1000.0, 1.0), ("rate", 0.001, 1000.0, 1.0)],
    "beta_direct":          [("concentration1", 0.001, 100.0, 1.0), ("concentration0", 0.001, 100.0, 1.0)],
    "normal_log":           [("loc", -20.0, 20.0, 0.0), ("scale", 0.001, 10.0, 1.0)],
    "normal_affine_log":    [("loc", -20.0, 20.0, 0.0), ("scale", 0.001, 10.0, 1.0)],
    "normal_logit":         [("loc", -20.0, 20.0, 0.0), ("scale", 0.001, 10.0, 1.0)],
    "normal_stickbreaking": [("loc", -20.0, 20.0, 0.0), ("scale", 0.001, 10.0, 1.0)],
    "normal":               [("loc", -100.0, 100.0, 0.0), ("scale", 0.001, 100.0, 1.0)],
}


def _vi_expander(spec: dict) -> None:
    """Render VI distribution selector for one ParameterSpec."""
    pid    = spec["id"]
    uid    = pid.replace(".", "_")
    param  = {"id": pid, "type": "Parameter",
               "tensor": spec["init"],
               **({} if spec["constraint"] != "simplex" else
                  {"@simplex": True})}  # minimal mock for compute_vi_info / constraint_badge
    # Patch constraint annotations for display helpers
    from torchtree.cli.utils import CONSTRAINT
    if spec["lower"] is not None:
        param[CONSTRAINT.LOWER.value] = spec["lower"]
    if spec["upper"] is not None:
        param[CONSTRAINT.UPPER.value] = spec["upper"]
    if spec["constraint"] == "simplex":
        param[CONSTRAINT.SIMPLEX.value] = True

    ct      = get_constraint_type(param)
    badge   = constraint_badge(param)
    options = VI_FAMILIES.get(ct, [])
    if not options:
        return

    current_family = spec["vi_family"]
    current_params = spec["vi_params"]
    family_keys    = [fk for fk, _ in options]
    family_labels  = [fl for _, fl in options]
    try:
        fam_idx = family_keys.index(current_family)
    except ValueError:
        fam_idx = 0

    with st.expander(f"`{pid}`  —  *{badge}*", expanded=True):
        if len(options) == 1:
            chosen_key = family_keys[0]
            st.caption(f"Distribution: **{family_labels[0]}**")
        else:
            chosen_label = st.selectbox(
                "Distribution", family_labels, index=fam_idx, key=f"vi_sel_{uid}",
            )
            chosen_key = family_keys[family_labels.index(chosen_label)]

        vi_info = compute_vi_info(param, chosen_key)

        if vi_info.get("transform"):
            st.markdown(
                f"Transform: **{vi_info['transform']}** "
                f"→ `{vi_info['transformed_id']}` "
                f"({vi_info.get('unconstrained_space', 'ℝ')})"
            )

        schema     = _VI_DIST_PARAMS.get(chosen_key, [])
        new_params : dict = {}
        for name, lo, hi, default in schema:
            full_id = vi_info.get("vi_param_names", {}).get(name, "")
            cl, ci  = st.columns([3, 2])
            with cl:
                st.markdown(f"**{name}**: `{full_id}`" if full_id else f"**{name}**")
            with ci:
                new_params[name] = st.number_input(
                    name, value=float(current_params.get(name, default)),
                    min_value=lo, max_value=hi, format="%.4f",
                    key=f"vi_p_{uid}_{name}", label_visibility="collapsed",
                )

        # Write back to registry
        if chosen_key != current_family or new_params != current_params:
            st.session_state["parameter_registry"] = set_spec_field(
                st.session_state["parameter_registry"], pid,
                vi_family=chosen_key, vi_params=new_params,
            )


def _render_tree_reparam(dates: dict, registry: list) -> None:
    st.subheader("Time-tree node-height reparameterisation")

    reparam_options = ["proportions", "shifts"]
    reparam_labels  = {
        "proportions": "Proportions — root height + internal ratios ∈ (0, 1)",
        "shifts":      "Shifts (coming soon)",
    }
    chosen = st.selectbox(
        "Reparameterisation", reparam_options,
        index=reparam_options.index(st.session_state.get("tree_reparam", "proportions")),
        format_func=lambda k: reparam_labels[k],
        key="tree_reparam",
    )
    # st.session_state["tree_reparam"] = chosen
    if chosen == "shifts":
        st.info("Shifts reparameterisation is not yet implemented.")
        return

    computed_offset = compute_offset(dates)

    # ── tree.root_height ────────────────────────────────────────────────────
    rh = next((s for s in registry if s["id"] == "tree.root_height"), None)
    if rh:
        from torchtree.cli.utils import CONSTRAINT
        mock = {"id": "tree.root_height", "type": "Parameter",
                "tensor": rh["init"], CONSTRAINT.LOWER.value: rh["lower"]}
        vi_info = compute_vi_info(mock, "normal_affine_log")
        current_params = rh["vi_params"]

        with st.expander("`tree.root_height`  —  *[offset, ∞)*", expanded=True):
            c1, c2 = st.columns(2)
            with c1:
                new_offset = st.number_input(
                    "Offset (lower bound)",
                    value=float(rh["lower"]),
                    min_value=float(computed_offset),
                    format="%.6f",
                    help=f"Must be ≥ {computed_offset:.4f} (date span).",
                    key="vi_root_offset",
                )
            with c2:
                cur_init = float(rh["init"][0])
                new_init = st.number_input(
                    "Starting value (original scale)",
                    value=float(max(cur_init, new_offset + 1e-4)),
                    min_value=float(new_offset + 1e-4),
                    format="%.6f", key="vi_root_init",
                )

            st.markdown(
                f"Transform: **{vi_info['transform']}** "
                f"→ `{vi_info['transformed_id']}` "
                f"({vi_info.get('unconstrained_space', 'ℝ')})"
            )
            schema = _VI_DIST_PARAMS["normal_affine_log"]
            new_vi: dict = {}
            for name, lo, hi, default in schema:
                full_id = vi_info["vi_param_names"].get(name, "")
                cl, ci  = st.columns([3, 2])
                with cl:
                    st.markdown(f"**{name}**: `{full_id}`")
                with ci:
                    new_vi[name] = st.number_input(
                        name, value=float(current_params.get(name, default)),
                        min_value=lo, max_value=hi, format="%.4f",
                        key=f"vi_p_tree_root_height_{name}",
                        label_visibility="collapsed",
                    )

            reg = st.session_state["parameter_registry"]
            if new_offset != rh["lower"] or new_init != cur_init or new_vi != current_params:
                reg = set_spec_field(reg, "tree.root_height",
                                     lower=new_offset, init=[new_init],
                                     vi_family="normal_affine_log", vi_params=new_vi)
            st.session_state["parameter_registry"] = reg

    # ── tree.ratios ─────────────────────────────────────────────────────────
    rat = next((s for s in registry if s["id"] == "tree.ratios"), None)
    if rat:
        from torchtree.cli.utils import CONSTRAINT
        mock = {"id": "tree.ratios", "type": "Parameter",
                "tensor": rat["init"],
                CONSTRAINT.LOWER.value: 0.0, CONSTRAINT.UPPER.value: 1.0}
        vi_info = compute_vi_info(mock, "normal_logit")
        current_params = rat["vi_params"]

        with st.expander("`tree.ratios`  —  *[0, 1]*", expanded=True):
            st.markdown(
                f"Transform: **{vi_info['transform']}** "
                f"→ `{vi_info['transformed_id']}` "
                f"({vi_info.get('unconstrained_space', 'ℝ')})"
            )
            schema = _VI_DIST_PARAMS["normal_logit"]
            new_vi = {}
            for name, lo, hi, default in schema:
                full_id = vi_info["vi_param_names"].get(name, "")
                cl, ci  = st.columns([3, 2])
                with cl:
                    st.markdown(f"**{name}**: `{full_id}`")
                with ci:
                    new_vi[name] = st.number_input(
                        name, value=float(current_params.get(name, default)),
                        min_value=lo, max_value=hi, format="%.4f",
                        key=f"vi_p_tree_ratios_{name}",
                        label_visibility="collapsed",
                    )

            if new_vi != current_params:
                st.session_state["parameter_registry"] = set_spec_field(
                    st.session_state["parameter_registry"], "tree.ratios",
                    vi_family="normal_logit", vi_params=new_vi,
                )


def render() -> None:
    init_state()
    st.header("Algorithm")

    if not has_alignment() or not has_tree():
        st.info("Load an alignment (Tab 1) and a tree (Tab 3) first.")
        return

    registry = get_registry()

    # ── Time-tree reparameterisation ─────────────────────────────────────────
    if is_time_tree():
        dates = st.session_state.get("dates", {})
        if dates:
            _render_tree_reparam(dates, registry)
        else:
            st.warning("No dates found — configure them in the Dates tab.")

    # ── Per-parameter variational distributions ──────────────────────────────
    other = [s for s in registry if s["id"] not in TREE_REPARAM_IDS and s["estimate"]]
    if other:
        st.subheader("Model parameters")
        for spec in other:
            if spec["vi_family"] is not None:
                _vi_expander(spec)

    # ── Objective ────────────────────────────────────────────────────────────
    st.subheader("Objective")
    st.session_state["vi_objective"] = st.selectbox(
            "Objective",
            ["ELBO", "KlpqImportance"],
            index=["ELBO", "KlpqImportance"].index(
                st.session_state.get("vi_objective", "ELBO")
            ),
        )
    st.session_state["grad_samples"] = int(st.number_input(
            "Gradient samples", value=int(st.session_state["grad_samples"]),
            min_value=1, step=1,
        ))

    # ── Optimiser ────────────────────────────────────────────────────────────
    st.subheader("Optimiser")
    c1, c2 = st.columns(2)
    with c1:
        st.session_state["optimizer"] = st.selectbox(
            "Algorithm",
            ["torch.optim.Adam", "torch.optim.RMSprop", "torch.optim.SGD"],
            index=["torch.optim.Adam", "torch.optim.RMSprop", "torch.optim.SGD"].index(
                st.session_state.get("optimizer", "torch.optim.Adam")
            ),
        )
        st.session_state["iterations"] = int(st.number_input(
            "Iterations", value=int(st.session_state["iterations"]),
            min_value=100, max_value=10_000_000, step=1000,
        ))
    with c2:
        st.session_state["lr"] = st.number_input(
            "Learning rate", value=float(st.session_state["lr"]),
            min_value=1e-6, max_value=1.0, format="%.6f", step=0.01,
        )
        # st.session_state["grad_samples"] = int(st.number_input(
        #     "Gradient samples", value=int(st.session_state["grad_samples"]),
        #     min_value=1, max_value=100, step=1,
        # ))

    st.subheader("Convergence criterion (Stan ELBO)")
    c3, c4, c5 = st.columns(3)
    with c3:
        st.session_state["elbo_samples"] = int(st.number_input(
            "ELBO evaluation samples", value=int(st.session_state["elbo_samples"]),
            min_value=10, max_value=10000, step=10,
        ))
    with c4:
        st.session_state["convergence_every"] = int(st.number_input(
            "Check every N iterations", value=int(st.session_state["convergence_every"]),
            min_value=10, max_value=10000, step=10,
        ))
    with c5:
        st.session_state["tol_rel_obj"] = st.number_input(
            "Relative tolerance", value=float(st.session_state["tol_rel_obj"]),
            min_value=1e-8, max_value=0.1, format="%.6f", step=0.001,
        )

    st.subheader("Output")
    c6, c7 = st.columns(2)
    with c6:
        st.session_state["output_stem"] = st.text_input(
            "Output file stem", value=st.session_state["output_stem"],
        )
    with c7:
        st.session_state["n_samples"] = int(st.number_input(
            "Posterior samples", value=int(st.session_state["n_samples"]),
            min_value=100, max_value=100_000, step=100,
        ))
