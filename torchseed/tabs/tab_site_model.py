"""Tab 4 – Site Model.

All parameter values (init, estimate) are read from and written to the
central parameter registry in st.session_state["parameter_registry"].
Model-structural choices (which model, rate-het on/off, etc.) remain as
plain session-state keys because they drive *which* specs exist.
"""
from __future__ import annotations

import streamlit as st

from torchseed.parameter_registry import set_spec_field
from torchseed.state import get_registry, has_alignment, init_state

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from scipy.stats import weibull_min
from scipy.special import gamma

_DNA_MODELS    = ["JC69", "HKY", "GTR", "K80", "Custom"]
_PROTEIN_MODELS = ["WAG", "LG"]


def _param_row(spec: dict, step=0.01, registry_key: str = "parameter_registry") -> None:
    """Render registry name | init value(s) | estimate checkbox for one spec."""
    pid        = spec["id"]
    constraint = spec["constraint"]
    uid        = pid.replace(".", "_")

    c_name, c_val, c_est = st.columns([3, 3, 1])
    with c_name:
        st.markdown(f"`{pid}`")

    with c_val:
        if constraint == "simplex" or spec["dim"] > 1:
            # Show as comma-separated text
            current = ", ".join(f"{v:.4g}" for v in spec["init"])
            raw = st.text_input(
                "init", value=current,
                label_visibility="collapsed", key=f"si_{uid}",
            )
            try:
                new_init = [float(x.strip()) for x in raw.split(",") if x.strip()]
            except ValueError:
                new_init = spec["init"]
        else:
            new_val = st.number_input(
                "init",
                value=float(spec["init"][0]),
                min_value=0.0 if constraint in ("positive", "positive_shifted", "unit_interval") else -1e9,
                max_value=1.0 if constraint == "unit_interval" else None,
                format="%.6g", step=step,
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
    st.header("Site Model")

    if not has_alignment():
        st.info("Load an alignment first (Tab 1).")
        return

    datatype: str = st.session_state.alignments[0]["datatype"]

    # ── Substitution model ──────────────────────────────────────────────────
    st.subheader("Substitution model")
    model_options = _DNA_MODELS if datatype == "DNA" else _PROTEIN_MODELS
    current_model = st.session_state["subst_model"]
    if current_model not in model_options:
        current_model = model_options[0]
        st.session_state["subst_model"] = current_model

    model = st.selectbox("Model", model_options,
                         index=model_options.index(current_model),
                         key="subst_model")

    if model == "Custom":
        st.text_input(
            "Custom model definition (e.g. GTR=0,1,2,3,4,5)",
            value=st.session_state.get("custom_model_str", ""),
            key="custom_model_str",
        )

    # ── Parameter rows (read from registry) ─────────────────────────────────
    registry = get_registry()
    reg_ids  = {s["id"] for s in registry}

    if model not in ("JC69", "WAG", "LG"):
        st.markdown("**Parameters** — *registry name · starting value · estimate?*")

    if "substmodel.kappa" in reg_ids:
        _param_row(next(s for s in registry if s["id"] == "substmodel.kappa"))
    if "substmodel.frequencies" in reg_ids:
        _param_row(next(s for s in registry if s["id"] == "substmodel.frequencies"))
    if "substmodel.rates" in reg_ids:
        _param_row(next(s for s in registry if s["id"] == "substmodel.rates"))

    if model in ("JC69", "WAG", "LG"):
        st.caption("No free parameters for this model.")

    if model == "GTR":
        latex_q = r"""
            Q =
            \begin{pmatrix}
            - & r_{AC}\pi_C & r_{AG}\pi_G & r_{AT}\pi_T \\
            r_{AC}\pi_A & - & r_{CG}\pi_G & r_{CT}\pi_T \\
            r_{AG}\pi_A & r_{CG}\pi_C & - & r_{GT}\pi_T \\
            r_{AT}\pi_A & r_{CT}\pi_C & r_{GT}\pi_G & -
            \end{pmatrix}
        """
        st.latex(latex_q)
    elif model == "HKY":
        latex_q = r"""
            Q =
            \begin{pmatrix}
            - & \kappa\pi_C & \pi_G & \pi_T \\
            \kappa\pi_A & - & \pi_G & \pi_T \\
            \pi_A & \pi_C & - & \kappa\pi_T \\
            \pi_A & \pi_C & \kappa\pi_G & -
            \end{pmatrix}
        """
        st.latex(latex_q)
    elif model == "K80":
        st.latex(r"Q = \begin{pmatrix} - & \kappa & 1 & 1 \\ \kappa & - & 1 & 1 \\ 1 & 1 & - & \kappa \\ 1 & 1 & \kappa & - \end{pmatrix}")
    elif model == "JC69":
        st.latex(r"Q = \begin{pmatrix} - & 1 & 1 & 1 \\ 1 & - & 1 & 1 \\ 1 & 1 & - & 1 \\ 1 & 1 & 1 & - \end{pmatrix}")
    
    st.latex(r"P(t) = e^{Qt}")

    # ── Rate heterogeneity ──────────────────────────────────────────────────
    st.subheader("Rate heterogeneity across sites")
    
    rate_het = st.checkbox("Discretised Weibull rate categories",
                           value=st.session_state["rate_heterogeneity"],
                           key="rate_heterogeneity")

    if rate_het:
        cats = st.number_input(
            "Number of categories (fixed, not estimated)",
            value=int(st.session_state.get("weibull_categories", 4)),
            min_value=2, max_value=32, step=1,
            key="weibull_categories",
        )
        st.markdown("**Parameters**")
        if "sitemodel.shape" in reg_ids:
            _param_row(next(s for s in registry if s["id"] == "sitemodel.shape"), step=0.1)
    
            shape = next(s for s in registry if s["id"] == "sitemodel.shape")["init"][0]
            # Scale chosen so mean = 1
            scale = 1.0 / gamma(1.0 + 1.0 / shape)

            # st.write(f"Scale (λ): {scale:.4f}")

            # Collapsible section
            with st.expander("Show Weibull distribution"):

                proportions = np.full(cats, 1.0 / cats)
                quantile = (2.0 * np.arange(cats) + 1.0) / (2.0 * cats)
                rates = np.pow(-np.log(1.0 - quantile), 1.0 / shape)
                rates = rates / np.sum(rates * proportions)
                    
                x = np.linspace(0, 4, 500)

                y = weibull_min.pdf(
                    x,
                    c=shape,
                    scale=scale
                )

                c_plot, c_table = st.columns([2,2])
                with c_plot:
                    fig = go.Figure()

                    fig.add_trace(
                        go.Scatter(
                            x=x,
                            y=y,
                            mode="lines",
                            name="PDF"
                        )
                    )
                    q = quantile[-1] - quantile[1:]
                    r = np.pow(-np.log(1.0 - quantile), 1.0 / shape)
                    r = r / np.sum(r * proportions)
                    for rate in rates:
                        fig.add_vline(
                            x=rate,
                            # line_dash="dash",
                            # annotation_text="mean",
                            # annotation_position="top"
                        )

                    fig.update_layout(
                        xaxis_title="x",
                        yaxis_title="Density",
                        template="plotly_white",
                        width=400,
                        height=400,
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )
                with c_table:
                    import pandas as pd
                    
                    st.dataframe(
                        pd.DataFrame({'Prob': proportions,
                                    'Quantile': quantile,
                                    'Rate': rates}),
                        use_container_width=True,
                        hide_index=True,
                    )
        st.latex(rf"P(D) = \sum_{{i=1}}^{{{cats}}} P(D|r=r_i) P(r_i)")

    inv = st.checkbox("Proportion of invariant sites (+I)",
                      value=st.session_state["invariant"],
                      key="invariant")

    if inv and "sitemodel.pinv" in reg_ids:
        _param_row(next(s for s in registry if s["id"] == "sitemodel.pinv"))
        st.latex(r"P(D) = P(D|r=0) P(r=0) + P(D|r>0) P(r>0)")
