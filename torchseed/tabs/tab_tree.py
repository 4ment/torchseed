"""Tab 3 – Tree."""
from __future__ import annotations

import re

import streamlit as st
import streamlit.components.v1 as components

from torchseed.analyses.root_to_tip import root_to_tip
from torchseed.state import has_alignment, has_dates, init_state
from torchseed.viewers.tree import phylocanvas_html


_CRIT_LABELS = {
    "r2":  "r²  (maximise coefficient of determination)",
    "ssr": "SSR  (minimise sum of squared residuals)",
}


def _render_root_to_tip(newick: str, dates: dict) -> None:
    """Inside the Tree tab: an expander housing root-to-tip regression."""
    with st.expander("Root-to-tip regression", expanded=False):
        c_crit, c_run = st.columns([3, 1])
        with c_crit:
            crit_key = st.selectbox(
                "Optimisation criterion",
                list(_CRIT_LABELS.keys()),
                format_func=lambda k: _CRIT_LABELS[k],
                key="r2t_criterion",
            )
        with c_run:
            st.write("")  # vertical alignment with the selectbox
            run = st.button("Compute", key="r2t_compute",
                            use_container_width=True)

        if run:
            try:
                with st.spinner("Searching for the optimal root…"):
                    st.session_state["r2t_result"] = root_to_tip(
                        newick, dates, criterion=crit_key,
                    )
            except Exception as e:
                st.session_state.pop("r2t_result", None)
                st.error(f"Root-to-tip failed: {e}")

        res = st.session_state.get("r2t_result")
        if not res:
            st.caption(
                "Hit **Compute** to search every edge for the rooting that "
                "best fits a molecular clock (linear date vs root-to-tip)."
            )
            return

        tmrca = f"{res['tmrca']:.4g}" if res["tmrca"] is not None else "—"
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rate (slope)", f"{res['slope']:.4g}")
        m2.metric("TMRCA (x-intercept)", tmrca)
        m3.metric("r²", f"{res['r2']:.4f}")
        m4.metric("n tips", str(res["n"]))

        import plotly.graph_objects as go
        xs    = res["dates"]
        ys    = res["root_to_tip"]
        names = res["leaf_names"]
        slope, intercept = res["slope"], res["intercept"]
        x_lo, x_hi = min(xs), max(xs)
        line_x = [x_lo, x_hi]
        line_y = [slope * x_lo + intercept, slope * x_hi + intercept]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers", name="tips",
            text=names,
            hovertemplate="%{text}<br>date %{x}<br>r2t %{y:.5g}<extra></extra>",
            marker=dict(color="#1f77b4", size=8),
        ))
        fig.add_trace(go.Scatter(
            x=line_x, y=line_y, mode="lines", name="regression",
            line=dict(color="#d62728"),
        ))
        fig.update_layout(
            xaxis_title="Date", yaxis_title="Root-to-tip distance",
            showlegend=False, height=360, margin=dict(l=40, r=20, t=20, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)


def render() -> None:
    init_state()
    st.header("Tree")

    if not has_alignment():
        st.info("Load an alignment first (Tab 1).")
        return

    # ── File upload ──────────────────────────────────────────────────────────
    uploaded = st.file_uploader(
        "Upload tree file (Newick or NEXUS)",
        # type=["nwk", "newick", "nex", "nexus", "tree", "txt"],
    )

    if uploaded is not None:
        raw = uploaded.read().decode("utf-8", errors="replace").strip()
        if raw.upper().startswith("#NEXUS"):
            m = re.search(
                r"\btree\b[^=]+=\s*(\S+.*?);", raw, re.IGNORECASE | re.DOTALL
            )
            if m:
                newick = re.sub(r"^\[.*?\]\s*", "", m.group(1).strip())
                if not newick.endswith(";"):
                    newick += ";"
            else:
                st.error("Could not extract a tree from the NEXUS file.")
                newick = None
        else:
            newick = raw if raw.endswith(";") else raw + ";"
            newick = newick.splitlines()[0].strip()

        if newick:
            st.session_state["tree_text"] = newick
            st.session_state["tree_filename"] = uploaded.name

    # ── View dialog ─────────────────────────────────────────────────────────

    @st.dialog("Tree viewer", width="large")
    def view_dialog(nwk: str):
        height = 600
        components.html(phylocanvas_html(nwk, height=height), height=height + 50, scrolling=False)

    # ── Summary ──────────────────────────────────────────────────────────────
    newick = st.session_state.get("tree_text")
    if newick:
        c_msg, c_view = st.columns([4, 1])
        with c_msg:
            st.success(
                f"Tree loaded from **{st.session_state.get('tree_filename', 'unknown')}**"
            )
        with c_view:
            view_clicked = st.button("👁 View tree", key="view_tree_btn")

        if view_clicked:
            view_dialog(newick)

        if has_dates():
            _render_root_to_tip(newick, st.session_state["dates"])
    else:
        st.info("No tree loaded yet.")
