"""Tab 3 – Tree."""
from __future__ import annotations

import re

import streamlit as st
import streamlit.components.v1 as components

from torchseed.state import has_alignment, init_state
from torchseed.viewers.tree import phylocanvas_html


def render() -> None:
    init_state()
    st.header("Tree")

    if not has_alignment():
        st.info("Load an alignment first (Tab 1).")
        return

    # ── File upload ──────────────────────────────────────────────────────────
    uploaded = st.file_uploader(
        "Upload tree file (Newick or NEXUS)",
        type=["nwk", "newick", "nex", "nexus", "tree", "txt"],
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
        with st.expander("Newick preview", expanded=False):
            preview = newick[:120] + ("…" if len(newick) > 120 else "")
            st.code(preview, language="text")

        if view_clicked:
            view_dialog(newick)
    else:
        st.info("No tree loaded yet.")
