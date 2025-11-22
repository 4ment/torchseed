"""Tab 3 – Tree."""
from __future__ import annotations

import re

import streamlit as st

from torchseed.state import has_alignment, init_state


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

    # ── Summary ──────────────────────────────────────────────────────────────
    newick = st.session_state.get("tree_text")
    if newick:
        st.success(
            f"Tree loaded from **{st.session_state.get('tree_filename', 'unknown')}**"
        )
        with st.expander("Newick preview", expanded=False):
            preview = newick[:120] + ("…" if len(newick) > 120 else "")
            st.code(preview, language="text")
    else:
        st.info("No tree loaded yet.")
