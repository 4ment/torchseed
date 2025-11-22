"""Tab 1 – Alignment."""
from __future__ import annotations
from pathlib import Path

import streamlit as st

from torchseed.builders.alignment import parse_fasta
from torchseed.state import init_state


def render() -> None:
    init_state()
    st.header("Alignment")

    # ---------- State ----------

    if "alignments" not in st.session_state:
        st.session_state.alignments = []

    if "pending_upload" not in st.session_state:
        st.session_state.pending_upload = None


    # ---------- Dialog ----------

    @st.dialog("Import Options")
    def import_dialog():

        uploaded = st.session_state.pending_upload

        datatype = st.selectbox(
            "Data type",
            ["DNA", "Protein"]
        )

        if st.button("Import"):

            text = uploaded.read().decode(
                "utf-8",
                errors="replace"
            )

            names, seqs = parse_fasta(text)

            if names:

                lengths = {len(s) for s in seqs.values()}

                st.session_state.alignments.append({
                    "name": Path(uploaded.name).stem,
                    "filename": uploaded.name,
                    "datatype": datatype,
                    "taxa_names": names,
                    "sequences": seqs,
                    "n_taxa": len(names),
                    "n_sites": max(lengths) if lengths else 0,
                })

                if len(st.session_state.alignments) == 1:
                    st.session_state["taxa_names"] = names

            st.session_state.pending_upload = None

            st.rerun()


    # ---------- Upload ----------

    uploaded = st.file_uploader(
        "Upload FASTA alignment",
        # type=["fasta", "fa", "fas", "txt"]
    )

    if uploaded is not None:

        # Prevent reopening dialog every rerun
        if st.session_state.pending_upload is None:

            st.session_state.pending_upload = uploaded

            import_dialog()


    # ---------- Alignment Table ----------

    if st.session_state.alignments:

        header = st.columns([3, 1, 1, 1, 1, 1])

        header[0].write("**Name**")
        header[1].write("**File**")
        header[2].write("**Taxa**")
        header[3].write("**Sites**")
        header[4].write("**Type**")
        
        to_delete = None

        for i, aln in enumerate(st.session_state.alignments):

            cols = st.columns([3, 1, 1, 1, 1, 1])

            cols[0].write(aln["name"])
            cols[1].write(aln["filename"])
            cols[2].write(aln["n_taxa"])
            cols[3].write(aln["n_sites"])
            cols[4].write(aln["datatype"])

            if cols[5].button(
                "🗑️",
                key=f"delete_{i}"
            ):
                to_delete = i

        if to_delete is not None:

            del st.session_state.alignments[to_delete]
            if len(st.session_state.alignments) == 0:
                st.session_state["taxa_names"] = []

            st.rerun()
