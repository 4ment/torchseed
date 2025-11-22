"""Tab 1 – Alignment."""
from __future__ import annotations
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from torchseed.builders.alignment import parse_fasta
from torchseed.state import init_state


def _alignment_to_fasta(aln: dict) -> str:
    """Serialize an alignment dict back to FASTA text."""
    lines: list[str] = []
    for name in aln["taxa_names"]:
        seq = aln["sequences"].get(name, "")
        lines.append(f">{name}")
        lines.append(seq)
    return "\n".join(lines)


def _msaviewer_html(aln: dict, height: int = 600) -> str:
    """Return an HTML document that renders the alignment in BioJS MSAViewer."""
    fasta_text = _alignment_to_fasta(aln)
    fasta_js   = json.dumps(fasta_text)   # safely escaped string literal for JS
    is_protein = aln.get("datatype", "DNA").lower() == "protein"
    palette    = "taylor" if is_protein else "nucleotide"
    align_h    = max(height - 80, 200)
    # Try several CDN mirrors in order — each <script> falls back to the next
    # if `msa` is still undefined after it executes.
    # NOTE: the `*.min.gz.js` builds shipped in the npm package are *raw gzip
    # bytes* served without `Content-Encoding: gzip`, so browsers can't execute
    # them. Use the uncompressed bundle instead.
    cdn_urls = [
        "https://cdn.jsdelivr.net/npm/msa@1.0.3/dist/msa.js",
        "https://unpkg.com/msa@1.0.3/dist/msa.js",
    ]
    cdn_js = json.dumps(cdn_urls)
    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <style>
    html, body {{ margin: 0; padding: 0; font-family: sans-serif; }}
    #status {{ padding: 6px 10px; font-size: 12px; color: #555; }}
    #err    {{ padding: 6px 10px; color: #b00; font-family: monospace;
              white-space: pre-wrap; }}
    #msa    {{ width: 100%; }}
  </style>
</head>
<body>
  <div id="status">Loading BioJS MSAViewer…</div>
  <div id="err"></div>
  <div id="msa"></div>
  <script>
    (function() {{
      var statusEl = document.getElementById("status");
      var errEl    = document.getElementById("err");
      var urls     = {cdn_js};
      var fastaText = {fasta_js};

      window.addEventListener("error", function(e) {{
        errEl.textContent += "[error] " + (e.message || e) + "\\n";
      }});

      // ES2022 added Array.prototype.at, which breaks msa@1.0.3's
      // `"at" in t` branch-detection in resetSeqs. Strip the offending
      // statement from the bundle source before executing it.
      var BAD = 't.on("add change reset ",e,this),e.call(this)';

      function inject(text) {{
        text = text.replace(BAD, "");
        var s = document.createElement("script");
        s.text = text;
        document.head.appendChild(s);
      }}

      function tryLoad(i) {{
        if (i >= urls.length) {{
          statusEl.style.display = "none";
          errEl.textContent = "Failed to load BioJS MSAViewer from any CDN. "
            + "Tried:\\n  " + urls.join("\\n  ");
          return;
        }}
        statusEl.textContent = "Fetching " + urls[i] + " …";
        fetch(urls[i])
          .then(function(r) {{ if (!r.ok) throw new Error(r.status); return r.text(); }})
          .then(function(text) {{
            inject(text);
            if (typeof msa === "undefined") {{ tryLoad(i + 1); return; }}
            statusEl.style.display = "none";
            try {{
              var m = new msa({{
                el: document.getElementById("msa"),
                colorscheme: {{ scheme: "{palette}" }},
                vis: {{ conserv: false, overviewbox: false, seqlogo: false,
                       labelId: false, metacell: false }},
                zoomer: {{ alignmentHeight: {align_h}, labelNameLength: 150 }},
              }});
              m.seqs.reset(msa.io.fasta.parse(fastaText));
              m.render();
            }} catch (e) {{
              errEl.textContent = "MSAViewer init error: " + e.message;
            }}
          }})
          .catch(function() {{ tryLoad(i + 1); }});
      }}
      tryLoad(0);
    }})();
  </script>
</body>
</html>"""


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


    # ---------- View Dialog ----------

    @st.dialog("Alignment viewer", width="large")
    def view_dialog(aln: dict):
        st.caption(
            f"`{aln['name']}` — {aln['n_taxa']} taxa × {aln['n_sites']} sites "
            f"({aln['datatype']})"
        )
        height = 600
        components.html(_msaviewer_html(aln, height=height), height=height, scrolling=True)

    # ---------- Alignment Table ----------

    if st.session_state.alignments:

        header = st.columns([3, 1, 1, 1, 1, 1, 1])

        header[0].write("**Name**")
        header[1].write("**File**")
        header[2].write("**Taxa**")
        header[3].write("**Sites**")
        header[4].write("**Type**")

        to_delete = None
        to_view   = None

        for i, aln in enumerate(st.session_state.alignments):

            cols = st.columns([3, 1, 1, 1, 1, 1, 1])

            cols[0].write(aln["name"])
            cols[1].write(aln["filename"])
            cols[2].write(aln["n_taxa"])
            cols[3].write(aln["n_sites"])
            cols[4].write(aln["datatype"])

            if cols[5].button("👁", key=f"view_{i}", help="View alignment"):
                to_view = i

            if cols[6].button("🗑️", key=f"delete_{i}"):
                to_delete = i

        if to_delete is not None:

            del st.session_state.alignments[to_delete]
            if len(st.session_state.alignments) == 0:
                st.session_state["taxa_names"] = []

            st.rerun()

        if to_view is not None:
            view_dialog(st.session_state.alignments[to_view])
