"""BioJS MSAViewer embed for displaying a multiple sequence alignment."""
from __future__ import annotations

import json


def _alignment_to_fasta(aln: dict) -> str:
    """Serialize an alignment dict back to FASTA text."""
    lines: list[str] = []
    for name in aln["taxa_names"]:
        seq = aln["sequences"].get(name, "")
        lines.append(f">{name}")
        lines.append(seq)
    return "\n".join(lines)


def msaviewer_html(aln: dict, height: int = 600) -> str:
    """Return an HTML document that renders the alignment in BioJS MSAViewer."""
    fasta_text = _alignment_to_fasta(aln)
    fasta_js   = json.dumps(fasta_text)   # safely escaped string literal for JS
    is_protein = aln.get("datatype", "DNA").lower() == "protein"
    palette    = "taylor" if is_protein else "nucleotide"
    align_h    = max(height - 80, 200)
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
      // https://github.com/wilzbach/msa/issues/257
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
