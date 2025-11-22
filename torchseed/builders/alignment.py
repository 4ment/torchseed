"""Build taxa, alignment, and site-pattern JSON dicts."""
from __future__ import annotations


def parse_fasta(text: str) -> tuple[list[str], dict[str, str]]:
    names: list[str] = []
    seqs: dict[str, str] = {}
    current: str | None = None
    buf: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current is not None:
                seqs[current] = "".join(buf)
            current = line[1:].split()[0]
            names.append(current)
            buf = []
        elif current is not None:
            buf.append(line)
    if current is not None:
        seqs[current] = "".join(buf)
    return names, seqs


def build_taxa_json(taxa_names: list[str], dates: dict[str, float] | None = None) -> dict:
    taxa_list = []
    for name in taxa_names:
        taxon: dict = {"id": name, "type": "Taxon"}
        if dates and name in dates:
            taxon["attributes"] = {"date": dates[name]}
        taxa_list.append(taxon)
    return {"id": "taxa", "type": "Taxa", "taxa": taxa_list}


def build_alignment_json(
    aln:dict
    # taxa_names: list[str], sequences: dict[str, str], datatype: str
) -> list[dict]:
    """Return [datatype_dict, alignment_dict, site_pattern_dict]."""
    datatype = aln["datatype"]
    taxa_names = aln["taxa_names"]
    sequences = aln["sequences"]
    if datatype == "DNA":
        dt = {"id": "datatype", "type": "NucleotideDataType"}
    else:
        dt = {"id": "datatype", "type": "AminoAcidDataType"}

    alignment = {
        "id": f"{aln['name']}.alignment",
        "type": "Alignment",
        "taxa": "taxa",
        "datatype": "datatype",
        "sequences": [
            {"taxon": name, "sequence": sequences[name]} for name in taxa_names
        ],
    }
    site_pattern = {"id": f"{aln['name']}.patterns", "type": "SitePattern", "alignment": alignment["id"]}
    return [dt, alignment, site_pattern]
