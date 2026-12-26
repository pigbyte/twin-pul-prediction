"""Build the dataset table from the OFFICIAL Feb-2025 dbCAN-PUL release (633 PULs).

Differences vs s3 (v5, 2023-10):
  * metadata: data/raw2/dbCAN-PUL_Feb-2025.xlsx  (633 PULs, header column is ID, not PULID)
  * sequences: data/raw2/PUL_12112023.faa        (8,600 proteins, ':'-separated headers)
  * new column cazymes_predicted_dbcan carries SUBFAMILY tokens (GH43_16, PL1_2, ...) for 336 PULs,
    which finally gives a real family-vs-subfamily contrast.

Outputs: data/pul_dataset_2025.csv, tmp/S9_DATASET_2025.json
"""
import collections, json, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XLSX = os.path.join(ROOT, "data", "raw", "r2025", "dbCAN-PUL_Feb-2025.xlsx")
FAA = os.path.join(ROOT, "data", "raw", "r2025", "PUL_12112023.faa")

RULES = [
    ("host_glycan", ["mucin", "o-glycan", "n-glycan", "host glycan", "glycosaminoglycan",
                     "sialic", "hyaluron", "heparin", "heparosan", "chondroitin", "chondrotin",
                     "blood group", "human milk oligosaccharide", "fucosyl", "galacto-n-biose",
                     "lacto-n", "sialoglycoconjugate", "core"]),
    ("chitin_chitosan", ["chitin", "chitosan", "n-acetylglucosamine", "n-acetyl-d-glucosamine",
                         "chitobiose", "chitooligosaccharide"]),
    ("marine_algal", ["alginate", "carrageenan", "agar", "fucoidan", "ulvan", "laminarin",
                      "porphyran"]),
    ("microbial_surface", ["capsule polysaccharide", "exopolysaccharide", "teichoic",
                           "lipopolysaccharide", "colanic", "poly-n-acetylglucosamine",
                           "outer core capsule", "k-antigen", "vi antigen", "xanthan",
                           "emulsan", "cell wall"]),
    ("storage_glucan", ["starch", "glycogen", "pullulan", "amylose", "amylopectin",
                        "maltodextrin", "dextran", "isomalt", "cyclodextrin", "trehalose",
                        "acarbose"]),
    ("plant_cell_wall", ["pectin", "xylan", "cellulose", "beta-glucan", "xyloglucan", "arabinan",
                         "galactan", "mannan", "hemicellulose", "lignocellulose", "lichenan",
                         "glucomannan", "galactomannan", "carboxymethylcellulose", "arabinoxylan",
                         "rhamnogalacturonan", "polygalacturon", "glucuronoxylan", "glucan",
                         "plant polysaccharide", "mixed-linkage", "xylobiose", "xylotriose",
                         "xylodextrin", "xylooligosaccharide", "cellooligosaccharide",
                         "cellodextrin", "cellotriose", "oligogalacturonide", "homogalacturonan",
                         "galacturonic", "aldouronate", "arabinofuranooligosaccharide",
                         "fructan", "levan", "inulin", "fructooligosaccharide", "kestose"]),
    ("simple_sugar", ["glucose", "cellobiose", "maltose", "sucrose", "lactose", "melibiose",
                      "raffinose", "galactose", "fructose", "mannose", "arabinose", "xylose",
                      "ribose", "sorbitol", "mannitol", "stachyose", "maltotriose", "lactulose",
                      "glucoside", "sophorose", "laminaribiose", "gentiobiose", "salicin",
                      "arbutin", "esculin", "amygdalin", "gluconate", "inositol", "sucralose",
                      "palatinose", "isomaltulose", "turanose", "nigerose", "kojibiose",
                      "melezitose", "panose", "galactooligosaccharide", "mannooligosaccharide",
                      "fucose", "rhamnose", "glucosamine", "galactosamine", "galactoside",
                      "mannoside", "arabinofuranose", "methylumbelliferyl"]),
    ("bacterial_glycan", ["peptidoglycan", "murein"]),
]
HOMOLOGY = {"sequence homology analysis"}


def split_tokens(cell):
    return [t.strip().lower() for t in str(cell).replace(";", ",").split(",") if t.strip()]


def to_group(token):
    if "unknown" in token:
        return "unknown"
    for group, keys in RULES:
        for k in keys:
            if k in token:
                return group
    return "other"


def evidence_class(v):
    toks = {t.strip().lower() for t in str(v).replace(";", ",").split(",") if t.strip()}
    if not toks:
        return "missing"
    if not (toks - HOMOLOGY):
        return "homology_only"
    return "experimental"


def split_cazyme_cell(cell):
    """'GH30_8,GH43_16|CBM6' -> ['GH30_8', 'GH43_16', 'CBM6']"""
    out = []
    for part in str(cell).split(","):
        for alt in part.split("|"):
            alt = alt.strip()
            if alt:
                out.append(alt)
    return out


def is_subfamily(tok):
    base = tok.split("_")[0]
    return "_" in tok and base.upper().startswith(("GH", "GT", "PL", "CE", "AA", "CBM"))


def parse_faa():
    per = collections.defaultdict(list)
    recs, name, buf = [], None, []
    for line in open(FAA, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith(">"):
            if name is not None:
                recs.append((name, "".join(buf)))
            name, buf = line[1:], []
        elif line:
            buf.append(line)
    if name is not None:
        recs.append((name, "".join(buf)))
    for hdr, seq in recs:
        parts = hdr.replace("\t", ":").split(":")
        if len(parts) < 6:
            continue
        per[parts[1].strip()].append({
            "pid": parts[0].strip(), "cat": parts[5].strip(),
            "family": parts[6].strip() if len(parts) > 6 else "", "len": len(seq),
        })
    return per


def main():
    xl = pd.ExcelFile(XLSX)
    df = pd.read_excel(XLSX, sheet_name=xl.sheet_names[0], dtype=str).fillna("")
    per = parse_faa()
    out = []
    for _, r in df.iterrows():
        pid = str(r["ID"]).strip()
        toks = split_tokens(r["substrate_final"])
        groups = sorted({to_group(t) for t in toks})
        prot = per.get(pid, [])
        caz = [p for p in prot if p["cat"] == "CAZyme"]
        fams = [p["family"].split("|")[0] for p in caz if p["family"]]
        meta_toks = split_cazyme_cell(r.get("cazymes_predicted_dbcan", ""))
        fam_only = sorted({t.split("_")[0] for t in meta_toks if not is_subfamily(t)})
        sub_only = sorted({t for t in meta_toks if is_subfamily(t)})
        org = str(r["organism_name"]).strip()
        out.append({
            "pul_id": pid,
            "pmid": str(r["PMID"]).strip(),
            "verification_final": str(r["verification_final"]).strip(),
            "evidence_class": evidence_class(r["verification_final"]),
            "genomic_accession": str(r["genomic_accession_number"]).strip(),
            "position_range": str(r["nucleotide_position_range"]).strip(),
            "substrate_final": str(r["substrate_final"]).strip(),
            "label_tokens": ";".join(toks),
            "n_label_tokens": len(toks),
            "multi_label": len(toks) > 1,
            "label_groups": ";".join(groups),
            "primary_group": to_group(toks[0]) if toks else "unknown",
            "organism_name": org,
            "species_taxid": str(r["ncbi_species_tax_id"]).strip(),
            "genus": org.split()[0] if org else "",
            "use_type": str(r["degradation_biosynthesis"]).strip().lower(),
            "num_genes": pd.to_numeric(r.get("num_genes"), errors="coerce"),
            "num_cazymes_meta": pd.to_numeric(r.get("num_cazymes"), errors="coerce"),
            "cazy_tokens_meta": ";".join(meta_toks),
            "cazy_families_meta": ";".join(fam_only),
            "cazy_subfamilies_meta": ";".join(sub_only),
            "has_official_proteins": len(prot) > 0,
            "n_prot_official": len(prot),
            "n_cazyme_official": len(caz),
            "n_tc_official": sum(1 for p in prot if p["cat"] == "TC"),
            "n_other_official": sum(1 for p in prot if p["cat"] not in ("CAZyme", "TC")),
            "cazy_families_official": ";".join(sorted(set(fams))),
        })
    ds = pd.DataFrame(out)
    ds.to_csv(os.path.join(ROOT, "data", "r2025", "pul_dataset_2025.csv"), index=False)

    use = ds["use_type"].map(lambda s: "degradation" if "degrad" in s else ("biosynthesis" if "biosynth" in s else "other"))
    main = ds[(use == "degradation") & (ds["evidence_class"] == "experimental") & (ds["n_cazyme_official"] > 0)]
    summ = {
        "n_pul": int(len(ds)), "use_type": use.value_counts().to_dict(),
        "evidence_class": ds["evidence_class"].value_counts().to_dict(),
        "n_with_proteins": int(ds["has_official_proteins"].sum()),
        "n_prot_total": int(ds["n_prot_official"].sum()),
        "n_cazyme_total": int(ds["n_cazyme_official"].sum()),
        "n_organisms": int(ds["organism_name"].nunique()), "n_genera": int(ds["genus"].nunique()),
        "n_pmid": int(ds["pmid"].nunique()),
        "n_main": int(len(main)), "n_main_genera": int(main["genus"].nunique()),
        "main_primary_group": main["primary_group"].value_counts().to_dict(),
        "n_tokens_distinct": int(len({t for ts in ds["label_tokens"] for t in ts.split(";") if t})),
        "n_pul_with_subfamily_tokens": int((ds["cazy_subfamilies_meta"] != "").sum()),
        "n_subfamily_tokens_distinct": int(len({t for ts in ds["cazy_subfamilies_meta"] for t in ts.split(";") if t})),
        "overlap_with_v5_602": None,
    }
    json.dump(summ, open(os.path.join(ROOT, "tmp", "r2025", "S9_DATASET_2025.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

