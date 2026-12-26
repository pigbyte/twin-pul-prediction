"""Generate publication-grade Figure E for P1-2 (5 Independent Enzyme Superfamilies) & P1-3 (strict97 Stratified Audit)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__import__("os").environ["PUL_EXT"]) / ""
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NAVY = "#1B365D"
TEAL = "#008080"
ORANGE = "#D95F02"
RED = "#C0392B"
SLATE = "#64748B"
PURPLE = "#7C3AED"


def main():
    l12 = pd.read_csv(ROOT / "p1_2/p1_2_enzyme_12layers.csv")
    ctrl = pd.read_csv(ROOT / "p1_2/p1_2_enzyme_controls.csv")
    s97 = pd.read_csv(ROOT / "p1_3/p1_3_stratified_generalization.csv")

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 4.9), gridspec_kw={"width_ratios": [1.15, 1.15, 1.1]}, constrained_layout=True)

    # --- Panel A: 12-Layer AUROC Trajectories across 5 Independent Enzyme Superfamilies ---
    ax = axes[0]
    fam_styles = [
        ("BKACE_DUF849", "BKACE / DUF849 (n=161)", ORANGE, "-o"),
        ("Esterase", "Esterase (n=146)", NAVY, "-s"),
        ("OleA_Thiolase", "OleA Thiolase (n=73)", TEAL, "-^"),
        ("GT1_Acceptors", "GT1 Glycosyltransf. (n=54)", SLATE, "--d"),
        ("Halogenase_NaBr", "Halogenase NaBr (n=42)", RED, "-v"),
    ]
    ax.axvspan(6.5, 9.5, color="#FEF3C7", alpha=0.55)
    for ds, lbl, col, sty in fam_styles:
        sub = l12[l12["dataset"] == ds].sort_values("layer")
        ax.plot(sub["layer"], sub["macro_AUROC"], sty, color=col, lw=1.9, ms=4.5, label=lbl)
    ax.text(8.0, 0.798, "Mid-layer peak\n(4/5 families)", ha="center", va="top", fontsize=7.1, color="#9A3412", fontweight="bold")
    ax.set_xticks(range(1, 13))
    ax.set_ylim(0.43, 0.81)
    ax.set_xlabel("ESM-2 35M Layer")
    ax.set_ylabel("5-Fold Homology-Split Macro AUROC")
    ax.set_title("a  P1-2: Layer Profiles Across 5 Enzyme Families", loc="left", pad=8)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=1, fontsize=6.9)
    ax.grid(alpha=0.25)

    # --- Panel B: P1-2 Dual L7+L12 vs Single L7, Single L12, L7 Bag-2, All-12 ---
    ax = axes[1]
    ds_order = ["BKACE_DUF849", "Esterase", "OleA_Thiolase", "GT1_Acceptors", "Halogenase_NaBr"]
    ds_lbls = ["BKACE\n(161)", "Esterase\n(146)", "OleA\n(73)", "GT1\n(54)", "Halog.\n(42)"]
    piv = ctrl.pivot(index="dataset", columns="model", values="macro_AP").loc[ds_order]
    x = np.arange(len(ds_order))
    w = 0.16
    mods = [
        ("Single L12", SLATE),
        ("Single L7", NAVY),
        ("Dual L7+L12", ORANGE),
        ("Same-Layer L7 Bag-2", PURPLE),
        ("All-12 Prob Avg", TEAL),
    ]
    for mi, (mname, col) in enumerate(mods):
        vals = piv[mname].values
        ax.bar(x + (mi - 2) * w, vals, width=w, color=col, alpha=0.88, edgecolor="black", lw=0.4, label=mname)
    ax.set_xticks(x); ax.set_xticklabels(ds_lbls)
    ax.set_ylim(0.20, 0.56)
    ax.set_ylabel("5-Fold Homology-Split Macro AP")
    ax.set_xlabel("Mean across 5 families: L12=0.408 | Dual=0.416 | L7 Bag-2=0.421 | All-12=0.423", fontsize=6.9, color="#475569")
    ax.set_title("b  P1-2: Dual L7+L12 vs Controls (Family-Dependent)", loc="left", pad=8)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel C: P1-3 strict97 Stratified (All 93 vs Unseen 54 vs Seen 39 Genera) ---
    ax = axes[2]
    m_order = [
        ("Family LR", "Family LR"),
        ("Single L12 MIL", "L12 MIL\n(Seq)"),
        ("Single L7 MIL", "L7 MIL\n(Seq)"),
        ("Dual MIL L7+L12", "Dual L7+L12\n(Seq)"),
        ("Fam + Single L12 MIL", "Fam + L12\nMIL"),
        ("Fam + Dual MIL L7+L12", "Fam + Dual\nL7+L12"),
    ]
    s97_i = s97.set_index("model")
    x3 = np.arange(len(m_order))
    w3 = 0.25
    v_all = [float(s97_i.loc[k, "all93_AP"]) for k, _ in m_order]
    v_un = [float(s97_i.loc[k, "unseen51_AP"]) for k, _ in m_order]
    v_sn = [float(s97_i.loc[k, "seen42_AP"]) for k, _ in m_order]
    ax.bar(x3 - w3, v_all, width=w3, color=NAVY, alpha=0.88, edgecolor="black", lw=0.4, label="All 93 (6 cls)")
    ax.bar(x3, v_un, width=w3, color=ORANGE, alpha=0.88, edgecolor="black", lw=0.4, label="Unseen genera (54, 5 cls*)")
    ax.bar(x3 + w3, v_sn, width=w3, color=TEAL, alpha=0.88, edgecolor="black", lw=0.4, label="Seen genera (39, 6 cls)")
    ax.set_xticks(x3); ax.set_xticklabels([lbl for _, lbl in m_order], fontsize=7.2)
    ax.set_ylim(0.40, 0.84)
    ax.set_ylabel("Historical Cross-Version Macro AP")
    ax.set_xlabel("*Revisited benchmark (27 total positives; 3 unseen classes have n_pos=1)", fontsize=6.8, color="#475569")
    ax.set_title("c  P1-3: strict97 Unseen vs Seen Genus Stratum", loc="left", pad=8)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    out_p = FIG_DIR / "fig_p1_2_3_cross_task_and_strict97.png"
    fig.savefig(out_p)
    plt.close(fig)
    print("Saved", out_p)


if __name__ == "__main__":
    main()
