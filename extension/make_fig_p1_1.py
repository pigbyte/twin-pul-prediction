"""Generate publication-grade Figure F for P1-1: Cross-Scale (ESM-2 150M) & Cross-Architecture (ProtT5-base-MT) Validation."""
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
    e35 = pd.read_csv(ROOT / "p0_2/p0_2_layer_profiles_12.csv")
    t5 = pd.read_csv(ROOT / "p1_1/p1_1_prott5_12layers.csv")
    m150 = pd.read_csv(ROOT / "p1_1/p1_1_esm2_150m_controls.csv").set_index("model")
    t5c = pd.read_csv(ROOT / "p1_1/p1_1_prott5_controls.csv").set_index("model")

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 4.9), gridspec_kw={"width_ratios": [1.15, 1.15, 1.1]}, constrained_layout=True)

    # --- Panel A: 3D Active-Pocket Rank vs Relative Depth (ESM-2 35M vs ESM-2 150M vs ProtT5-base-MT) ---
    ax = axes[0]
    ax.axhline(10.0, color="#94A3B8", lw=0.9, ls=":")
    ax.plot(e35["layer"] / 12.0, e35["mil_3d_med_k"], "-o", color=ORANGE, lw=2.2, ms=5.2, label="ESM-2 35M (12L, RoPE+MLM)")
    ax.plot([10/30, 29/30, 30/30], [9.62, 5.76, 5.21], "--s", color=NAVY, lw=2.0, ms=5.8, label="ESM-2 150M (30L, RoPE+MLM)")
    ax.plot(t5["layer"] / 12.0, t5["mil_3d_med_k"], "-^", color=TEAL, lw=2.0, ms=5.2, label="ProtT5-base-MT (12L, T5+MT)")
    ax.annotate("ESM-2 35M\nmid plateau\n(L6–L10)", xy=(7/12, 15.32), xytext=(0.35, 16.5),
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.0), fontsize=7.1, color=ORANGE, fontweight="bold")
    ax.annotate("ProtT5-MT:\nno mid plateau\n(k = 6.4–8.0)", xy=(8/12, 6.79), xytext=(0.45, 3.6),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0), fontsize=7.1, color=TEAL, fontweight="bold")
    ax.set_xlabel("Relative Transformer Depth (Layer / Total Layers)")
    ax.set_ylabel("3D Active-Pocket Rank (MIL median k / 20)")
    ax.set_xlim(0.04, 1.05); ax.set_ylim(2.5, 18.2)
    ax.set_title("a  3D Pocket Trajectory: ESM-2 vs ProtT5-base-MT", loc="left", pad=8)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25)

    # --- Panel B: ESM-2 150M Controls (Seq-only vs Family+Seq Boundary Condition!) ---
    ax = axes[1]
    k150 = [
        ("150M Single L30 MIL (100%)", "L30\n(Final)"),
        ("150M Same-Layer L30 Bag-2", "L30\nBag-2"),
        ("150M Adj L29+L30 MIL", "Adj\nL29+30"),
        ("150M Single L15 MIL (50%)", "L15\n(Mid)"),
        ("150M Dual L15+L30 MIL", "Dual\nL15+30"),
        ("150M Single L10 MIL (33%)", "L10\n(33%)"),
        ("150M Dual L10+L30 MIL", "Dual\nL10+30"),
    ]
    x = np.arange(len(k150)); w = 0.36
    v_seq = [float(m150.loc[k, "seq_joint_AP"]) for k, _ in k150]
    v_fam = [float(m150.loc[k, "fam_joint_AP"]) for k, _ in k150]
    ax.bar(x - w/2, v_seq, width=w, color=ORANGE, alpha=0.88, edgecolor="black", lw=0.5, label="Seq-only Joint AP")
    ax.bar(x + w/2, v_fam, width=w, color=NAVY, alpha=0.88, edgecolor="black", lw=0.5, label="Fam + Seq Joint AP")
    for xi, vs, vf in zip(x, v_seq, v_fam):
        ax.text(xi - w/2, vs + 0.004, f"{vs:.3f}", ha="center", va="bottom", fontsize=6.4, rotation=90)
        ax.text(xi + w/2, vf + 0.004, f"{vf:.3f}", ha="center", va="bottom", fontsize=6.4, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in k150], fontsize=7.2)
    ax.set_ylim(0.38, 0.595)
    ax.set_ylabel("Joint Macro AP (ESM-2 150M)")
    ax.set_xlabel("Boundary: severe L30 drop (0.422) drags 50/50 Fam+Dual below L10/L15", fontsize=6.8, color="#475569")
    ax.set_title("b  ESM-2 150M: Dual-Depth vs Mid & Bagging Controls", loc="left", pad=8)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel C: ProtT5-base-MT Controls (Seq-only & Family+Seq) ---
    ax = axes[2]
    kt5 = [
        ("ProtT5 Single L7 MIL", "L7\nSingle"),
        ("ProtT5 Same-Layer L7 Bag-2", "L7\nBag-2"),
        ("ProtT5 Single L12 MIL", "L12\nSingle"),
        ("ProtT5 Same-Layer L12 Bag-2", "L12\nBag-2"),
        ("ProtT5 Adj L11+L12 MIL", "Adj\nL11+12"),
        ("ProtT5 Dual L7+L12 MIL", "Dual\nL7+L12"),
        ("ProtT5 Dual L8+L12 MIL", "Dual\nL8+L12*"),
    ]
    x3 = np.arange(len(kt5))
    vs5 = [float(t5c.loc[k, "seq_joint_AP"]) for k, _ in kt5]
    vf5 = [float(t5c.loc[k, "fam_joint_AP"]) for k, _ in kt5]
    ax.bar(x3 - w/2, vs5, width=w, color=TEAL, alpha=0.88, edgecolor="black", lw=0.5, label="Seq-only Joint AP")
    ax.bar(x3 + w/2, vf5, width=w, color=NAVY, alpha=0.88, edgecolor="black", lw=0.5, label="Fam + Seq Joint AP")
    for xi, vs, vf in zip(x3, vs5, vf5):
        ax.text(xi - w/2, vs + 0.003, f"{vs:.3f}", ha="center", va="bottom", fontsize=6.4, rotation=90)
        ax.text(xi + w/2, vf + 0.003, f"{vf:.3f}", ha="center", va="bottom", fontsize=6.4, rotation=90)
    ax.set_xticks(x3); ax.set_xticklabels([lbl for _, lbl in kt5], fontsize=7.2)
    ax.set_ylim(0.36, 0.545)
    ax.set_ylabel("Joint Macro AP (ProtT5-base-MT)")
    ax.set_xlabel("*Dual L8+L12 beats Single L12 seq AP (+0.015 [+0.001, +0.042])", fontsize=6.8, color="#475569")
    ax.set_title("c  ProtT5-base-MT: Cross-Architecture Fusion Controls", loc="left", pad=8)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    out_p = FIG_DIR / "fig_p1_1_cross_plm.png"
    fig.savefig(out_p)
    plt.close(fig)
    print("Saved", out_p)


if __name__ == "__main__":
    main()
