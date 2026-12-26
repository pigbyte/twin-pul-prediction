"""Generate publication-grade 300 DPI Supplementary Figure S3:
a, 42-layer Joint Macro AP dissociation; b, 42-layer Strict Exact-Subfamily Twins (/80);
c, 3D Layer-Wise Spatial Drift (Final -> Mid-Depth across 6 prospective components);
d, Dual-Depth Pareto Frontier breakout (Joint Macro AP vs Strict Twins /80).
"""
import shutil
from pathlib import Path
from study_paths import ROOT, DATA, SCAN42, SOURCE, SCRATCH, BRAIN, ST, FROZEN_NPZ, YOU


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Okabe-Ito colorblind-safe palette
C_35M = "#D55E00"      # vermilion
C_150M = "#0072B2"     # blue
C_MIL = "#009E73"      # bluish green
C_DUAL = "#CC79A7"     # reddish purple
C_DARK = "#222222"
C_GREY = "#777777"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def main():
    l35 = pd.read_csv(SCAN42 / "results" / "35m/layers.csv")
    l35 = l35[l35["split"] == "joint"].copy()
    l35["rel_depth"] = l35["layer"] / 12.0

    l150 = pd.read_csv(SCAN42 / "results" / "150m/layers.csv")
    l150 = l150[l150["split"] == "joint"].copy()
    l150["rel_depth"] = l150["layer"] / 30.0

    comp3d = pd.read_csv(SOURCE / "layer_3d_components.csv")
    comp3d = comp3d[comp3d["mode"] == "all_21_pairs_primary"].copy()

    dd = pd.read_csv(SOURCE / "dual_depth_model_eval.csv").set_index("model")

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.4), dpi=300)
    plt.subplots_adjust(left=0.07, right=0.97, top=0.94, bottom=0.07, wspace=0.25, hspace=0.32)

    # ==================== Panel a: 42-Layer Joint Macro AP ====================
    ax = axes[0, 0]
    ax.plot(l35["rel_depth"], l35["macro_ap"], "-o", color=C_35M, lw=1.8, ms=4.5, label="ESM-2 35M Mean (12 layers)")
    ax.plot(l150["rel_depth"], l150["macro_ap"], "-s", color=C_150M, lw=1.6, ms=3.5, label="ESM-2 150M Mean (30 layers)")
    ax.axhline(0.4274, color=C_GREY, ls="--", lw=1.0, label="Family LR baseline (0.427)")

    # Key annotations
    r150_10 = l150[l150["layer"] == 10].iloc[0]
    r150_30 = l150[l150["layer"] == 30].iloc[0]
    r35_7 = l35[l35["layer"] == 7].iloc[0]
    r35_11 = l35[l35["layer"] == 11].iloc[0]
    r35_12 = l35[l35["layer"] == 12].iloc[0]

    ax.annotate("150M L10\n(0.489)", xy=(r150_10["rel_depth"], r150_10["macro_ap"]),
                xytext=(0.14, 0.495), fontsize=7.5, color=C_150M, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_150M, lw=0.8))
    ax.annotate("35M L7\n(0.470)", xy=(r35_7["rel_depth"], r35_7["macro_ap"]),
                xytext=(0.45, 0.355), fontsize=7.5, color=C_35M, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_35M, lw=0.8))
    ax.annotate("35M L11 (0.476)", xy=(r35_11["rel_depth"], r35_11["macro_ap"]),
                xytext=(0.64, 0.505), fontsize=7.4, color=C_35M,
                arrowprops=dict(arrowstyle="->", color=C_35M, lw=0.8))
    ax.annotate("150M L30\ncollapse\n(0.395)", xy=(r150_30["rel_depth"], r150_30["macro_ap"]),
                xytext=(0.74, 0.305), fontsize=7.4, color=C_150M, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_150M, lw=0.8))

    ax.set_xlabel("Relative transformer depth (layer / total layers)")
    ax.set_ylabel("Joint-split Macro AP (421 PULs, 13 classes)")
    ax.set_title("a   42-layer scan: Macro AP peaks at mid-depth, collapses at final layer", loc="left", fontweight="bold", pad=8)
    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(0.17, 0.535)
    ax.grid(axis="y", ls=":", alpha=0.4)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor="#CCCCCC")

    # ==================== Panel b: 42-Layer Strict Exact-Subfamily Twins (/80) ====================
    ax = axes[0, 1]
    ax.plot(l35["rel_depth"], l35["exact_wins"], "-o", color=C_35M, lw=1.8, ms=4.5, label="ESM-2 35M Mean (L12 = 62/80)")
    ax.plot(l150["rel_depth"], l150["exact_wins"], "-s", color=C_150M, lw=1.6, ms=3.5, label="ESM-2 150M Mean (L30 = 65/80)")
    ax.axhline(55, color=C_GREY, ls="--", lw=1.0, label="AA 3-mer baseline (55/80)")

    ax.annotate("150M L30\n(65/80)", xy=(1.0, 65), xytext=(0.76, 66.5), fontsize=7.5, color=C_150M, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_150M, lw=0.8))
    ax.annotate("35M L12 (62/80)", xy=(1.0, 62), xytext=(0.66, 63.0), fontsize=7.4, color=C_35M, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_35M, lw=0.8))
    ax.annotate("L29 dip (51/80)", xy=(29/30, 51), xytext=(0.68, 41.0), fontsize=7.4, color=C_150M,
                arrowprops=dict(arrowstyle="->", color=C_150M, lw=0.8))
    ax.annotate("35M L7\n(61/80)", xy=(7/12, 61), xytext=(0.40, 64.5), fontsize=7.4, color=C_35M,
                arrowprops=dict(arrowstyle="->", color=C_35M, lw=0.8))

    ax.set_xlabel("Relative transformer depth (layer / total layers)")
    ax.set_ylabel("Strict exact-subfamily twin wins (out of 80)")
    ax.set_title("b   Opposite trend: strict twin resolution peaks at final layer", loc="left", fontweight="bold", pad=8)
    ax.set_xlim(0.0, 1.06)
    ax.set_ylim(36, 70.5)
    ax.grid(axis="y", ls=":", alpha=0.4)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor="#CCCCCC")

    # ==================== Panel c: 3D Layer-Wise Spatial Drift (Final -> Mid) ====================
    ax = axes[1, 0]
    ax.axhspan(15, 20.5, color="#FDE8E8", alpha=0.65, zorder=0)
    ax.axhspan(-0.5, 5, color="#E3F2FD", alpha=0.65, zorder=0)
    ax.axhline(15, color="#B22222", ls="--", lw=0.9, alpha=0.8)
    ax.axhline(5, color="#004D7A", ls="--", lw=0.9, alpha=0.8)
    ax.axhline(10, color=C_GREY, ls=":", lw=0.8, alpha=0.6)

    groups_spec = [
        ("35M MIL\nL12 → L7\n(6/6 up, P=0.031)", "35m", "mil_35m", 12, 7, 0.0, C_MIL),
        ("35M Mean\nL12 → L7\n(5/6 up, 0 down)", "35m", "mean_35m", 12, 7, 1.35, C_35M),
        ("150M Mean\nL30 → L10\n(4/6 up)", "150m", "mean_150m", 30, 10, 2.70, C_150M),
    ]
    comps_order = ["Comp_1", "Comp_2", "Comp_3", "Comp_4", "Comp_5", "Comp_6"]
    comp_markers = {"Comp_1": "o", "Comp_2": "s", "Comp_3": "^", "Comp_4": "D", "Comp_5": "v", "Comp_6": "P"}

    x_ticks, x_labels = [], []
    for title_lbl, sc, mod, l_fin, l_mid, x0, col in groups_spec:
        sub_f = comp3d[(comp3d["scale"] == sc) & (comp3d["model"] == mod) & (comp3d["layer"] == l_fin)].set_index("component")
        sub_m = comp3d[(comp3d["scale"] == sc) & (comp3d["model"] == mod) & (comp3d["layer"] == l_mid)].set_index("component")
        x_f, x_m = x0, x0 + 0.72
        x_ticks.extend([x_f, x_m])
        x_labels.extend([f"L{l_fin}", f"L{l_mid}"])
        for c in comps_order:
            yf = float(sub_f.loc[c, "k_wins_of_20"])
            ym = float(sub_m.loc[c, "k_wins_of_20"])
            ax.plot([x_f, x_m], [yf, ym], color=col, alpha=0.55, lw=1.2, zorder=2)
            ax.scatter([x_f], [yf], color="white", edgecolor=col, marker=comp_markers[c], s=38, lw=1.2, zorder=3)
            ax.scatter([x_m], [ym], color=col, edgecolor=C_DARK, marker=comp_markers[c], s=42, lw=0.6, zorder=4)
        # Median thick bar
        med_f = float(sub_f["k_wins_of_20"].median())
        med_m = float(sub_m["k_wins_of_20"].median())
        ax.plot([x_f, x_m], [med_f, med_m], color=C_DARK, lw=2.4, zorder=5)
        ax.scatter([x_f, x_m], [med_f, med_m], color=C_DARK, s=26, zorder=6)
        ax.text((x_f + x_m) / 2, 21.1, title_lbl, ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=col)

    ax.text(3.56, 17.7, "Pocket ≥15", ha="right", va="center", fontsize=7.2, color="#8E1622")
    ax.text(-0.28, 2.3, "Distal ≤5", ha="left", va="center", fontsize=7.2, color="#004D7A")
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels)
    ax.set_xlim(-0.35, 3.65)
    ax.set_ylim(-3.6, 25.0)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_ylabel("Component mean pocket rank k / 20\n(21 prospective pairs, 6 components)")
    ax.set_title("c   3D spatial drift: mid-depth aligns with ≤12 Å active pockets", loc="left", fontweight="bold", pad=8)

    handles = [plt.Line2D([0], [0], marker=comp_markers[c], color="w", markerfacecolor="#555555", markersize=5, label=c.replace("_", " ")) for c in comps_order]
    handles.append(plt.Line2D([0], [0], color=C_DARK, lw=2.2, label="Median"))
    ax.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(0.50, 0.005), frameon=True, framealpha=0.92, fontsize=6.7, handletextpad=0.3, columnspacing=0.6)

    # ==================== Panel d: Dual-Depth Pareto Frontier Breakout ====================
    ax = axes[1, 1]
    pts = [
        ("35M Mean L12 (paper)", "35M L12 Mean", C_GREY, "o", (0.400, 62.8), "left"),
        ("35M Mean L7", "35M L7 Mean", C_35M, "o", (0.422, 58.6), "left"),
        ("35M Mean L11", "35M L11 Mean", C_35M, "v", (0.456, 51.3), "left"),
        ("150M Mean L30 (paper)", "150M L30 Mean", C_150M, "s", (0.402, 65.0), "left"),
        ("150M Mean L10", "150M L10 Mean", C_150M, "^", (0.478, 63.1), "center"),
        ("35M Fam+MIL L12 (paper)", "Paper Best:\nFam+MIL L12", C_DARK, "D", (0.512, 51.8), "left"),
        ("35M Dual-Depth MIL (L7+L12)", "Seq-only Dual MIL\n(L7+L12, no Family)", C_MIL, "P", (0.436, 66.8), "left"),
        ("Fam + 35M Dual MIL (Nested+L12)", "Fam + Dual MIL\n(Nested+L12, leak-free)", C_DUAL, "*", (0.455, 57.2), "left"),
        ("Fam + 35M Dual MIL (L7+L12)", "Fam + Dual MIL\n(L7+L12: 0.543, 65/80)", "#B2182B", "*", (0.502, 67.3), "left"),
    ]

    for key, lbl, col, mk, xy_txt, ha in pts:
        row = dd.loc[key]
        x_ap = float(row["joint_AP"])
        y_tw = int(str(row["sub80"]).split("/")[0])
        sz = 140 if mk == "*" else (70 if mk in ("D", "P") else 48)
        ax.scatter([x_ap], [y_tw], color=col, marker=mk, s=sz, edgecolor="white" if mk != "*" else C_DARK, lw=0.7, zorder=5)
        dist = abs(xy_txt[0] - x_ap) + abs(xy_txt[1] - y_tw) * 0.01
        ax.annotate(lbl, xy=(x_ap, y_tw), xytext=xy_txt, textcoords="data", ha=ha, va="center",
                    fontsize=7.0, color=col, fontweight="bold" if mk in ("*", "D", "P") else "normal",
                    arrowprops=dict(arrowstyle="->", color=col, lw=0.7, alpha=0.8, shrinkA=2, shrinkB=4) if dist > 0.015 else None)

    # Arrow showing shift from Paper Best -> Dual-Depth
    x0, y0 = float(dd.loc["35M Fam+MIL L12 (paper)", "joint_AP"]), 55
    x1, y1 = float(dd.loc["Fam + 35M Dual MIL (L7+L12)", "joint_AP"]), 65
    ax.annotate("", xy=(x1 - 0.001, y1 - 0.55), xytext=(x0 + 0.001, y0 + 0.55),
                arrowprops=dict(arrowstyle="->", color="#B2182B", lw=1.6, ls="--"))

    ax.set_xlabel("Joint-split Macro AP (421 PULs, 13 classes)")
    ax.set_ylabel("Strict exact-subfamily twin wins (out of 80)")
    ax.set_title("d   Dual-Depth (Mid + Final) breaks single-layer Pareto trade-off", loc="left", fontweight="bold", pad=8)
    ax.set_xlim(0.385, 0.568)
    ax.set_ylim(50.5, 69.5)
    ax.grid(ls=":", alpha=0.4)

    out_png = SCRATCH / "figS3_layer_drift_dual_depth.png"
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(out_png)


if __name__ == "__main__":
    main()
