"""Generate Supplementary Fig. S2: Exhaustive pre-registered 3D cohort summary."""
from pathlib import Path
from study_paths import ROOT, DATA, SCAN42, SOURCE, SCRATCH, BRAIN, ST, FROZEN_NPZ, YOU

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})


def main():
    comp = pd.read_csv(SOURCE / "prospective_3d_components.csv")
    pairs = pd.read_csv(SOURCE / "prospective_3d_pairs.csv")
    elig = pd.read_csv(SOURCE / "prospective_3d_eligibility_log.csv")

    prosp_c = comp[comp["scope"] == "prospective_only"].copy()
    expl_c = comp[comp["scope"] == "exploratory_only"].copy()
    prosp_p = pairs[pairs["cohort"] == "prospective"].copy()

    elig_map = elig.set_index("pair_key").to_dict("index")

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.8, 10.6), gridspec_kw={"height_ratios": [1.0, 1.85]}
    )

    # Colors & markers (Okabe-Ito colorblind-safe)
    styles = {
        "mean_35m":  dict(label="ESM-2 35M Mean LR",  color="#B2182B", marker="D", s=62, dx=-0.18, zorder=5),
        "mil_35m":   dict(label="ESM-2 35M MIL",      color="#E69F00", marker="s", s=54, dx=0.00,  zorder=4),
        "mean_150m": dict(label="ESM-2 150M Mean LR", color="#004488", marker="o", s=56, dx=0.18,  zorder=4),
    }

    # --- Panel A: Independent Connected Components (Prospective vs Exploratory) ---
    prosp_order = ["Comp_1", "Comp_2", "Comp_3", "Comp_4", "Comp_5", "Comp_6"]
    expl_order  = ["Comp_1", "Comp_6", "Comp_7", "Comp_8"]
    x_positions = [i * 1.05 for i in range(len(prosp_order))] + [len(prosp_order) * 1.05 + 0.65 + j * 1.15 for j in range(len(expl_order))]

    ax1.axhspan(15, 20.5, color="#FCEAE6", alpha=0.8, zorder=0)
    ax1.axhspan(-0.6, 5, color="#E6F2FA", alpha=0.85, zorder=0)
    ax1.axhline(15, color="#B2182B", lw=0.8, ls=":", alpha=0.65)
    ax1.axhline(10, color="#666666", lw=0.9, ls="--", alpha=0.75)
    ax1.axhline(5, color="#0072B2", lw=0.8, ls=":", alpha=0.65)
    divider_x = (x_positions[len(prosp_order) - 1] + x_positions[len(prosp_order)]) / 2.0
    ax1.axvline(divider_x, color="#333333", lw=1.1, ls="-.", alpha=0.7)

    x_labels = []
    for i, cid in enumerate(prosp_order):
        xp = x_positions[i]
        sub = prosp_c[prosp_c["component"] == cid]
        npairs = int(sub["n_pairs"].iloc[0])
        fam = sub["cazy_families"].iloc[0]
        x_labels.append(f"{cid.replace('_', ' ')}\n{fam} ({npairs}p)")
        for m, st in styles.items():
            row = sub[sub["model"] == m]
            if len(row):
                ax1.scatter(xp + st["dx"], row["k_wins_of_20"].iloc[0],
                            c=st["color"], marker=st["marker"], s=st["s"],
                            edgecolors="white", linewidths=0.7, zorder=st["zorder"])

    expl_tag = {"Comp_1": "Pair 2\nGH1", "Comp_6": "Pair 4\nGH1", "Comp_7": "Pair 1*\nGH51", "Comp_8": "Pair 3\nGH51_1"}
    for j, cid in enumerate(expl_order):
        xp = x_positions[len(prosp_order) + j]
        sub = expl_c[expl_c["component"] == cid]
        x_labels.append(f"{cid.replace('_', ' ')}\n{expl_tag[cid]}")
        for m, st in styles.items():
            row = sub[sub["model"] == m]
            if len(row):
                ax1.scatter(xp + st["dx"], row["k_wins_of_20"].iloc[0],
                            c=st["color"], marker=st["marker"], s=st["s"],
                            edgecolors="white", linewidths=0.7, zorder=st["zorder"])

    ax1.set_xticks(x_positions)
    ax1.set_xticklabels(x_labels, fontsize=8.3)
    ax1.set_xlim(-0.6, x_positions[-1] + 0.65)
    ax1.set_ylim(-0.6, 22.8)
    ax1.set_yticks([0, 5, 10, 15, 20])
    ax1.set_ylabel("Mean pocket rank k / 20\n(≤12 Å vs. 20 random >20 Å draws)", fontsize=9.5)
    ax1.set_title("a   Independent connected-component summary: prospective validation (n = 21 pairs) vs. exploratory (n = 4)", loc="left", fontweight="bold", fontsize=10.5, pad=26)

    ax1.text(np.mean(x_positions[:6]), 21.6, "PROSPECTIVE VALIDATION COHORT (6 components)", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#222222")
    ax1.text(np.mean(x_positions[6:]), 21.6, "EXPLORATORY (4 pairs)", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#444444")
    ax1.text(x_positions[-1] + 0.55, 17.5, "Pocket-preferential (k ≥ 15)", ha="right", va="center", fontsize=7.8, color="#8E1622")
    ax1.text(x_positions[-1] + 0.55, 2.5, "Distal-preferential (k ≤ 5)", ha="right", va="center", fontsize=7.8, color="#004D7A")

    handles = [
        plt.Line2D([0], [0], marker=st["marker"], color="none", markerfacecolor=st["color"],
                   markeredgecolor="white", markersize=7.5, label=st["label"])
        for st in styles.values()
    ]
    ax1.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.005), frameon=True,
               facecolor="white", framealpha=0.95, edgecolor="#CCCCCC", fontsize=8.5, ncol=3)

    # --- Panel B: All 21 Eligible Prospective Pairs ---
    prosp_p_sorted = prosp_p[["component", "pair_key", "cazy_family", "n_pocket", "n_far"]].drop_duplicates().sort_values(["component", "pair_key"], ascending=[True, True]).reset_index(drop=True)
    # Put Comp_1 at top -> Comp_6 at bottom (reverse for y-axis)
    prosp_p_sorted = prosp_p_sorted.iloc[::-1].reset_index(drop=True)

    ax2.axvspan(15, 20.6, color="#FCEAE6", alpha=0.8, zorder=0)
    ax2.axvspan(-0.6, 5, color="#E6F2FA", alpha=0.85, zorder=0)
    ax2.axvline(15, color="#B2182B", lw=0.8, ls=":", alpha=0.65)
    ax2.axvline(10, color="#666666", lw=0.9, ls="--", alpha=0.75)
    ax2.axvline(5, color="#0072B2", lw=0.8, ls=":", alpha=0.65)

    y_labels = []
    prev_comp = None
    for yi, row in prosp_p_sorted.iterrows():
        pk = row["pair_key"]
        comp_id = row["component"]
        if prev_comp is not None and comp_id != prev_comp:
            ax2.axhline(yi - 0.5, color="#BBBBBB", lw=0.8, ls="-")
        prev_comp = comp_id

        # Alternate subtle shading by component
        if int(comp_id.split("_")[1]) % 2 == 0:
            ax2.axhspan(yi - 0.48, yi + 0.48, xmin=0, xmax=1, color="#F7F7F7", alpha=0.45, zorder=0)

        ep_info = elig_map[pk]
        plabel = pk.replace("__", "–")
        tag = ""
        if pk in ("PUL0356__PUL0465", "PUL0356__PUL0470"):
            tag = " [same genome]"
        elif pk == "PUL0407__PUL0603":
            tag = " [same genus]"
        y_labels.append(f"{comp_id.replace('_', ' ')} | {plabel} ({row['cazy_family']}, n_pkt={int(row['n_pocket'])}, pLDDT={ep_info['anchor_min_plddt']:.1f}){tag}")

        sub = prosp_p[prosp_p["pair_key"] == pk]
        # Slight vertical offsets so coincident points remain visible
        dy_map = {"mean_35m": 0.16, "mil_35m": 0.0, "mean_150m": -0.16}
        for m, st in styles.items():
            mrow = sub[sub["model"] == m]
            if len(mrow):
                ax2.scatter(mrow["k_wins_of_20"].iloc[0], yi + dy_map[m],
                            c=st["color"], marker=st["marker"], s=st["s"] * 0.86,
                            edgecolors="white", linewidths=0.6, zorder=st["zorder"])

    ax2.set_yticks(range(len(prosp_p_sorted)))
    ax2.set_yticklabels(y_labels, fontsize=8.0)
    ax2.set_ylim(-0.7, 21.4)
    ax2.set_xlim(-0.6, 21.0)
    ax2.set_xticks([0, 5, 10, 15, 20])
    ax2.set_xlabel("Empirical pocket rank k out of 20 size-matched random >20 Å distal draws (reciprocal full-swap % rank)", fontsize=9.5)
    ax2.set_title("b   All 21 eligible prospective twin pairs (grouped by independent connected component; 4/25 Comp 3 pairs lacked AFDB match)", loc="left", fontweight="bold", fontsize=10.5, pad=8)

    # Helpful callouts in open space
    ax2.text(2.5, 20.85, "Distal ≤ 5", ha="center", va="center", fontsize=7.8, color="#004D7A", fontweight="bold")
    ax2.text(17.5, 20.85, "Pocket ≥ 15", ha="center", va="center", fontsize=7.8, color="#8E1622", fontweight="bold")

    fig.tight_layout(h_pad=2.2)
    out_path = SCRATCH / "figS2_exhaustive_3d_cohort.png"
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
