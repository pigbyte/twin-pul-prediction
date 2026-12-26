"""Generate publication-grade Figure D for P0-4 (Covariate Balance, Matched vs Threshold Sensitivity, WT Selection Audit)."""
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
    "legend.fontsize": 7.4,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NAVY = "#1B365D"
TEAL = "#008080"
ORANGE = "#D95F02"
RED = "#C0392B"
SLATE = "#64748B"


def main():
    cb = pd.read_csv(ROOT / "p0_4/p0_4_covariate_balance.csv")
    ss = pd.read_csv(ROOT / "p0_4/p0_4_sensitivity_summary.csv")
    wt = pd.read_csv(ROOT / "p0_4/p0_4_selection_bias_wt_split.csv")

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 4.9), gridspec_kw={"width_ratios": [1.05, 1.25, 1.05]}, constrained_layout=True)

    # --- Panel A: Covariate Balance |SMD| Love Plot (Before vs After Matching) ---
    ax = axes[0]
    pretty = {
        "burial_10a": "10 Å Burial\n(heavy atoms)",
        "ss_E": "β-Strand (ss_E)",
        "ss_H": "α-Helix (ss_H)",
        "plddt": "AFDB pLDDT",
        "local_id": "Local 11-aa\nConservation",
        "blosum62": "BLOSUM62",
        "rel_pos": "Relative Seq.\nPosition",
    }
    cb["abs_rand"] = cb["SMD_pkt_vs_random"].abs()
    cb["abs_match"] = cb["SMD_pkt_vs_matched"].abs()
    cb = cb.sort_values("abs_rand", ascending=True).reset_index(drop=True)
    y = np.arange(len(cb))
    for yi, r in enumerate(cb.itertuples(index=False)):
        ax.plot([r.abs_match, r.abs_rand], [yi, yi], color="#94A3B8", lw=1.6, zorder=1)
    ax.scatter(cb["abs_rand"], y, color=RED, s=52, zorder=3, label="Pocket vs Random >20 Å")
    ax.scatter(cb["abs_match"], y, color=TEAL, s=54, marker="D", zorder=4, label="Pocket vs Matched >20 Å")
    ax.axvline(0.20, color="#334155", lw=0.9, ls="--", label="|SMD| = 0.20 balance target")
    ax.set_yticks(y); ax.set_yticklabels([pretty[c] for c in cb["covariate"]], fontsize=7.6)
    ax.set_xlabel("Absolute Standardized Mean Difference |SMD|")
    ax.set_xlim(-0.05, 2.65)
    ax.annotate("Irreducible core\nburial gap (1.87)", xy=(1.867, 6), xytext=(1.22, 5.15),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.0), fontsize=7.1, color=RED, fontweight="bold")
    ax.set_title("a  Covariate Balance Before vs After Matching", loc="left", pad=8)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(axis="x", alpha=0.25)

    # --- Panel B: Multi-Threshold & Matched Sensitivity (MIL, Robust den>=0.05) ---
    ax = axes[1]
    order = [
        ("Matched_le12_vs_gt20", "Matched >20 Å\n(≤12 Å pocket)"),
        ("Random_le12_vs_gt20", "Random >20 Å\n(≤12 Å pocket)"),
        ("Thr_le8_vs_gt20", "Pocket ≤8 Å\n(vs >20 Å)"),
        ("Thr_le10_vs_gt20", "Pocket ≤10 Å\n(vs >20 Å)"),
        ("Thr_le15_vs_gt20", "Pocket ≤15 Å\n(vs >20 Å)"),
        ("Distal_le12_vs_gt15", "Distal >15 Å\n(≤12 Å pocket)"),
        ("Distal_le12_vs_gt25", "Distal >25 Å\n(n=2 comps)"),
    ]
    sub_r = ss[(ss["model"] == "mil") & (ss["filter"] == "robust_den005")].set_index("suite")
    sub_a = ss[(ss["model"] == "mil") & (ss["filter"] == "all_pairs")].set_index("suite")
    y2 = np.arange(len(order))[::-1]
    for yi, (sk, slbl) in zip(y2, order):
        rr = sub_r.loc[sk]
        ra = sub_a.loc[sk]
        k7, k12 = float(rr["L7_med_k"]), float(rr["L12_med_k"])
        ax.plot([k12, k7], [yi, yi], color=ORANGE, lw=2.5, zorder=2)
        ax.scatter([k12], [yi], color=NAVY, s=48, zorder=3, label="L12 (Final)" if yi == y2[0] else None)
        ax.scatter([k7], [yi], color=ORANGE, s=56, zorder=4, label="L7 (Mid-depth)" if yi == y2[0] else None)
        lbl_t = f"k: {rr['shift_up_dn_k'].split(',')[0]} | raw: {ra['shift_up_dn_raw'].split(',')[0]}"
        ax.text(max(k7, k12) + 0.45, yi, lbl_t, va="center", fontsize=6.9, color="#1E293B", fontweight="bold")
    ax.axvline(10.0, color="#94A3B8", lw=0.9, ls=":")
    ax.set_yticks(y2); ax.set_yticklabels([x[1] for x in order], fontsize=7.5)
    ax.set_xlim(3.5, 23.2)
    ax.set_xlabel("3D Active-Pocket Rank (median k / 20, MIL, |den| ≥ 0.05)")
    ax.set_title("b  L7 vs L12 Shift Across Matched & Threshold Grids", loc="left", pad=8)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(axis="x", alpha=0.25)

    # --- Panel C: Dual Raw Directed Δlogit & WT Selection-Bias Split (Matched >20 A, MIL) ---
    ax = axes[2]
    m_wt = wt[(wt["suite"] == "Matched_le12_vs_gt20") & (wt["model"] == "mil")]
    cats = ["L7\nWT-Correct\n(n=35)", "L7\nWT-Wrong\n(n=2)", "L12\nWT-Correct\n(n=32)", "L12\nWT-Wrong\n(n=5)"]
    vals_k = [
        float(m_wt[(m_wt["layer"] == 7) & (m_wt["wt_correct"] == True)]["median_k_ep"].iloc[0]),
        float(m_wt[(m_wt["layer"] == 7) & (m_wt["wt_correct"] == False)]["median_k_ep"].iloc[0]),
        float(m_wt[(m_wt["layer"] == 12) & (m_wt["wt_correct"] == True)]["median_k_ep"].iloc[0]),
        float(m_wt[(m_wt["layer"] == 12) & (m_wt["wt_correct"] == False)]["median_k_ep"].iloc[0]),
    ]
    vals_raw = [
        float(m_wt[(m_wt["layer"] == 7) & (m_wt["wt_correct"] == True)]["median_raw_diff"].iloc[0]),
        float(m_wt[(m_wt["layer"] == 7) & (m_wt["wt_correct"] == False)]["median_raw_diff"].iloc[0]),
        float(m_wt[(m_wt["layer"] == 12) & (m_wt["wt_correct"] == True)]["median_raw_diff"].iloc[0]),
        float(m_wt[(m_wt["layer"] == 12) & (m_wt["wt_correct"] == False)]["median_raw_diff"].iloc[0]),
    ]
    x3 = np.arange(len(cats))
    bcols = [ORANGE, "#FDBA74", NAVY, "#93C5FD"]
    ax.bar(x3, vals_k, width=0.55, color=bcols, edgecolor="black", lw=0.6, alpha=0.9)
    for xi, vk, vr in zip(x3, vals_k, vals_raw):
        ax.text(xi, vk + 0.55, f"k={vk:.1f}\nΔ={vr:+.2f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax.axhline(10.0, color="#64748B", lw=0.9, ls=":")
    ax.set_xticks(x3); ax.set_xticklabels(cats, fontsize=7.4)
    ax.set_ylim(0, 24.5)
    ax.set_ylabel("Endpoint Median Pocket Rank (k / 20, Matched)")
    ax.set_xlabel("Census: 14/43 twin pairs excluded by WT-correct rule", fontsize=7.0, color="#475569")
    ax.set_title("c  Selection-Bias Audit (Matched MIL, Raw Δlogit)", loc="left", pad=8)
    ax.grid(axis="y", alpha=0.25)

    out_p = FIG_DIR / "fig_p0_4_matched_3d_sensitivity.png"
    fig.savefig(out_p)
    plt.close(fig)
    print("Saved", out_p)


if __name__ == "__main__":
    main()
