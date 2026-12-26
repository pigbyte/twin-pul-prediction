"""Generate publication-grade figures for P0-1, P0-2, and P0-3 (300 DPI, Nature/ICLR style)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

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
GREEN = "#1B7837"


def make_fig_p0_1():
    p66 = pd.read_csv(ROOT / "p0_1/all_66_layer_pairs_35m.csv")
    con = pd.read_csv(ROOT / "p0_1/p0_1_paired_contrasts.csv")
    sum_df = pd.read_csv(ROOT / "p0_1/p0_1_controls_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(17.4, 5.0), gridspec_kw={"width_ratios": [1.18, 1.25, 1.08]}, constrained_layout=True)

    # --- Panel A: 12x12 Heatmap (Joint Fam AP) ---
    ax = axes[0]
    mat = np.full((12, 12), np.nan)
    for r in p66.itertuples(index=False):
        i, j = int(r.L_a) - 1, int(r.L_b) - 1
        mat[i, j] = r.joint_fam_AP
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.46, vmax=0.545, aspect="equal", origin="upper")
    ax.set_xticks(range(12)); ax.set_xticklabels([f"L{k}" for k in range(1, 13)], rotation=45, ha="right")
    ax.set_yticks(range(12)); ax.set_yticklabels([f"L{k}" for k in range(1, 13)])
    ax.set_xlabel("Layer j (diagonal = Single-Layer MIL)")
    ax.set_ylabel("Layer i")
    ax.set_title("a  66 Layer Pairs + 12 Singles (Fam + Seq AP)", loc="left", pad=8)
    rect = patches.Rectangle((11 - 0.5, 6 - 0.5), 1, 1, linewidth=2.0, edgecolor=ORANGE, facecolor="none", zorder=5)
    ax.add_patch(rect)
    ax.text(11, 6, ".543", ha="center", va="center", color="white", fontsize=6.5, fontweight="bold")
    zone = patches.Rectangle((10 - 0.5, 5 - 0.5), 2, 5, linewidth=1.3, linestyle="--", edgecolor=RED, facecolor="none", zorder=4)
    ax.add_patch(zone)
    ax.annotate("Cross-depth ridge\n(L6–L10 × L11–L12)", xy=(9.5, 8.2), xytext=(3.8, 9.6),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.1), color=RED, fontsize=7.2, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=RED, lw=0.8, alpha=0.95))
    cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
    cbar.set_label("Joint Macro AP", fontsize=7.8)
    ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)

    # --- Panel B: Paired Bootstrap Delta AP Forest Plot ---
    ax = axes[1]
    sel_labels = [
        ("Fam + Dual MIL L7+L12", "Fam + Single L12 MIL", "vs Single L12 MIL"),
        ("Fam + Dual MIL L7+L12", "Fam + Single L7 MIL", "vs Single L7 MIL"),
        ("Fam + Dual MIL L7+L12", "Fam + Single L11 MIL", "vs Single L11 MIL"),
        ("Fam + Dual MIL L7+L12", "Fam + Adjacent MIL L6+L7", "vs Adjacent L6+L7"),
        ("Fam + Dual MIL L7+L12", "Fam + Adjacent MIL L11+L12", "vs Adjacent L11+L12"),
        ("Fam + Dual MIL L7+L12", "Fam + Same-Layer L7 Bag-2 (80% grp)", "vs L7 Same-Layer Bag-2"),
        ("Fam + Dual MIL L7+L12", "Fam + Same-Layer L12 Bag-2 (80% grp)", "vs L12 Same-Layer Bag-2"),
        ("Fam + Dual MIL L7+L12", "Fam + Same-Layer L12 Reg-Div (C=0.5+2)", "vs L12 Reg-Div (C=0.5+2)"),
        ("Fam + Dual MIL L7+L12", "Fam + All-12 MIL Prob Avg", "vs All-12 Prob Avg"),
        ("Fam + Dual MIL L7+L12", "Fam + Concat [L7; L12] -> MIL (C=1)", "vs Concat [L7; L12]"),
        ("Fam + Nested Mid+L12 MIL", "Fam + Nested Single MIL", "Nested Mid+L12 vs Single"),
    ]
    pts, los, his, cols, ylabs = [], [], [], [], []
    for ma, mb, lbl in sel_labels:
        row = con[(con["model_A"] == ma) & (con["model_B"] == mb)].iloc[0]
        ci = [float(x) for x in row["joint_CI95"].strip("[]").split(",")]
        pts.append(float(row["joint_dAP"])); los.append(ci[0]); his.append(ci[1])
        cols.append(GREEN if bool(row["joint_excl0"]) else SLATE)
        ylabs.append(lbl)
    y_pos = np.arange(len(ylabs))[::-1]
    ax.axvline(0.0, color="#334155", lw=1.0, ls="--", zorder=1)
    for y, p, lo, hi, c in zip(y_pos, pts, los, his, cols):
        ax.plot([lo, hi], [y, y], color=c, lw=2.2, zorder=2)
        ax.scatter([p], [y], color=c, s=36, zorder=3)
        ax.text(hi + 0.0025, y, f"{p:+.3f}", va="center", ha="left", fontsize=7.2, color=c, fontweight="bold" if c == GREEN else "normal")
    ax.set_yticks(y_pos); ax.set_yticklabels(ylabs)
    ax.set_xlim(-0.040, 0.068)
    ax.set_xlabel("Paired Joint Macro ΔAP (95% group-bootstrap CI)")
    ax.set_title("b  Fam + Dual L7+L12 vs Fair Controls", loc="left", pad=8)
    ax.grid(axis="x", alpha=0.25)

    # --- Panel C: AP vs Strict Twins Pareto Frontier ---
    ax = axes[2]
    sing = p66[p66["is_single"]]
    pairs = p66[~p66["is_single"]]
    ax.scatter(pairs["joint_fam_AP"], pairs["joint_fam_twins80"], c="#CBD5E1", s=26, alpha=0.85, label="Other 66 pairs", zorder=2)
    adj = pairs[pairs["is_adjacent"]]
    ax.scatter(adj["joint_fam_AP"], adj["joint_fam_twins80"], c=TEAL, s=34, marker="s", alpha=0.85, label="Adjacent pairs (11)", zorder=3)
    ax.scatter(sing["joint_fam_AP"], sing["joint_fam_twins80"], c=NAVY, s=38, marker="^", label="Single layers (12)", zorder=4)
    for bname in ["Fam + Same-Layer L7 Bag-2 (80% grp)", "Fam + Same-Layer L12 Bag-2 (80% grp)"]:
        rb = sum_df[sum_df["model"] == bname].iloc[0]
        ax.scatter([rb["joint_AP"]], [rb["twins_sub80_int"]], c="#7C3AED", s=46, marker="D", zorder=5,
                   label="Same-layer Bag-2" if "L7" in bname else None)
    pf_x = [0.51626, 0.54301]; pf_y = [68, 65]
    ax.plot(pf_x, pf_y, color=ORANGE, lw=1.8, ls="--", zorder=5, label="Pareto frontier")
    ax.scatter(pf_x, pf_y, color=ORANGE, edgecolor="black", lw=0.8, s=78, zorder=6)
    ax.annotate("L7+L12\n(0.543, 65/80)", xy=(0.54301, 65), xytext=(0.524, 60.0),
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.0), fontsize=7.4, fontweight="bold", color=ORANGE)
    ax.annotate("Single L7\n(0.516, 68/80)", xy=(0.51626, 68), xytext=(0.483, 66.8),
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0), fontsize=7.4, fontweight="bold", color=NAVY)
    ax.annotate("Single L12\n(0.522, 55/80)", xy=(0.52248, 55), xytext=(0.484, 51.3),
                arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.9), fontsize=7.1, color=SLATE)
    ax.set_xlabel("Joint Macro AP (Family + Seq)")
    ax.set_ylabel("Exact-Subfamily Twin Wins (/80)")
    ax.set_title("c  AP–Twin Pareto Frontier (All 78 Configs)", loc="left", pad=8)
    ax.set_xlim(0.478, 0.552); ax.set_ylim(43, 71)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25)

    out_p = FIG_DIR / "fig_p0_1_dual_depth_controls.png"
    fig.savefig(out_p)
    plt.close(fig)
    print("Saved", out_p)


def make_fig_p0_2():
    lp = pd.read_csv(ROOT / "p0_2/p0_2_layer_profiles_12.csv")
    c66 = pd.read_csv(ROOT / "p0_2/p0_2_66pairs_complementarity.csv")
    sel = pd.read_csv(ROOT / "p0_2/p0_2_selection_rules.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), gridspec_kw={"width_ratios": [1.15, 1.15, 1.05]}, constrained_layout=True)

    # --- Panel A: All 12 Layers 3D Pocket Rank + MIL AP ---
    ax = axes[0]
    L = lp["layer"].values
    ax.axvspan(5.6, 10.4, color="#FEF3C7", alpha=0.6)
    ax.axvspan(10.6, 12.4, color="#E0F2FE", alpha=0.65)
    l1, = ax.plot(L, lp["mil_3d_med_k"], "-o", color=ORANGE, lw=2.2, ms=5.5, label="3D Pocket Rank (MIL med k/20)")
    ax.axhline(10.0, color=ORANGE, lw=0.9, ls=":", alpha=0.7)
    ax.text(8.0, 17.5, "Pocket plateau\n(L6–L10)", ha="center", va="top", fontsize=7.2, color="#9A3412", fontweight="bold")
    ax.text(11.5, 17.5, "Scaffold\n(L11–12)", ha="center", va="top", fontsize=7.0, color=NAVY, fontweight="bold")
    ax.set_xlabel("ESM-2 35M Transformer Layer")
    ax.set_ylabel("3D Active-Pocket Rank (median k / 20)", color=ORANGE)
    ax.tick_params(axis="y", labelcolor=ORANGE)
    ax.set_xticks(range(1, 13)); ax.set_ylim(4, 18.5)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2, = ax2.plot(L, lp["mil_AP"], "--s", color=NAVY, lw=1.8, ms=4.5, label="Single-Layer MIL Joint AP")
    ax2.set_ylabel("Single-Layer MIL Joint Macro AP", color=NAVY)
    ax2.tick_params(axis="y", labelcolor=NAVY)
    ax2.set_ylim(0.18, 0.56)
    ax.set_title("a  All-12-Layer 3D Pocket vs AP Trajectory", loc="left", pad=8)
    ax.legend(handles=[l1, l2], loc="lower right", frameon=True, framealpha=0.92)

    # --- Panel B: Spatial Divergence |Delta dpp| vs Fam AP (L5-L12 competent layers) ---
    ax = axes[1]
    c28 = c66[(c66["L_a"] >= 5) & (c66["L_b"] >= 5)].copy()
    cross = c28["L_a"].between(6, 10) & c28["L_b"].isin([11, 12])
    ax.scatter(c28.loc[~cross, "spatial_diff_dpp"], c28.loc[~cross, "fam_AP"], c=SLATE, s=36, alpha=0.75, label="Within-regime pairs (n=18)")
    ax.scatter(c28.loc[cross, "spatial_diff_dpp"], c28.loc[cross, "fam_AP"], c=ORANGE, edgecolor="black", lw=0.6, s=58, label="Cross-regime L6–10 × L11–12 (n=10)")
    m, b = np.polyfit(c28["spatial_diff_dpp"], c28["fam_AP"], 1)
    xs = np.linspace(0, c28["spatial_diff_dpp"].max() + 2, 50)
    ax.plot(xs, m * xs + b, color=NAVY, lw=1.4, ls="--")
    for la, lb, dx, dy in [(7, 12, -14, -0.001), (8, 12, -16, -0.003), (10, 12, 4.5, 0.0025), (11, 12, 5, 0.002)]:
        r = c28[(c28["L_a"] == la) & (c28["L_b"] == lb)].iloc[0]
        ax.annotate(f"L{la}+L{lb}", xy=(r["spatial_diff_dpp"], r["fam_AP"]),
                    xytext=(r["spatial_diff_dpp"] + dx, r["fam_AP"] + dy),
                    arrowprops=dict(arrowstyle="->", color="#475569", lw=0.7),
                    fontsize=7.3, fontweight="bold" if la == 7 else "normal")
    ax.set_ylim(0.500, 0.5475)
    ax.set_xlim(-3, 73)
    ax.text(0.03, 0.96, "Exploratory L5–L12 (n=28):\nSpearman r = +0.649\nLayer-perm P = 0.0005\n(Depth gap r = +0.174, P = 0.38)",
            transform=ax.transAxes, va="top", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=NAVY, lw=0.8, alpha=0.92))
    ax.set_xlabel("3D Spatial Sensitivity Divergence |Δpp(i) − Δpp(j)|")
    ax.set_ylabel("Paired Fusion Joint Macro AP (Fam + Seq)")
    ax.set_title("b  Spatial Divergence Predicts Fusion AP (L5–L12)", loc="left", pad=8)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25)

    # --- Panel C: Outer-fold comparisons, including the original Rule C diagnostic ---
    ax = axes[2]
    rA = sel[sel["selection_rule"].str.contains("RuleA")].iloc[0]
    rB = sel[sel["selection_rule"].str.contains("RuleB")].iloc[0]
    rC = sel[sel["selection_rule"].str.contains("RuleC")].iloc[0]
    names = ["Single L12\n(Baseline)", "Rule B\n(AP−ErrCorr)", "Rule A\n(Inner AP)", "Rule C\n(original)", "Fixed\nL7+L12*"]
    fam_aps = [0.5225, float(rB["fam_joint_AP"]), float(rA["fam_joint_AP"]), float(rC["fam_joint_AP"]), 0.5430]
    twins = [55, int(rB["fam_twins80"]), int(rA["fam_twins80"]), int(rC["fam_twins80"]), 65]
    x = np.arange(len(names))
    bar_cols = [SLATE, RED, NAVY, TEAL, ORANGE]
    ax.bar(x, fam_aps, width=0.56, color=bar_cols, alpha=0.88, edgecolor="black", lw=0.6)
    for xi, ap, tw in zip(x, fam_aps, twins):
        ax.text(xi, ap + 0.0022, f"{ap:.3f}\n({tw}/80)", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=7.4)
    ax.set_ylim(0.47, 0.568)
    ax.set_ylabel("Joint Macro AP (Family + Seq)")
    ax.set_xlabel("*L7+L12 fixed ref; Rules A–C strictly outer-train only", fontsize=7.0, color="#475569")
    ax.set_title("c  Outer-fold comparison (C reuses 3D heads)", loc="left", pad=8)
    ax.grid(axis="y", alpha=0.25)

    out_p = FIG_DIR / "fig_p0_2_mechanism_12layers.png"
    fig.savefig(out_p)
    plt.close(fig)
    print("Saved", out_p)


def make_fig_p0_3():
    vdf = pd.read_csv(ROOT / "p0_3/p0_3_layernorm_variants.csv")
    sdf = pd.read_csv(ROOT / "p0_3/p0_3_layernorm_3d_shifts.csv")
    fdf = pd.read_csv(ROOT / "p0_3/p0_3_layernorm_dual_fusion.csv")

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 4.9), gridspec_kw={"width_ratios": [1.12, 1.18, 1.15]}, constrained_layout=True)

    # --- Panel A: Spectral Effective Rank & AP across L7, L11, L12_preLN, L12_postLN ---
    ax = axes[0]
    order = ["L7_raw", "L11_raw", "L12_preLN", "L12_postLN"]
    lbls = ["L7\n(raw)", "L11\n(raw)", "L12\n(pre-LN)", "L12\n(post-LN)"]
    sub = vdf.set_index("variant").loc[order]
    x = np.arange(len(order))
    ax.bar(x, sub["eff_rank"].values, width=0.50, color=[TEAL, NAVY, RED, SLATE], alpha=0.85, edgecolor="black", lw=0.6)
    for xi, r_val in zip(x, sub["eff_rank"].values):
        ax.text(xi, r_val + 0.8, f"{r_val:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls)
    ax.set_ylabel("Spectral Effective Rank (exp H)")
    ax.set_ylim(0, 39)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l1, = ax2.plot(x, sub["joint_mean_AP"].values, "-o", color=ORANGE, lw=2.0, ms=6, label="Mean LR Joint AP")
    l2, = ax2.plot(x, sub["joint_mil_AP"].values, "--^", color="#0F172A", lw=1.8, ms=5.5, label="Protein-MIL Joint AP")
    ax2.set_ylabel("Joint Macro AP")
    ax2.set_ylim(0.38, 0.54)
    ax.annotate("−38% rank drop\nBEFORE LN", xy=(2, 19.24), xytext=(1.1, 11.2),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.2), fontsize=7.3, fontweight="bold", color=RED, ha="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RED, lw=0.7, alpha=0.9))
    ax.set_title("a  Final-Block Compression Precedes LayerNorm", loc="left", pad=8)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92)

    # --- Panel B: 3D Shift Invariance across Normalization Controls (MIL) ---
    ax = axes[1]
    vmap = vdf.set_index("variant")["3d_mil_med_k"].to_dict()
    pair_specs = [
        ("Original (L7_raw vs L12_postLN)", "L7_raw", "L12_postLN", "Original\n(L7 raw vs L12 postLN)"),
        ("Both Pre-LN (L7_raw vs L12_preLN)", "L7_raw", "L12_preLN", "Both Pre-LN\n(L7 raw vs L12 preLN)"),
        ("Both Unit-LN (L7_unitLN vs L12_unitLN)", "L7_unitLN", "L12_unitLN", "Both Unit-LN\n(L7 unit vs L12 unit)"),
        ("Both ESM-LN (L7_esmLN vs L12_postLN)", "L7_esmLN", "L12_postLN", "Both ESM-LN\n(L7 esmLN vs L12 postLN)"),
        ("Pure LN Effect on L12 (L12_preLN vs L12_postLN)", "L12_preLN", "L12_postLN", "Pure LN on L12\n(L12 pre vs postLN)"),
    ]
    y = np.arange(len(pair_specs))[::-1]
    for yi, (cname, va, vb, slbl) in zip(y, pair_specs):
        row = sdf[(sdf["contrast"] == cname) & (sdf["model"] == "mil")].iloc[0]
        ka, kb = vmap[va], vmap[vb]
        sig = float(row["exact_sign_P"]) < 0.05
        c_line = ORANGE if sig else SLATE
        ax.plot([kb, ka], [yi, yi], color=c_line, lw=2.6, zorder=2)
        ax.scatter([kb], [yi], color=NAVY, s=48, zorder=3, label="Layer B (L12)" if yi == y[0] else None)
        ax.scatter([ka], [yi], color=ORANGE, s=54, zorder=4, label="Layer A (L7 / preLN)" if yi == y[0] else None)
        p_txt = f"{int(row['n_up'])}/6 up, P={row['exact_sign_P']:.4f}" if sig else f"{int(row['n_up'])}/6 up, NS"
        ax.text(max(ka, kb) + 0.5, yi, p_txt, va="center", fontsize=7.1,
                color=ORANGE if sig else SLATE, fontweight="bold" if sig else "normal")
    ax.axvline(10.0, color="#94A3B8", lw=0.9, ls=":")
    ax.set_yticks(y); ax.set_yticklabels([x[3] for x in pair_specs], fontsize=7.4)
    ax.set_xlim(5.5, 22.8)
    ax.set_xlabel("3D Active-Pocket Rank (median k / 20, MIL)")
    ax.set_title("b  3D Pocket Shift Survives All LN Controls", loc="left", pad=8)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(axis="x", alpha=0.25)

    # --- Panel C: Dual-Depth Gain across LN Controls vs LN-Only Ensemble ---
    ax = axes[2]
    f_names = [
        "Original\n(L7_raw + L12_postLN)",
        "Both Pre-LN\n(L7_raw + L12_preLN)",
        "Both Unit-LN\n(L7_unit + L12_unit)",
        "Both ESM-LN\n(L7_esm + L12_postLN)",
        "LN-Only Ensemble\n(L12_pre + L12_post)",
    ]
    y2 = np.arange(len(fdf))[::-1]
    ax.axvline(0.0, color="#334155", lw=1.0, ls="--")
    for yi, row in zip(y2, fdf.itertuples(index=False)):
        ci = [float(v) for v in row.CI95.strip("[]").split(",")]
        c = GREEN if bool(row.excl0) else RED
        ax.plot([ci[0], ci[1]], [yi, yi], color=c, lw=2.3)
        ax.scatter([row.dAP_vs_second_single], [yi], color=c, s=48, zorder=4)
        ax.text(ci[1] + 0.002, yi, f"{row.dAP_vs_second_single:+.4f}\n({int(row.fam_tw80)}/80)", va="center", fontsize=7.1, color=c, fontweight="bold")
    ax.set_yticks(y2); ax.set_yticklabels(f_names[:len(fdf)], fontsize=7.4)
    ax.set_xlim(-0.015, 0.056)
    ax.set_xlabel("Fam + Fusion Joint ΔAP vs Single L12 (95% CI)")
    ax.set_title("c  Dual-Depth Gain vs LN-Only Ensemble", loc="left", pad=8)
    ax.grid(axis="x", alpha=0.25)

    out_p = FIG_DIR / "fig_p0_3_layernorm_spectral.png"
    fig.savefig(out_p)
    plt.close(fig)
    print("Saved", out_p)


if __name__ == "__main__":
    make_fig_p0_1()
    make_fig_p0_2()
    make_fig_p0_3()
