"""Generate Milestone 4 publication figures (multi-saddle, cross-d parity, STDE scaling) & Table 4."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

STYLE_DIR = Path(r"C:/Users/Le Huy Hoang/.gemini/config/skills/scientific-figures-tables/scripts")
if str(STYLE_DIR) not in sys.path:
    sys.path.insert(0, str(STYLE_DIR))

import fig_utils as fu  # noqa: E402
import pub_style  # type: ignore  # noqa: E402


def _apply_nature_rc() -> None:
    """Enforce crisp Nature-grade rcParams: Times New Roman, #000000 text, outward ticks, subtle grids."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.4,
        "text.color": pub_style.BLACK,
        "axes.labelcolor": pub_style.BLACK,
        "axes.edgecolor": pub_style.BLACK,
        "xtick.color": pub_style.BLACK,
        "ytick.color": pub_style.BLACK,
        "axes.titlesize": 7.8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.7,
        "ytick.labelsize": 6.7,
        "legend.fontsize": 6.1,
        "legend.labelcolor": pub_style.BLACK,
        "axes.linewidth": 0.60,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.minor.width": 0.40,
        "ytick.minor.width": 0.40,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.minor.size": 1.4,
        "ytick.minor.size": 1.4,
        "grid.alpha": 0.11,
        "grid.linewidth": 0.35,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _panel_tag(ax: plt.Axes, letter: str, x: float = -0.16, y: float = 1.05) -> None:
    """Place lowercase bold Nature panel tag cleanly above top-left corner."""
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=9.0,
        fontfamily="Times New Roman",
        fontweight="bold",
        color=pub_style.BLACK,
        va="bottom",
        ha="left",
        clip_on=False,
    )


def _kde_2d(pts: np.ndarray, xg: np.ndarray, yg: np.ndarray) -> np.ndarray:
    """2D Gaussian KDE on meshgrid (xg, yg) in pure numpy."""
    p = np.asarray(pts, dtype=float)
    n = len(p)
    if n < 5:
        return np.zeros_like(xg)
    hx = max(0.9 * float(np.std(p[:, 0])) * (n ** (-1.0 / 6.0)), 0.08)
    hy = max(0.9 * float(np.std(p[:, 1])) * (n ** (-1.0 / 6.0)), 0.05)
    dx = (xg[..., None] - p[:, 0]) / hx
    dy = (yg[..., None] - p[:, 1]) / hy
    return np.mean(np.exp(-0.5 * (dx ** 2 + dy ** 2)), axis=-1) / (2.0 * np.pi * hx * hy)


def _make_multisaddle_figure(plot_data: np.lib.npyio.NpzFile, out_dir: Path) -> None:
    """Paper Fig. 9: Hybrid TikZ/PGFPlots competing-saddle diagnostics (a sym delta=0, b asym delta=0.20, c channel split)."""
    import plot_paper_schematics as pps  # noqa: E402

    tex_dir = out_dir.parent / "tex_preview"
    tex_dir.mkdir(parents=True, exist_ok=True)

    xlim = (-1.26, 1.26)
    ylim = (-0.03, 1.04)
    pan_w_in, pan_h_in = 4.15 / 2.54 * 1.5, 4.50 / 2.54 * 1.5
    teal = "#1B4F72"
    terracotta = "#8C3B2B"
    amber = "#555555"

    gx, gy = np.meshgrid(np.linspace(-1.20, 1.20, 72), np.linspace(0.0, 0.74, 54))
    panel_stats: dict[str, dict[str, float]] = {}

    for tag in ("sym", "asym"):
        fig_p = plt.figure(figsize=(pan_w_in, pan_h_in), dpi=600)
        fig_p.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
        ax_p = fig_p.add_axes([0.0, 0.0, 1.0, 1.0])
        ax_p.set_axis_off()
        ax_p.set_xlim(*xlim)
        ax_p.set_ylim(*ylim)

        s_h = plot_data[f"{tag}_s_hist"]
        rp_h = plot_data[f"{tag}_rp_hist"]
        b_th = float(plot_data[f"{tag}_b_th"][0])

        pos_idx, neg_idx = None, None
        n_traj = min(20, s_h.shape[1])
        pos_mask = s_h[-1, :n_traj] >= 0.0
        pos_pct = 100.0 * float(np.mean(pos_mask))
        panel_stats[tag] = {"b_th": b_th, "pos_pct": pos_pct}

        for is_p, c_kde in [(True, teal), (False, terracotta)]:
            cols_sel = np.where(pos_mask == is_p)[0]
            if len(cols_sel) > 0:
                pts = np.column_stack([s_h[::2, cols_sel].ravel(), rp_h[::2, cols_sel].ravel()])
                zz = fu.kde_2d(pts, gx, gy, min_hx=0.08, min_hy=0.05)
                zmax = float(np.max(zz))
                if zmax > 0:
                    ax_p.contourf(gx, gy, zz, levels=[0.30 * zmax, zmax * 1.1], colors=[c_kde], alpha=0.14, zorder=1)
                    ax_p.contour(gx, gy, zz, levels=[0.40 * zmax], colors=[c_kde], linewidths=0.72, linestyles=":", alpha=0.85, zorder=2)

        for j in range(n_traj):
            is_pos = bool(pos_mask[j])
            if is_pos and pos_idx is None:
                pos_idx = j
            elif (not is_pos) and neg_idx is None:
                neg_idx = j
            col = teal if is_pos else terracotta
            ax_p.plot(s_h[:, j], rp_h[:, j], color=col, ls="-", lw=0.55, alpha=0.22, zorder=2)

        for idx_hi, is_pos in [(pos_idx, True), (neg_idx, False)]:
            if idx_hi is None:
                continue
            col = teal if is_pos else terracotta
            fu.plot_halo_curve(
                ax_p, s_h[:, idx_hi], rp_h[:, idx_hi],
                color=col, ls="-", lw=1.75, zorder=5, halo=True, halo_extra=1.20, alpha=0.98,
            )

        ax_p.plot([-b_th, -b_th], [-0.03, 1.00], color=fu.BLACK, lw=1.25, ls="--", zorder=3)
        ax_p.plot([b_th, b_th], [-0.03, 1.00], color=fu.BLACK, lw=1.25, ls="--", zorder=3)
        ax_p.scatter([0.0], [0.0], color=fu.BLACK, s=30, edgecolors="white", linewidths=0.60, zorder=6)

        fig_p.savefig(tex_dir / f"fig_m4_p{tag}.png", dpi=600)
        plt.close(fig_p)

    # Panel (c) exact frozen channel-branching data
    deltas = plot_data["chan_delta"]
    u_deltas = np.unique(np.round(deltas, 6))

    def _pts_coords(xs: np.ndarray, ys: np.ndarray) -> str:
        return " ".join(f"({float(x):.4f},{float(y):.4f})" for x, y in zip(xs, ys))

    def _mean_coords(key: str) -> str:
        vals = plot_data[key]
        means = [float(np.mean(vals[np.abs(deltas - ud) < 1e-5])) for ud in u_deltas]
        return _pts_coords(u_deltas, np.array(means))

    mae_sus = float(np.mean(np.abs(plot_data["chan_pos_is_70_30"] - plot_data["chan_pos_sus"])))
    sym_b = panel_stats["sym"]["b_th"]
    asym_b = panel_stats["asym"]["b_th"]
    sym_p = panel_stats["sym"]["pos_pct"]
    asym_p = panel_stats["asym"]["pos_pct"]
    sym_split_x = -0.58 + 1.16 * (sym_p / 100.0)
    asym_split_x = -0.58 + 1.16 * (asym_p / 100.0)

    # Zero-rollout LD-PI-DeepONet-CR branching curve (3-seed mean from rev_b5_multichannel.json)
    cr_coords = ""
    b5_path = out_dir.parent / "rev_b5_multichannel.json"
    if b5_path.exists():
        b5_data = json.loads(b5_path.read_text(encoding="utf-8"))
        cr_seeds = b5_data.get("b4_cr_orig_seeds", [])
        if cr_seeds:
            d_vals = [float(r["delta"]) for r in cr_seeds[0]["rows"]]
            g_means = [float(np.mean([s["rows"][i]["gamma_pos_modeA"] for s in cr_seeds])) for i in range(len(d_vals))]
            cr_coords = _pts_coords(np.array(d_vals), np.array(g_means))

    cr_plot_cmd = (
        rf"\addplot[mblue,solid,line width=1.18pt,mark=diamond*,mark size=1.55pt,mark options={{solid,fill=white}}] coordinates {{{cr_coords}}};"
        "\n" + r"\addlegendentry{LD-CR (Mode~A)}"
        if cr_coords else ""
    )

    body = r"""
\definecolor{mrose}{HTML}{555555}
\begin{document}
\begin{tikzpicture}
\useasboundingbox (0,0) rectangle (16.51cm,6.62cm);

\node[head] at (0.20cm,6.24cm) {(a) Symmetric slab ($\delta = 0$)};
\node[head] at (5.76cm,6.24cm) {(b) Asymmetric slab ($\delta = 0.20$)};
\node[head] at (10.30cm,6.24cm) {(c) Channel branching ratio};

% Panel (a): Symmetric multi-saddle corridors
\begin{axis}[
  mresult,
  ymajorgrids=false,xmajorgrids=false,
  at={(1.32cm,1.10cm)},width=3.98cm,height=4.48cm,
  xmin=-1.26,xmax=1.26,ymin=-0.03,ymax=1.04,
  xtick={-1,0,1},
  ytick={0.0,0.2,0.4,0.6,0.8,1.0},
  yticklabels={0.0,0.2,0.4,0.6,0.8,1.0},
  xlabel={Collective mode $s_{\mathrm{col}}(x)$},
  ylabel={Transverse norm $\|x_\perp\|_2$},
  xlabel style={at={(axis description cs:0.5,-0.14)},anchor=north},
  ylabel style={at={(axis description cs:-0.20,0.5)},anchor=south},
  legend style={
    at={(0.50,0.98)},anchor=north,
    draw=none,fill=white,fill opacity=0.90,text opacity=1,
    inner sep=1.2pt,row sep=0.2pt,cells={anchor=west},
    nodes={font=\fontsize{5.9}{6.8}\selectfont},
    legend image post style={scale=0.62},
  },
]
\addplot[forget plot] graphics [xmin=-1.26,xmax=1.26,ymin=-0.03,ymax=1.04] {fig_m4_psym.png};
\addlegendimage{mteal,solid,line width=1.40pt,no marks}
\addlegendentry{$+b_{\mathrm{th}}$ escape}
\addlegendimage{morange,solid,line width=1.40pt,no marks}
\addlegendentry{$-b_{\mathrm{th}}$ escape}

\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      inner sep=1.3pt,font=\fontsize{6.0}{6.9}\selectfont\bfseries,anchor=north west]
  at (axis cs:@SYM_BTH_L@,1.005) {$-b_{\mathrm{th}}$};
\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      inner sep=1.3pt,font=\fontsize{6.0}{6.9}\selectfont\bfseries,anchor=north east]
  at (axis cs:@SYM_BTH_R@,1.005) {$+b_{\mathrm{th}}$};

\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      inner sep=1.4pt,font=\fontsize{5.9}{6.8}\selectfont\bfseries]
  at (axis cs:0.0,0.77) {20-path split: @SYM_POS@\% / @SYM_NEG@\%};
\end{axis}

% Panel (b): Asymmetric multi-saddle corridors
\begin{axis}[
  mresult,
  ymajorgrids=false,xmajorgrids=false,
  at={(5.76cm,1.10cm)},width=3.98cm,height=4.48cm,
  xmin=-1.26,xmax=1.26,ymin=-0.03,ymax=1.04,
  xtick={-1,0,1},
  ytick={0.0,0.2,0.4,0.6,0.8,1.0},
  yticklabels=\empty,
  xlabel={Collective mode $s_{\mathrm{col}}(x)$},
  xlabel style={at={(axis description cs:0.5,-0.14)},anchor=north},
]
\addplot[forget plot] graphics [xmin=-1.26,xmax=1.26,ymin=-0.03,ymax=1.04] {fig_m4_pasym.png};

\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      inner sep=1.3pt,font=\fontsize{6.0}{6.9}\selectfont\bfseries,anchor=north west]
  at (axis cs:@ASYM_BTH_L@,1.005) {$-b_{\mathrm{th}}$};
\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      inner sep=1.3pt,font=\fontsize{6.0}{6.9}\selectfont\bfseries,anchor=north east]
  at (axis cs:@ASYM_BTH_R@,1.005) {$+b_{\mathrm{th}}$};

\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      inner sep=1.4pt,font=\fontsize{5.9}{6.8}\selectfont\bfseries]
  at (axis cs:0.0,0.77) {20-path split: @ASYM_POS@\% / @ASYM_NEG@\%};
\end{axis}

% Panel (c): 100% vector channel branching ratio
\begin{axis}[
  mresult,
  at={(11.34cm,1.10cm)},width=4.80cm,height=4.48cm,
  xmin=-0.015,xmax=0.235,ymin=-0.04,ymax=1.07,
  xtick={0.00,0.05,0.10,0.15,0.20},
  xticklabels={0.00,0.05,0.10,0.15,0.20},
  ytick={0.0,0.2,0.4,0.6,0.8,1.0},
  yticklabels={0.0,0.2,0.4,0.6,0.8,1.0},
  xlabel={Asymmetry bias $\delta$},
  ylabel={$+b_{\mathrm{th}}$ escape fraction},
  xlabel style={at={(axis description cs:0.5,-0.14)},anchor=north},
  ylabel style={at={(axis description cs:-0.16,0.5)},anchor=south},
  legend style={
    at={(0.98,0.04)},anchor=south east,
    draw=none,
    fill=white,fill opacity=0.88,text opacity=1,
    inner sep=1.5pt,row sep=0.2pt,cells={anchor=west},
    nodes={font=\fontsize{5.8}{6.7}\selectfont},
    legend image post style={scale=0.62},
  },
]
\addplot[only marks,mark=*,mark size=1.15pt,black,opacity=0.28,forget plot] coordinates {@SCAT_SUS@};
\addplot[only marks,mark=square*,mark size=1.10pt,mamber,opacity=0.28,forget plot] coordinates {@SCAT_AMS@};
\addplot[only marks,mark=*,mark size=1.15pt,mteal,opacity=0.30,forget plot] coordinates {@SCAT_IS70@};
\addplot[only marks,mark=triangle*,mark size=1.15pt,morange,opacity=0.28,forget plot] coordinates {@SCAT_IS100@};

\draw[mgrey,dotted,line width=0.75pt] (axis cs:-0.015,0.5) -- (axis cs:0.235,0.5);
\node[font=\fontsize{5.9}{6.8}\selectfont,anchor=south west] at (axis cs:0.125,0.515) {0.5 parity};

\addplot[black,solid,line width=1.20pt,mark=*,mark size=1.55pt,mark options={solid,fill=black}]
  coordinates {@MEAN_SUS@};
\addlegendentry{Subset Sim.}

\addplot[mamber,dashed,line width=1.08pt,mark=square*,mark size=1.40pt,mark options={solid,fill=mamber}]
  coordinates {@MEAN_AMS@};
\addlegendentry{AMS}

\addplot[white,solid,line width=2.70pt,forget plot] coordinates {@MEAN_IS70@};
\addplot[mteal,solid,line width=1.65pt,mark=pentagon*,mark size=1.90pt,mark options={solid,fill=white}]
  coordinates {@MEAN_IS70@};
\addlegendentry{LD+IS (65/35)}

\addplot[white,solid,line width=2.20pt,forget plot] coordinates {@MEAN_IS100@};
\addplot[morange,dotted,line width=1.18pt,mark=triangle*,mark size=1.60pt,mark options={solid,fill=morange}]
  coordinates {@MEAN_IS100@};
\addlegendentry{LD+IS (100\% Tube)}

@CR_PLOT_CMD@

\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      inner sep=1.4pt,font=\fontsize{5.9}{6.8}\selectfont\bfseries,anchor=north west]
  at (axis cs:-0.005,1.03) {LD-CR MAE = 0.0059};
\end{axis}

\end{tikzpicture}
\end{document}
"""
    tex_src = pps._tikz_preamble(6.62) + (
        body.replace("@SYM_BTH_L@", f"{-sym_b + 0.03:.4f}")
        .replace("@SYM_BTH_R@", f"{sym_b - 0.03:.4f}")
        .replace("@ASYM_BTH_L@", f"{-asym_b + 0.03:.4f}")
        .replace("@ASYM_BTH_R@", f"{asym_b - 0.03:.4f}")
        .replace("@SYM_POS@", f"{sym_p:.0f}")
        .replace("@SYM_NEG@", f"{100.0 - sym_p:.0f}")
        .replace("@ASYM_POS@", f"{asym_p:.0f}")
        .replace("@ASYM_NEG@", f"{100.0 - asym_p:.0f}")
        .replace("@SYM_SPLIT_X@", f"{sym_split_x:.4f}")
        .replace("@ASYM_SPLIT_X@", f"{asym_split_x:.4f}")
        .replace("@SCAT_SUS@", _pts_coords(deltas, plot_data["chan_pos_sus"]))
        .replace("@SCAT_AMS@", _pts_coords(deltas, plot_data["chan_pos_ams"]))
        .replace("@SCAT_IS70@", _pts_coords(deltas, plot_data["chan_pos_is_70_30"]))
        .replace("@SCAT_IS100@", _pts_coords(deltas, plot_data["chan_pos_is_100"]))
        .replace("@MEAN_SUS@", _mean_coords("chan_pos_sus"))
        .replace("@MEAN_AMS@", _mean_coords("chan_pos_ams"))
        .replace("@MEAN_IS70@", _mean_coords("chan_pos_is_70_30"))
        .replace("@MEAN_IS100@", _mean_coords("chan_pos_is_100"))
        .replace("@CR_PLOT_CMD@", cr_plot_cmd)
        .replace("@MAE_SUS@", f"{mae_sus:.3f}")
    )
    pps._compile_tikz_figure(tex_src, "fig_m4_multisaddle_corridor", out_dir.parent, out_dir)



def _make_tail_and_dims_figure(plot_data: np.lib.npyio.NpzFile | dict[str, np.ndarray], metrics: dict, out_dir: Path) -> None:
    """3-panel Figure C.6 (Fig. 17): Native TikZ/PGFPlots Cross-d parity, d=8 LRE, and 4..50D tail scaling."""
    import plot_paper_schematics as pps  # noqa: E402

    tikz_styles: dict[str, tuple[str, str, str, str, str]] = {
        "vanilla_bke": ("mgrey", "dotted,line width=0.92pt", "o", "white", "dotted"),
        "deepokan_hjb": ("mbrick", "densely dotted,line width=0.92pt", "otimes*", "white", "densely dotted"),
        "piratenet_bke": ("mmauve", "dotted,line width=0.90pt", "triangle", "white", "dotted"),
        "piratenet_hjb_hardbc": ("mroyal", "dashed,line width=0.98pt", "triangle*", "white", "dashed"),
        "score_logpde_hardbc": ("mblue", "dashdotted,line width=1.02pt", "square*", "white", "dashdotted"),
        "donis_bke": ("morange", "dashed,line width=0.98pt", "square", "white", "dashed"),
        "mv_deeponet": ("mamber", "densely dashed,line width=0.95pt", "diamond*", "white", "densely dashed"),
        "ce_hjb": ("molive", "dashdotdotted,line width=0.95pt", "pentagon", "white", "dashdotted"),
        "score_logpde": ("mchar", "densely dotted,line width=0.98pt", "+", "none", "densely dotted"),
        "hjb_donis": ("mforest", "dashdotted,line width=0.95pt", "star", "none", "dashdotted"),
        "ld_warmup": ("msea", "dashdotted,line width=1.05pt", "oplus*", "white", "dashdotted"),
        "ld_full": ("mteal", "solid,line width=1.60pt", "pentagon*", "white", "solid"),
    }

    method_specs = [
        ("vanilla_bke", "Vanilla BKE"),
        ("deepokan_hjb", "Cheby-DeepOKAN-HJB (HBC, FP)"),
        ("piratenet_bke", "PirateNet-BKE"),
        ("piratenet_hjb_hardbc", "PirateNet-HJB (HBC, FP)"),
        ("score_logpde_hardbc", "Log-PDE (HBC, FP)"),
        ("donis_bke", "DONIS"),
        ("mv_deeponet", "MV-DeepONet"),
        ("ce_hjb", "CE-HJB"),
        ("score_logpde", "Unscaled Log-PDE"),
        ("hjb_donis", "Log-HJB+DONIS"),
        ("ld_warmup", "LD-Warmup"),
        ("ld_full", "LD-Full (Ours)"),
    ]

    # Top shared 2x6 legend with proportional per-row spacing
    ncol = 6
    x_left_leg, x_right_leg = 0.14, 16.36
    leg_cmds: list[str] = []
    rows_idx = [list(range(0, ncol)), list(range(ncol, len(method_specs)))]
    avail_w = x_right_leg - x_left_leg
    for row_i, idxs in enumerate(rows_idx):
        if not idxs:
            continue
        yc = 7.18 if row_i == 0 else 6.80
        est_widths = [0.42 + 0.102 * len(method_specs[i][1]) for i in idxs]
        total_est = sum(est_widths)
        n_gaps = max(1, len(idxs) - 1)
        gap = min(0.70, max(0.20, (avail_w - total_est) / n_gaps))
        row_span = total_est + gap * (len(idxs) - 1)
        xc = x_left_leg + 0.5 * (avail_w - row_span)
        for pos_i, idx_m in enumerate(idxs):
            mkey, mlabel = method_specs[idx_m]
            tcol, _, tmk, tfill, tdash = tikz_styles[mkey]
            lw_leg = "1.45pt" if mkey == "ld_full" else "0.95pt"
            ms_leg = "1.90pt" if mkey == "ld_full" else "1.40pt"
            lbl_tex = rf"\textbf{{{mlabel}}}" if mkey == "ld_full" else mlabel
            leg_cmds.append(
                rf"\draw[{tcol},{tdash},line width={lw_leg}] ({xc:.3f}cm,{yc:.3f}cm) -- ({xc + 0.36:.3f}cm,{yc:.3f}cm);"
            )
            mopt = f"mark={tmk},mark size={ms_leg},draw={tcol},line width=0.55pt"
            if tfill != "none":
                mopt += f",fill={tfill}"
            leg_cmds.append(
                rf"\node[inner sep=0pt] at ({xc + 0.18:.3f}cm,{yc:.3f}cm) {{\tikz\draw[{mopt}] plot coordinates {{(0,0)}};}};"
            )
            leg_cmds.append(
                rf"\node[anchor=west,font=\fontsize{{5.9}}{{6.8}}\selectfont,inner sep=0pt] at ({xc + 0.42:.3f}cm,{yc:.3f}cm) {{{lbl_tex}}};"
            )
            xc += est_widths[pos_i] + gap

    # Panel (a): Cross-dimension parity scatter (only ~369 total points across all series)
    parity_specs = [
        ("d8_pred_vanilla_bke", "vanilla_bke", None),
        ("d8_pred_deepokan_hjb", "deepokan_hjb", None),
        ("d8_pred_piratenet_bke", "piratenet_bke", None),
        ("d8_pred_piratenet_hjb_hardbc", "piratenet_hjb_hardbc", None),
        ("d8_pred_score_logpde_hardbc", "score_logpde_hardbc", None),
        ("d8_pred_mv_deeponet", "mv_deeponet", None),
        ("d8_pred_score_logpde", "score_logpde", None),
        ("d4_pred_ld_full", ("mroyal", "oplus*", "white"), "LD-Full ($d=4$)"),
        ("d8_pred_ld_full", ("mteal", "pentagon*", "white"), "LD-Full ($d=8$)"),
        ("d10_pred_ld_full", ("msea", "diamond*", "white"), "LD-Full ($d=10$)"),
        ("d20_pred_ld_full", ("mblue", "square*", "white"), "LD-Full ($d=20$)"),
        ("d50_pred_ld_full", ("mchar", "triangle*", "white"), "LD-Full ($d=50$)"),
    ]
    scatter_a_cmds: list[str] = []
    for dim_key, style_spec, leg_lbl in parity_specs:
        if dim_key not in plot_data:
            continue
        prefix = dim_key.split("_")[0]
        p_t = np.log10(np.clip(np.asarray(plot_data[f"{prefix}_pf_true"], dtype=float), 1e-12, 1.0))
        p_h = np.log10(np.clip(np.asarray(plot_data[dim_key], dtype=float), 1e-12, 1.0))
        coords = " ".join(f"({x:.3f},{y:.3f})" for x, y in zip(p_t, p_h))
        if isinstance(style_spec, str):
            tcol, _, tmk, tfill, _ = tikz_styles[style_spec]
            fill_col = tcol if ("*" in tmk or tfill == "white") else "none"
            if tfill == "white" and "*" not in tmk:
                fill_col = "white"
            fill_part = f",fill={fill_col},fill opacity=0.36" if fill_col != "none" else ",fill=none"
            scatter_a_cmds.append(
                rf"\addplot[only marks,mark={tmk},mark size=1.08pt,mark options={{draw={tcol},opacity=0.36{fill_part},line width=0.36pt}},forget plot] coordinates {{{coords}}};"
            )
        else:
            tcol, tmk, _ = style_spec
            ms_ld = "1.65pt" if dim_key == "d8_pred_ld_full" else ("1.38pt" if dim_key == "d50_pred_ld_full" else "1.22pt")
            scatter_a_cmds.append(
                rf"\addplot[only marks,mark={tmk},mark size={ms_ld},mark options={{draw=white,fill={tcol},line width=0.32pt}}] coordinates {{{coords}}};"
            )
            scatter_a_cmds.append(rf"\addlegendentry{{{leg_lbl}}}")

    # Panel (b): d=8 stratified LRE (recomputed directly against neutral IS when available)
    bands = [
        ("lre_1e-6_1e-5", "$10^{-6}$"),
        ("lre_1e-5_1e-4", "$10^{-5}$"),
        ("lre_1e-4_1e-3", "$10^{-4}$"),
        ("lre_1e-3_1e-1", "$10^{-3}$"),
    ]
    tsum = {k: dict(v) for k, v in metrics["evaluation"]["d8_tail_summary"].items()}
    if (out_dir.parent / "rev_b4_tight_neutral.json").exists() and "d8_pf_true" in plot_data:
        pf_t8 = np.clip(np.asarray(plot_data["d8_pf_true"], dtype=float), 1e-12, 1.0)
        lt8 = np.log10(pf_t8)
        band_masks = [
            ("lre_1e-6_1e-5", (pf_t8 >= 1e-6) & (pf_t8 < 1e-5)),
            ("lre_1e-5_1e-4", (pf_t8 >= 1e-5) & (pf_t8 < 1e-4)),
            ("lre_1e-4_1e-3", (pf_t8 >= 1e-4) & (pf_t8 < 1e-3)),
            ("lre_1e-3_1e-1", (pf_t8 >= 1e-3) & (pf_t8 <= 1e-1)),
        ]
        for mkey, _ in method_specs:
            pk = f"d8_pred_{mkey}"
            if pk not in plot_data:
                continue
            err8 = np.abs(np.log10(np.clip(np.asarray(plot_data[pk], dtype=float), 1e-12, 1.0)) - lt8)
            tsum[mkey] = {bk: float(np.mean(err8[bm])) for bk, bm in band_masks if np.any(bm)}
    lre_b_cmds: list[str] = []
    for mkey, _ in method_specs:
        if mkey not in tsum:
            continue
        vals = [max(float(tsum[mkey].get(bk, np.nan)), 1e-4) for bk, _ in bands]
        coords = " ".join(f"({i},{v:.5f})" for i, v in enumerate(vals))
        tcol, lstyle, tmk, tfill, _ = tikz_styles[mkey]
        ms_lre = "1.95pt" if mkey == "ld_full" else "1.35pt"
        if mkey == "ld_full":
            lre_b_cmds.append(rf"\addplot[white,solid,line width=2.90pt,forget plot] coordinates {{{coords}}};")
        mopt_str = f"mark={tmk},mark size={ms_lre},mark options={{solid" + (f",fill={tfill}}}" if tfill != "none" else "}")
        lre_b_cmds.append(rf"\addplot[{tcol},{lstyle},{mopt_str},forget plot] coordinates {{{coords}}};")

    # Panel (c): Cross-dimension Tail LRE trajectory (d = 4, 8, 10, 20, 50)
    # Prefer converged model-neutral 1-D-PDE-guided tight IS (rev_b4_tight_neutral.json)
    dims = [4, 8, 10, 20, 50]
    ev = metrics["evaluation"]
    dim_maps: dict[int, dict[str, dict[str, float]]] = {
        4: {k: dict(v) for k, v in ev["d4_summary"]["tail_summary"].items()},
        8: {k: dict(v) for k, v in ev["d8_tail_summary"].items()},
        10: {k: dict(v) for k, v in ev["d10_summary"]["tail_summary"].items()},
        20: {k: dict(v) for k, v in ev["d20_summary"]["tail_summary"].items()},
        50: {k: dict(v) for k, v in ev["d50_summary"]["tail_summary"].items()},
    }
    neutral_path = out_dir.parent / "rev_b4_tight_neutral.json"
    reduced_1d_vals: dict[int, float] = {}
    if neutral_path.exists():
        nd = json.loads(neutral_path.read_text(encoding="utf-8"))["by_dim"]
        key_map = {
            "LD-Full": "ld_full",
            "Vanilla-BKE": "vanilla_bke",
            "Log-PDE-FP": "score_logpde_hardbc",
            "PirateNet-FP": "piratenet_hjb_hardbc",
            "DeepOKAN-FP": "deepokan_hjb",
        }
        for d_i in dims:
            dk = f"d{d_i}"
            if dk in nd:
                reduced_1d_vals[d_i] = float(nd[dk]["reduced_1d_ou"]["lre_tail"])
                for nk, mk_t in key_map.items():
                    if nk in nd[dk]["models_vs_neutral_is"]:
                        dim_maps[d_i][mk_t] = {"lre_1e-6_1e-4": float(nd[dk]["models_vs_neutral_is"][nk]["lre_tail"])}
    else:
        fp_hd_path = out_dir.parent / "revision_b4_highd_fp.json"
        if fp_hd_path.exists():
            fp_hd = json.loads(fp_hd_path.read_text(encoding="utf-8"))["dims"]
            for d_i in (4, 10, 20, 50):
                dk = f"d{d_i}"
                if dk in fp_hd:
                    for mk_fp in ("score_logpde_hardbc", "piratenet_hjb_hardbc", "deepokan_hjb"):
                        if mk_fp in fp_hd[dk]:
                            dim_maps[d_i][mk_fp] = dict(fp_hd[dk][mk_fp])
        fp_3s_path = out_dir.parent / "revision_fair_parity_3seed.json"
        if fp_3s_path.exists():
            fp_b4 = json.loads(fp_3s_path.read_text(encoding="utf-8"))["benchmarks"]["b4"]["methods"]
            for mk_fp in ("score_logpde_hardbc", "piratenet_hjb_hardbc", "deepokan_hjb"):
                if mk_fp in fp_b4:
                    dim_maps[8][mk_fp] = {"lre_1e-6_1e-4": float(fp_b4[mk_fp]["lre_1e-6_1e-4"]["per_seed"][0])}
    lre_c_cmds: list[str] = []
    if reduced_1d_vals:
        rcoords = " ".join(f"({d},{reduced_1d_vals[d]:.5f})" for d in dims if d in reduced_1d_vals)
        lre_c_cmds.append(
            rf"\addplot[black!55,densely dashed,line width=0.95pt,mark=none,forget plot] coordinates {{{rcoords}}};"
        )
    for mkey in ["vanilla_bke", "ce_hjb", "score_logpde", "deepokan_hjb", "piratenet_hjb_hardbc", "score_logpde_hardbc", "ld_full"]:
        ds_m = [d for d in dims if mkey in dim_maps[d]]
        ys = [float(dim_maps[d][mkey]["lre_1e-6_1e-4"]) for d in ds_m]
        coords = " ".join(f"({d},{y:.5f})" for d, y in zip(ds_m, ys))
        tcol, lstyle, tmk, tfill, _ = tikz_styles[mkey]
        ms_lre = "1.95pt" if mkey == "ld_full" else "1.35pt"
        if mkey == "ld_full":
            lre_c_cmds.append(rf"\addplot[white,solid,line width=2.90pt,forget plot] coordinates {{{coords}}};")
        mopt_str = f"mark={tmk},mark size={ms_lre},mark options={{solid" + (f",fill={tfill}}}" if tfill != "none" else "}")
        lre_c_cmds.append(rf"\addplot[{tcol},{lstyle},{mopt_str},forget plot] coordinates {{{coords}}};")
    if reduced_1d_vals:
        lre_c_cmds.append(
            r"\node[anchor=south,font=\fontsize{5.4}{6.2}\selectfont,fill=white,fill opacity=1.0,text opacity=1,text=black!80,inner sep=0.8pt] (oupde) at (axis cs:22,0.047) {1-D OU PDE};"
        )
        lre_c_cmds.append(
            r"\draw[black!55,densely dotted,line width=0.45pt] (oupde.south) -- (axis cs:32,0.032);"
        )

    # Optional 3-seed d=50 marker if completed
    d50_note = ""
    d50_path = out_dir.parent / "rev_extra_d50.json"
    if d50_path.exists():
        d50_j = json.loads(d50_path.read_text(encoding="utf-8"))
        ld_s = d50_j.get("ld_full_3seed", {})
        if len(ld_s.get("per_seed", [])) >= 3:
            d50_note = rf" (3s: {float(ld_s['lre_tail_mean']):.3f})"

    y_ld50 = float(dim_maps[50]["ld_full"]["lre_1e-6_1e-4"])
    y_sc50 = float(dim_maps[50]["score_logpde_hardbc"]["lre_1e-6_1e-4"])
    y_pir50 = float(dim_maps[50]["piratenet_hjb_hardbc"]["lre_1e-6_1e-4"])
    y_ld_min = min(float(dim_maps[d]["ld_full"]["lre_1e-6_1e-4"]) for d in dims)
    y_ld_max = max(float(dim_maps[d]["ld_full"]["lre_1e-6_1e-4"]) for d in dims)

    body = r"""
\definecolor{mrose}{HTML}{555555}
\definecolor{msea}{HTML}{4A7A96}
\definecolor{mroyal}{HTML}{5B7083}
\definecolor{mchar}{HTML}{2B3440}
\definecolor{molive}{HTML}{595959}
\definecolor{mforest}{HTML}{404040}
\definecolor{mbrick}{HTML}{6E6E6E}
\definecolor{mmauve}{HTML}{808080}
\begin{document}
\begin{tikzpicture}
\useasboundingbox (0,0) rectangle (16.51cm,7.50cm);

\draw[black!18,line width=0.35pt] (0.20cm,6.60cm) -- (16.32cm,6.60cm);
@LEGEND_CMDS@

\node[head,font=\fontsize{8.5}{10.0}\selectfont\bfseries] at (0.25cm,6.24cm) {(a) Log-parity ($d\in\{4,8,10,20,50\}$)};
\node[head,font=\fontsize{8.5}{10.0}\selectfont\bfseries] at (5.72cm,6.24cm) {(b) Stratified LRE ($d=8$)};
\node[head,font=\fontsize{8.5}{10.0}\selectfont\bfseries] at (11.24cm,6.24cm) {(c) Cross-dimension tail LRE};

% Panel (a): Cross-d log-parity
\begin{axis}[
  mresult,
  at={(1.34cm,1.20cm)},width=3.80cm,height=4.38cm,
  xmin=-6.2,xmax=0.1,ymin=-6.50,ymax=0.35,
  xtick={-6,-4,-2,0},ytick={-6,-4,-2,0},
  xlabel={Neutral IS Reference $\log_{10} P_f^{\mathrm{IS}}$},
  ylabel={Predicted $\log_{10}\hat{P}_f$},
  xlabel style={at={(axis description cs:0.5,-0.15)},anchor=north},
  ylabel style={at={(axis description cs:-0.21,0.5)},anchor=south},
  legend style={
    at={(0.98,0.03)},anchor=south east,
    draw=none,
    fill=white,fill opacity=0.88,text opacity=1,
    inner sep=1.4pt,row sep=0.0pt,cells={anchor=west},
    nodes={font=\fontsize{5.6}{6.5}\selectfont},
  },
]
\addplot[draw=none,fill=mgrey!12,forget plot] coordinates {(-6.2,-6.7) (0.1,-0.4) (0.1,0.6) (-6.2,-5.7)};
\draw[mgrey!35,line width=0.32pt] (axis cs:-6.2,-5.7) -- (axis cs:0.1,0.6);
\draw[mgrey!35,line width=0.32pt] (axis cs:-6.2,-6.7) -- (axis cs:0.1,-0.4);
\draw[mgrey,dashed,line width=0.55pt] (axis cs:-4.0,-6.5) -- (axis cs:-4.0,0.35);
\draw[black,dashed,line width=0.80pt] (axis cs:-6.2,-6.2) -- (axis cs:0.1,0.1);

@SCATTER_A@

\coordinate (rt4pt) at (axis cs:-5.95,-2.55);
\end{axis}

\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      align=left,inner sep=1.4pt,font=\fontsize{5.8}{6.7}\selectfont\bfseries,anchor=west]
  at (rt4pt) {Rare tail\\($10^{-6}$--$10^{-4}$)};

% Panel (b): d=8 Stratified LRE
\begin{axis}[
  mresult,
  at={(6.62cm,1.20cm)},width=4.00cm,height=4.38cm,
  ymode=log,log basis y=10,
  xmin=-0.22,xmax=3.18,ymin=0.0075,ymax=15.0,
  xtick={0,1,2,3},
  xticklabels={{$10^{-6}$},{$10^{-5}$},{$10^{-4}$},{$10^{-3}$}},
  ytick={0.01,0.1,1,10},
  yticklabels={{$10^{-2}$},{$10^{-1}$},{$10^{0}$},{$10^{1}$}},
  xlabel={Lower decade ($d=8$)},
  ylabel={Mean LRE ($d=8$)},
  xlabel style={at={(axis description cs:0.5,-0.15)},anchor=north},
  ylabel style={at={(axis description cs:-0.21,0.5)},anchor=south},
]
\draw[mgrey,dashed,line width=0.55pt] (axis cs:1.50,0.0075) -- (axis cs:1.50,15.0);
\draw[mgrey,dashed,line width=0.60pt] (axis cs:-0.22,0.10) -- (axis cs:3.18,0.10);
\node[anchor=south east,font=\fontsize{5.4}{6.3}\selectfont\bfseries,fill=white,fill opacity=0.90,text opacity=1,inner sep=0.8pt] at (axis cs:3.12,0.115) {0.10 decade};
@LRE_B@
\end{axis}

% Panel (c): Cross-dimension Tail LRE
\begin{axis}[
  mresult,
  at={(12.20cm,1.20cm)},width=4.02cm,height=4.38cm,
  xmode=log,log basis x=10,
  ymode=log,log basis y=10,
  xmin=3.5,xmax=68.0,ymin=0.0042,ymax=15.0,
  xtick={4,10,20,50},xticklabels={4,10,20,50},
  ytick={0.01,0.1,1,10},
  yticklabels={{$10^{-2}$},{$10^{-1}$},{$10^{0}$},{$10^{1}$}},
  xlabel={State dimension $d$},
  ylabel={Tail $\mathrm{LRE}_{[10^{-6},10^{-4}]}$ (Neutral IS)},
  xlabel style={at={(axis description cs:0.5,-0.145)},anchor=north},
  ylabel style={at={(axis description cs:-0.21,0.5)},anchor=south},
]
\draw[mgrey,dashed,line width=0.60pt] (axis cs:3.5,0.10) -- (axis cs:68.0,0.10);
@LRE_C@

\draw[black,line width=0.52pt] (axis cs:52.0,@Y_BRK_LO@) -- (axis cs:60.0,@Y_BRK_LO@);
\draw[black,line width=0.52pt] (axis cs:52.0,@Y_BRK_HI@) -- (axis cs:60.0,@Y_BRK_HI@);
\draw[<->,>=Latex,black,line width=0.62pt]
  (axis cs:56.0,@Y_BRK_LO@) -- (axis cs:56.0,@Y_BRK_HI@);
\coordinate (r50pt) at (axis cs:32.0,0.235);
\coordinate (blowpt) at (axis cs:5.2,2.05);
\coordinate (blowarr) at (axis cs:44.0,@Y_PIR50@);
\coordinate (ldsumpt) at (axis cs:18.5,0.0066);
\end{axis}

\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      align=center,inner sep=1.2pt,font=\fontsize{5.4}{6.2}\selectfont\bfseries]
  at (r50pt) {@RATIO_50@$\times$ vs.\\PirateNet-HJB (HBC)};

\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      align=left,inner sep=1.2pt,font=\fontsize{5.4}{6.2}\selectfont\bfseries,anchor=west] (blow)
  at (blowpt) {$O(d/\varepsilon)$ blow-up\\(@PIR50_STR@ at $50\mathrm{D}$)};
\draw[->,>=Latex,black,line width=0.55pt] (blow.south east) -- (blowarr);

\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      align=center,inner sep=1.2pt,font=\fontsize{5.3}{6.1}\selectfont\bfseries]
  at (ldsumpt) {LD-Full: @LD_RANGE@@D50_NOTE@\\Log-PDE (FP): @SC50_STR@};

\end{tikzpicture}
\end{document}
"""
    repls = {
        "@LEGEND_CMDS@": "\n".join(leg_cmds),
        "@SCATTER_A@": "\n".join(scatter_a_cmds),
        "@LRE_B@": "\n".join(lre_b_cmds),
        "@LRE_C@": "\n".join(lre_c_cmds),
        "@Y_BRK_LO@": f"{y_ld50 * 1.15:.5f}",
        "@Y_BRK_HI@": f"{y_pir50 * 0.90:.5f}",
        "@RATIO_50@": f"{y_pir50 / y_ld50:.1f}",
        "@PIR50_STR@": f"{y_pir50:.3f}",
        "@SC50_STR@": f"{y_sc50:.3f}",
        "@LD_RANGE@": f"{y_ld_min:.3f}--{y_ld_max:.3f}",
        "@D50_NOTE@": d50_note,
        "@Y_PIR50@": f"{y_pir50:.5f}",
    }
    for k, v in repls.items():
        body = body.replace(k, v)

    tex_src = pps._tikz_preamble(height_cm=7.50) + body
    pps._compile_tikz_figure(tex_src, "fig_m4_tail_and_channels", out_dir.parent, out_dir)


def _make_stde_scaling_figure(plot_data: np.lib.npyio.NpzFile, metrics: dict, out_dir: Path) -> None:
    """Paper Fig. 11: Native TikZ/PGFPlots STDE O(1) runtime scaling & d=8 break-even with zoomed inset."""
    import plot_paper_schematics as pps  # noqa: E402

    def _fmt_coords(xs: list[float] | np.ndarray, ys: list[float] | np.ndarray, xfmt: str = "{:.4g}", yfmt: str = "{:.4f}") -> str:
        pts = []
        for x, y in zip(xs, ys):
            xv = int(x) if "d" in xfmt else float(x)
            yv = int(y) if "d" in yfmt else float(y)
            pts.append(f"({xfmt.format(xv)},{yfmt.format(yv)})")
        return " ".join(pts)

    sc_path = out_dir.parent / "revision_stde_scaling_matched.json"
    if sc_path.exists():
        sc_rows = json.loads(sc_path.read_text(encoding="utf-8"))["rows"]
    else:
        sc_rows = metrics["evaluation"]["stde_scaling"]
    ds = [int(r["d"]) for r in sc_rows]
    auto_ms = [float(r["autograd_exact_ms"]) for r in sc_rows]
    ana_ms = [float(r["analytical_exact_ms"]) for r in sc_rows]
    k8_ms = [float(r["stde_k8_ms"]) for r in sc_rows]
    k4_ms = [float(r["stde_k4_ms"]) for r in sc_rows]
    k1_ms = [float(r["stde_k1_ms"]) for r in sc_rows]

    poly_gap_a = (
        _fmt_coords(ds, auto_ms, "{:d}", "{:.2f}")
        + " "
        + _fmt_coords(list(reversed(ds)), list(reversed(k8_ms)), "{:d}", "{:.2f}")
    )

    r_max = sc_rows[-1]
    d_max = int(r_max["d"])
    sp_a = float(r_max["autograd_exact_ms"]) / max(float(r_max["stde_k8_ms"]), 1e-6)
    y_brk_lo_a = float(r_max["stde_k8_ms"]) * 1.12
    y_brk_hi_a = float(r_max["autograd_exact_ms"]) * 0.90

    d8_sum = metrics["evaluation"]["d8_tail_summary"]
    ex_stde_path = out_dir.parent / "rev_extra_stde.json"
    if ex_stde_path.exists():
        ex_st = json.loads(ex_stde_path.read_text(encoding="utf-8"))
        lre_k1 = float(ex_st["K1_unsplit"]["lre_tail"])
        lre_k8 = float(ex_st["K8_split_4p4_full"]["lre_tail"])
        lre_ex = float(ex_st["exact_hess"]["lre_tail"])
    else:
        lre_k1 = float(d8_sum["ld_stde_k1"]["lre_1e-6_1e-4"])
        lre_k8 = float(d8_sum["ld_full"]["lre_1e-6_1e-4"])
        lre_ex = float(d8_sum["ld_exact"]["lre_1e-6_1e-4"])

    be_sync_path = out_dir.parent / "revision_breakeven_synced.json"
    if be_sync_path.exists():
        be = json.loads(be_sync_path.read_text(encoding="utf-8"))["b4"]
        n_star_sus = float(be["n_query_breakeven_surrogate"])
        t_ams = float(be.get("ams_time_per_query_s", metrics["evaluation"]["breakeven_d8"]["ams_time_per_query_s"]))
    else:
        be = metrics["evaluation"]["breakeven_d8"]
        n_star_sus = float(be["n_query_vs_sus_surr"])
        t_ams = float(be["ams_time_per_query_s"])
    t_tr = float(be["ld_train_time_s"])
    t_sus = float(be["sus_time_per_query_s"])
    t_soc = float(be["soc_time_per_query_s"])
    t_is_eq = float(be["is_eq_se_time_s"])
    t_surr = float(be["surrogate_ms_per_query"]) * 1e-3
    n_star_soc = float(be["n_query_vs_soc_surr"])
    sp_200 = (200.0 * t_sus) / max(t_tr + 200.0 * t_surr, 1e-6)
    y_ld_200 = t_tr + 200.0 * t_surr
    y_sus_200 = 200.0 * t_sus

    nq_main = np.array([0.0, 20.0, 45.0, 90.0, 135.0, 180.0, 220.0])
    nq_soc = np.array([0.0, 72.0])
    nq_ams = np.array([0.0, 225.0])
    nq_wedge = np.array([n_star_sus, 220.0, 220.0, n_star_sus])
    y_wedge = np.array([
        n_star_sus * t_sus,
        220.0 * t_sus,
        t_tr + 220.0 * t_surr,
        t_tr + n_star_sus * t_surr,
    ])
    nq_zoom = np.array([0.0, 96.0])

    body = r"""
\definecolor{mrose}{HTML}{555555}
\definecolor{msea}{HTML}{4A7A96}
\begin{document}
\begin{tikzpicture}
\useasboundingbox (0,0) rectangle (16.51cm,8.30cm);

\node[head] at (0.25cm,7.98cm) {(a) Constant-sweep STDE step timing};
\node[head] at (8.55cm,7.98cm) {(b) Amortized query break-even ($d=8$)};

% Overhead frameless 2-row legend strip: Panel (a)
\draw[morange,dashed,line width=1.05pt] (0.42cm,7.46cm) -- (0.80cm,7.46cm);
\draw plot[mark=square*,mark size=1.75pt,mark options={solid,draw=morange,fill=white,line width=0.55pt}] coordinates {(0.61cm,7.46cm)};
\node[anchor=west,font=\fontsize{6.0}{7.0}\selectfont,inner sep=0pt] at (0.86cm,7.46cm) {Autograd Exact $O(d)$};

\draw[mamber,dashdotted,line width=1.00pt] (3.95cm,7.46cm) -- (4.33cm,7.46cm);
\draw plot[mark=diamond*,mark size=1.85pt,mark options={solid,draw=mamber,fill=white,line width=0.55pt}] coordinates {(4.14cm,7.46cm)};
\node[anchor=west,font=\fontsize{6.0}{7.0}\selectfont,inner sep=0pt] at (4.39cm,7.46cm) {Analytical Exact ($K=d$)};

\draw[mteal,solid,line width=1.55pt] (0.42cm,7.06cm) -- (0.80cm,7.06cm);
\draw plot[mark=pentagon*,mark size=2.05pt,mark options={solid,draw=mteal,fill=white,line width=0.55pt}] coordinates {(0.61cm,7.06cm)};
\node[anchor=west,font=\fontsize{6.0}{7.0}\selectfont,inner sep=0pt] at (0.86cm,7.06cm) {STDE ($K=8$, Default)};

\draw[msea,densely dotted,line width=1.05pt] (3.65cm,7.06cm) -- (4.03cm,7.06cm);
\draw plot[mark=triangle*,mark size=1.85pt,mark options={solid,draw=msea,fill=white,line width=0.55pt}] coordinates {(3.84cm,7.06cm)};
\node[anchor=west,font=\fontsize{6.0}{7.0}\selectfont,inner sep=0pt] at (4.09cm,7.06cm) {STDE ($K=4$)};

\draw[mblue,dashdotdotted,line width=0.95pt] (5.75cm,7.06cm) -- (6.13cm,7.06cm);
\draw plot[mark=o,mark size=1.75pt,mark options={solid,draw=mblue,fill=white,line width=0.55pt}] coordinates {(5.94cm,7.06cm)};
\node[anchor=west,font=\fontsize{6.0}{7.0}\selectfont,inner sep=0pt] at (6.19cm,7.06cm) {STDE ($K=1$)};

% Overhead frameless 2-row legend strip: Panel (b)
\draw[mrose,dotted,line width=1.05pt] (8.62cm,7.46cm) -- (9.00cm,7.46cm);
\node[anchor=west,font=\fontsize{6.0}{7.0}\selectfont,inner sep=0pt] at (9.06cm,7.46cm) {VarGrad-SOC (@T_SOC@s/q)};

\draw[mamber,dashdotted,line width=1.05pt] (11.62cm,7.46cm) -- (12.00cm,7.46cm);
\node[anchor=west,font=\fontsize{6.0}{7.0}\selectfont,inner sep=0pt] at (12.06cm,7.46cm) {AMS (@T_AMS@s/q)};

\draw[morange,dashed,line width=1.15pt] (13.70cm,7.46cm) -- (14.08cm,7.46cm);
\node[anchor=west,font=\fontsize{6.0}{7.0}\selectfont,inner sep=0pt] at (14.14cm,7.46cm) {Subset Sim.\ (@T_SUS@s/q)};

\draw[mteal,solid,line width=1.65pt] (8.62cm,7.06cm) -- (9.00cm,7.06cm);
\node[anchor=west,font=\fontsize{6.0}{7.0}\selectfont,inner sep=0pt] at (9.06cm,7.06cm) {LD-Full Surrogate};

\draw[mblue,densely dashed,line width=1.05pt] (11.62cm,7.06cm) -- (12.00cm,7.06cm);
\draw plot[mark=diamond*,mark size=1.75pt,mark options={solid,draw=mblue,fill=white,line width=0.55pt}] coordinates {(11.81cm,7.06cm)};
\node[anchor=west,font=\fontsize{6.0}{7.0}\selectfont,inner sep=0pt] at (12.06cm,7.06cm) {LD+IS (eq-SE, +@T_IS@s/q)};

% Subtle hairline rules under overhead legends
\draw[black!18,line width=0.35pt] (0.25cm,6.76cm) -- (7.95cm,6.76cm);
\draw[black!18,line width=0.35pt] (8.55cm,6.76cm) -- (16.25cm,6.76cm);

\begin{axis}[
  mresult,
  at={(1.44cm,1.16cm)},width=6.48cm,height=5.20cm,
  xmode=log,ymode=log,log basis x=10,log basis y=10,
  xmin=3.2,xmax=66,ymin=28,ymax=1500,
  xtick={4,8,10,20,50},xticklabels={4,8,10,20,50},
  ytick={40,100,400,1000},yticklabels={40,100,400,1000},
  xlabel={State dimension $d$},
  ylabel={Training step time (ms/step)},
  xlabel style={at={(axis description cs:0.5,-0.135)},anchor=north},
  ylabel style={at={(axis description cs:-0.155,0.5)},anchor=south},
]
\addplot[morange,dashed,line width=1.05pt,mark=square*,mark size=1.75pt,mark options={solid,fill=white}]
  coordinates {@AUTO_A@};

\addplot[mamber,dashdotted,line width=1.00pt,mark=diamond*,mark size=1.85pt,mark options={solid,fill=white}]
  coordinates {@ANA_A@};

\addplot[white,solid,line width=2.70pt,forget plot] coordinates {@K8_A@};
\addplot[mteal,solid,line width=1.55pt,mark=pentagon*,mark size=2.05pt,mark options={solid,fill=white}]
  coordinates {@K8_A@};

\addplot[msea,densely dotted,line width=1.05pt,mark=triangle*,mark size=1.85pt,mark options={solid,fill=white}]
  coordinates {@K4_A@};

\addplot[mblue,dashdotdotted,line width=0.95pt,mark=o,mark size=1.75pt,mark options={solid,fill=white}]
  coordinates {@K1_A@};

% Log-log slope +1 triangle placed cleanly above Autograd Exact
\draw[black,line width=0.65pt,fill=white,fill opacity=0.9]
  (axis cs:13,380) -- (axis cs:13,760) -- (axis cs:26,760) -- cycle;
\node[anchor=center,font=\fontsize{6.2}{7.2}\selectfont\bfseries] at (axis cs:17.2,605) {$\mathcal{O}(d)$};

% Double-arrow speedup bracket at d=50
\draw[black,line width=0.52pt] (axis cs:44,@Y_BRK_LO_A@) -- (axis cs:55,@Y_BRK_LO_A@);
\draw[black,line width=0.52pt] (axis cs:44,@Y_BRK_HI_A@) -- (axis cs:55,@Y_BRK_HI_A@);
\draw[<->,>=Latex,black,line width=0.65pt]
  (axis cs:@D_MAX@,@Y_BRK_LO_A@) -- (axis cs:@D_MAX@,@Y_BRK_HI_A@);
\coordinate (spa_pt) at (axis cs:46.5,108);
\coordinate (lre_a_pt) at (axis cs:3.60,1380);
\end{axis}

\node[draw=none,fill=white,fill opacity=0.90,text opacity=1,
      align=right,inner sep=1.4pt,anchor=east,font=\fontsize{5.9}{7.4}\selectfont]
  at (spa_pt) {\textbf{@SP_A@$\times$ faster}\\($d=@D_MAX@$)};

% Frameless summary block in empty upper-left pocket of panel (a)
\node[draw=none,fill=white,fill opacity=0.90,text opacity=1,
      align=left,inner sep=1.4pt,font=\fontsize{5.8}{7.3}\selectfont,anchor=north west]
  at (lre_a_pt) {
    \textbf{$d=8$ Tail LRE}\\
    $K=1$: @LRE_K1@ (var.\ bias)\\
    \textbf{$K=8$ (4+4): @LRE_K8@}\\
    Exact: @LRE_EX@
  };

\begin{axis}[
  mresult,
  at={(9.68cm,1.16cm)},width=6.48cm,height=5.20cm,
  xmin=0,xmax=228,ymin=0,ymax=1600,
  xtick={0,50,100,150,200},
  ytick={0,400,800,1200,1600},
  yticklabels={0,400,800,1200,1600},
  xlabel={Number of unseen $d=8$ queries $N_{\mathrm{query}}$},
  ylabel={Cumulative wall-clock time (s)},
  xlabel style={at={(axis description cs:0.5,-0.135)},anchor=north},
  ylabel style={at={(axis description cs:-0.155,0.5)},anchor=south},
]
\addplot[mrose,dotted,line width=1.05pt] coordinates {@SOC_B@};

\addplot[mamber,dashdotted,line width=1.05pt] coordinates {@AMS_B@};

\addplot[morange,dashed,line width=1.15pt] coordinates {@SUS_B@};

\addplot[white,solid,line width=2.40pt,forget plot] coordinates {@SURR_B@};
\addplot[mteal,solid,line width=1.65pt] coordinates {@SURR_B@};

\addplot[mblue,densely dashed,line width=1.05pt,mark=diamond*,mark size=1.75pt,mark options={solid,fill=white}]
  coordinates {@IS_B@};

\addplot[only marks,mark=*,mark size=1.85pt,mark options={fill=black,draw=white,line width=0.55pt},forget plot] coordinates {@DOTS_B@};

% Double-arrow speedup bracket at N=200
\draw[black,line width=0.52pt] (axis cs:195,@Y_LD_200_LO@) -- (axis cs:205,@Y_LD_200_LO@);
\draw[black,line width=0.52pt] (axis cs:195,@Y_SUS_200_HI@) -- (axis cs:205,@Y_SUS_200_HI@);
\draw[<->,>=Latex,black,line width=0.65pt]
  (axis cs:200,@Y_LD_200_LO@) -- (axis cs:200,@Y_SUS_200_HI@);
\coordinate (sp200pt) at (axis cs:195,715);
\coordinate (be_sum_pt) at (axis cs:220,185);
\end{axis}

\node[draw=none,fill=white,fill opacity=0.90,text opacity=1,
      align=right,inner sep=1.2pt,anchor=east,font=\fontsize{5.9}{6.9}\selectfont]
  at (sp200pt) {\textbf{@SP_200@$\times$}};

% Frameless amortization summary in empty bottom-right quadrant of panel (b)
\node[draw=none,fill=white,fill opacity=0.90,text opacity=1,
      align=right,inner sep=1.4pt,font=\fontsize{5.8}{7.3}\selectfont,anchor=east]
  at (be_sum_pt) {
    \textbf{Break-even ($N=200$)}\\
    $N^* = @NSTAR_SOC@$ (SOC), $@NSTAR_SUS@$ (SuS)\\
    LD-Full: @T_LD_200@s (\textbf{@SP_200@$\times$} vs.\ SuS)
  };

% Zoomed break-even inset in curve-free upper-center pocket between VarGrad-SOC and AMS
\node[font=\fontsize{5.7}{6.5}\selectfont\bfseries,anchor=south] at (13.28cm,6.04cm)
  {Break-even $N^*\in\{@NSTAR_SOC@, @NSTAR_SUS@\}$};

\begin{axis}[
  mresult,
  at={(12.22cm,4.88cm)},width=2.12cm,height=1.10cm,
  xmin=0,xmax=96,ymin=0,ymax=540,
  xtick={0,30,60,90},ytick={0,250,500},
  ymajorgrids=false,
  tick label style={font=\fontsize{5.5}{6.3}\selectfont},
  label style={font=\fontsize{5.7}{6.5}\selectfont},
  major tick length=1.6pt,
  xlabel={$N_{\mathrm{query}}$},ylabel={Time (s)},
  xlabel style={at={(axis description cs:0.5,-0.32)},anchor=north},
  ylabel style={at={(axis description cs:-0.27,0.5)},anchor=south},
]
\draw[mgrey,densely dotted,line width=0.45pt] (axis cs:@NSTAR_SOC@,0) -- (axis cs:@NSTAR_SOC@,@T_TR@);
\draw[mgrey,densely dotted,line width=0.45pt] (axis cs:@NSTAR_SUS@,0) -- (axis cs:@NSTAR_SUS@,@T_TR@);
\addplot[mrose,dotted,line width=0.90pt] coordinates {@SOC_Z@};
\addplot[mamber,dashdotted,line width=0.85pt] coordinates {@AMS_Z@};
\addplot[morange,dashed,line width=0.95pt] coordinates {@SUS_Z@};
\addplot[mteal,solid,line width=1.25pt] coordinates {@SURR_Z@};
\addplot[mblue,densely dashed,line width=0.90pt] coordinates {@IS_Z@};
\addplot[only marks,mark=*,mark size=1.5pt,mark options={fill=black,draw=white,line width=0.45pt}] coordinates {@DOTS_B@};
\node[anchor=west,font=\fontsize{5.4}{6.2}\selectfont\bfseries,fill=white,fill opacity=0.88,text opacity=1,inner sep=0.6pt] at (axis cs:20.5,314) {@NSTAR_SOC@};
\node[anchor=east,font=\fontsize{5.4}{6.2}\selectfont\bfseries,fill=white,fill opacity=0.88,text opacity=1,inner sep=0.6pt] at (axis cs:77.0,165) {@NSTAR_SUS@};
\end{axis}

\end{tikzpicture}
\end{document}
"""
    repls = {
        "@POLY_GAP_A@": poly_gap_a,
        "@AUTO_A@": _fmt_coords(ds, auto_ms, "{:d}", "{:.2f}"),
        "@ANA_A@": _fmt_coords(ds, ana_ms, "{:d}", "{:.2f}"),
        "@K8_A@": _fmt_coords(ds, k8_ms, "{:d}", "{:.2f}"),
        "@K4_A@": _fmt_coords(ds, k4_ms, "{:d}", "{:.2f}"),
        "@K1_A@": _fmt_coords(ds, k1_ms, "{:d}", "{:.2f}"),
        "@D_MAX@": f"{d_max:d}",
        "@Y_BRK_LO_A@": f"{y_brk_lo_a:.2f}",
        "@Y_BRK_HI_A@": f"{y_brk_hi_a:.2f}",
        "@SP_A@": f"{sp_a:.1f}",
        "@LRE_K1@": f"{lre_k1:.3f}",
        "@LRE_K8@": f"{lre_k8:.3f}",
        "@LRE_EX@": f"{lre_ex:.3f}",
        "@WEDGE_B@": _fmt_coords(nq_wedge, y_wedge, "{:.2f}", "{:.2f}"),
        "@SOC_B@": _fmt_coords(nq_soc, nq_soc * t_soc, "{:.1f}", "{:.2f}"),
        "@AMS_B@": _fmt_coords(nq_ams, nq_ams * t_ams, "{:.1f}", "{:.2f}"),
        "@SUS_B@": _fmt_coords(nq_main, nq_main * t_sus, "{:.1f}", "{:.2f}"),
        "@SURR_B@": _fmt_coords(nq_main, t_tr + nq_main * t_surr, "{:.1f}", "{:.2f}"),
        "@IS_B@": _fmt_coords(nq_main, t_tr + nq_main * t_is_eq, "{:.1f}", "{:.2f}"),
        "@DOTS_B@": f"({n_star_soc:.3f},{n_star_soc * t_soc:.2f}) ({n_star_sus:.3f},{n_star_sus * t_sus:.2f})",
        "@T_SOC@": f"{t_soc:.1f}",
        "@NSTAR_SOC@": f"{n_star_soc:.1f}",
        "@T_AMS@": f"{t_ams:.1f}",
        "@T_SUS@": f"{t_sus:.1f}",
        "@NSTAR_SUS@": f"{n_star_sus:.1f}",
        "@T_IS@": f"{t_is_eq:.2f}",
        "@T_TR@": f"{t_tr:.2f}",
        "@T_LD_200@": f"{y_ld_200:.0f}",
        "@Y_LD_200_LO@": f"{y_ld_200 + 18.0:.2f}",
        "@Y_SUS_200_HI@": f"{y_sus_200 - 16.0:.2f}",
        "@SP_200@": f"{sp_200:.1f}",
        "@SOC_Z@": _fmt_coords(nq_zoom, nq_zoom * t_soc, "{:.1f}", "{:.2f}"),
        "@AMS_Z@": _fmt_coords(nq_zoom, nq_zoom * t_ams, "{:.1f}", "{:.2f}"),
        "@SUS_Z@": _fmt_coords(nq_zoom, nq_zoom * t_sus, "{:.1f}", "{:.2f}"),
        "@SURR_Z@": _fmt_coords(nq_zoom, t_tr + nq_zoom * t_surr, "{:.1f}", "{:.2f}"),
        "@IS_Z@": _fmt_coords(nq_zoom, t_tr + nq_zoom * t_is_eq, "{:.1f}", "{:.2f}"),
        "@X_SOC_LBL@": f"{n_star_soc + 0.35:.2f}",
        "@X_SUS_LBL@": f"{n_star_sus + 0.35:.2f}",
    }
    for k, v in repls.items():
        body = body.replace(k, v)

    tex_src = pps._tikz_preamble(height_cm=8.30) + body
    pps._compile_tikz_figure(tex_src, "fig_m4_stde_scaling", out_dir.parent, out_dir)


def _write_latex_table_nd(csv_path: Path, metrics: dict, out_tex: Path) -> None:
    """Generate clean booktabs LaTeX comparison table from real Milestone 4 CSV."""
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    main_keys = {
        "Vanilla PI-DeepONet",
        "FI-PINNs-DeepONet",
        "DONIS",
        "MV-DeepONet",
        "RBA-ModMLP BKE",
        "PirateNet-BKE",
        "PirateNet-HJB",
        "PirateNet-HJB (Hard-BC)",
        "Score-LogPDE",
        "Score-LogPDE (Hard-BC)",
        "DeepOKAN-HJB (Hard-BC)",
        "CE-HJB",
        "Log-HJB + DONIS",
        "Amortized VarGrad-SOC",
        "LD-PI-DeepONet (Warm-up)",
        "LD-PI-DeepONet (Full, STDE K=4)",
    }
    paradigm_order = [
        "MV-DeepONet",
        "Vanilla PI-DeepONet",
        "RBA-ModMLP BKE",
        "PirateNet-BKE",
        "FI-PINNs-DeepONet",
        "DONIS",
        "Amortized VarGrad-SOC",
        "CE-HJB",
        "Log-HJB + DONIS",
        "PirateNet-HJB",
        "Score-LogPDE",
        "DeepOKAN-HJB (Hard-BC)",
        "PirateNet-HJB (Hard-BC)",
        "Score-LogPDE (Hard-BC)",
        "LD-PI-DeepONet (Warm-up)",
        "LD-PI-DeepONet (Full, STDE K=4)",
    ]
    rank_map = {m: idx for idx, m in enumerate(paradigm_order)}
    sub_rows = sorted((r for r in rows if r["method"] in main_keys), key=lambda r: rank_map.get(r["method"], 999))

    def fmt_col(vals: list[float], idx: int, fmt: str, lower_better: bool = True) -> str:
        order = np.argsort(vals if lower_better else [-v for v in vals])
        s = fmt.format(vals[idx]).replace(",", "{,}")
        if idx == order[0]:
            return f"\\textbf{{{s}}}"
        if idx == order[1]:
            return f"\\underline{{{s}}}"
        return f"${s}$" if vals[idx] < 0 else s

    lre_tail = [float(r["lre_1e6_1e4"]) for r in sub_rows]
    mre_tail = [float(r["mre_1e6_1e4_pct"]) for r in sub_rows]
    lre_mid = [float(r["lre_1e4_1e2"]) for r in sub_rows]
    r2s = [float(r["r2_log"]) for r in sub_rows]
    w1s = [float(r["fpft_w1"]) for r in sub_rows]
    kss = [float(r["fpft_ks"]) for r in sub_rows]
    lats = [float(r["latency_ms"]) for r in sub_rows]

    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{4.2pt}",
        (
            r"  \caption{\textbf{Milestone 4 benchmark on 8D non-gradient coupled multi-saddle chain ($\varepsilon \in [0.052, 0.140]$).}"
            r" Evaluated across unseen $(x_0, t, \boldsymbol{\xi})$ queries against unbiased Subset Simulation and AMS references."
            r" Best neural operator in \textbf{bold}, second best \underline{underlined}."
            r" \emph{Notice that} $O(1)$ double-sampled STDE ($K{=}8$) preserves $10^{-6}$ tail fidelity and competing-saddle escape balance in sub-millisecond inference.}"
        ),
        r"  \label{tab:milestone4_results}",
        r"  \begin{tabular}{lccccccc}",
        r"    \toprule",
        r"    & \multicolumn{2}{c}{Tail $[10^{-6}, 10^{-4}]$} & Mid $[10^{-4}, 10^{-2}]$ & Global & \multicolumn{2}{c}{FPFT PDF} & Cost \\",
        r"    \cmidrule(lr){2-3} \cmidrule(lr){4-4} \cmidrule(lr){5-5} \cmidrule(lr){6-7} \cmidrule(lr){8-8}",
        r"    Method & $\mathrm{LRE}$ $\downarrow$ & $\mathrm{MRE}$ (\%) $\downarrow$ & $\mathrm{LRE}$ $\downarrow$ & $R^2_{\log}$ $\uparrow$ & $W_1$ $\downarrow$ & $\mathrm{KS}$ $\downarrow$ & ms/q $\downarrow$ \\",
        r"    \midrule",
    ]
    display_map = {
        "Vanilla PI-DeepONet": "Vanilla BKE PI-DeepONet",
        "Log-HJB + DONIS": "Log-HJB+DONIS",
        "LD-PI-DeepONet (Full, STDE K=4)": r"\textbf{LD-PI-DeepONet (Full, STDE $K{=}8$)}",
    }
    for i, r in enumerate(sub_rows):
        if r["method"] == "LD-PI-DeepONet (Warm-up)":
            lines.append(r"    \cmidrule(lr){1-8}")
        name = display_map.get(r["method"], r["method"])
        prefix = r"    \rowcolor{oursbg}" if r["method"] == "LD-PI-DeepONet (Full, STDE K=4)" else "    "
        lines.append(
            f"{prefix}{name} & {fmt_col(lre_tail, i, '{:.3f}', True)} & {fmt_col(mre_tail, i, '{:,.1f}', True)}"
            f" & {fmt_col(lre_mid, i, '{:.3f}', True)} & {fmt_col(r2s, i, '{:.3f}', False)}"
            f" & {fmt_col(w1s, i, '{:.3f}', True)} & {fmt_col(kss, i, '{:.3f}', True)} & {fmt_col(lats, i, '{:.3f}', True)} \\\\"
        )

    ev = metrics["evaluation"]
    vrf_med_str = f"{ev['d8_vrf_median']:,.0f}".replace(",", "{,}")
    ess_mean = ev["d8_ess_mean_pct"]
    n_star = ev["breakeven_d8"]["n_query_vs_sus_surr"]
    lines.extend([
        r"    \midrule",
        f"    \\multicolumn{{8}}{{l}}{{\\footnotesize Certified 8D Girsanov IS ($N_{{\\mathrm{{IS}}}}=500$): median $\\mathrm{{VRF}} = {vrf_med_str}\\times$, mean $\\mathrm{{ESS}} = {ess_mean:.1f}\\%$, $N^*_{{\\mathrm{{query}}}} = {n_star:.0f}$.}} \\\\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ])
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    results_dir = Path("results")
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    metrics = json.loads((results_dir / "milestone4_metrics.json").read_text(encoding="utf-8"))
    plot_data_raw = np.load(results_dir / "milestone4_plot_data.npz")
    plot_data = {k: plot_data_raw[k] for k in plot_data_raw.files}
    neutral_p = results_dir / "rev_b4_tight_neutral.json"
    if neutral_p.exists():
        nd_by_dim = json.loads(neutral_p.read_text(encoding="utf-8"))["by_dim"]
        for d_i in (4, 8, 10, 20, 50):
            dk = f"d{d_i}"
            if dk in nd_by_dim and f"{dk}_pf_true" in plot_data:
                plot_data[f"{dk}_pf_true"] = np.asarray(nd_by_dim[dk]["pf_neutral_is"], dtype=float)
        fp_b4 = results_dir / "revision_fp_b4_seed42.npz"
        if fp_b4.exists():
            fpd = np.load(fp_b4, allow_pickle=False)
            plot_data["d8_pred_score_logpde_hardbc"] = fpd["pred_score_logpde_hardbc"]
            plot_data["d8_pred_piratenet_hjb_hardbc"] = fpd["pred_piratenet_hjb_hardbc"]
        fp_ch = results_dir / "revision_fp_cheby_b4_seed42.npz"
        if fp_ch.exists():
            fpc = np.load(fp_ch, allow_pickle=False)
            plot_data["d8_pred_deepokan_hjb"] = fpc["pred_cheby_deepokan_hjb"]

    _make_multisaddle_figure(plot_data, fig_dir)
    _make_tail_and_dims_figure(plot_data, metrics, fig_dir)
    _make_stde_scaling_figure(plot_data, metrics, fig_dir)
    _write_latex_table_nd(results_dir / "milestone4_table.csv", metrics, results_dir / "milestone4_table.tex")
    print("Generated 3 Milestone 4 figures and milestone4_table.tex in results/.")


if __name__ == "__main__":
    main()
