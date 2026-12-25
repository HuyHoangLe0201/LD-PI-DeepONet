"""Generate publication-grade Milestone 1 figures and LaTeX booktabs table."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

STYLE_DIR = Path(r"C:/Users/Le Huy Hoang/.gemini/config/skills/scientific-figures-tables/scripts")
if str(STYLE_DIR) not in sys.path:
    sys.path.insert(0, str(STYLE_DIR))

import pub_style  # type: ignore  # noqa: E402
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))
import fig_utils as fu  # noqa: E402
from src.models import LDPI_DeepONet  # noqa: E402
from src.physics import DoubleWellDomain  # noqa: E402
from src.sampling import build_doob_girsanov_tube_buffer  # noqa: E402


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


def _kde_1d(samples: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Silverman Gaussian KDE in pure numpy."""
    s = np.asarray(samples, dtype=float)
    n = len(s)
    if n < 2:
        return np.zeros_like(grid)
    sd = float(np.std(s))
    iqr = float(np.percentile(s, 75) - np.percentile(s, 25))
    sig = min(sd, iqr / 1.34) if iqr > 1e-8 else sd
    h = max(0.9 * sig * (n ** (-0.2)), 0.04)
    diff = (grid[:, None] - s[None, :]) / h
    return np.mean(np.exp(-0.5 * diff ** 2), axis=1) / (h * np.sqrt(2.0 * np.pi))


def _draw_tail_residual_inset(
    ax_parent: plt.Axes,
    p_true: np.ndarray,
    plot_data: np.lib.npyio.NpzFile,
    specs: list[tuple[str, str, str]],
    xlim: tuple[float, float] = (-0.78, 0.22),
    bbox: list[float] | None = None,
) -> None:
    """Embed compact horizontal median+IQR log-residual distribution on [1e-6, 1e-4] probes."""
    mask = (p_true >= 1e-6) & (p_true <= 1e-4)
    if int(mask.sum()) < 5:
        return
    lt = np.log10(p_true[mask])
    ax_ins = ax_parent.inset_axes(bbox or [0.56, 0.11, 0.41, 0.34])
    ax_ins.set_zorder(10)
    ax_ins.patch.set_facecolor("white")
    ax_ins.patch.set_alpha(0.97)
    for sp in ("top", "right"):
        ax_ins.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax_ins.spines[sp].set_linewidth(0.45)
        ax_ins.spines[sp].set_color(pub_style.BLACK)
    ax_ins.axvline(0.0, color=pub_style.BLACK, ls="--", lw=0.65, zorder=1)
    y_vals = np.arange(len(specs))[::-1]
    rng = np.random.default_rng(17)
    for row_i, (k, lbl, col) in enumerate(specs):
        if k not in plot_data:
            continue
        yy = float(y_vals[row_i])
        err = np.log10(np.clip(plot_data[k][mask], 1e-12, 1.0)) - lt
        q25, q50, q75 = np.percentile(err, [25, 50, 75])
        err_clip = np.clip(err, xlim[0] + 0.01, xlim[1] - 0.01)
        sub = err_clip if len(err_clip) <= 80 else err_clip[rng.choice(len(err_clip), 80, replace=False)]
        jy = yy + rng.uniform(-0.18, 0.18, size=len(sub))
        ax_ins.scatter(sub, jy, s=4.0, color=col, alpha=0.28, linewidths=0.0, zorder=2)
        ax_ins.plot([q25, q75], [yy, yy], color=col, ls="-", lw=2.3, solid_capstyle="round", zorder=4)
        ax_ins.scatter([q50], [yy], s=18, color=col, edgecolors="white", linewidths=0.45, zorder=5)
    ax_ins.set_xlim(*xlim)
    ax_ins.set_ylim(-0.55, len(specs) - 0.45)
    ax_ins.set_yticks(y_vals)
    ax_ins.set_yticklabels([s[1] for s in specs], fontsize=5.0, color=pub_style.BLACK)
    for tick_lbl in ax_ins.get_yticklabels():
        tick_lbl.set_bbox(dict(boxstyle="round,pad=0.06", facecolor="white", edgecolor="none", alpha=0.92))
    ax_ins.tick_params(axis="x", labelsize=5.0, length=1.8, width=0.45, pad=1.0, colors=pub_style.BLACK)
    ax_ins.tick_params(axis="y", length=0.0, pad=1.8)
    ax_ins.set_xlabel(
        r"Tail $\Delta\log_{10} P_f$", fontsize=5.2, labelpad=1.0, color=pub_style.BLACK,
        bbox=dict(boxstyle="round,pad=0.06", facecolor="white", edgecolor="none", alpha=0.92),
    )
    ax_ins.set_title("Tail Residual IQR", fontsize=5.5, pad=1.8, color=pub_style.BLACK)


def _make_tail_accuracy_figure(plot_data: np.lib.npyio.NpzFile, metrics: dict, out_dir: Path) -> None:
    """Figure C.1 (Fig. 12): Native TikZ/PGFPlots Log-parity and stratified LRE on 1D Kramers."""
    series_specs = [
        ("pred_vanilla_bke", "vanilla_bke", "Vanilla BKE"),
        ("pred_deepokan_hjb", "deepokan_hjb", "Cheby-DeepOKAN-HJB (HBC, FP)"),
        ("pred_piratenet_bke", "piratenet_bke", "PirateNet-BKE"),
        ("pred_piratenet_hjb_hardbc", "piratenet_hjb_hardbc", "PirateNet-HJB (HBC, FP)"),
        ("pred_score_logpde_hardbc", "score_logpde_hardbc", "Log-PDE (HBC, FP)"),
        ("pred_donis_bke", "donis_bke", "DONIS"),
        ("pred_mv_deeponet", "mv_deeponet", "MV-DeepONet"),
        ("pred_ce_hjb", "ce_hjb", "CE-HJB"),
        ("pred_score_logpde", "score_logpde", "Unscaled Log-PDE"),
        ("pred_hjb_donis", "hjb_donis", "Log-HJB+DONIS"),
        ("pred_ld_warmup", "ld_warmup", "LD-Warmup"),
        ("pred_ld_full", "ld_full", "LD-Full (Ours)"),
    ]
    inset_specs = [
        ("pred_ld_full", "LD-Full"),
        ("pred_ld_warmup", "Warm-up"),
        ("pred_score_logpde_hardbc", "Log-PDE-HBC"),
        ("pred_piratenet_hjb_hardbc", "Pirate-HBC"),
    ]
    fu.render_tail_accuracy_tikz(
        stem="fig_m1_tail_accuracy",
        bench_tag="1D Kramers",
        plot_data=plot_data,
        metrics=metrics,
        out_dir=out_dir,
        series_specs=series_specs,
        inset_specs=inset_specs,
        inset_xlim=(-0.78, 0.22),
        parity_xlabel=r"Reference $\log_{10} P_f^{\mathrm{true}}$",
        lre_xlabel="Failure probability regime (1D Kramers)",
        parity_ylim=(-7.35, 0.45),
        parity_yticks=(-6, -4, -2, 0),
        lre_ylim=(0.011, 15.0),
        lre_yticks=(0.01, 0.1, 1.0, 10.0),
        lre_yticklabels=(r"$10^{-2}$", r"$10^{-1}$", r"$10^{0}$", r"$10^{1}$"),
        tail_callout_y=-2.55,
        zero_floor_callout=False,
        ratio_style="bracket",
        exclude_warmup_from_best=True,
        inset_seed=17,
        height_cm=7.78,
    )


def _sample_ld_tube_points() -> tuple[np.ndarray, np.ndarray]:
    """Sample full-time Phase-2 Doob-Girsanov tube coordinates from trained ld_full.pt."""
    st = torch.load("results/checkpoints/ld_full.pt", map_location="cpu", weights_only=True)
    has_rff = "trunk.b_ff" in st
    b_w = int(st["branch.linears.0.bias"].shape[0]) if (has_rff and "branch.linears.0.bias" in st) else 96
    n_lin_st = int(st["trunk.lin_0.bias"].shape[0]) if "trunk.lin_0.bias" in st else 0
    model = LDPI_DeepONet(
        branch_hidden_dims=[b_w, b_w, b_w],
        trunk_hidden_dims=[76, 76] if has_rff else [96, 96, 96],
        use_gated_mlp=True,
        n_heads=4,
        use_pirate_trunk=has_rff,
        pirate_n_lin=n_lin_st,
    )
    model.load_state_dict(st)
    domain = DoubleWellDomain()
    torch.manual_seed(123)
    rng = np.random.default_rng(123)
    _, _, bx, bt, _ = build_doob_girsanov_tube_buffer(
        model, domain, rng, torch.device("cpu"), n_params=48, trajs_per_param=16, n_steps=80
    )
    idx = rng.choice(len(bx), size=min(900, len(bx)), replace=False)
    return bx[idx, 0].cpu().numpy(), bt[idx, 0].cpu().numpy()


def _make_potential_and_tube_figure(
    plot_data: np.lib.npyio.NpzFile,
    colloc_data: np.lib.npyio.NpzFile | None,
    out_dir: Path,
) -> None:
    """Figure C.2 (Fig. 13): Native TikZ/PGFPlots quasi-potential slices & Phase-2 tube marginal p(x)."""
    import plot_paper_schematics as pps  # noqa: E402

    def _fmt_coords(xs: np.ndarray, ys: np.ndarray, xfmt: str = "{:.4f}", yfmt: str = "{:.4f}") -> str:
        return " ".join(f"({xfmt.format(float(x))},{yfmt.format(float(y))})" for x, y in zip(xs, ys))

    x_prof = plot_data["vprof_x"]
    t_slices = plot_data["vprof_t_slices"]
    v_ex = plot_data["vprof_v_exact"]
    v_pr = plot_data["vprof_v_pred"]

    idx_v = np.arange(0, len(x_prof), 2)
    if idx_v[-1] != len(x_prof) - 1:
        idx_v = np.append(idx_v, len(x_prof) - 1)
    x_sub = x_prof[idx_v]

    # Match exact DONIS + Phase-2 Doob-Girsanov tube samples used in marginal KDE
    donis_x = np.zeros(10)
    donis_x_sub = np.zeros(0)
    donis_t_sub = np.zeros(0)
    rng = np.random.default_rng(7)
    if colloc_data is not None and "donis_x" in colloc_data:
        donis_x = np.asarray(colloc_data["donis_x"], dtype=float)
        n_don = min(420, len(donis_x))
        d_idx = rng.choice(len(donis_x), size=n_don, replace=False)
        donis_x_sub = donis_x[d_idx]
        donis_t_sub = np.asarray(colloc_data["donis_t"], dtype=float)[d_idx]

    ld_x, ld_t = _sample_ld_tube_points()
    n_ld = min(420, len(ld_x))
    l_idx = rng.choice(len(ld_x), size=n_ld, replace=False)
    ld_x_sub = ld_x[l_idx]
    ld_t_sub = ld_t[l_idx]

    xg = np.linspace(-1.55, 0.0, 140)
    kd = fu.kde_1d(np.concatenate([donis_x, -donis_x]), xg, min_bw=0.04)
    kl = fu.kde_1d(np.concatenate([ld_x, -ld_x]), xg, min_bw=0.04)
    peak = max(float(np.max(kd)), float(np.max(kl)), 1e-6)
    kd_n = kd / peak
    kl_n = kl / peak
    med_ld = float(np.median(ld_x))
    med_do = float(np.median(donis_x))
    kl_at_med = float(np.interp(med_ld, xg, kl_n))
    kd_at_med = float(np.interp(med_do, xg, kd_n))

    ld_fill = f"(0.0000,{float(xg[0]):.4f}) " + _fmt_coords(kl_n, xg) + f" (0.0000,{float(xg[-1]):.4f})"

    body = r"""
\definecolor{mrose}{HTML}{555555}
\begin{document}
\begin{tikzpicture}
\useasboundingbox (0,0) rectangle (16.51cm,6.50cm);

\node[head] at (0.25cm,6.12cm) {(a) Learned quasi-potential $V(x,t)$};
\node[head] at (8.10cm,6.12cm) {(b) Phase-2 tube vs.\ DONIS collocation};

% Panel (a): V(x, t) profiles
\begin{axis}[
  mresult,
  at={(1.34cm,1.08cm)},width=6.12cm,height=4.48cm,
  xmin=-1.52,xmax=0.04,ymin=-0.20,ymax=5.95,
  xtick={-1.5,-1.0,-0.5,0.0},
  ytick={0,1,2,3,4,5},
  xlabel={State $x \in D$},
  ylabel={Quasi-potential $V(x,t)$},
  xlabel style={at={(axis description cs:0.5,-0.135)},anchor=north},
  ylabel style={at={(axis description cs:-0.145,0.5)},anchor=south},
  legend style={
    at={(0.98,0.98)},anchor=north east,
    draw=none,fill=white,fill opacity=0.92,text opacity=1,
    inner sep=1.4pt,row sep=0.3pt,cells={anchor=west},
    nodes={font=\fontsize{6.0}{7.0}\selectfont},
    legend image post style={scale=0.68},
  },
]
\addplot[white,solid,line width=2.45pt,forget plot] coordinates {@V_PR_0@};
\addplot[morange,solid,line width=1.45pt] coordinates {@V_PR_0@};
\addlegendentry{$t=@T0@$ (LD-Full)}

\addplot[white,solid,line width=2.45pt,forget plot] coordinates {@V_PR_1@};
\addplot[black!65,solid,line width=1.45pt] coordinates {@V_PR_1@};
\addlegendentry{$t=@T1@$ (LD-Full)}

\addplot[white,solid,line width=2.45pt,forget plot] coordinates {@V_PR_3@};
\addplot[mteal,solid,line width=1.45pt] coordinates {@V_PR_3@};
\addlegendentry{$t=@T3@$ (LD-Full)}

\addplot[black,densely dotted,line width=1.18pt] coordinates {@V_EX_0@};
\addlegendentry{Crank--Nicolson Ref.}
\addplot[black,densely dotted,line width=1.18pt,forget plot] coordinates {@V_EX_1@};
\addplot[black,densely dotted,line width=1.18pt,forget plot] coordinates {@V_EX_3@};

\addplot[only marks,mark=*,mark size=1.55pt,mark options={draw=white,fill=black,line width=0.35pt},forget plot]
  coordinates {(0.0,0.0)};

\node[fill=white,fill opacity=0.88,text opacity=1,inner sep=1.0pt,font=\fontsize{6.1}{7.0}\selectfont\bfseries,anchor=south west]
  at (axis cs:@X_AN0@,@Y_AN0@) {$t=@T0@$};
\node[fill=white,fill opacity=0.88,text opacity=1,inner sep=1.0pt,font=\fontsize{6.1}{7.0}\selectfont\bfseries,anchor=south west]
  at (axis cs:@X_AN1@,@Y_AN1@) {$t=@T1@$};
\node[fill=white,fill opacity=0.88,text opacity=1,inner sep=1.0pt,font=\fontsize{6.1}{7.0}\selectfont\bfseries,anchor=north west]
  at (axis cs:@X_AN3@,@Y_AN3@) {$t=@T3@$};
\end{axis}

% Panel (b): Phase-2 tube vs DONIS scatter
\begin{axis}[
  mresult,
  at={(8.98cm,1.08cm)},width=4.90cm,height=4.48cm,
  xmin=0.0,xmax=5.05,ymin=-1.55,ymax=0.18,
  xtick={0,1,2,3,4,5},
  ytick={-1.5,-1.0,-0.5,0.0},
  xlabel={Remaining time $t$},
  ylabel={Collocation state $x$},
  xlabel style={at={(axis description cs:0.5,-0.135)},anchor=north},
  ylabel style={at={(axis description cs:-0.175,0.5)},anchor=south},
  legend style={
    at={(0.98,0.03)},anchor=south east,
    draw=none,fill=white,fill opacity=0.88,text opacity=1,
    inner sep=1.4pt,row sep=0.2pt,cells={anchor=west},
    nodes={font=\fontsize{5.9}{6.8}\selectfont},
    legend image post style={scale=0.80},
  },
]
\addplot[only marks,mark=o,mark size=1.05pt,mark options={draw=morange,fill=morange,opacity=0.34,fill opacity=0.28,line width=0.35pt}]
  coordinates {@DONIS_SCAT@};
\addlegendentry{DONIS ($L_2$ residual)}

\addplot[only marks,mark=*,mark size=1.05pt,mark options={draw=mteal,fill=mteal,opacity=0.52,fill opacity=0.52,line width=0.25pt}]
  coordinates {@LD_SCAT@};
\addlegendentry{LD Phase-2 Tube}

\draw[black,dashed,line width=0.78pt] (axis cs:0.0,0.0) -- (axis cs:5.05,0.0);
\draw[mgrey,dotted,line width=0.72pt] (axis cs:0.0,-1.0) -- (axis cs:5.05,-1.0);

\coordinate (abspt) at (axis cs:0.15,0.09);
\coordinate (metpt) at (axis cs:0.15,-1.16);
\end{axis}

\node[draw=none,fill=white,fill opacity=0.96,text opacity=1,
      rounded corners=1.2pt,inner xsep=2.0pt,inner ysep=1.4pt,font=\fontsize{5.9}{6.8}\selectfont\bfseries,anchor=west]
  at (abspt) {Absorbing boundary $x_b = 0$};
\node[draw=none,fill=white,fill opacity=0.96,text opacity=1,
      rounded corners=1.2pt,inner xsep=2.0pt,inner ysep=1.4pt,font=\fontsize{5.9}{6.8}\selectfont\bfseries,anchor=west]
  at (metpt) {Metastable well $x = -1$};

% Attached marginal density p(x)
\begin{axis}[
  mresult,
  at={(14.42cm,1.08cm)},width=1.78cm,height=4.48cm,
  xmin=0.0,xmax=1.08,ymin=-1.55,ymax=0.18,
  xtick={0,1},xticklabels={0,1},
  ytick={-1.5,-1.0,-0.5,0.0},yticklabels={},
  ymajorgrids=false,xmajorgrids=false,
  xlabel={$p(x)$},
  xlabel style={at={(axis description cs:0.5,-0.135)},anchor=north},
]
\addplot[morange,dashed,line width=1.05pt,forget plot] coordinates {@DON_KDE@};
\addplot[white,solid,line width=2.45pt,forget plot] coordinates {@LD_KDE@};
\addplot[mteal,solid,line width=1.35pt,forget plot] coordinates {@LD_KDE@};

\draw[black,dashed,line width=0.68pt] (axis cs:0.0,0.0) -- (axis cs:1.08,0.0);
\draw[mgrey,dotted,line width=0.65pt] (axis cs:0.0,-1.0) -- (axis cs:1.08,-1.0);
\draw[mteal,dashdotted,line width=0.72pt] (axis cs:0.0,@MED_LD@) -- (axis cs:@KL_MED@,@MED_LD@);
\draw[morange,dashdotted,line width=0.72pt] (axis cs:0.0,@MED_DO@) -- (axis cs:@KD_MED@,@MED_DO@);
\addplot[only marks,mark=*,mark size=1.45pt,mark options={draw=white,fill=mteal,line width=0.35pt},forget plot]
  coordinates {(@KL_MED@,@MED_LD@)};
\addplot[only marks,mark=o,mark size=1.40pt,mark options={draw=morange,fill=white,line width=0.60pt},forget plot]
  coordinates {(@KD_MED@,@MED_DO@)};

\coordinate (medpt) at (axis cs:1.05,-1.32);
\end{axis}

\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      align=right,inner sep=1.4pt,font=\fontsize{5.6}{6.5}\selectfont\bfseries,anchor=east]
  at (medpt) {Med.\ $x$:\\LD $@MED_LD_STR@$\\DONIS $@MED_DO_STR@$};

\end{tikzpicture}
\end{document}
"""
    an_x = float(x_prof[14])
    repls = {
        "@V_PR_0@": _fmt_coords(x_sub, v_pr[0, idx_v]),
        "@V_PR_1@": _fmt_coords(x_sub, v_pr[1, idx_v]),
        "@V_PR_3@": _fmt_coords(x_sub, v_pr[3, idx_v]),
        "@V_EX_0@": _fmt_coords(x_sub, v_ex[0, idx_v]),
        "@V_EX_1@": _fmt_coords(x_sub, v_ex[1, idx_v]),
        "@V_EX_3@": _fmt_coords(x_sub, v_ex[3, idx_v]),
        "@T0@": f"{float(t_slices[0]):.1f}",
        "@T1@": f"{float(t_slices[1]):.1f}",
        "@T3@": f"{float(t_slices[3]):.1f}",
        "@X_AN0@": f"{an_x + 0.08:.4f}",
        "@Y_AN0@": f"{float(v_ex[0, 14]) + 0.14:.4f}",
        "@X_AN1@": f"{an_x + 0.04:.4f}",
        "@Y_AN1@": f"{float(v_ex[1, 14]) + 0.16:.4f}",
        "@X_AN3@": f"{an_x + 0.04:.4f}",
        "@Y_AN3@": f"{float(v_ex[3, 14]) - 0.16:.4f}",
        "@DONIS_SCAT@": _fmt_coords(donis_t_sub, donis_x_sub, "{:.3f}", "{:.3f}"),
        "@LD_SCAT@": _fmt_coords(ld_t_sub, ld_x_sub, "{:.3f}", "{:.3f}"),
        "@LD_KDE_FILL@": ld_fill,
        "@DON_KDE@": _fmt_coords(kd_n, xg),
        "@LD_KDE@": _fmt_coords(kl_n, xg),
        "@MED_LD@": f"{med_ld:.4f}",
        "@MED_DO@": f"{med_do:.4f}",
        "@KL_MED@": f"{kl_at_med:.4f}",
        "@KD_MED@": f"{kd_at_med:.4f}",
        "@MED_LD_STR@": f"{med_ld:.2f}",
        "@MED_DO_STR@": f"{med_do:.2f}",
    }
    for k, v in repls.items():
        body = body.replace(k, v)

    tex_src = pps._tikz_preamble(height_cm=6.50) + body
    pps._compile_tikz_figure(tex_src, "fig_m1_potential_and_tube", out_dir.parent, out_dir)


def _make_fpft_and_is_figure(plot_data: np.lib.npyio.NpzFile, metrics: dict, out_dir: Path) -> None:
    """Figure C.3 (Fig. 14): Native TikZ/PGFPlots FPFT PDF recovery & Girsanov IS convergence."""
    import plot_paper_schematics as pps  # noqa: E402

    def _fmt_coords(
        xs: list[float] | np.ndarray,
        ys: list[float] | np.ndarray,
        xfmt: str = "{:.4f}",
        yfmt: str = "{:.4f}",
        y_cap: float | None = None,
    ) -> str:
        pts = []
        for x, y in zip(xs, ys):
            xv = int(x) if "d" in xfmt else float(x)
            yv = float(y)
            if y_cap is not None:
                yv = min(yv, y_cap)
            yv_out = int(yv) if "d" in yfmt else yv
            pts.append(f"({xfmt.format(xv)},{yfmt.format(yv_out)})")
        return " ".join(pts)

    t = plot_data["fpft_t"]
    scale_pdf = 1e3
    ref_pdf = plot_data["fpft_pdf_true"] * scale_pdf
    van_pdf = plot_data["fpft_pdf_vanilla_bke"] * scale_pdf
    don_pdf = plot_data["fpft_pdf_donis_bke"] * scale_pdf
    pir_pdf = plot_data["fpft_pdf_piratenet_hjb_hardbc"] * scale_pdf if "fpft_pdf_piratenet_hjb_hardbc" in plot_data else np.zeros_like(t)
    ld_pdf = plot_data["fpft_pdf_ld_full"] * scale_pdf

    idx_sub = np.arange(0, len(t), 2)
    if idx_sub[-1] != len(t) - 1:
        idx_sub = np.append(idx_sub, len(t) - 1)
    t_sub = t[idx_sub]

    ref_fill = (
        f"({float(t[0]):.4f},0.0000) "
        + _fmt_coords(t, ref_pdf, "{:.4f}", "{:.4f}", y_cap=18.5)
        + f" ({float(t[-1]):.4f},0.0000)"
    )
    w1_m1 = float(metrics["evaluation"]["tail_summary"]["ld_full"]["fpft_w1_mean"])
    ks_m1 = float(metrics["evaluation"]["tail_summary"]["ld_full"]["fpft_ks_mean"])

    scale_pf = 1e6
    rm = plot_data["conv_running_mean"] * scale_pf
    rse = plot_data["conv_running_se"] * scale_pf
    ns = np.arange(1, len(rm) + 1)
    p_true_raw = float(plot_data["conv_pf_pde"][0])
    p_true = p_true_raw * scale_pf
    p_sus = float(plot_data["conv_pf_sus"][0]) * scale_pf
    se_sus = float(plot_data["conv_se_sus"][0]) * scale_pf
    case1 = metrics["evaluation"]["rare_is_cases"][1]
    sus_rollouts = int(case1["sus_rollouts"])
    se_ratio = float(plot_data["b1_se_ratio500"][0]) if "b1_se_ratio500" in plot_data else float(case1["se_sus"] / max(case1["se_is"], 1e-15))
    vrf_e7 = float(plot_data["b1_vrf500"][0]) / 1e7 if "b1_vrf500" in plot_data else float(case1["vrf"]) / 1e7
    ess_pct = float(plot_data["b1_ess500"][0]) if "b1_ess500" in plot_data else float(case1["ess_pct"])
    m_raw, e_raw = f"{p_true_raw:.2e}".split("e")
    p_true_sci_tex = rf"${m_raw}\times 10^{{{int(e_raw)}}}$"

    idx_is = np.unique(np.geomspace(20, len(rm), num=90, dtype=int)) - 1
    ns_i = ns[idx_is]
    rm_i = rm[idx_is]
    lo_i = rm_i - rse[idx_is]
    hi_i = rm_i + rse[idx_is]
    poly_is = _fmt_coords(ns_i, hi_i, "{:d}", "{:.4f}") + " " + _fmt_coords(ns_i[::-1], lo_i[::-1], "{:d}", "{:.4f}")

    body = r"""
\definecolor{mrose}{HTML}{555555}
\begin{document}
\begin{tikzpicture}
\useasboundingbox (0,0) rectangle (16.51cm,6.92cm);

\node[head] at (0.25cm,6.54cm) {(a) 1D double-well FPFT density};
\node[head] at (8.55cm,6.54cm) {(b) Gobet-shifted Girsanov IS convergence};

\begin{axis}[
  mresult,
  at={(1.52cm,1.14cm)},width=6.40cm,height=4.80cm,
  xmin=-0.10,xmax=5.15,ymin=-0.5,ymax=16.0,
  xtick={0,1,2,3,4,5},
  ytick={0,2,4,6,8,10,12,14,16},
  xlabel={First-passage time $t$},
  ylabel={FPFT density $f_{\tau_D}(t)$ ($\times 10^{-3}$)},
  xlabel style={at={(axis description cs:0.5,-0.135)},anchor=north},
  ylabel style={at={(axis description cs:-0.15,0.5)},anchor=south},
  legend style={
    at={(0.60,0.98)},anchor=north,
    draw=none,fill=white,fill opacity=0.92,text opacity=1,
    inner sep=1.4pt,row sep=0.4pt,cells={anchor=west},
    nodes={font=\fontsize{5.9}{6.8}\selectfont},
    legend image post style={scale=0.68},
  },
]
\addplot[mgrey,dotted,line width=0.95pt,opacity=0.76] coordinates {@VAN_A@};
\addlegendentry{Vanilla BKE}

\addplot[morange,dashed,line width=1.02pt,opacity=0.76] coordinates {@DON_A@};
\addlegendentry{DONIS}

\addplot[mblue!85,densely dashed,line width=0.98pt,opacity=0.78] coordinates {@PIR_A@};
\addlegendentry{PirateNet-HJB (HBC)}

\addplot[white,solid,line width=2.45pt,forget plot] coordinates {@LD_A@};
\addplot[mteal,solid,line width=1.55pt,mark=pentagon*,mark repeat=7,mark size=1.85pt,mark options={solid,fill=white}]
  coordinates {@LD_A@};
\addlegendentry{LD-Full (Ours)}

\addplot[black,densely dotted,line width=1.25pt] coordinates {@REF_A@};
\addlegendentry{Crank--Nicolson Ref.}

\coordinate (w1pt) at (axis cs:2.22,5.35);
\end{axis}

\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      align=left,inner sep=1.4pt,font=\fontsize{6.0}{7.0}\selectfont\bfseries,anchor=west]
  at (w1pt) {$W_1 = @W1_M1@,\;\mathrm{KS} = @KS_M1@$};

\begin{axis}[
  mresult,
  at={(9.68cm,1.14cm)},width=6.48cm,height=4.80cm,
  xmode=log,log basis x=10,
  xmin=16,xmax=2400,ymin=3.22,ymax=4.74,
  xtick={100,1000},xticklabels={$10^2$,$10^3$},
  ytick={3.4,3.6,3.8,4.0,4.2,4.4,4.6},
  xlabel={Girsanov IS trajectories $N_{\mathrm{IS}}$},
  ylabel={Failure probability $\hat{P}_f$ ($\times 10^{-6}$)},
  xlabel style={at={(axis description cs:0.5,-0.135)},anchor=north},
  ylabel style={at={(axis description cs:-0.155,0.5)},anchor=south},
  legend style={
    at={(0.03,0.04)},anchor=south west,
    draw=none,
    fill=white,fill opacity=0.88,text opacity=1,
    inner sep=1.6pt,row sep=0.3pt,cells={anchor=west},
    nodes={font=\fontsize{5.9}{6.8}\selectfont},
    legend image post style={scale=0.65},
  },
]
\addplot[draw=none,fill=black!3,forget plot] coordinates {
  (16,@SUS_LO@) (2400,@SUS_LO@) (2400,@SUS_HI@) (16,@SUS_HI@)
};
\addplot[black!45,dashed,line width=0.55pt,forget plot] coordinates {(16,@SUS_LO@) (2400,@SUS_LO@)};
\addplot[black!45,dashed,line width=0.55pt,forget plot] coordinates {(16,@SUS_HI@) (2400,@SUS_HI@)};
\addlegendimage{area legend,draw=black!45,line width=0.55pt,fill=black!3}
\addlegendentry{SuS ($N=@SUS_N@$)}

\addplot[black,solid,line width=1.15pt] coordinates {(16,@P_TRUE@) (2400,@P_TRUE@)};
\addlegendentry{Exact PDE (@P_TRUE_SCI@)}

\addplot[draw=none,fill=mteal!10,forget plot] coordinates {@POLY_IS@};
\addplot[white,solid,line width=2.40pt,forget plot] coordinates {@MEAN_IS@};
\addplot[mteal,solid,line width=1.45pt] coordinates {@MEAN_IS@};
\addlegendentry{LD-IS $\pm 1\,\mathrm{SE}$}

\draw[black,dotted,line width=0.78pt] (axis cs:500,3.22) -- (axis cs:500,4.74);
\addplot[only marks,mark=*,mark size=1.85pt,mark options={fill=mteal,draw=white,line width=0.65pt},forget plot] coordinates {(500,@Y_AT_500@)};

\draw[black,line width=0.52pt] (axis cs:1420,@BRK_LO@) -- (axis cs:1910,@BRK_LO@);
\draw[black,line width=0.52pt] (axis cs:1420,@BRK_HI@) -- (axis cs:1910,@BRK_HI@);
\draw[<->,>=Latex,black,line width=0.65pt]
  (axis cs:1650,@BRK_LO@) -- (axis cs:1650,@BRK_HI@);
\coordinate (se1pt) at (axis cs:1400,4.18);
\end{axis}

\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      align=center,inner sep=1.4pt,font=\fontsize{5.9}{6.9}\selectfont,anchor=east]
  at (se1pt) {\textbf{@SE_RATIO@$\times$ tighter SE}};

\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      align=center,inner sep=1.4pt,font=\fontsize{5.8}{6.8}\selectfont,anchor=center]
  at (12.17cm,5.15cm) {Mode B IS ($N_{\mathrm{IS}}=500$)\\\textbf{@VRF_E7@$\times 10^7$ VRF} $\cdot$ \textbf{@ESS_PCT@\% ESS}};

\end{tikzpicture}
\end{document}
"""
    repls = {
        "@REF_FILL_A@": ref_fill,
        "@VAN_A@": _fmt_coords(t_sub, van_pdf[idx_sub], "{:.4f}", "{:.4f}", y_cap=18.5),
        "@DON_A@": _fmt_coords(t_sub, don_pdf[idx_sub], "{:.4f}", "{:.4f}", y_cap=18.5),
        "@PIR_A@": _fmt_coords(t_sub, pir_pdf[idx_sub], "{:.4f}", "{:.4f}", y_cap=18.5),
        "@LD_A@": _fmt_coords(t_sub, ld_pdf[idx_sub], "{:.4f}", "{:.4f}", y_cap=18.5),
        "@REF_A@": _fmt_coords(t_sub, ref_pdf[idx_sub], "{:.4f}", "{:.4f}", y_cap=18.5),
        "@W1_M1@": f"{w1_m1:.3f}",
        "@KS_M1@": f"{ks_m1:.3f}",
        "@SUS_LO@": f"{p_sus - se_sus:.4f}",
        "@SUS_HI@": f"{p_sus + se_sus:.4f}",
        "@SUS_N@": f"{sus_rollouts:,}".replace(",", "{,}"),
        "@P_TRUE@": f"{p_true:.4f}",
        "@P_TRUE_SCI@": p_true_sci_tex,
        "@POLY_IS@": poly_is,
        "@MEAN_IS@": _fmt_coords(ns_i, rm_i, "{:d}", "{:.4f}"),
        "@Y_AT_500@": f"{float(np.interp(500.0, ns_i, rm_i)):.4f}",
        "@BRK_LO@": f"{p_sus - se_sus * 0.96:.4f}",
        "@BRK_HI@": f"{p_sus + se_sus * 0.96:.4f}",
        "@SE_RATIO@": f"{se_ratio:.1f}",
        "@VRF_E7@": f"{vrf_e7:.2f}",
        "@ESS_PCT@": f"{ess_pct:.1f}",
    }
    for k, v in repls.items():
        body = body.replace(k, v)

    tex_src = pps._tikz_preamble(height_cm=6.92) + body
    pps._compile_tikz_figure(tex_src, "fig_m1_fpft_and_is", out_dir.parent, out_dir)


def _write_latex_table(csv_path: Path, metrics: dict, out_tex: Path) -> None:
    """Generate clean booktabs LaTeX comparison table from real Milestone 1 CSV."""
    with csv_path.open("r", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))

    paradigm_order = [
        "MV-DeepONet",
        "Vanilla PI-DeepONet",
        "RBA-ModMLP BKE",
        "PirateNet-BKE",
        "DONIS",
        "CE-HJB",
        "Log-HJB + DONIS",
        "PirateNet-HJB",
        "Score-LogPDE",
        "DeepOKAN-HJB (Hard-BC)",
        "PirateNet-HJB (Hard-BC)",
        "Score-LogPDE (Hard-BC)",
        "LD-PI-DeepONet (1-Head)",
        "LD-PI-DeepONet (Warm-up)",
        "LD-PI-DeepONet (Full)",
    ]
    rank_map = {m: idx for idx, m in enumerate(paradigm_order)}
    rows = sorted(raw_rows, key=lambda r: rank_map.get(r["method"], 999))

    def fmt_col(vals: list[float], idx: int, fmt: str, lower_better: bool = True) -> str:
        order = np.argsort(vals if lower_better else [-v for v in vals])
        s = fmt.format(vals[idx]).replace(",", "{,}")
        if idx == order[0]:
            return f"\\textbf{{{s}}}"
        if idx == order[1]:
            return f"\\underline{{{s}}}"
        return f"${s}$" if vals[idx] < 0 else s

    lre_tail = [float(r["lre_1e6_1e4"]) for r in rows]
    mre_tail = [float(r["mre_1e6_1e4_pct"]) for r in rows]
    lre_mid = [float(r["lre_1e4_1e2"]) for r in rows]
    r2s = [float(r["r2_log"]) for r in rows]
    w1s = [float(r["fpft_w1"]) for r in rows]
    kss = [float(r["fpft_ks"]) for r in rows]
    lats = [float(r["latency_ms"]) for r in rows]

    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{4.2pt}",
        (
            r"  \caption{\textbf{Milestone 1 benchmark on 1D double-well escape ($\varepsilon \in [0.03, 0.15]$).}"
            r" Evaluated across 40 unseen parameter vectors against exact Crank--Nicolson PDE reference."
            r" Best neural surrogate in \textbf{bold}, second best \underline{underlined}."
            r" \emph{Notice that} linear BKE baselines degrade severely in $[10^{-6}, 10^{-4}]$, whereas \texttt{LD-PI-DeepONet} achieves low log-relative error at sub-millisecond latency.}"
        ),
        r"  \label{tab:milestone1_results}",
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
        "LD-PI-DeepONet (Full)": r"\textbf{LD-PI-DeepONet (Full)}",
    }
    for i, r in enumerate(rows):
        if r["method"] == "LD-PI-DeepONet (1-Head)":
            lines.append(r"    \cmidrule(lr){1-8}")
        name = display_map.get(r["method"], r["method"])
        c1 = fmt_col(lre_tail, i, "{:.3f}", True)
        c2 = fmt_col(mre_tail, i, "{:,.1f}", True)
        c3 = fmt_col(lre_mid, i, "{:.3f}", True)
        c4 = fmt_col(r2s, i, "{:.3f}", False)
        c5 = fmt_col(w1s, i, "{:.3f}", True)
        c6 = fmt_col(kss, i, "{:.3f}", True)
        c7 = fmt_col(lats, i, "{:.3f}", True)
        prefix = r"    \rowcolor{oursbg}" if r["method"] == "LD-PI-DeepONet (Full)" else "    "
        lines.append(f"{prefix}{name} & {c1} & {c2} & {c3} & {c4} & {c5} & {c6} & {c7} \\\\")

    vrf_med_str = f"{metrics['evaluation']['vrf_median']:,.0f}".replace(",", "{,}")
    ess_mean = metrics["evaluation"]["ess_mean_pct"]
    lines.extend([
        r"    \midrule",
        f"    \\multicolumn{{8}}{{l}}{{\\footnotesize Certified Girsanov IS ($N_{{\\mathrm{{IS}}}}=500$): median $\\mathrm{{VRF}} = {vrf_med_str}\\times$, mean $\\mathrm{{ESS}} = {ess_mean:.1f}\\%$.}} \\\\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ])
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    results_dir = Path("results")
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with (results_dir / "milestone1_metrics.json").open("r", encoding="utf-8") as f:
        metrics = json.load(f)
    plot_data_raw = np.load(results_dir / "milestone1_plot_data.npz")
    plot_data = {k: plot_data_raw[k] for k in plot_data_raw.files}
    fp_preds_p = results_dir / "rev_fp_plot_preds.npz"
    if fp_preds_p.exists():
        fpp = np.load(fp_preds_p, allow_pickle=False)
        for src_k, dst_k in [
            ("b1_score_logpde_hardbc_FP", "pred_score_logpde_hardbc"),
            ("b1_piratenet_hjb_hardbc_FP", "pred_piratenet_hjb_hardbc"),
            ("b1_cheby_deepokan_hjb_FP", "pred_deepokan_hjb"),
        ]:
            if src_k in fpp and dst_k in plot_data:
                plot_data[dst_k] = fpp[src_k]
    tr_p = results_dir / "rev_conv_traces_b1b2.npz"
    if tr_p.exists():
        trd = np.load(tr_p, allow_pickle=False)
        plot_data["conv_running_mean"] = trd["b1_rm"]
        plot_data["conv_running_se"] = trd["b1_rse"]
        plot_data["b1_vrf500"] = trd["b1_vrf500"]
        plot_data["b1_ess500"] = trd["b1_ess500"]
        plot_data["b1_se_ratio500"] = trd["b1_se_ratio500"]
    colloc_path = results_dir / "collocation_samples.npz"
    colloc_data = np.load(colloc_path) if colloc_path.exists() else None

    _make_tail_accuracy_figure(plot_data, metrics, fig_dir)
    _make_potential_and_tube_figure(plot_data, colloc_data, fig_dir)
    _make_fpft_and_is_figure(plot_data, metrics, fig_dir)
    _write_latex_table(results_dir / "milestone1_table.csv", metrics, results_dir / "milestone1_table.tex")
    print("Generated 3 figures and milestone1_table.tex in results/.")


if __name__ == "__main__":
    main()
