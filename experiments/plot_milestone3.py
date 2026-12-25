"""Generate publication-grade Milestone 3 figures, RUL LaTeX table, and break-even visualization."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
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


def _kde_2d(pts: np.ndarray, xg: np.ndarray, yg: np.ndarray) -> np.ndarray:
    """2D Gaussian KDE on meshgrid (xg, yg) in pure numpy."""
    p = np.asarray(pts, dtype=float)
    n = len(p)
    if n < 5:
        return np.zeros_like(xg)
    hx = max(0.9 * float(np.std(p[:, 0])) * (n ** (-1.0 / 6.0)), 0.06)
    hy = max(0.9 * float(np.std(p[:, 1])) * (n ** (-1.0 / 6.0)), 0.08)
    dx = (xg[..., None] - p[:, 0]) / hx
    dy = (yg[..., None] - p[:, 1]) / hy
    return np.mean(np.exp(-0.5 * (dx ** 2 + dy ** 2)), axis=-1) / (2.0 * np.pi * hx * hy)


def _draw_tail_residual_inset(
    ax_parent: plt.Axes,
    p_true: np.ndarray,
    plot_data: np.lib.npyio.NpzFile,
    specs: list[tuple[str, str, str]],
    xlim: tuple[float, float] = (-0.58, 0.22),
    bbox: list[float] | None = None,
) -> None:
    """Embed compact horizontal median+IQR log-residual distribution on [1e-6, 1e-4] probes."""
    mask = (p_true >= 1e-6) & (p_true <= 1e-4)
    if int(mask.sum()) < 5:
        return
    lt = np.log10(p_true[mask])
    ax_ins = ax_parent.inset_axes(bbox or [0.56, 0.18, 0.41, 0.31])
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
    rng = np.random.default_rng(13)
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


def _make_rul_corridor_figure(
    plot_data: np.lib.npyio.NpzFile,
    colloc_data: np.lib.npyio.NpzFile | None,
    out_dir: Path,
) -> None:
    """Paper Fig. 7: Hybrid TikZ/PGFPlots 2D RUL phase space, 2-channel control, Phase-2 tube, and load density."""
    import plot_paper_schematics as pps  # noqa: E402

    tex_dir = out_dir.parent / "tex_preview"
    tex_dir.mkdir(parents=True, exist_ok=True)

    l_can = float(plot_data["phase_l_fail"][0]) if "phase_l_fail" in plot_data else 1.22
    pot_cmap = fu.make_potential_cmap()

    xlim = (-0.55, 1.32)
    ylim = (-2.55, 2.65)
    pan_w_in, pan_h_in = 3.44 / 2.54 * 1.6, 4.38 / 2.54 * 1.6
    teal = "#1B4F72"
    teal_deep = "#123650"
    terracotta = "#8C3B2B"
    rose = "#555555"

    def _new_borderless_ax() -> tuple[plt.Figure, plt.Axes]:
        fig_p = plt.figure(figsize=(pan_w_in, pan_h_in), dpi=600)
        fig_p.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
        ax_p = fig_p.add_axes([0.0, 0.0, 1.0, 1.0])
        ax_p.set_axis_off()
        ax_p.set_xlim(*xlim)
        ax_p.set_ylim(*ylim)
        return fig_p, ax_p

    # Panel (a) rasterized interior: quasi-potential + 2-channel quiver + trajectories
    fig_a, ax_a = _new_borderless_ax()
    ax_a.axvspan(l_can, 1.32, color=fu.FAIL_ZONE_TINT, alpha=0.95, lw=0, zorder=1)
    if "phase_x1_grid" in plot_data:
        x1g = plot_data["phase_x1_grid"]
        x2g = plot_data["phase_x2_grid"]
        vex = np.clip(plot_data["phase_v_exact"], 0.0, 0.9)
        vpred = np.clip(plot_data["phase_v_pred"], 0.0, 0.9)
        ax_a.contourf(
            x1g, x2g, vex, levels=np.linspace(0.0, 0.64, 17),
            cmap=pot_cmap, alpha=0.92, extend="max", zorder=2,
        )
        ax_a.contour(
            x1g, x2g, vpred, levels=[0.15, 0.30, 0.45],
            colors=fu.BLACK, linestyles=":", linewidths=0.80, alpha=0.72, zorder=3,
        )
        dv_dx1, dv_dx2 = np.gradient(vpred, x1g[:, 0], x2g[0, :])
        ii = np.linspace(38, x1g.shape[0] - 12, 5, dtype=int)
        jj = np.linspace(10, x1g.shape[1] - 11, 5, dtype=int)
        qx = x1g[np.ix_(ii, jj)]
        qy = x2g[np.ix_(ii, jj)]
        qu = -(0.55 ** 2) * dv_dx1[np.ix_(ii, jj)]
        qv = -(0.90 ** 2) * dv_dx2[np.ix_(ii, jj)]
        ax_a.quiver(
            qx, qy, qu, qv, color="#FFFFFF", alpha=0.96,
            scale=2.2, width=0.0110, headwidth=3.8, headlength=4.2, pivot="middle", zorder=5,
        )
        ax_a.quiver(
            qx, qy, qu, qv, color=fu.BLACK, alpha=0.98,
            scale=2.2, width=0.0058, headwidth=3.2, headlength=3.6, pivot="middle", zorder=6,
        )
    if "phase_traj_hist" in plot_data:
        trajs = plot_data["phase_traj_hist"]
        for p_idx in range(min(6, trajs.shape[1])):
            fu.plot_halo_curve(
                ax_a, trajs[:, p_idx, 0], trajs[:, p_idx, 1],
                color=terracotta, ls="-", lw=1.18, zorder=4,
                halo=(p_idx < 2), halo_extra=0.95, alpha=0.92,
            )
    ax_a.plot([l_can, l_can], [-2.55, 2.68], color=fu.BLACK, lw=1.25, ls="--", zorder=7)
    ax_a.scatter([0.0], [0.0], color=fu.BLACK, s=28, edgecolors="white", linewidths=0.60, zorder=8)
    fig_a.savefig(tex_dir / "fig_m3_pa.png", dpi=600)
    plt.close(fig_a)

    fig_cb = plt.figure(figsize=(0.24, 3.00), dpi=600)
    fig_cb.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    ax_cb = fig_cb.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_cb.set_axis_off()
    cb_grad = np.linspace(0.0, 0.64, 256)[:, None] * np.ones((1, 8))
    ax_cb.imshow(cb_grad, origin="lower", aspect="auto", cmap=pot_cmap, vmin=0.0, vmax=0.64, alpha=0.92)
    fig_cb.savefig(tex_dir / "fig_m3_cb.png", dpi=600)
    plt.close(fig_cb)

    # Panel (b) rasterized interior: Baseline collocation
    fig_b, ax_b = _new_borderless_ax()
    rng = np.random.default_rng(7)
    d_x2_all = np.zeros(10)
    f_x2_all = np.zeros(10)
    if colloc_data is not None and "donis_x1" in colloc_data:
        l_d = colloc_data["donis_xi"][:, 3]
        d_x2_all = colloc_data["donis_x2"]
        n_d = min(750, len(l_d))
        id_d = rng.choice(len(l_d), size=n_d, replace=False)
        ax_b.scatter(
            colloc_data["donis_x1"][id_d] / l_d[id_d] * l_can,
            d_x2_all[id_d],
            s=6.8, color=terracotta, marker="o", alpha=0.40, linewidths=0.0, zorder=2,
        )
    if colloc_data is not None and "fipinns_x1" in colloc_data:
        l_f = colloc_data["fipinns_xi"][:, 3]
        f_x2_all = colloc_data["fipinns_x2"]
        n_f = min(750, len(l_f))
        id_f = rng.choice(len(l_f), size=n_f, replace=False)
        ax_b.scatter(
            colloc_data["fipinns_x1"][id_f] / l_f[id_f] * l_can,
            f_x2_all[id_f],
            s=7.8, color=rose, marker="^", alpha=0.42, linewidths=0.0, zorder=3,
        )
    ax_b.plot([l_can, l_can], [-2.55, 2.68], color=fu.BLACK, lw=1.25, ls="--", zorder=6)
    ax_b.scatter([0.0], [0.0], color=fu.BLACK, s=28, edgecolors="white", linewidths=0.60, zorder=7)
    fig_b.savefig(tex_dir / "fig_m3_pb.png", dpi=600)
    plt.close(fig_b)

    # Panel (c) rasterized interior: Phase-2 tube + 2D KDE contour
    fig_c, ax_c = _new_borderless_ax()
    tc_x2 = np.zeros(10)
    if "phase_tube_cloud" in plot_data:
        tc = plot_data["phase_tube_cloud"]
        tc_x2 = tc[:, 1]
        n_c = min(1600, len(tc))
        id_c = rng.choice(len(tc), size=n_c, replace=False)
        ax_c.scatter(
            tc[id_c, 0], tc[id_c, 1],
            s=6.8, color=teal, alpha=0.36, linewidths=0.0, zorder=2,
        )
        gx, gy = np.meshgrid(np.linspace(-0.50, l_can, 70), np.linspace(-1.20, 1.20, 60))
        kde_sub = tc[rng.choice(len(tc), size=min(2500, len(tc)), replace=False)]
        zz = fu.kde_2d(kde_sub, gx, gy, min_hx=0.06, min_hy=0.08)
        z_max = float(np.max(zz))
        if z_max > 0:
            ax_c.contourf(
                gx, gy, zz, levels=[0.22 * z_max, 0.52 * z_max, z_max * 1.1],
                colors=["#DCE7EE", teal], alpha=0.18, zorder=3,
            )
            ax_c.contour(
                gx, gy, zz, levels=[0.25 * z_max, 0.55 * z_max],
                colors=teal_deep, linewidths=1.00, alpha=0.95, zorder=4,
            )
    if "phase_traj_hist" in plot_data:
        trajs = plot_data["phase_traj_hist"]
        for p_idx in range(min(4, trajs.shape[1])):
            fu.plot_halo_curve(
                ax_c, trajs[:, p_idx, 0], trajs[:, p_idx, 1],
                color=fu.BLACK, ls="-", lw=0.98, zorder=5,
                halo=(p_idx == 0), halo_extra=0.90, alpha=0.82,
            )
    ax_c.plot([l_can, l_can], [-2.55, 2.68], color=fu.BLACK, lw=1.25, ls="--", zorder=6)
    ax_c.axhline(0.0, color=fu.WALL_COLOR, lw=0.75, ls=":")
    ax_c.scatter([0.0], [0.0], color=fu.BLACK, s=28, edgecolors="white", linewidths=0.60, zorder=7)
    fig_c.savefig(tex_dir / "fig_m3_pc.png", dpi=600)
    plt.close(fig_c)

    # Vector marginal load-density p(x2)
    y_grid = np.linspace(-2.55, 2.62, 120)
    k_d = fu.kde_1d(d_x2_all, y_grid, min_bw=0.04)
    k_f = fu.kde_1d(f_x2_all, y_grid, min_bw=0.04)
    k_ld = fu.kde_1d(tc_x2, y_grid, min_bw=0.04)
    peak_ld = max(float(np.max(k_ld)), 1e-6)
    k_d_n = k_d / peak_ld
    k_f_n = k_f / peak_ld
    k_ld_n = k_ld / peak_ld
    ratio_sig = float(np.std(d_x2_all) / max(float(np.std(tc_x2)), 1e-6))

    def _xy_coords(xs: np.ndarray, ys: np.ndarray) -> str:
        return " ".join(f"({float(x):.4f},{float(y):.4f})" for x, y in zip(xs, ys))

    ld_fill_poly = f"(0.0000,{y_grid[0]:.4f}) " + _xy_coords(k_ld_n, y_grid) + f" (0.0000,{y_grid[-1]:.4f})"

    body = r"""
\definecolor{mrose}{HTML}{555555}
\begin{document}
\begin{tikzpicture}
\useasboundingbox (0,0) rectangle (16.51cm,6.62cm);

\node[head] at (0.20cm,6.24cm) {(a) Potential \& $-D_\Sigma\nabla_x \hat{V}_\Phi$};
\node[head] at (6.42cm,6.24cm) {(b) Baseline collocation};
\node[head] at (10.34cm,6.24cm) {(c) Phase-2 tube \& load density};

% Compact overhead keys above Panels (b) & (c) (eliminates top interior gap!)
\node[anchor=center,font=\fontsize{5.9}{6.8}\selectfont] at (8.14cm,5.74cm) {
  \tikz[baseline=-0.5ex]\draw[morange,fill=morange] (0,0) circle[radius=1.5pt];\ DONIS ($L_2$)\quad
  \tikz[baseline=-0.3ex]\fill[mrose] (0,-1.5pt) -- (1.8pt,1.5pt) -- (-1.8pt,1.5pt) -- cycle;\ FI-PINNs ($\Omega_F$)
};
\node[anchor=center,font=\fontsize{6.0}{6.8}\selectfont] at (12.06cm,5.74cm) {
  \tikz[baseline=-0.5ex]\draw[mteal,fill=mteal] (0,0) circle[radius=1.55pt];\ LD Tube $\tilde{\mathbb{P}}$
};

% Panel (a): Potential contour + 2-channel control
\begin{axis}[
  mresult,
  ymajorgrids=false,xmajorgrids=false,
  at={(1.22cm,1.10cm)},width=3.44cm,height=4.38cm,
  xmin=-0.55,xmax=1.32,ymin=-2.55,ymax=2.65,
  xtick={-0.5,0.0,0.5,1.0},
  ytick={-2,-1,0,1,2},
  xlabel={Log-crack $x_1 = \log(a/a_0)$},
  ylabel={Stochastic load $x_2$},
  xlabel style={at={(axis description cs:0.5,-0.14)},anchor=north},
  ylabel style={at={(axis description cs:-0.20,0.5)},anchor=south},
]
\addplot[forget plot] graphics [xmin=-0.55,xmax=1.32,ymin=-2.55,ymax=2.65] {fig_m3_pa.png};
\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      inner sep=1.4pt,font=\fontsize{6.2}{7.2}\selectfont\bfseries,anchor=north east]
  at (axis cs:@LFAIL_BADGE@,2.46) {$L_{\mathrm{fail}}$};
\end{axis}

% Colorbar for Panel (a)
\begin{axis}[
  mresult,
  ymajorgrids=false,xmajorgrids=false,
  axis y line*=right,axis x line=none,
  at={(4.76cm,1.10cm)},width=0.20cm,height=4.38cm,
  xmin=0,xmax=1,ymin=0,ymax=0.64,
  ytick={0.0,0.2,0.4,0.6},
  yticklabels={0.0,0.2,0.4,0.6},
  yticklabel style={font=\fontsize{6.4}{7.6}\selectfont},
]
\addplot[forget plot] graphics [xmin=0,xmax=1,ymin=0,ymax=0.64] {fig_m3_cb.png};
\draw[black,line width=0.48pt] (axis cs:0,0) rectangle (axis cs:1,0.64);
\end{axis}
\node[rotate=90,anchor=center,font=\fontsize{7.1}{8.4}\selectfont] at (5.74cm,3.29cm) {$\hat{V}_\Phi(x_1, x_2, T)$};

% Panel (b): Baseline collocation
\begin{axis}[
  mresult,
  ymajorgrids=false,xmajorgrids=false,
  at={(6.42cm,1.10cm)},width=3.44cm,height=4.38cm,
  xmin=-0.55,xmax=1.32,ymin=-2.55,ymax=2.65,
  xtick={-0.5,0.0,0.5,1.0},
  ytick={-2,-1,0,1,2},
  yticklabels=\empty,
  xlabel={Log-crack $x_1$},
  xlabel style={at={(axis description cs:0.5,-0.14)},anchor=north},
]
\addplot[forget plot] graphics [xmin=-0.55,xmax=1.32,ymin=-2.55,ymax=2.65] {fig_m3_pb.png};
\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      inner sep=1.4pt,font=\fontsize{6.0}{7.0}\selectfont\bfseries,anchor=south west]
  at (axis cs:-0.47,-2.38) {$\sigma_{x_2} = @SIGMA_D@$};
\end{axis}

% Panel (c): Phase-2 tube
\begin{axis}[
  mresult,
  ymajorgrids=false,xmajorgrids=false,
  at={(10.34cm,1.10cm)},width=3.44cm,height=4.38cm,
  xmin=-0.55,xmax=1.32,ymin=-2.55,ymax=2.65,
  xtick={-0.5,0.0,0.5,1.0},
  ytick={-2,-1,0,1,2},
  yticklabels=\empty,
  xlabel={Log-crack $x_1$},
  xlabel style={at={(axis description cs:0.5,-0.14)},anchor=north},
]
\addplot[forget plot] graphics [xmin=-0.55,xmax=1.32,ymin=-2.55,ymax=2.65] {fig_m3_pc.png};
\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      inner sep=1.4pt,font=\fontsize{6.0}{7.0}\selectfont\bfseries,anchor=south west]
  at (axis cs:-0.47,-2.38) {$\sigma_{x_2} = @SIGMA_LD@$ (tube)};
\end{axis}

% Marginal p(x2) vector panel
\begin{axis}[
  mresult,
  ymajorgrids=false,xmajorgrids=false,
  at={(13.98cm,1.10cm)},width=1.96cm,height=4.38cm,
  xmin=0.0,xmax=1.08,ymin=-2.55,ymax=2.65,
  xtick={0.0,1.0},
  xticklabels={0,1},
  ytick={-2,-1,0,1,2},
  yticklabels=\empty,
  xlabel={$p(x_2)$},
  xlabel style={at={(axis description cs:0.5,-0.14)},anchor=north},
]
\draw[mgrey,dotted,line width=0.58pt] (axis cs:0.0,0.0) -- (axis cs:1.08,0.0);
\addplot[morange,dashed,line width=1.10pt] coordinates {@D_CURVE@};
\addplot[mrose,dashdotted,line width=1.00pt] coordinates {@F_CURVE@};
\addplot[white,solid,line width=2.55pt,forget plot] coordinates {@LD_CURVE@};
\addplot[mteal,solid,line width=1.45pt] coordinates {@LD_CURVE@};
\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      align=center,inner sep=1.4pt,font=\fontsize{6.0}{7.0}\selectfont\bfseries,anchor=east]
  at (axis cs:1.02,1.52) {@RATIO_SIG@$\times$\\tighter};
\end{axis}

\end{tikzpicture}
\end{document}
"""
    tex_src = pps._tikz_preamble(6.62) + (
        body.replace("@LFAIL_BADGE@", f"{l_can - 0.06:.4f}")
        .replace("@SIGMA_D@", f"{np.std(d_x2_all):.2f}")
        .replace("@SIGMA_LD@", f"{np.std(tc_x2):.2f}")
        .replace("@LD_FILL@", ld_fill_poly)
        .replace("@D_CURVE@", _xy_coords(k_d_n, y_grid))
        .replace("@F_CURVE@", _xy_coords(k_f_n, y_grid))
        .replace("@LD_CURVE@", _xy_coords(k_ld_n, y_grid))
        .replace("@RATIO_SIG@", f"{ratio_sig:.1f}")
    )
    pps._compile_tikz_figure(tex_src, "fig_m3_rul_corridor", out_dir.parent, out_dir)



def _make_tail_accuracy_figure_rul(plot_data: np.lib.npyio.NpzFile, metrics: dict, out_dir: Path) -> None:
    """Paper Fig. 8: Native TikZ/PGFPlots 2D RUL Log-parity plot & stratified LRE."""
    series_specs = [
        ("pred_data_driven", "data_driven", "Data-Driven"),
        ("pred_deepokan_hjb", "deepokan_hjb", "Cheby-DeepOKAN-HJB (HBC, FP)"),
        ("pred_vanilla_bke", "vanilla_bke", "Vanilla BKE"),
        ("pred_piratenet_bke", "piratenet_bke", "PirateNet-BKE"),
        ("pred_piratenet_hjb_hardbc", "piratenet_hjb_hardbc", "PirateNet-HJB (HBC, FP)"),
        ("pred_score_logpde_hardbc", "score_logpde_hardbc", "Log-PDE (HBC, FP)"),
        ("pred_donis_bke", "donis_bke", "DONIS"),
        ("pred_mv_deeponet", "mv_deeponet", "MV-DeepONet"),
        ("pred_ce_hjb", "ce_hjb", "CE-HJB"),
        ("pred_score_logpde", "score_logpde", "Unscaled Log-PDE"),
        ("pred_hjb_donis", "hjb_donis", "Log-HJB+DONIS"),
        ("pred_ld_full", "ld_full", "LD-Full (Ours)"),
    ]
    inset_specs = [
        ("pred_ld_full", "LD-Full"),
        ("pred_score_logpde_hardbc", "Log-PDE-HBC"),
        ("pred_piratenet_hjb_hardbc", "Pirate-HBC"),
        ("pred_ce_hjb", "CE-HJB"),
    ]
    fu.render_tail_accuracy_tikz(
        stem="fig_m3_tail_accuracy",
        bench_tag="2D RUL",
        plot_data=plot_data,
        metrics=metrics,
        out_dir=out_dir,
        series_specs=series_specs,
        inset_specs=inset_specs,
        inset_xlim=(-0.56, 0.48),
        parity_xlabel=r"PDE Reference $\log_{10} P_f^{\mathrm{true}}$",
        lre_xlabel="Failure probability regime (2D RUL)",
        parity_ylim=(-12.9, 0.45),
        parity_yticks=(-12, -10, -8, -6, -4, -2, 0),
        lre_ylim=(0.008, 18.0),
        lre_yticks=(0.01, 0.1, 1.0, 10.0),
        lre_yticklabels=(r"$10^{-2}$", r"$10^{-1}$", r"$10^{0}$", r"$10^{1}$"),
        tail_callout_y=-3.35,
        zero_floor_callout=True,
        ratio_style="callout",
        exclude_warmup_from_best=False,
        inset_seed=13,
        height_cm=7.78,
    )


def _make_fpft_and_breakeven_figure(plot_data: np.lib.npyio.NpzFile, metrics: dict, out_dir: Path) -> None:
    """Paper Fig. 10: Native TikZ/PGFPlots RUL FPFT PDF recovery & Amortized Break-Even with Mode B IS inset."""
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

    def _norm_pdf(y: np.ndarray) -> np.ndarray:
        y_pos = np.maximum(y, 0.0)
        m = float(np.trapezoid(y_pos, t))
        return y_pos / m if m > 1e-12 else y_pos

    ref_pdf = _norm_pdf(plot_data["fpft_pdf_true"])
    ld_pdf = _norm_pdf(plot_data["fpft_pdf_ld_full"])
    dd_pdf = _norm_pdf(plot_data["fpft_pdf_data_driven"]) if "fpft_pdf_data_driven" in plot_data else np.zeros_like(t)
    van_pdf = _norm_pdf(plot_data["fpft_pdf_vanilla_bke"])
    fi_pdf = _norm_pdf(plot_data["fpft_pdf_fipinns_bke"]) if "fpft_pdf_fipinns_bke" in plot_data else np.zeros_like(t)
    don_pdf = _norm_pdf(plot_data["fpft_pdf_donis_bke"])
    pir_pdf = _norm_pdf(plot_data["fpft_pdf_piratenet_hjb_hardbc"]) if "fpft_pdf_piratenet_hjb_hardbc" in plot_data else np.zeros_like(t)

    # Shaded fill polygon under reference FPFT density
    ref_fill = (
        f"({float(t[0]):.4f},0.0000) "
        + _fmt_coords(t, ref_pdf, "{:.4f}", "{:.4f}", y_cap=5.0)
        + f" ({float(t[-1]):.4f},0.0000)"
    )

    # Subsample evenly every 2 points for smooth clean lines and markevery=6 (every 12 original)
    t_sub = t[::2]
    if t_sub[-1] != t[-1]:
        idx_sub = np.append(np.arange(0, len(t), 2), len(t) - 1)
    else:
        idx_sub = np.arange(0, len(t), 2)

    w1_m3 = float(metrics["evaluation"]["tail_summary"]["ld_full"]["fpft_w1_mean"])
    ks_m3 = float(metrics["evaluation"]["tail_summary"]["ld_full"]["fpft_ks_mean"])

    be_sync_path = out_dir.parent / "revision_breakeven_synced.json"
    if be_sync_path.exists():
        b3_be = json.loads(be_sync_path.read_text(encoding="utf-8"))["b3"]
    else:
        be_list = metrics["evaluation"]["breakeven_analysis"]
        b3_be = next((b for b in be_list if b["benchmark"].startswith("B3")), be_list[-1])
    t_train = float(b3_be["ld_train_time_s"])
    t_sus = float(b3_be["sus_time_per_query_s"])
    t_is_eq = float(b3_be["is_eq_se_time_s"])
    t_surr = float(b3_be["surrogate_ms_per_query"]) * 1e-3
    n_star_surr = float(b3_be["n_query_breakeven_surrogate"])
    n_star_is = float(b3_be["n_query_breakeven_is_eq_se"])
    n_star_is_lbl = r"$\infty$" if not np.isfinite(n_star_is) or n_star_is > 999 else f"{n_star_is:.1f}"
    y_max_b3 = max(1350.0, 300.0 * t_sus * 1.12, (t_train + 300.0 * t_is_eq) * 1.05 if np.isfinite(t_is_eq) and t_is_eq < t_sus else 0.0)

    nq_line = np.array([1.0, 300.0])
    nq_wedge = np.array([n_star_surr, 300.0, 300.0, n_star_surr])
    y_wedge = np.array([
        n_star_surr * t_sus,
        300.0 * t_sus,
        t_train + 300.0 * t_surr,
        t_train + n_star_surr * t_surr,
    ])
    sp_300 = (300.0 * t_sus) / max(t_train + 300.0 * t_surr, 1e-6)
    y_surr_290 = t_train + 290.0 * t_surr
    y_sus_290 = 290.0 * t_sus

    # Mode B IS convergence inset arrays
    rm = plot_data["conv_running_mean"] * 1e5
    rse = plot_data["conv_running_se"] * 1e5
    ns = np.arange(1, len(rm) + 1)
    p_true = float(plot_data["conv_pf_pde"][0]) * 1e5
    p_sus = float(plot_data["conv_pf_sus"][0]) * 1e5
    se_sus = float(plot_data["conv_se_sus"][0]) * 1e5
    case2 = metrics["evaluation"]["rare_is_cases"][2]
    vrf_e4 = float(case2["vrf"]) / 1e4
    ess_pct = float(case2["ess_pct"])
    b3_conv_p = out_dir.parent / "rev_b3_converged.json"
    if b3_conv_p.exists():
        b3c = json.loads(b3_conv_p.read_text(encoding="utf-8"))
        pf_adi = float(b3c["r_pf_new_adi480"][2])
        p_true = pf_adi * 1e5
        se_500 = float(case2["se_is"])
        vrf_e4 = (pf_adi * (1.0 - pf_adi) / (500.0 * se_500 * se_500)) / 1e4
    idx_ins = np.unique(np.geomspace(20, len(rm), num=64, dtype=int)) - 1
    ns_i = ns[idx_ins]
    rm_i = rm[idx_ins]
    lo_i = rm_i - rse[idx_ins]
    hi_i = rm_i + rse[idx_ins]
    ins_poly = (
        _fmt_coords(ns_i, hi_i, "{:d}", "{:.4f}")
        + " "
        + _fmt_coords(ns_i[::-1], lo_i[::-1], "{:d}", "{:.4f}")
    )
    ins_ymin = min(float(np.min(lo_i)), p_sus - se_sus) * 0.96
    ins_ymax = max(p_true, p_sus + se_sus) * 1.03

    body = r"""
\definecolor{mrose}{HTML}{555555}
\definecolor{msea}{HTML}{4A7A96}
\begin{document}
\begin{tikzpicture}
\useasboundingbox (0,0) rectangle (16.51cm,7.00cm);

\node[head] at (0.25cm,6.62cm) {(a) RUL first-passage failure-time density};
\node[head] at (8.55cm,6.62cm) {(b) Amortized query break-even (2D RUL)};

\begin{axis}[
  mresult,
  at={(1.52cm,1.16cm)},width=6.40cm,height=4.86cm,
  xmin=0.15,xmax=4.12,ymin=-0.10,ymax=3.68,
  xtick={0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0},
  ytick={0.0,0.5,1.0,1.5,2.0,2.5,3.0,3.5},
  xlabel={RUL failure time $t$},
  ylabel={Normalized FPFT density $\tilde{f}_{\tau_D}(t)$},
  xlabel style={at={(axis description cs:0.5,-0.135)},anchor=north},
  ylabel style={at={(axis description cs:-0.15,0.5)},anchor=south},
  legend style={
    at={(0.12,0.98)},anchor=north west,
    draw=none,fill=white,fill opacity=0.92,text opacity=1,
    inner sep=1.4pt,column sep=3pt,row sep=0.2pt,cells={anchor=west},
    nodes={font=\fontsize{5.9}{6.8}\selectfont},
    legend image post style={scale=0.68},
  },
  legend columns=2,
]
\addplot[mrose!65,densely dotted,line width=0.88pt,opacity=0.72] coordinates {@DD_A@};
\addlegendentry{Data-Driven}

\addplot[mblue!80,densely dashed,line width=0.98pt,opacity=0.80] coordinates {@PIR_A@};
\addlegendentry{PirateNet-HJB (HBC)}

\addplot[mgrey,dotted,line width=0.88pt,opacity=0.72] coordinates {@VAN_A@};
\addlegendentry{Vanilla BKE}

\addplot[white,solid,line width=2.45pt,forget plot] coordinates {@LD_A@};
\addplot[mteal,solid,line width=1.55pt,mark=pentagon*,mark repeat=6,mark size=1.85pt,mark options={solid,fill=white}]
  coordinates {@LD_A@};
\addlegendentry{LD-Full (Ours)}

\addplot[mrose,dashdotted,line width=0.90pt,opacity=0.72] coordinates {@FI_A@};
\addlegendentry{FI-PINNs}

\addplot[black,densely dotted,line width=1.25pt] coordinates {@REF_A@};
\addlegendentry{Rect.\ PDE Ref.}

\addplot[morange,dashed,line width=0.92pt,opacity=0.74] coordinates {@DON_A@};
\addlegendentry{DONIS}

\end{axis}

\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      align=left,inner sep=1.4pt,font=\fontsize{6.0}{7.0}\selectfont\bfseries,anchor=center]
  at (3.67cm,3.82cm) {$W_1 = @W1_M3@$\\$\mathrm{KS} = @KS_M3@$};

\begin{axis}[
  mresult,
  at={(9.68cm,1.16cm)},width=6.48cm,height=4.86cm,
  xmin=-8,xmax=308,ymin=-55,ymax=1420,
  xtick={0,50,100,150,200,250,300},
  ytick={0,300,600,900,1200},
  yticklabels={0,300,600,900,1200},
  xlabel={Number of unseen RUL queries $N_{\mathrm{query}}$},
  ylabel={Cumulative wall-clock time (s)},
  xlabel style={at={(axis description cs:0.5,-0.135)},anchor=north},
  ylabel style={at={(axis description cs:-0.155,0.5)},anchor=south},
  legend style={
    at={(0.985,0.015)},anchor=south east,
    draw=none,
    fill=white,fill opacity=0.88,text opacity=1,
    inner sep=1.3pt,row sep=-0.4pt,cells={anchor=west},
    nodes={font=\fontsize{5.6}{6.4}\selectfont},
    legend image post style={scale=0.58},
  },
]
\addplot[morange,dashed,line width=1.18pt] coordinates {@SUS_B@};
\addlegendentry{Subset Sim.\ (@T_SUS@s/q)}

\addplot[mblue,dashdotted,line width=1.08pt] coordinates {@IS_B@};
\addlegendentry{LD+IS (eq-SE, @T_IS@s/q)}

\addplot[white,solid,line width=2.40pt,forget plot] coordinates {@SURR_B@};
\addplot[mteal,solid,line width=1.65pt] coordinates {@SURR_B@};
\addlegendentry{LD-Full Surrogate ($N^*=@NSTAR_SURR@$)}

\draw[black,dotted,line width=0.72pt] (axis cs:@NSTAR_VAL@,-55) -- (axis cs:@NSTAR_VAL@,@Y_STAR_VAL@);
\addplot[only marks,mark=*,mark size=1.85pt,mark options={fill=black,draw=white,line width=0.55pt},forget plot] coordinates {(@NSTAR_VAL@,@Y_STAR_VAL@)};

\coordinate (nstar3pt) at (axis cs:60,120);
\coordinate (nstar3arr) at (axis cs:@NSTAR_ARR_X@,@Y_STAR_ARR_Y@);

% Double-arrow speedup bracket at N=290
\draw[black,line width=0.52pt] (axis cs:283,@Y_SURR_290_LO@) -- (axis cs:297,@Y_SURR_290_LO@);
\draw[black,line width=0.52pt] (axis cs:283,@Y_SUS_290_HI@) -- (axis cs:297,@Y_SUS_290_HI@);
\draw[<->,>=Latex,black,line width=0.65pt]
  (axis cs:290,@Y_SURR_290_LO@) -- (axis cs:290,@Y_SUS_290_HI@);
\coordinate (sp300pt) at (axis cs:246,@Y_MID_290@);
\end{axis}

\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      align=center,inner sep=1.4pt,font=\fontsize{5.9}{6.9}\selectfont\bfseries] (nstarbox)
  at (nstar3pt) {$N^* = @NSTAR_SURR@$};
\draw[->,>=Latex,black,line width=0.58pt] (nstarbox.north east) -- (nstar3arr);

\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      align=center,inner sep=1.4pt,font=\fontsize{5.9}{6.9}\selectfont]
  at (sp300pt) {\textbf{@SP_300@$\times$ faster}\\at $N=300$};

% Frameless opaque white mask for Mode B IS convergence inset in upper-left of panel (b)
\fill[white,fill opacity=1]
  (9.74cm,3.84cm) rectangle (13.10cm,5.98cm);
\node[font=\fontsize{5.6}{6.4}\selectfont\bfseries,anchor=south] at (11.42cm,5.68cm)
  {IS: $@VRF_E4@\times 10^4$ VRF, $@ESS_PCT@$\% ESS};

\begin{axis}[
  mresult,
  at={(10.94cm,4.48cm)},width=1.98cm,height=1.16cm,
  xmode=log,log basis x=10,
  xmin=18,xmax=2200,ymin=@INS_YMIN@,ymax=@INS_YMAX@,
  xtick={100,1000},xticklabels={$10^2$,$10^3$},
  ytick={2.5,3.0,3.5,4.0},
  ymajorgrids=false,
  tick label style={font=\fontsize{5.5}{6.3}\selectfont},
  label style={font=\fontsize{5.8}{6.6}\selectfont},
  major tick length=1.6pt,
  xlabel={Mode B $N_{\mathrm{IS}}$},ylabel={$\hat{P}_f\,(\times 10^{-5})$},
  xlabel style={at={(axis description cs:0.5,-0.32)},anchor=north},
  ylabel style={at={(axis description cs:-0.33,0.5)},anchor=south},
]
\addplot[draw=none,fill=black!3] coordinates {
  (18,@SUS_BAND_LO@) (2200,@SUS_BAND_LO@) (2200,@SUS_BAND_HI@) (18,@SUS_BAND_HI@)
};
\addplot[draw=none,fill=mteal!10] coordinates {@INS_POLY@};
\addplot[black,solid,line width=0.80pt] coordinates {(18,@P_TRUE@) (2200,@P_TRUE@)};
\addplot[black,dotted,line width=0.65pt] coordinates {(500,@INS_YMIN@) (500,@INS_YMAX@)};
\addplot[mteal,solid,line width=1.05pt] coordinates {@INS_MEAN@};
\addplot[only marks,mark=*,mark size=1.45pt,mark options={fill=mteal,draw=white,line width=0.50pt},forget plot] coordinates {(500,@Y_INS_500@)};
\end{axis}

\end{tikzpicture}
\end{document}
"""
    repls = {
        "@REF_FILL_A@": ref_fill,
        "@DD_A@": _fmt_coords(t_sub, dd_pdf[idx_sub], "{:.4f}", "{:.4f}", y_cap=4.6),
        "@PIR_A@": _fmt_coords(t_sub, pir_pdf[idx_sub], "{:.4f}", "{:.4f}", y_cap=4.6),
        "@VAN_A@": _fmt_coords(t_sub, van_pdf[idx_sub], "{:.4f}", "{:.4f}", y_cap=4.6),
        "@LD_A@": _fmt_coords(t_sub, ld_pdf[idx_sub], "{:.4f}", "{:.4f}", y_cap=4.6),
        "@FI_A@": _fmt_coords(t_sub, fi_pdf[idx_sub], "{:.4f}", "{:.4f}", y_cap=4.6),
        "@REF_A@": _fmt_coords(t_sub, ref_pdf[idx_sub], "{:.4f}", "{:.4f}", y_cap=4.6),
        "@DON_A@": _fmt_coords(t_sub, don_pdf[idx_sub], "{:.4f}", "{:.4f}", y_cap=4.6),
        "@W1_M3@": f"{w1_m3:.4f}",
        "@KS_M3@": f"{ks_m3:.4f}",
        "@WEDGE_B@": _fmt_coords(nq_wedge, y_wedge, "{:.2f}", "{:.2f}"),
        "@SUS_B@": _fmt_coords(nq_line, nq_line * t_sus, "{:.1f}", "{:.2f}"),
        "@IS_B@": _fmt_coords(nq_line, t_train + nq_line * t_is_eq, "{:.1f}", "{:.2f}"),
        "@SURR_B@": _fmt_coords(nq_line, t_train + nq_line * t_surr, "{:.1f}", "{:.2f}"),
        "@T_SUS@": f"{t_sus:.2f}",
        "@T_IS@": f"{t_is_eq:.2f}",
        "@NSTAR_IS@": n_star_is_lbl,
        "@NSTAR_SURR@": f"{n_star_surr:.1f}",
        "@NSTAR_VAL@": f"{n_star_surr:.3f}",
        "@Y_STAR_VAL@": f"{n_star_surr * t_sus:.2f}",
        "@NSTAR_ARR_X@": f"{n_star_surr - 2.5:.2f}",
        "@Y_STAR_ARR_Y@": f"{n_star_surr * t_sus - 28.0:.2f}",
        "@Y_SURR_290_LO@": f"{y_surr_290 * 1.05:.2f}",
        "@Y_SUS_290_HI@": f"{y_sus_290 * 0.96:.2f}",
        "@Y_MID_290@": f"{0.52 * (y_surr_290 + y_sus_290):.2f}",
        "@SP_300@": f"{sp_300:.1f}",
        "@VRF_E4@": f"{vrf_e4:.2f}",
        "@ESS_PCT@": f"{ess_pct:.1f}",
        "@INS_YMIN@": f"{ins_ymin:.4f}",
        "@INS_YMAX@": f"{ins_ymax:.4f}",
        "@SUS_BAND_LO@": f"{p_sus - se_sus:.4f}",
        "@SUS_BAND_HI@": f"{p_sus + se_sus:.4f}",
        "@INS_POLY@": ins_poly,
        "@P_TRUE@": f"{p_true:.4f}",
        "@INS_MEAN@": _fmt_coords(ns_i, rm_i, "{:d}", "{:.4f}"),
        "@Y_INS_500@": f"{float(np.interp(500.0, ns_i, rm_i)):.4f}",
    }
    for k, v in repls.items():
        body = body.replace(k, v)

    tex_src = pps._tikz_preamble(height_cm=7.00) + body
    pps._compile_tikz_figure(tex_src, "fig_m3_rul_fpft_and_breakeven", out_dir.parent, out_dir)


def _write_latex_table_rul(csv_path: Path, metrics: dict, out_tex: Path) -> None:
    """Generate clean booktabs LaTeX comparison table from real Milestone 3 CSV."""
    with csv_path.open("r", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))

    paradigm_order = [
        "Data-Driven DeepONet",
        "MV-DeepONet",
        "Vanilla PI-DeepONet",
        "RBA-ModMLP BKE",
        "PirateNet-BKE",
        "FI-PINNs-DeepONet",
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
            r"  \caption{\textbf{Benchmark B3 on 2D coupled crack-load RUL degradation ($\varepsilon \in [0.022, 0.085]$).}"
            r" Evaluated across 36 unseen parameter vectors against Scharfetter--Gummel BDF2 Log-Richardson PDE reference."
            r" Best method in \textbf{bold}, second best \underline{underlined}."
            r" \emph{Notice that} the forward trajectory surrogate (\texttt{Data-Driven DeepONet}, $N_{\mathrm{MC}}=1{,}500$) collapses below $10^{-3}$, whereas \texttt{LD-PI-DeepONet} resolves $10^{-6}$ RUL tails cleanly.}"
        ),
        r"  \label{tab:milestone3_results}",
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
    be_b3 = next(b for b in metrics["evaluation"]["breakeven_analysis"] if b["benchmark"].startswith("B3"))
    lines.extend([
        r"    \midrule",
        f"    \\multicolumn{{8}}{{l}}{{\\footnotesize Certified 2-Ch. Girsanov IS ($N_{{\\mathrm{{IS}}}}=500$): median $\\mathrm{{VRF}} = {vrf_med_str}\\times$, mean $\\mathrm{{ESS}} = {ess_mean:.1f}\\%$, $N^*_{{\\mathrm{{query}}}} = {be_b3['n_query_breakeven_surrogate']:.0f}$.}} \\\\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ])
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    results_dir = Path("results")
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with (results_dir / "milestone3_metrics.json").open("r", encoding="utf-8") as f:
        metrics = json.load(f)
    plot_data_raw = np.load(results_dir / "milestone3_plot_data.npz")
    plot_data = {k: plot_data_raw[k] for k in plot_data_raw.files}
    fp_preds_p = results_dir / "rev_fp_plot_preds.npz"
    if fp_preds_p.exists():
        fpp = np.load(fp_preds_p, allow_pickle=False)
        for src_k, dst_k in [
            ("b3_score_logpde_hardbc_FP", "pred_score_logpde_hardbc"),
            ("b3_piratenet_hjb_hardbc_FP", "pred_piratenet_hjb_hardbc"),
            ("b3_cheby_deepokan_hjb_FP", "pred_deepokan_hjb"),
        ]:
            if src_k in fpp and dst_k in plot_data:
                plot_data[dst_k] = fpp[src_k]
    m3_ref_p = results_dir / "rev_m3_ref_cache.npz"
    if m3_ref_p.exists():
        m3r = np.load(m3_ref_p, allow_pickle=False)
        if "pf_true" in m3r and "pf_true" in plot_data:
            plot_data["pf_true"] = m3r["pf_true"]
    colloc_path = results_dir / "collocation_samples_m3.npz"
    colloc_data = np.load(colloc_path) if colloc_path.exists() else None

    _make_rul_corridor_figure(plot_data, colloc_data, fig_dir)
    _make_tail_accuracy_figure_rul(plot_data, metrics, fig_dir)
    _make_fpft_and_breakeven_figure(plot_data, metrics, fig_dir)
    _write_latex_table_rul(results_dir / "milestone3_table.csv", metrics, results_dir / "milestone3_table.tex")
    print("Generated 3 Milestone 3 figures and milestone3_table.tex in results/.")


if __name__ == "__main__":
    main()
