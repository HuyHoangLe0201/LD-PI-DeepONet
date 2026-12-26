"""Generate Figure 1 (Nature-grade LD-PI-DeepONet architecture) and Figure 2 (empirical overview)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.path import Path as MPath
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.serif"] = ["Times New Roman", "Times", "STIXGeneral"]

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import fig_utils as fu  # noqa: E402
import pub_style  # noqa: E402

C_INK = fu.BLACK
C_EDGE = "#4A5A6D"
C_SLATE = "#39485C"
C_HAIR = "#CFD9E3"
C_SHADOW = "#E8EEF3"
C_BG_SUBTLE = "#F9FBFB"
C_BLUE = "#1A4D8A"
C_TEAL = "#0A7B6A"
C_ORANGE = "#C44519"

STAGE_HDR_FILLS = {
    C_BLUE: "#E3EDF8",
    C_TEAL: "#DCEFE9",
    C_ORANGE: "#F9E7DB",
}

STAGE_HDR_GRADS = {
    C_BLUE: ("#E3EDF8", "#F7FAFE"),
    C_TEAL: ("#DCEFE9", "#F5FBF9"),
    C_ORANGE: ("#F9E7DB", "#FDF9F6"),
}

CARD_HDR_FILLS = {
    C_BLUE: "#EBF2FA",
    C_TEAL: "#E6F5F0",
    C_ORANGE: "#FBEFE6",
    C_SLATE: "#E9EEF4",
}

CARD_HDR_GRADS = {
    C_BLUE: ("#EBF2FA", "#FAFDFE"),
    C_TEAL: ("#E6F5F0", "#F8FDFB"),
    C_ORANGE: ("#FBEFE6", "#FEFBF8"),
    C_SLATE: ("#E9EEF4", "#FAFCFD"),
}

STAGE_BODY_GRADS = {
    C_BLUE: ("#F5F9FD", "#FFFFFF"),
    C_TEAL: ("#F3FAF8", "#FFFFFF"),
    C_ORANGE: ("#FDF8F4", "#FFFFFF"),
}


def _load_b1_b4_tail_metrics(
    results_dir: Path,
) -> tuple[dict[str, dict[str, tuple[float, float]]], dict[str, dict[str, object]], tuple[float, float]]:
    """Load 3-seed tail LRE, 3-seed IS certification VRF/ESS, and latency range from multiseed_summary.json."""
    with (results_dir / "multiseed_summary.json").open("r", encoding="utf-8") as f:
        ms = json.load(f)["benchmarks"]
    fp_path = results_dir / "revision_fair_parity_3seed.json"
    fp_data = json.loads(fp_path.read_text(encoding="utf-8"))["benchmarks"] if fp_path.exists() else {}
    conv_json_map = {
        "b2": ("rev_b2_converged.json", "models_3seed"),
        "b3": ("rev_b3_converged.json", "models_3seed"),
        "b4": ("rev_b4_tight_neutral.json", "d8_3seed"),
    }
    conv_data: dict[str, dict[str, dict[str, float]]] = {}
    for bk_c, (fn_c, key_c) in conv_json_map.items():
        pc = results_dir / fn_c
        if pc.exists():
            raw_c = json.loads(pc.read_text(encoding="utf-8"))
            conv_data[bk_c] = raw_c[key_c]["models"] if key_c == "d8_3seed" else raw_c[key_c]

    labels = {
        "b1": "B1 (1D Kramers)",
        "b2": "B2 (2D Hypoelliptic)",
        "b3": "B3 (2D RUL)",
        "b4": "B4 (8D Coupled Chain)",
    }
    keys = {
        "vanilla": "vanilla_bke",
        "piratenet": "piratenet_bke",
        "piratenet_hjb": "piratenet_hjb",
        "piratenet_hjb_hardbc": "piratenet_hjb_hardbc",
        "donis": "donis_bke",
        "mv": "mv_deeponet",
        "ce_hjb": "ce_hjb",
        "score": "score_logpde",
        "score_hardbc": "score_logpde_hardbc",
        "deepokan": "deepokan_hjb",
        "hjb_donis": "hjb_donis",
        "ld": "ld_full",
    }
    out: dict[str, dict[str, tuple[float, float]]] = {}
    lats: list[float] = []
    is_cert: dict[str, dict[str, object]] = {}
    m_files = {
        "b1": "milestone1_metrics.json",
        "b2": "milestone2_metrics.json",
        "b3": "milestone3_metrics.json",
        "b4": "milestone4_metrics.json",
    }
    for bk, lbl in labels.items():
        mth = ms[bk]["methods"]
        fp_mth = fp_data.get(bk, {}).get("methods", {})
        cv_mth = conv_data.get(bk, {})
        row_out: dict[str, tuple[float, float]] = {}
        for short, full in keys.items():
            fp_alt = full + "_FP"
            if fp_alt in cv_mth:
                row_out[short] = (float(cv_mth[fp_alt]["lre_tail_mean"]), float(cv_mth[fp_alt]["lre_tail_std"]))
            elif full == "deepokan_hjb" and "cheby_deepokan_hjb_FP" in cv_mth:
                row_out[short] = (
                    float(cv_mth["cheby_deepokan_hjb_FP"]["lre_tail_mean"]),
                    float(cv_mth["cheby_deepokan_hjb_FP"]["lre_tail_std"]),
                )
            elif full in cv_mth:
                row_out[short] = (float(cv_mth[full]["lre_tail_mean"]), float(cv_mth[full]["lre_tail_std"]))
            elif full in fp_mth and "lre_1e-6_1e-4" in fp_mth[full]:
                row_out[short] = (
                    float(fp_mth[full]["lre_1e-6_1e-4"]["mean"]),
                    float(fp_mth[full]["lre_1e-6_1e-4"]["std"]),
                )
            else:
                row_out[short] = (
                    float(mth[full]["lre_1e-6_1e-4"]["mean"]),
                    float(mth[full]["lre_1e-6_1e-4"]["std"]),
                )
        out[lbl] = row_out
        lats.append(float(mth["ld_full"]["latency_ms_per_query"]["mean"]))

        cert = ms[bk]["is_certification"]
        with (results_dir / m_files[bk]).open("r", encoding="utf-8") as mf:
            ev = json.load(mf)["evaluation"]
        cases = ev["d8_rare_is_cases"] if bk == "b4" else ev["rare_is_cases"]
        sus_vrfs = []
        for c in cases:
            p_ref = float(c.get("pf_pde", c["pf_sus"]))
            n_sus = float(c.get("sus_rollouts", 30000))
            sus_vrfs.append(p_ref * (1.0 - p_ref) / (n_sus * (float(c["se_sus"]) ** 2)))
        is_cert[lbl] = {
            "vrf_mean": float(cert["vrf_median"]["mean"]),
            "vrf_std": float(cert["vrf_median"]["std"]),
            "vrf_seeds": [float(v) for v in cert["vrf_median"]["per_seed"]],
            "ess_mean": float(cert["ess_mean_pct"]["mean"]),
            "sus_vrf_med": float(np.median(sus_vrfs)),
        }
    return out, is_cert, (min(lats), max(lats))



def generate_fig1_architecture(results_dir: Path, out_dir: Path, lat_lo: float, lat_hi: float) -> None:
    """Generate full-width 6.50 x 4.36 in native LaTeX TikZ architectural blueprint (Figure 3)."""
    _ = (lat_lo, lat_hi)
    from plot_paper_schematics import _compile_tikz_figure, _tikz_preamble  # noqa: E402

    def _coords(xs: np.ndarray, ys: np.ndarray) -> str:
        return " ".join(f"({float(xv):.4f},{float(yv):.4f})" for xv, yv in zip(xs, ys))

    # Mini-curve coordinates inside 1b (monotone tanh & macro-masked RFF)
    s_u = np.linspace(-1.0, 1.0, 33)
    tanh_x = 1.40 + 0.76 * s_u
    tanh_y1 = 5.36 + 0.24 * np.tanh(2.1 * s_u)
    tanh_y2 = 5.36 + 0.24 * np.tanh(1.1 * (s_u + 0.15))
    rff_x = 3.74 + 0.76 * s_u
    rff_y1 = 5.36 + 0.18 * np.cos(4.6 * s_u)
    rff_y2 = 5.36 + 0.13 * np.sin(3.4 * s_u)

    # Mini-curve coordinates inside 2a (Caustic ridge V1, V2 -> smooth LSE)
    xs_c = np.linspace(-1.0, 1.0, 49)
    eps_c = 0.20
    v1 = 0.56 - 0.36 * xs_c - 0.06 * xs_c**2
    v2 = 0.56 + 0.36 * xs_c - 0.06 * xs_c**2
    v_lse = -eps_c * np.log(0.5 * np.exp(-v1 / eps_c) + 0.5 * np.exp(-v2 / eps_c))
    cx = 9.82 + 0.72 * xs_c
    cy_v1 = 7.42 + 1.46 * v1
    cy_v2 = 7.42 + 1.46 * v2
    cy_lse = 7.42 + 1.46 * v_lse
    cy_kink = 7.42 + 1.46 * 0.56
    cy_lse0 = 7.42 + 1.46 * float(v_lse[24])

    # Mini-curve coordinates inside 3b (Mode A FPFT density) & 3c (Mode B IS band)
    t_m = np.linspace(0.0, 1.0, 37)
    fpft_x = 14.34 + 1.66 * t_m
    fpft_ref = 5.10 + 1.24 * np.exp(-((t_m - 0.68) / 0.25) ** 2)
    fpft_hat = 5.10 + 1.24 * np.exp(-((t_m - 0.69) / 0.245) ** 2)
    fpft_fill = _coords(fpft_x, fpft_hat) + " " + f"({float(fpft_x[-1]):.4f},5.1000) ({float(fpft_x[0]):.4f},5.1000)"

    is_x = 14.34 + 1.66 * t_m
    env = 0.42 * np.exp(-2.8 * t_m) + 0.04
    rng_m = np.random.default_rng(7)
    is_mean = 3.08 + 0.22 * env * np.sin(14.0 * t_m + 0.4) + 0.06 * env * rng_m.normal(size=t_m.size)
    is_hi = 3.08 + env
    is_lo = 3.08 - env
    is_band = _coords(is_x, is_hi) + " " + _coords(is_x[::-1], is_lo[::-1])

    h_cm = 11.32
    tex_body = r"""
\begin{document}
\noindent\begin{tikzpicture}[x=1cm,y=1cm]
\begin{pgfinterruptboundingbox}

% ==================== THREE-COLUMN HEADERS ====================
\node[head] at (0.36,10.98) {(I) Multiscale conditioning};
\node[head] at (5.48,10.98) {(II) Caustic LSE operator \& split STDE};
\node[head] at (11.56,10.98) {(III) Corridor \& dual inference};

% ==================== COLUMN I: MULTISCALE CONDITIONING ====================
% --- 1a: Cole-Hopf Branch MLP ---
\draw[black!24,line width=0.38pt] (0.36,10.16)--(4.84,10.16);
\node[tinytext,anchor=west] at (0.36,10.35) {\textbf{1a. Cole--Hopf branch MLP}};
\node[tinytext,anchor=east] at (4.84,10.35) {$\tilde{\boldsymbol{\xi}}\in\mathbb{R}^{d_\xi}$};

\node[tinytext,inner xsep=0.7mm,inner ysep=0.8mm] (br_in) at (0.70,8.79) {$\tilde{\boldsymbol{\xi}}$};
\node[fwbox,draw=black!60,line width=0.42pt,text width=1.18cm,inner xsep=0.8mm,inner ysep=0.8mm] (br_mlp) at (2.02,8.79) {Branch MLP\\$\phi_{\mathrm{br}}(\tilde{\boldsymbol{\xi}})$};
\node[tinytext,align=center,text width=1.34cm,inner xsep=0.6mm,inner ysep=0.6mm] (br_coef) at (3.92,9.34) {$\mathbf{b}_m,\,b_{0,m},\,\boldsymbol{\ell}$};
\node[tinytext,align=center,text width=1.34cm,inner xsep=0.6mm,inner ysep=0.6mm] (br_gate) at (3.92,8.22) {gates $(\mathbf{c}_u,\mathbf{c}_v)$};

\draw[arr,black!80] (br_in.east)--(br_mlp.west);
\draw[arr,black!80] (br_mlp.east) -- ++(0.20,0) |- (br_coef.west);
\draw[arr,black!80] (br_mlp.east) -- ++(0.20,0) |- (br_gate.west);

% Gate tap routed down clear lane x = 4.90 directly into g^(l) in 1b
\draw[arr,mteal,line width=0.72pt] (br_gate.east) -- (4.90,8.22) -- (4.90,3.06) -- (4.58,3.06);
\node[tinytext,fill=white,inner sep=0.7pt,anchor=center] at (4.90,7.58) {\rotatebox{90}{gate tap}};

% --- 1b: Split gated trunk ---
\draw[black!24,line width=0.38pt] (0.36,6.96)--(4.76,6.96);
\node[tinytext,anchor=west] at (0.36,7.15) {\textbf{1b. Split gated trunk}};
\node[tinytext,anchor=east] at (4.76,7.15) {$\boldsymbol{\tau}(x,t)$};

% Coordinate vector z (frameless)
\node[font=\fontsize{5.9}{7.1}\selectfont] (z_vec) at (2.60,6.56) {$\mathbf{z}=[\tilde{x},\psi_{\partial D},\psi_{\partial D}/\sqrt{\varepsilon},r_\perp^2,t/T,\log t,t_{\min}/t]$};

% Clean T-fork from z to Monotone tanh & Macro-masked RFF
\draw[wire,black!75] (2.56,6.36)--(2.56,6.18);
\draw[wire,black!75] (1.40,6.18)--(3.74,6.18);
\draw[arr,black!75] (1.40,6.18)--(1.40,6.00);
\draw[arr,black!75] (3.74,6.18)--(3.74,6.00);

% Monotone tanh & Macro-masked RFF motifs (frameless)
\node[tinytext] at (1.40,5.85) {\textbf{Monotone $\tanh$}};
\draw[mathaxis] (0.62,5.10)--(2.18,5.10);
\draw[mathaxis] (0.62,5.10)--(0.62,5.64);
\draw[black!45,densely dashed,line width=0.62pt] plot coordinates {@TANH_Y2@};
\draw[mteal,line width=0.95pt] plot coordinates {@TANH_Y1@};
\node[tinytext] at (1.40,4.82) {boundary-scaled};

\node[tinytext] at (3.74,5.85) {\textbf{Macro-masked RFF}};
\draw[mathaxis] (2.96,5.10)--(4.52,5.10);
\draw[mathaxis] (2.96,5.10)--(2.96,5.64);
\draw[black!45,densely dashed,line width=0.62pt] plot coordinates {@RFF_Y2@};
\draw[mteal,line width=0.95pt] plot coordinates {@RFF_Y1@};
\node[tinytext] at (3.74,4.82) {macro-only harmonics};

% Direct sum junction -> Gated residual highway (frameless)
\draw[wire,fill=white] (2.56,4.28) circle[radius=0.16cm];
\node[tinytext] at (2.56,4.28) {$\oplus$};
\draw[arr,black!75] (1.40,4.66) |- (2.40,4.28);
\draw[arr,black!75] (3.74,4.66) |- (2.72,4.28);
\draw[arr,mteal] (2.56,4.12)--(2.56,3.84);

\node[font=\fontsize{6.1}{7.3}\selectfont] at (2.56,3.64) {\textbf{Gated highway} ($\ell=1,\dots,L,\;\alpha_\ell^{(0)}=0$)};
\draw[black!18,line width=0.30pt] (0.44,3.42)--(4.68,3.42);
\node[font=\fontsize{5.9}{7.2}\selectfont] (g_eq) at (2.56,3.06) {$\mathbf{g}^{(\ell)}=\mathbf{f}^{(\ell)}\odot\mathbf{u}(\mathbf{c}_u)+(1-\mathbf{f}^{(\ell)})\odot\mathbf{v}(\mathbf{c}_v)$};
\node[font=\fontsize{5.85}{7.0}\selectfont] (h_eq) at (2.50,2.50) {$\mathbf{h}^{(\ell)}=\alpha_\ell\tanh(W_{2,\ell}\mathbf{g}^{(\ell)}+\mathbf{b}_{2,\ell})+(1-\alpha_\ell)\mathbf{h}^{(\ell-1)}$};

% ==================== COLUMN II: CAUSTIC LSE & SPLIT STDE ====================
% --- 2a: Shared-core M-head Boltzmann LSE ---
\draw[black!24,line width=0.38pt] (5.48,10.16)--(10.98,10.16);
\node[tinytext,anchor=west] at (5.48,10.35) {\textbf{2a. Shared-core $M$-head LSE}};
\node[tinytext,anchor=east] at (10.98,10.35) {$M\geq 2$ sheets};

% Left subcolumn (5.60..8.34): shared core + M heads -> ansatz -> hard BC
\node[tinytext] at (7.02,9.62) {$\boldsymbol{\tau}_{\mathrm{sh}}\oplus\boldsymbol{\tau}_{\mathrm{res},m}$};
\fill[white] (5.60,8.78) rectangle (6.72,9.32);
\draw[black!55,line width=0.40pt] (5.60,8.78) rectangle (6.72,9.32);
\node[font=\fontsize{6.4}{7.6}\selectfont] at (6.16,9.05) {Core $\boldsymbol{\tau}_{\mathrm{sh}}$};
\draw[wire,black!75] (6.72,9.05)--(6.80,9.05);
\draw[wire,fill=white] (6.92,9.05) circle[radius=0.12cm];
\node[font=\fontsize{6.0}{7.2}\selectfont] at (6.92,9.05) {$\oplus$};
\draw[wire,black!75] (7.04,9.05)--(7.12,9.05);

% Explicit M-head blocks
\fill[white] (7.12,8.78) rectangle (7.38,9.32);
\draw[black!55,line width=0.40pt] (7.12,8.78) rectangle (7.38,9.32);
\node[font=\fontsize{6.2}{7.2}\selectfont] at (7.25,9.05) {$1$};
\fill[white] (7.44,8.78) rectangle (7.70,9.32);
\draw[black!55,line width=0.40pt] (7.44,8.78) rectangle (7.70,9.32);
\node[font=\fontsize{6.2}{7.2}\selectfont] at (7.57,9.05) {$2$};
\fill[white] (7.76,8.78) rectangle (8.02,9.32);
\draw[black!55,line width=0.40pt] (7.76,8.78) rectangle (8.02,9.32);
\node[font=\fontsize{6.2}{7.2}\selectfont] at (7.89,9.05) {$\cdots$};
\fill[white] (8.08,8.78) rectangle (8.34,9.32);
\draw[black!55,line width=0.40pt] (8.08,8.78) rectangle (8.34,9.32);
\node[font=\fontsize{6.2}{7.2}\selectfont] at (8.21,9.05) {$M$};

\node[font=\fontsize{5.6}{8.8}\selectfont,align=center] (vm_eq) at (7.10,7.93) {$V_m = \psi_{\partial D}(x)\,\mathrm{softplus}(g_{\Phi,m} + s_0)$\\$g_{\Phi,m} = \langle\mathbf{b}_m,\boldsymbol{\tau}_m\rangle + b_{0,m}$};
\draw[arr,mteal] (6.92,8.93)--(6.92,8.32);

\node[font=\fontsize{6.1}{7.3}\selectfont] at (7.10,7.00) {Hard BC: $\psi_{\partial D}\equiv 0\Rightarrow\hat{P}_f\equiv 1$};
\draw[arr,mteal] (6.92,7.52)--(6.92,7.18);

% Right subcolumn (8.76..10.88): pure-math Caustic ridge motif (frameless)
\node[font=\fontsize{6.1}{7.3}\selectfont] at (9.66,9.56) {\textbf{Caustic} ($V_1,V_2\to\hat{V}_\Phi$)};
\draw[mathaxis] (8.92,7.42)--(10.74,7.42);
\draw[mathaxis] (8.92,7.42)--(8.92,9.24);
\draw[black!55,densely dashed,line width=0.45pt] (9.04,7.42)--(9.04,9.10) (10.58,7.42)--(10.58,9.10);
\draw[mgrey,densely dotted,line width=0.45pt] (9.82,7.42)--(9.82,9.16);
\draw[black!65,densely dashed,line width=0.88pt] plot coordinates {@CX_V1@};
\draw[morange,densely dashed,line width=0.88pt] plot coordinates {@CX_V2@};
\draw[white,line width=2.25pt] plot coordinates {@CX_LSE@};
\draw[mteal,line width=1.18pt] plot coordinates {@CX_LSE@};
\draw[fill=mteal,draw=white,line width=0.45pt] (9.82,@CY_LSE0@) circle[radius=1.35pt];
\node[tinytext] at (9.22,9.02) {$V_1$};
\node[tinytext] at (10.42,9.02) {$V_2$};
\node[tinytext] at (9.82,7.88) {$\hat{V}_\Phi$};
\node[font=\fontsize{6.1}{7.3}\selectfont] at (9.82,6.98) {$\gamma_m(x)$ switch};

% Equation lines 2a (clean open typography, thin hairline)
\draw[black!18,line width=0.30pt] (5.52,6.68)--(10.88,6.68);
\draw[arr,mteal] (8.20,6.84)--(8.20,6.54);
\node[font=\fontsize{6.2}{7.4}\selectfont,align=center] (vhat_eq) at (8.20,6.34) {$\hat{V}_\Phi = -\varepsilon\log\sum_{m=1}^M \pi_m e^{-V_m/\varepsilon}$};
\node[font=\fontsize{6.2}{7.4}\selectfont,align=center] (prop1_eq) at (8.20,5.84) {Prop.~1: $\mathcal{R}_{\mathrm{HJB}}[\hat{V}_\Phi] = \sum_{m=1}^M \gamma_m\mathcal{R}_{\mathrm{HJB}}[V_m]$};

% --- 2b: Split Rademacher-Sigma STDE ---
\draw[black!24,line width=0.38pt] (5.48,4.96)--(10.98,4.96);
\node[tinytext,anchor=west] at (5.48,5.15) {\textbf{2b. Split Rademacher--$\Sigma$ STDE}};
\node[tinytext,anchor=east] at (10.98,5.15) {$K$ sweeps};

% Offline residual fork from Prop. 1 into R_{K/2}^(A) and R_{K/2}^(B)
\draw[white,line width=2.4pt] (9.48,5.08)--(9.48,4.86);
\draw[wire,black!75,densely dashed,line width=0.68pt] (9.48,5.64)--(9.48,4.80);
\draw[wire,black!75,densely dashed,line width=0.68pt] (8.71,4.80)--(10.25,4.80);
\draw[arr,black!75,densely dashed,line width=0.68pt] (8.71,4.80)--(8.71,4.64);
\draw[arr,black!75,densely dashed,line width=0.68pt] (10.25,4.80)--(10.25,4.64);

% Left motif: anisotropic D_Sigma ellipsoid with bipolar Z = Sigma*eta probes (frameless)
\node[font=\fontsize{6.1}{7.2}\selectfont] at (6.72,4.58) {$D_\Sigma = \Sigma\Sigma^\top,\;\boldsymbol{\eta}\in\{\pm 1\}^q$};
\begin{scope}[shift={(6.72,3.88)},rotate=20]
  \draw[black!60,line width=0.52pt] (0,0) ellipse (0.80cm and 0.38cm);
  \draw[arr,mteal,line width=0.72pt] (0,0)--(0.64,0.15);
  \draw[arr,mteal,line width=0.72pt] (0,0)--(-0.64,-0.15);
  \draw[arr,black!65,densely dashed,line width=0.68pt] (0,0)--(0.40,-0.25);
  \draw[arr,black!65,densely dashed,line width=0.68pt] (0,0)--(-0.40,0.25);
  \fill[black] (0,0) circle[radius=1.15pt];
\end{scope}
\node[tinytext] at (6.72,3.18) {$\mathbf{v}=\Sigma\boldsymbol{\eta}\;(Z^{(A)}\!\perp Z^{(B)})$};

% Probe vectors arrow feeding R_{K/2}^(A/B) from ellipsoid upper-right boundary
\draw[arr,black!75,densely dashed,line width=0.68pt] (7.48,4.18)--(8.08,4.18);

% Right motif: orthogonal probe banks -> tensor product
\fill[white] (8.10,4.06) rectangle (9.32,4.62);
\draw[black!55,line width=0.40pt] (8.10,4.06) rectangle (9.32,4.62);
\node[tinytext] at (8.71,4.34) {$\mathcal{R}_{K/2}^{(A)}$};
\node[tinytext] at (9.48,4.34) {$\perp$};
\fill[white] (9.64,4.06) rectangle (10.86,4.62);
\draw[black!55,line width=0.40pt] (9.64,4.06) rectangle (10.86,4.62);
\node[tinytext] at (10.25,4.34) {$\mathcal{R}_{K/2}^{(B)}$};

\draw[wire,fill=white] (9.48,3.52) circle[radius=0.16cm];
\node[tinytext] at (9.48,3.52) {$\otimes$};
\draw[arr,mteal] (8.71,4.06) |- (9.32,3.52);
\draw[arr,black!70] (10.25,4.06) |- (9.64,3.52);
\node[tinytext] at (9.48,3.14) {Unbiased $\mathbb{E}[\cdot]=\mathcal{R}_{\mathrm{HJB}}^2$};
\draw[arr,black!75,densely dashed,line width=0.68pt] (9.48,2.96)--(9.48,2.68);

% Equation line 2b (frameless)
\draw[black!18,line width=0.30pt] (5.56,2.80)--(10.86,2.80);
\node[font=\fontsize{6.0}{7.2}\selectfont] (lpde_eq) at (8.21,2.48) {$\mathcal{L}_{\mathrm{PDE}}=\mathbb{E}[w_{\mathrm{det}}^2\,\mathcal{R}_{K/2}^{(A)}\mathcal{R}_{K/2}^{(B)}],\; \mathbb{E}_Z[\widehat{\mathcal{D}}_{m,K}]=\mathrm{tr}(D_\Sigma\nabla_x^2 V_m)$};

% ==================== COLUMN III: CORRIDOR & DUAL INFERENCE ====================
% --- 3a: Phase-2 Doob-Girsanov corridor ---
\draw[black!24,line width=0.38pt] (11.56,10.16)--(16.22,10.16);
\node[tinytext,anchor=west] at (11.56,10.35) {\textbf{3a. Phase-2 Doob--Girsanov corridor}};

% Mini oblique tube to dD (no gradient/tint/hatch)
\draw[mathaxis] (11.94,8.34)--(15.94,8.34);
\draw[mathaxis] (11.94,8.34)--(11.94,9.76);
\draw[wire,black!85,line width=0.65pt] (11.94,9.52)--(15.78,9.52);
\node[tinytext,anchor=west] at (12.02,9.32) {$\partial D$};
\draw[mteal!80,densely dashed,line width=0.52pt] (11.94,8.58) .. controls (13.16,8.68) and (14.16,9.02) .. (14.88,9.52);
\draw[mteal!80,densely dashed,line width=0.52pt] (11.94,8.44) .. controls (13.42,8.52) and (14.60,8.88) .. (15.32,9.52);
\draw[mteal,line width=1.02pt] (11.94,8.51) .. controls (13.28,8.60) and (14.38,8.95) .. (15.10,9.52);
\foreach \px/\py in {12.64/8.57,13.42/8.68,14.14/8.90,14.72/9.22}{
  \draw[fill=mteal,draw=white,line width=0.30pt] (\px,\py) circle[radius=1.05pt];
}
\node[tinytext,black!55] at (12.88,9.18) {$\times$};
\node[tinytext,black!55] at (15.46,8.74) {$\times$};
\draw[fill=white,draw=mteal,line width=0.60pt] (11.94,8.51) circle[radius=1.20pt];
\node[tinytext,anchor=east,inner sep=0.5pt] at (11.88,8.51) {$x_0$};
\node[tinytext,anchor=south] at (14.22,8.50) {$\tilde{\mathbb{P}}$ tube};

\node[tinytext] (ftilde_eq) at (13.89,7.88) {$\tilde{f} = f - D_\Sigma\nabla_x\hat{V}_\Phi,\quad \hat{V}_\Phi/\varepsilon\leq c_{\max}$};

% --- 3b: Mode A single-pass surrogate (formulas LEFT -> plot RIGHT) ---
\draw[black!24,line width=0.38pt] (11.56,6.74)--(16.22,6.74);
\node[tinytext,anchor=west] at (11.56,6.93) {\textbf{3b. Mode A: single-pass surrogate}};

% Left formula expressions (frameless)
\node[tinytext] at (12.78,6.30) {$\hat{P}_f = e^{-\hat{V}_\Phi/\varepsilon}$};
\node[tinytext] at (12.78,5.76) {$\hat{f}_{\tau_D}(t) = \partial_t\hat{P}_f$};
\node[tinytext] at (12.78,5.22) {zero rollouts};
\draw[arr,mteal,line width=0.72pt] (13.78,5.76)--(14.22,5.76);

% Right mini FPFT density
\draw[mathaxis] (14.34,5.10)--(16.10,5.10);
\draw[mathaxis] (14.34,5.10)--(14.34,6.52);
\draw[mteal,line width=1.05pt] plot coordinates {@FPFT_HAT@};
\draw[black,densely dashed,line width=0.72pt] plot coordinates {@FPFT_REF@};
\node[tinytext,anchor=south west] at (14.44,6.12) {$\hat{f}_{\tau_D}(t)$};

% --- 3c: Mode B Gobet-shifted IS (formulas LEFT -> plot RIGHT) ---
\draw[black!24,line width=0.38pt] (11.56,4.02)--(16.22,4.02);
\node[tinytext,anchor=west] at (11.56,4.21) {\textbf{3c. Mode B: Gobet-shifted IS}};

% Left formula expressions (frameless)
\node[font=\fontsize{6.1}{7.2}\selectfont] at (12.78,3.62) {$d_{\mathrm{eff}} = 0.5826\,\sigma_n\sqrt{\varepsilon\Delta t}$};
\node[tinytext] at (12.78,3.08) {$\hat{P}_f^{\mathrm{IS}}\pm\mathrm{SE}$ via $\hat{Y}_i$};
\node[tinytext] at (12.78,2.52) {$\mathrm{Var}_{\tilde{\mathbb{P}}}(\hat{Y})\ll\mathrm{Var}_{\mathrm{CMC}}$};
\draw[arr,mteal,line width=0.72pt] (13.86,3.08)--(14.22,3.08);

% Right mini IS convergence funnel
\draw[mathaxis] (14.34,2.40)--(16.10,2.40);
\draw[mathaxis] (14.34,2.40)--(14.34,3.82);
\fill[mteal!12] plot coordinates {@IS_BAND@} -- cycle;
\draw[black,line width=0.72pt] (14.34,3.08)--(16.00,3.08);
\draw[mteal,line width=0.95pt] plot coordinates {@IS_MEAN@};
\node[tinytext,anchor=south west] at (14.40,3.44) {$P_f$};
\node[tinytext,anchor=south east] at (16.04,2.44) {$N_{\mathrm{IS}}$};

% ==================== INTER-COLUMN ORTHOGONAL CONDUITS ====================
% I -> II: branch coefficients (b_m, b_{0,m}, ell) -> g_{Phi,m} & Vhat_Phi (lane x = 5.38)
\draw[wire,black!80,line width=0.74pt] (br_coef.east) -- (5.38,9.34) -- (5.38,6.34);
\draw[arr,black!80,line width=0.74pt] (5.38,7.77)--(5.84,7.77);
\draw[arr,black!80,line width=0.74pt] (5.38,6.34)--(6.52,6.34);
\node[tinytext,fill=white,fill opacity=1.0,text opacity=1.0,inner sep=0.6pt] at (5.38,7.06) {\rotatebox{90}{$\mathbf{b}_m,\boldsymbol{\ell}$}};

% I -> II: trunk output h^(l) -> Core tau_sh (lane x = 5.14, white-halo jump over x = 5.38 at y = 9.05)
\draw[wire,mteal,line width=0.80pt] (4.76,2.50)--(5.14,2.50)--(5.14,9.05);
\draw[white,line width=2.8pt] (5.26,9.05)--(5.50,9.05);
\draw[arr,mteal,line width=0.80pt] (5.14,9.05)--(5.58,9.05);
\node[tinytext,fill=white,fill opacity=1.0,text opacity=1.0,inner sep=0.8pt] at (5.14,5.78) {$\boldsymbol{\tau}$};

% II -> III: single source at Vhat_Phi (y = 6.34) -> bus x = 11.26
\draw[wire,mteal,line width=0.80pt] (9.86,6.34)--(11.26,6.34);
% Offline branch UP -> 3a tilde{f} equation
\draw[arr,black!75,densely dashed,line width=0.75pt] (11.26,6.34)--(11.26,7.88)--(11.98,7.88);
\node[font=\fontsize{5.8}{6.8}\selectfont,fill=white,fill opacity=1.0,text opacity=1.0,inner sep=0.9pt] at (11.26,7.42) {$\nabla_x\hat{V}_\Phi$};
% Online branch -> 3b Mode A formulas (aligned on y = 5.76 centerline)
\draw[wire,mteal,line width=0.80pt] (11.26,6.34)--(11.26,5.76);
\draw[arr,mteal,line width=0.80pt] (11.26,5.76)--(11.74,5.76);
% Online branch -> 3c Mode B formulas (aligned on y = 3.08 centerline)
\draw[arr,mteal,line width=0.80pt] (11.26,5.76)--(11.26,3.08)--(11.70,3.08);
\node[font=\fontsize{5.8}{6.8}\selectfont,fill=white,fill opacity=1.0,text opacity=1.0,inner sep=0.8pt] at (11.26,4.52) {$\nabla_x\hat{V}_\Phi$};

% ==================== BOTTOM OFFLINE PHASE-2 FEEDBACK RAIL ====================
\draw[black!18,line width=0.35pt] (0.36,1.94)--(16.22,1.94);

% Legend (bottom-left, clean borderless)
\draw[arr,mteal,line width=0.78pt] (0.44,1.44)--(0.90,1.44);
\node[tinytext,anchor=west] at (0.98,1.44) {Online forward pass};
\draw[arr,black!75,densely dashed,line width=0.75pt] (0.44,1.10)--(0.90,1.10);
\node[tinytext,anchor=west] at (0.98,1.10) {Offline Phase-2 loop};

% Loop A: L_PDE flows DOWN -> Offline Split-STDE Update -> updates trainable weights Phi
\node[font=\fontsize{6.2}{8.4}\selectfont,align=center] (upd_node) at (8.21,1.28) {\textbf{Offline Split-STDE Update}\\$\Phi \leftarrow \Phi - \alpha_{\mathrm{lr}}\nabla_\Phi(\mathcal{L}_{\mathrm{PDE}}+\mathcal{L}_{\mathrm{sheet}}+\mathcal{L}_{\mathrm{aux}})$};
\draw[arr,black!75,densely dashed,line width=0.78pt] (8.21,2.24)--(8.21,1.68);
\draw[arr,black!75,densely dashed,line width=0.78pt] (upd_node.west)--(4.26,1.28)--(4.26,2.24);
\node[tinytext,fill=white,inner sep=0.7pt] at (5.00,1.48) {updates $\Phi$};

% Loop B: 3a tube -> Live-Policy Refresh -> bottom return lane -> left margin -> z input of 1b
\node[font=\fontsize{6.2}{8.4}\selectfont,align=center] (ref_node) at (14.24,1.28) {\textbf{Live-Policy Refresh} (live $\Phi$)\\harvests $(\tilde{X}_s,t)\in\mathcal{B}_{\mathrm{tube}}$};
\draw[arr,black!75,densely dashed,line width=0.78pt] (15.86,8.90)--(16.34,8.90)--(16.34,1.28)--(ref_node.east);
\draw[arr,black!75,densely dashed,line width=0.78pt] (ref_node.south)--(14.24,0.44)--(0.14,0.44)--(0.14,6.56)--(0.44,6.56);
\node[font=\fontsize{6.0}{7.2}\selectfont,fill=white,fill opacity=1.0,text opacity=1.0,inner sep=1.2pt] at (7.40,0.44) {Phase-2 corridor states $(\tilde{X}_s,t)\sim\mathcal{B}_{\mathrm{tube}}$};

% Bottom footer removed (caption owned by LaTeX)

\end{pgfinterruptboundingbox}
\useasboundingbox (0,0) rectangle (16.51,@H_CM@);
\end{tikzpicture}
\end{document}
"""
    repls = {
        "@TANH_Y2@": _coords(tanh_x, tanh_y2),
        "@TANH_Y1@": _coords(tanh_x, tanh_y1),
        "@RFF_Y2@": _coords(rff_x, rff_y2),
        "@RFF_Y1@": _coords(rff_x, rff_y1),
        "@CX_V1@": _coords(cx, cy_v1),
        "@CX_V2@": _coords(cx, cy_v2),
        "@CX_LSE@": _coords(cx, cy_lse),
        "@CY_LSE0@": f"{cy_lse0:.4f}",
        "@FPFT_HAT@": _coords(fpft_x, fpft_hat),
        "@FPFT_REF@": _coords(fpft_x, fpft_ref),
        "@IS_BAND@": is_band,
        "@IS_MEAN@": _coords(is_x, is_mean),
        "@H_CM@": f"{h_cm:.2f}",
    }
    for k_r, v_r in repls.items():
        tex_body = tex_body.replace(k_r, v_r)
    tex_src = _tikz_preamble(h_cm) + tex_body

    pdf_path, png_path = _compile_tikz_figure(tex_src, "fig1_overview", results_dir, out_dir)
    print(f"Saved Figure 3 (Architecture): {pdf_path} and {png_path}")



def generate_fig2_empirical(
    results_dir: Path,
    out_dir: Path,
    tail_data: dict[str, dict[str, tuple[float, float]]],
    is_cert: dict[str, dict[str, object]],
) -> None:
    """Generate digit-free native LaTeX TikZ/PGFPlots Figure 2 (exact 6.50 in width)."""
    import os
    import re
    import shutil
    import subprocess
    import fitz
    from plot_paper_schematics import _tikz_math_size_floor  # noqa: E402

    math_floor = _tikz_math_size_floor()

    plot_data = np.load(results_dir / "milestone1_plot_data.npz")
    x_prof = plot_data["vprof_x"]
    v_exact = plot_data["vprof_v_exact"][3]
    v_pred = plot_data["vprof_v_pred"][3]
    eps_ref = float(plot_data["conv_xi"][2])
    pf_exact = np.exp(-np.clip(v_exact, 0.0, 40.0) / max(eps_ref, 1e-6))

    dv_all = np.abs(np.gradient(v_exact, x_prof))
    dp_all = np.abs(np.gradient(pf_exact, x_prof))

    # Subsample B1 profile while preserving exact probe x=-0.68 and wall x=0.0
    mask_a = (x_prof >= -1.52) & (x_prof <= 0.0)
    idx_cand = np.where(mask_a)[0]
    pick_idx = sorted(
        set(idx_cand[::3].tolist())
        | {int(idx_cand[0]), int(idx_cand[-1]), int(np.argmin(np.abs(x_prof - (-0.68))))}
    )

    def _coords(xs: np.ndarray, ys: np.ndarray) -> str:
        return " ".join(f"({float(xv):.4f},{float(yv):.6g})" for xv, yv in zip(xs, ys))

    x_sub = x_prof[pick_idx]
    coords_vp = _coords(x_sub, v_pred[pick_idx])
    coords_ve = _coords(x_sub, v_exact[pick_idx])
    coords_pf = _coords(x_sub, pf_exact[pick_idx])
    coords_dv = _coords(x_sub, np.clip(dv_all[pick_idx], 1e-6, 15.0))
    coords_dp = _coords(x_sub, np.clip(dp_all[pick_idx], 1e-6, 15.0))

    # Closed basin gradient-gap ribbon on [-1.20, -0.60] matching Figure 4(a-right)
    dv_clip = np.clip(dv_all, 1e-6, 15.0)
    dp_clip = np.clip(dp_all, 1e-6, 15.0)
    x_rib = np.concatenate(([-1.20], x_sub[(x_sub > -1.20) & (x_sub < -0.60)], [-0.60]))
    dv_rib = np.interp(x_rib, x_prof, dv_clip)
    dp_rib = np.interp(x_rib, x_prof, dp_clip)
    coords_grad_ribbon = " ".join(
        [f"({float(xv):.4f},{float(yv):.6g})" for xv, yv in zip(x_rib, dv_rib)]
        + [f"({float(xv):.4f},{float(yv):.6g})" for xv, yv in zip(x_rib[::-1], dp_rib[::-1])]
    )

    idx_probe = int(np.argmin(np.abs(x_prof - (-0.68))))
    vp_probe = float(v_pred[idx_probe])
    pf_probe_scaled = float(pf_exact[idx_probe]) * (0.60 / 1.05)
    slope_v = float((v_pred[idx_probe + 2] - v_pred[idx_probe - 2]) / max(float(x_prof[idx_probe + 2] - x_prof[idx_probe - 2]), 1e-6))
    dx_t = 0.16
    dy_t = abs(slope_v) * dx_t

    idx_cal = int(np.argmin(np.abs(x_prof - (-0.85))))
    dv_cal = float(dv_all[idx_cal])
    dp_cal = float(dp_all[idx_cal])

    idx_l1 = int(np.argmin(np.abs(x_prof - (-1.18))))
    dv_lbl_y = float(dv_all[idx_l1]) * 1.95
    idx_l2 = int(np.argmin(np.abs(x_prof - (-0.42))))
    dp_lbl_y = max(float(dp_all[idx_l2]) * 0.24, 3e-5)

    def _fmt_sci_tex(val: float) -> str:
        exp = int(np.floor(np.log10(val)))
        mant = val / (10.0 ** exp)
        if mant >= 9.95:
            exp += 1
            mant = 1.0
        return f"${mant:.1f}{{\\times}}10^{{{exp}}}$"

    def _fmt_lre_tex(val: float) -> str:
        return f"${val:.3f}$"

    names = list(tail_data.keys())
    y_vals_b = [4.0, 3.0, 2.0, 1.0]

    # Paradigm-grouped Mode A encoding: 4 cleanly separated tracks per benchmark row
    # (zero 44-point vertical smearing across rows).
    linear_keys = ("vanilla", "piratenet")
    softbc_keys = ("donis", "mv", "ce_hjb", "score", "piratenet_hjb", "hjb_donis")
    hardbc_keys = ("deepokan", "piratenet_hjb_hardbc", "score_hardbc")

    b_extras_list: list[str] = []
    lin_pts_tex: list[str] = []
    soft_best_tex: list[str] = []
    hard_best_rows: list[str] = []
    ld_rows_tex: list[str] = []
    ld_lbls_tex: list[str] = []

    for idx_b, bname in enumerate(names):
        yy = y_vals_b[idx_b]

        # Track 1 (+0.30): Linear BKE (P_f, 2 ops) [min, max]
        y_lin = yy + 0.30
        lin_vals = [float(tail_data[bname][k][0]) for k in linear_keys]
        lin_lo, lin_hi = min(lin_vals), max(lin_vals)
        b_extras_list.append(
            f"\\addplot[mgrey,line width=1.15pt] coordinates {{({lin_lo:.6g},{y_lin:.2f})({lin_hi:.6g},{y_lin:.2f})}};"
        )
        lin_pts_tex.append(f"({lin_lo:.6g},{y_lin:.2f}) ({lin_hi:.6g},{y_lin:.2f})")

        # Track 2 (+0.10): Soft-BC / DONIS (6 ops) best marker + full [best, worst] span
        y_soft = yy + 0.10
        soft_vals = [float(tail_data[bname][k][0]) for k in softbc_keys]
        soft_lo, soft_hi = min(soft_vals), max(soft_vals)
        b_extras_list.append(
            f"\\addplot[morange!60,line width=1.00pt] coordinates {{({soft_lo:.6g},{y_soft:.2f})({soft_hi:.6g},{y_soft:.2f})}};\n"
            f"\\addplot[morange!75,line width=0.60pt] coordinates {{({soft_hi:.6g},{y_soft - 0.06:.2f})({soft_hi:.6g},{y_soft + 0.06:.2f})}};"
        )
        soft_best_tex.append(f"({soft_lo:.6g},{y_soft:.2f})")

        # Track 3 (-0.10): Hard-BC baselines (3 ops) best marker (±SD) + [best, worst] span
        y_hard = yy - 0.10
        hard_pairs = [tail_data[bname][k] for k in hardbc_keys]
        hard_best_m, hard_best_sd = min(hard_pairs, key=lambda t: float(t[0]))
        hard_best_m, hard_best_sd = float(hard_best_m), float(hard_best_sd)
        hard_hi = max(float(t[0]) for t in hard_pairs)
        ep_h = min(hard_best_sd, 17.5 - hard_best_m)
        em_h = min(hard_best_sd, hard_best_m * 0.60)
        b_extras_list.append(
            f"\\addplot[mblue!65,line width=1.00pt] coordinates {{({hard_best_m:.6g},{y_hard:.2f})({hard_hi:.6g},{y_hard:.2f})}};\n"
            f"\\addplot[mblue!80,line width=0.60pt] coordinates {{({hard_hi:.6g},{y_hard - 0.06:.2f})({hard_hi:.6g},{y_hard + 0.06:.2f})}};"
        )
        hard_best_rows.append(f"{hard_best_m:.6g} {y_hard:.2f} {ep_h:.6g} {em_h:.6g}\\\\")

        # Track 4 (-0.30): LD-PI-DeepONet (Ours, 3-seed mean ± SD) + direct value readout
        y_ld = yy - 0.30
        l_m, l_sd = tail_data[bname]["ld"]
        l_m, l_sd = float(l_m), float(l_sd)
        em_l = min(l_sd, l_m * 0.60)
        ep_l = l_sd
        ld_rows_tex.append(f"{l_m:.6g} {y_ld:.2f} {ep_l:.6g} {em_l:.6g}\\\\")
        x_lbl = max(0.0040, (l_m - em_l) * 0.78)
        ld_lbls_tex.append(
            f"\\node[anchor=east,font=\\fontsize{{6.0}}{{7.2}}\\selectfont,fill=white,fill opacity=0.82,text opacity=1.0,inner sep=0.6pt] "
            f"at (axis cs:{x_lbl:.6g},{y_ld:.2f}) {{{_fmt_lre_tex(l_m)}}};"
        )

    b_extras_str = "\n".join(b_extras_list)
    lin_coords_str = " ".join(lin_pts_tex)
    soft_coords_str = " ".join(soft_best_tex)
    hard_tbl_str = "\n".join(hard_best_rows)
    ld_tbl_str = "\n".join(ld_rows_tex)
    ld_lbls_str = "\n".join(ld_lbls_tex)

    # Mode B: crisp progression stems CMC(1) -> SuS(median) -> LD+IS(3-seed mean + [min, max] bracket) + ESS (%) bars
    c_plots_tex: list[str] = []
    sus_rows_tex: list[str] = []
    ldis_rows_tex: list[str] = []
    c_lbls_tex: list[str] = []
    ess_bars_tex: list[str] = []

    for idx_b, bname in enumerate(names):
        yy = y_vals_b[idx_b]
        cd = is_cert[bname]
        v_mean = float(cd["vrf_mean"])
        v_seeds = [float(v) for v in cd["vrf_seeds"]]
        v_lo, v_hi = min(v_seeds), max(v_seeds)
        ess_m = float(cd["ess_mean"])
        sus_v = float(cd["sus_vrf_med"])

        c_plots_tex.append(
            f"\\addplot[mgrey!85,line width=0.95pt] coordinates {{(1,{yy:.1f})({sus_v:.6g},{yy:.1f})}};\n"
            f"\\addplot[mteal,line width=1.35pt] coordinates {{({sus_v:.6g},{yy:.1f})({v_mean:.6g},{yy:.1f})}};\n"
            f"\\addplot[mteal!75!black,line width=0.80pt] coordinates {{({v_lo:.6g},{yy:.1f})({v_hi:.6g},{yy:.1f})}};\n"
            f"\\addplot[mteal!75!black,line width=0.55pt] coordinates {{({v_lo:.6g},{yy - 0.055:.3f})({v_lo:.6g},{yy + 0.055:.3f})}};\n"
            f"\\addplot[mteal!75!black,line width=0.55pt] coordinates {{({v_hi:.6g},{yy - 0.055:.3f})({v_hi:.6g},{yy + 0.055:.3f})}};\n"
            f"\\addplot[only marks,mark=*,mark size=1.45pt,mark options={{fill=white,draw=black,line width=0.55pt}}] coordinates {{(1,{yy:.1f})}};"
        )
        sus_rows_tex.append(f"({sus_v:.6g},{yy:.1f})")
        ldis_rows_tex.append(f"({v_mean:.6g},{yy:.1f})")
        c_lbls_tex.append(
            f"\\node[anchor=south,font=\\fontsize{{5.9}}{{7.0}}\\selectfont,inner sep=0.8pt] "
            f"at (axis cs:{sus_v:.6g},{yy + 0.16:.2f}) {{${int(round(sus_v))}$}};\n"
            f"\\node[anchor=west,font=\\fontsize{{6.1}}{{7.2}}\\selectfont,inner sep=0.8pt] "
            f"at ([xshift=3.0pt]axis cs:{v_hi:.6g},{yy:.1f}) {{{_fmt_sci_tex(v_mean)}}};"
        )

        # Match exact axis vertical mapping: at y=3.26cm, height=3.14cm, ymin=0.35, ymax=4.65
        y_cm = 3.26 + ((yy - 0.35) / 4.30) * 3.14
        bar_x0, bar_w, bar_h = 14.08, 1.44, 0.22
        fill_w = bar_w * np.clip(ess_m / 100.0, 0.0, 1.0)
        y_bot = 3.26 + (((0.35 if idx_b == 3 else yy - 0.50) - 0.35) / 4.30) * 3.14
        y_top = 3.26 + (((4.65 if idx_b == 0 else yy + 0.50) - 0.35) / 4.30) * 3.14
        band_fill = f"\\fill[black!3] (14.08,{y_bot:.3f}) rectangle (16.44,{y_top:.3f});\n" if idx_b in (0, 2) else ""
        ess_bars_tex.append(
            f"{band_fill}"
            f"\\fill[mteal!82,draw=mteal!90!black,line width=0.35pt] ({bar_x0:.3f},{y_cm - 0.5 * bar_h:.3f}) rectangle ({bar_x0 + fill_w:.3f},{y_cm + 0.5 * bar_h:.3f});\n"
            f"\\node[anchor=west,font=\\fontsize{{6.3}}{{7.5}}\\selectfont,inner sep=1.0pt] at ({bar_x0 + bar_w + 0.08:.3f},{y_cm:.3f}) {{${ess_m:.1f}\\%$}};"
        )

    c_all_tex = "\n".join(c_plots_tex)
    c_lbls_str = "\n".join(c_lbls_tex)
    ess_all_tex = "\n".join(ess_bars_tex)

    # Panel-specific 2x2 dedicated bottom legends (zero Mode A / Mode B symbol confusion)
    leg_tex_str = "\n".join([
        # Mode A Legend (left half: x = 0.20 .. 8.05)
        r"\draw[mgrey,line width=1.15pt] (0.28,1.24)--(0.76,1.24);",
        r"\draw[fill=mgrey!80,draw=black!75,line width=0.45pt] (0.32,1.24) circle[radius=1.30pt] (0.72,1.24) circle[radius=1.30pt];",
        r"\node[anchor=west,font=\fontsize{6.4}{7.6}\selectfont,inner sep=1pt] at (0.88,1.24) {Linear BKE ($2$ ops, min--max)};",

        r"\draw[morange!60,line width=1.00pt] (4.24,1.24)--(4.72,1.24);",
        r"\draw[morange!75,line width=0.60pt] (4.72,1.18)--(4.72,1.30);",
        r"\node[inner sep=0pt] at (4.30,1.24) {\tikz\draw[morange,only marks,mark=square*,mark size=1.45pt,mark options={solid,fill=morange,draw=white,line width=0.35pt}] plot coordinates {(0,0)};};",
        r"\node[anchor=west,font=\fontsize{6.4}{7.6}\selectfont,inner sep=1pt] at (4.84,1.24) {Soft-BC / DONIS ($6$, best \& span)};",

        r"\draw[mblue!65,line width=1.00pt] (0.28,0.68)--(0.76,0.68);",
        r"\draw[mblue!80,line width=0.60pt] (0.76,0.62)--(0.76,0.74);",
        r"\node[inner sep=0pt] at (0.34,0.68) {\tikz\draw[mblue,only marks,mark=triangle*,mark size=1.65pt,mark options={solid,fill=white,draw=mblue!95!black,line width=0.70pt}] plot coordinates {(0,0)};};",
        r"\node[anchor=west,font=\fontsize{6.4}{7.6}\selectfont,inner sep=1pt] at (0.88,0.68) {Hard-BC baselines ($3$, best \& span)};",

        r"\draw[mteal!80!black,line width=0.80pt] (4.24,0.68)--(4.72,0.68);",
        r"\draw[mteal!80!black,line width=0.60pt] (4.24,0.62)--(4.24,0.74) (4.72,0.62)--(4.72,0.74);",
        r"\node[inner sep=0pt] at (4.48,0.68) {\tikz\draw[mteal,only marks,mark=star,mark size=2.30pt,mark options={solid,fill=mteal,draw=mteal!65!black,line width=0.45pt}] plot coordinates {(0,0)};};",
        r"\node[anchor=west,font=\fontsize{6.4}{7.6}\selectfont,inner sep=1pt] at (4.84,0.68) {\textbf{LD-PI-DeepONet} (mean $\pm$ SD)};",

        # Mode B + ESS Legend (right half: x = 8.40 .. 16.39)
        r"\node[inner sep=0pt] at (8.62,1.24) {\tikz\draw[only marks,mark=*,mark size=1.45pt,mark options={fill=white,draw=black,line width=0.55pt}] plot coordinates {(0,0)};};",
        r"\node[anchor=west,font=\fontsize{6.4}{7.6}\selectfont,inner sep=1pt] at (8.82,1.24) {CMC ($1{\times}$ reference)};",

        r"\node[inner sep=0pt] at (12.30,1.24) {\tikz\draw[only marks,mark=diamond*,mark size=1.80pt,mark options={fill=morange,draw=white,line width=0.35pt}] plot coordinates {(0,0)};};",
        r"\node[anchor=west,font=\fontsize{6.4}{7.6}\selectfont,inner sep=1pt] at (12.50,1.24) {SuS (median VRF)};",

        r"\draw[mteal!80!black,line width=0.80pt] (8.44,0.68)--(8.84,0.68);",
        r"\draw[mteal!80!black,line width=0.60pt] (8.44,0.62)--(8.44,0.74) (8.84,0.62)--(8.84,0.74);",
        r"\node[inner sep=0pt] at (8.64,0.68) {\tikz\draw[mteal,only marks,mark=star,mark size=2.30pt,mark options={solid,fill=mteal,draw=mteal!65!black,line width=0.45pt}] plot coordinates {(0,0)};};",
        r"\node[anchor=west,font=\fontsize{6.4}{7.6}\selectfont,inner sep=1pt] at (8.94,0.68) {\textbf{LD+IS} (3-seed mean, range)};",

        r"\fill[mteal!82,draw=mteal!90!black,line width=0.35pt] (12.16,0.59) rectangle (12.50,0.77);",
        r"\node[anchor=west,font=\fontsize{6.4}{7.6}\selectfont,inner sep=1pt] at (12.60,0.68) {\textbf{ESS} (effective sample size)};",
    ])

    tex_src = rf"""\documentclass{{article}}
\usepackage[paperwidth=16.51cm,paperheight=13.65cm,margin=0pt]{{geometry}}
\usepackage[utf8]{{inputenc}}
\usepackage{{times}}
\usepackage{{mathtools}}
\usepackage{{newtxmath}}
\usepackage{{bm}}
\usepackage{{xcolor}}
\usepackage{{tikz}}
\usepackage{{pgfplots}}
\usetikzlibrary{{arrows.meta,positioning,calc,patterns,plotmarks}}
\pgfplotsset{{compat=1.18}}
\pagestyle{{empty}}
\setlength{{\parindent}}{{0pt}}
{math_floor}

\definecolor{{mblue}}{{HTML}}{{4A6572}}
\definecolor{{morange}}{{HTML}}{{8C3B2B}}
\definecolor{{mteal}}{{HTML}}{{1B4F72}}
\definecolor{{mgrey}}{{HTML}}{{666666}}
\definecolor{{mamber}}{{HTML}}{{444444}}
\definecolor{{mgrid}}{{HTML}}{{E8EAEC}}

\tikzset{{
  every picture/.style={{font=\fontsize{{8.2}}{{10}}\selectfont,>=Latex}},
  every node/.style={{font=\fontsize{{8.2}}{{10}}\selectfont,inner sep=1.5pt}},
  head/.style={{font=\fontsize{{9.0}}{{11}}\selectfont\bfseries,anchor=west}},
  tinytext/.style={{font=\fontsize{{7.1}}{{8.6}}\selectfont}},
  eq/.style={{font=\fontsize{{7.4}}{{9.0}}\selectfont,align=center}},
  wire/.style={{draw=black,line width=.50pt}},
  arr/.style={{->,black,line width=.65pt}},
}}
\pgfplotsset{{
  mresult/.style={{
    scale only axis,anchor=south west,axis lines*=left,
    axis line style={{black,line width=.55pt}},
    tick align=outside,tick style={{black,line width=.50pt}},
    major tick length=2.3pt,minor tick num=0,scaled ticks=false,
    tick label style={{font=\fontsize{{7.2}}{{8.6}}\selectfont}},
    label style={{font=\fontsize{{7.8}}{{9.2}}\selectfont}},
    ymajorgrids=true,xmajorgrids=false,
    grid style={{mgrid,line width=.35pt}},
    unbounded coords=jump,clip=true,
  }}
}}

\begin{{document}}
\noindent\begin{{tikzpicture}}[x=1cm,y=1cm]
\begin{{pgfinterruptboundingbox}}

% ==================== TOP ROW (a) ====================
\node[head] at (0.12,13.26) {{(a) Cole--Hopf log-potential lift, gradient rescue, and dual-space geometry}};

% --- a1: Real B1 dual profile (V left, Pf right, purely symbolic ticks) ---
\node[tinytext,anchor=south west,inner sep=1pt] at (0.85,12.28) {{$V(x,T)$}};
\node[tinytext,anchor=south east,inner sep=1pt] at (4.70,12.28) {{$P_f(x,T)$}};
\begin{{axis}}[mresult,at={{(0.85cm,9.18cm)}},width=3.85cm,height=3.04cm,
  xmin=-1.52,xmax=0.04,xtick={{-1.0,0}},xticklabels={{well,$\partial D$}},
  ymin=0,ymax=0.60,ytick=\empty,
  xlabel={{State $x \in D$}},
  xlabel style={{at={{(axis description cs:.5,-.15)}},anchor=north}},
  clip=true]
\draw[mgrey,densely dotted,line width=0.48pt] (axis cs:-0.60,0)--(axis cs:-0.60,0.60);
\draw[black!75,line width=0.55pt] (axis cs:0.0,0)--(axis cs:0.0,0.60);

\addplot[mteal,line width=1.18pt] coordinates {{{coords_vp}}};
\addplot[black,densely dotted,line width=0.95pt] coordinates {{{coords_ve}}};

% Vertical CH lift arrow + tangent triangle above V at basin probe (clear of left inline key)
\draw[arr,mamber,densely dashed,line width=0.65pt] (axis cs:-0.68,{pf_probe_scaled + 0.014:.5f})--(axis cs:-0.68,{vp_probe - 0.015:.5f});
\node[font=\fontsize{{5.8}}{{6.8}}\selectfont,fill=white,fill opacity=0.90,text opacity=1.0,anchor=west,inner sep=0.6pt] at (axis cs:-0.63,{0.5*(pf_probe_scaled + vp_probe):.5f}) {{$-\varepsilon\log$}};
\draw[black!60,line width=0.45pt] (axis cs:-0.68,{vp_probe:.5f}) -- (axis cs:{-0.68 + dx_t:.4f},{vp_probe:.5f}) -- (axis cs:{-0.68 + dx_t:.4f},{vp_probe - dy_t:.5f}) -- cycle;
\draw[fill=white,draw=mteal,line width=0.65pt] (axis cs:-0.68,{vp_probe:.5f}) circle[radius=1.5pt];
\draw[fill=white,draw=morange,line width=0.65pt] (axis cs:-0.68,{pf_probe_scaled:.5f}) circle[radius=1.4pt];

% Exact BC node at dD & flat P_f callout (zero digits)
\draw[fill=mamber,draw=mteal!70!black,line width=0.55pt] (axis cs:0,0) circle[radius=1.5pt];
\draw[arr,mteal!70!black,line width=0.5pt] (axis cs:-0.28,0.07)--(axis cs:-0.03,0.01);
\node[tinytext,fill=white,fill opacity=0.92,text opacity=1.0,anchor=east,inner sep=1pt] at (axis cs:-0.26,0.08) {{exact BC}};
\draw[arr,morange,line width=0.5pt] (axis cs:-1.05,0.12)--(axis cs:-1.05,0.016);
\node[tinytext,anchor=south,inner sep=1pt] at (axis cs:-1.06,0.125) {{$P_f \ll \varepsilon$}};

% Compact borderless inline key inside open left basin
\draw[mteal,line width=1.15pt] (axis cs:-1.46,0.38)--(axis cs:-1.30,0.38);
\node[tinytext,anchor=west,inner sep=1pt] at (axis cs:-1.27,0.38) {{$\hat{{V}}_\Phi$}};
\draw[black,densely dotted,line width=0.95pt] (axis cs:-1.46,0.31)--(axis cs:-1.30,0.31);
\node[tinytext,anchor=west,inner sep=1pt] at (axis cs:-1.27,0.31) {{Exact $V$}};
\draw[morange,dashed,line width=1.0pt] (axis cs:-1.46,0.24)--(axis cs:-1.30,0.24);
\node[tinytext,anchor=west,inner sep=1pt] at (axis cs:-1.27,0.24) {{$P_f=e^{{-V/\varepsilon}}$}};
\end{{axis}}

\begin{{axis}}[mresult,at={{(0.85cm,9.18cm)}},width=3.85cm,height=3.04cm,
  axis y line*=right,axis x line=none,
  axis line style={{black,line width=.55pt}},
  tick style={{black,line width=.50pt}},
  xmin=-1.52,xmax=0.04,ymin=0,ymax=1.05,ytick=\empty,
  ymajorgrids=false,xmajorgrids=false,clip=false]
\addplot[morange,dashed,line width=1.05pt] coordinates {{{coords_pf}}};
\draw[fill=white,draw=morange,line width=0.65pt] (axis cs:0,1) circle[radius=1.4pt];
\end{{axis}}
\node[eq] at (2.78,7.80) {{$V(x,T)=-\varepsilon\log P_f(x,T),\quad \varepsilon \ll 1$}};

% Operator a1 -> a2
\draw[arr,mteal,line width=0.75pt] (5.12,10.70)--node[above,tinytext,black]{{$\partial_x$}}(5.62,10.70);

% --- a2: Real Semi-Log Spatial Gradient Rescue (symbolic) ---
\node[tinytext,anchor=south west,inner sep=1pt] at (6.20,12.28) {{$|\partial_x(\cdot)|$}};
\begin{{axis}}[mresult,at={{(6.20cm,9.18cm)}},width=3.80cm,height=3.04cm,
  xmin=-1.52,xmax=0.04,xtick={{-1.0,0}},xticklabels={{well,$\partial D$}},
  ymode=log,ymin=1e-6,ymax=32,ytick=\empty,
  xlabel={{State $x \in D$}},
  xlabel style={{at={{(axis description cs:.5,-.15)}},anchor=north}},
  clip=true]
\draw[black!45,dotted,line width=0.48pt] (axis cs:-1.20,1e-6)--(axis cs:-1.20,32) (axis cs:-0.60,1e-6)--(axis cs:-0.60,32);
\draw[black!75,line width=0.55pt] (axis cs:0.0,1e-6)--(axis cs:0.0,32);

\addplot[mteal,line width=1.15pt] coordinates {{{coords_dv}}};
\addplot[morange,dashed,line width=1.05pt] coordinates {{{coords_dp}}};

\draw[wire,black,line width=0.52pt] (axis cs:-0.89,{dp_cal:.6g})--(axis cs:-0.81,{dp_cal:.6g}) (axis cs:-0.89,{dv_cal:.6g})--(axis cs:-0.81,{dv_cal:.6g});
\draw[<->,black,line width=0.65pt] (axis cs:-0.85,{dp_cal * 1.15:.6g})--(axis cs:-0.85,{dv_cal * 0.87:.6g});
\draw[fill=white,draw=mteal,line width=0.65pt] (axis cs:-0.85,{dv_cal:.6g}) circle[radius=1.45pt];
\draw[fill=white,draw=morange,line width=0.65pt] (axis cs:-0.85,{dp_cal:.6g}) circle[radius=1.45pt];
\draw[mamber,line width=0.55pt] (axis cs:-0.85,{dv_cal * 1.25:.6g})--(axis cs:-0.70,4.2)--(axis cs:-0.26,4.2);
\node[tinytext,anchor=south,fill=white,fill opacity=0.95,text opacity=1.0,inner sep=1.1pt] at (axis cs:-0.50,4.6) {{$\varepsilon e^{{V/\varepsilon}}$ rescue}};

\node[tinytext,anchor=south,inner sep=1pt] at (axis cs:-1.18,{dv_lbl_y:.6g}) {{$|\partial_x V|$}};
\node[tinytext,anchor=north west,inner sep=1pt] at (axis cs:-0.44,{dp_lbl_y:.6g}) {{$|\partial_x P_f|$}};
\end{{axis}}
\node[eq] at (8.10,7.80) {{$|\partial_x V|/|\partial_x P_f|=\varepsilon/P_f=\varepsilon e^{{V/\varepsilon}}$}};

% Operator a2 -> a3
\draw[arr,mamber,line width=0.75pt] (10.22,10.70)--node[above,tinytext,black]{{$-D_\Sigma\nabla_x$}}(10.74,10.70);

% --- a3: Native TikZ Isometric Dual Quotient Planes (zero digits) ---
\begin{{scope}}[shift={{(10.92,8.46)}}]
  \fill[white,draw=black!65,line width=0.60pt] (0.15,0.85)--(3.55,0.40)--(4.85,1.38)--(1.45,1.83)--cycle;
  \draw[black!16,line width=0.30pt] (1.00,0.74)--(2.30,1.72) (1.85,0.63)--(3.15,1.61) (2.70,0.51)--(4.00,1.49);
  \draw[black!16,line width=0.30pt] (0.58,1.18)--(3.98,0.73) (1.02,1.50)--(4.42,1.05);
  \draw[morange,densely dashed,line width=0.92pt] (3.55,0.40)--(4.85,1.38);

  \fill[white,draw=mteal,line width=0.70pt] (0.15,3.15)--(3.55,2.70)--(4.85,3.68)--(1.45,4.13)--cycle;
  \draw[black!16,line width=0.30pt] (1.00,3.04)--(2.30,4.02) (1.85,2.93)--(3.15,3.91) (2.70,2.81)--(4.00,3.79);
  \draw[black!16,line width=0.30pt] (0.58,3.48)--(3.98,3.03) (1.02,3.80)--(4.42,3.35);
  \draw[mteal,densely dashed,line width=0.95pt] (3.55,2.70)--(4.85,3.68);

  \draw[mamber,dotted,line width=0.55pt] (1.25,1.35)--(1.25,3.65);
  \draw[mamber,dotted,line width=0.55pt] (2.95,1.22)--(2.95,3.52);
  \draw[arr,mamber,densely dashed,line width=0.68pt] (1.82,1.10)--(1.82,3.30);
  \node[tinytext,fill=white,fill opacity=0.92,text opacity=1.0,anchor=east,inner sep=1.0pt] at (1.68,2.26) {{$-\varepsilon\log$}};

  \draw[fill=white,draw=morange,line width=0.65pt] (1.82,1.10) circle[radius=1.5pt];
  \draw[fill=morange] (1.25,1.35) circle[radius=1.0pt] (2.95,1.22) circle[radius=1.0pt];
  \draw[arr,morange!85!black,line width=0.65pt] (1.82,1.10)--(2.38,1.03);
  \node[tinytext,fill=white,fill opacity=0.88,text opacity=1,inner sep=0.9pt,anchor=north] at (2.54,0.88) {{$\nabla_x P_f$ vanishes}};
  \node[tinytext,anchor=west,inner sep=1pt] at (4.35,0.68) {{$\partial D$}};
  \node[tinytext,anchor=north west,inner sep=1pt] at (0.20,0.48) {{Linear manifold $P_f$}};

  \draw[fill=white,draw=mteal,line width=0.70pt] (1.82,3.40) circle[radius=1.55pt];
  \draw[fill=mteal] (1.25,3.65) circle[radius=1.05pt] (2.95,3.52) circle[radius=1.05pt];
  \draw[arr,mblue,line width=0.78pt] (1.82,3.40)--(3.72,3.02);
  \draw[arr,mteal!85!black,line width=0.92pt] (1.82,3.40)--(4.18,3.48);
  \draw[mamber,dotted,line width=0.50pt] (3.72,3.02)--(4.18,3.48);
  \draw[fill=white,draw=mblue,line width=0.65pt] (4.24,3.48) circle[radius=1.4pt];

  \node[tinytext,anchor=east,inner sep=1pt] at (1.66,3.40) {{$x$}};
  \node[tinytext,anchor=south,inner sep=1pt] at (3.45,4.16) {{$\tilde{{f}}=f-D_\Sigma\nabla_x V$}};
  \node[tinytext,fill=white,fill opacity=0.88,text opacity=1.0,anchor=north,inner sep=0.8pt] at (3.18,2.58) {{$-\nabla_x V$}};
  \node[tinytext,fill=white,fill opacity=0.85,text opacity=1,inner sep=0.8pt,anchor=west] at (4.36,3.20) {{exact BC}};
  \node[tinytext,anchor=south west,inner sep=1pt] at (0.20,4.22) {{Action manifold $V$}};
\end{{scope}}
\node[eq] at (13.65,7.80) {{$\tilde{{f}}=f-D_\Sigma\nabla_x V,\quad\|\nabla_x P_f\|\ll\|\nabla_x V\|$}};

% ==================== BOTTOM ROW (b) & (c) ====================
\node[head] at (0.12,7.10) {{(b) Mode A: Tail accuracy across operator families}};
\node[head] at (8.40,7.10) {{(c) Mode B: Girsanov IS speedup (VRF) \& ESS}};

% --- Panel (b): Mode A ---
\begin{{axis}}[mresult,at={{(2.94cm,3.26cm)}},width=5.12cm,height=3.14cm,
  xmode=log,log basis x=10,xmin=0.0028,xmax=18.0,xtick={{0.01,0.1,1,10}},xticklabels={{$10^{{-2}}$,$10^{{-1}}$,$10^0$,$10^1$}},
  ymin=0.35,ymax=4.65,ytick={{1,2,3,4}},
  yticklabels={{\textbf{{B4}}\;Two-sided slab (8D),\textbf{{B3}}\;Crack-load RUL (2D),\textbf{{B2}}\;Hypoelliptic (2D),\textbf{{B1}}\;Double-well (1D)}},
  xmajorgrids=false,ymajorgrids=false,
  xlabel={{Mode A: Rare-tail $\mathrm{{LRE}}$ ($\downarrow$ better)}},
  xlabel style={{at={{(axis description cs:.5,-.16)}},anchor=north}},
  clip=false]
\fill[black!3] (axis cs:0.0028,3.5)--(axis cs:18.0,3.5)--(axis cs:18.0,4.65)--(axis cs:0.0028,4.65)--cycle;
\fill[black!3] (axis cs:0.0028,1.5)--(axis cs:18.0,1.5)--(axis cs:18.0,2.5)--(axis cs:0.0028,2.5)--cycle;
\fill[mteal!5] (axis cs:0.0028,0.35)--(axis cs:0.10,0.35)--(axis cs:0.10,4.65)--(axis cs:0.0028,4.65)--cycle;
\fill[morange!4] (axis cs:1.0,0.35)--(axis cs:18.0,0.35)--(axis cs:18.0,4.65)--(axis cs:1.0,4.65)--cycle;

\draw[black!55,densely dashed,line width=0.60pt] (axis cs:0.10,0.35)--(axis cs:0.10,4.65);
\draw[black!45,dotted,line width=0.55pt] (axis cs:1.0,0.35)--(axis cs:1.0,4.65);
\node[tinytext,anchor=south,inner sep=1pt] at (axis cs:0.017,4.68) {{accurate ($<0.1$)}};
\node[tinytext,anchor=south,inner sep=1pt] at (axis cs:4.2,4.68) {{tail collapse ($\ge 1$)}};

\draw[black!16,line width=0.35pt] (axis cs:0.0028,1.5)--(axis cs:18.0,1.5);
\draw[black!16,line width=0.35pt] (axis cs:0.0028,2.5)--(axis cs:18.0,2.5);
\draw[black!16,line width=0.35pt] (axis cs:0.0028,3.5)--(axis cs:18.0,3.5);

{b_extras_str}

\addplot[only marks,mark=*,mark size=1.35pt,mark options={{solid,fill=mgrey!80,draw=black!75,line width=0.45pt}}] coordinates {{{lin_coords_str}}};
\addplot[only marks,mark=square*,mark size=1.50pt,mark options={{solid,fill=morange,draw=white,line width=0.35pt}}] coordinates {{{soft_coords_str}}};
\addplot[mblue,only marks,mark=triangle*,mark size=1.70pt,mark options={{solid,fill=white,draw=mblue!95!black,line width=0.70pt}},
  error bars/.cd,x dir=both,x explicit,
  error bar style={{color=mblue!95!black,line width=0.55pt}},
  error mark options={{rotate=90,mark size=1.2pt,line width=0.50pt}}]
table[row sep=crcr,x=x,y=y,x error plus=ep,x error minus=em] {{
x y ep em\\
{hard_tbl_str}
}};

\addplot[mteal,only marks,mark=star,mark size=2.65pt,mark options={{solid,fill=mteal,draw=mteal!65!black,line width=0.45pt}},line width=0.80pt,
  error bars/.cd,x dir=both,x explicit,
  error bar style={{color=mteal!75!black,line width=0.80pt}},
  error mark options={{rotate=90,mark size=1.5pt,line width=0.65pt}}]
table[row sep=crcr,x=x,y=y,x error plus=ep,x error minus=em] {{
x y ep em\\
{ld_tbl_str}
}};
{ld_lbls_str}
\end{{axis}}
\node[eq] at (5.50,2.04) {{$\mathrm{{LRE}}=\mathbb{{E}}[|\log_{{10}}(\hat{{P}}_f/P_f)|]$}};

% --- Panel (c): Mode B ---
\begin{{axis}}[mresult,at={{(8.42cm,3.26cm)}},width=5.32cm,height=3.14cm,
  xmode=log,log basis x=10,xmin=0.50,xmax=1.8e9,xtick={{1,1e2,1e4,1e6,1e8}},xticklabels={{$10^0$,$10^2$,$10^4$,$10^6$,$10^8$}},
  ymin=0.35,ymax=4.65,ytick={{1,2,3,4}},yticklabels={{}},
  xmajorgrids=false,ymajorgrids=false,
  xlabel={{Mode B: Variance reduction $\mathrm{{VRF}}$ vs.\ CMC ($\uparrow$)}},
  xlabel style={{at={{(axis description cs:.5,-.16)}},anchor=north}},
  clip=false]
\fill[black!3] (axis cs:0.50,3.5)--(axis cs:1.8e9,3.5)--(axis cs:1.8e9,4.65)--(axis cs:0.50,4.65)--cycle;
\fill[black!3] (axis cs:0.50,1.5)--(axis cs:1.8e9,1.5)--(axis cs:1.8e9,2.5)--(axis cs:0.50,2.5)--cycle;
\draw[black!16,line width=0.35pt] (axis cs:0.50,1.5)--(axis cs:1.8e9,1.5);
\draw[black!16,line width=0.35pt] (axis cs:0.50,2.5)--(axis cs:1.8e9,2.5);
\draw[black!16,line width=0.35pt] (axis cs:0.50,3.5)--(axis cs:1.8e9,3.5);

\draw[black,dotted,line width=0.75pt] (axis cs:1,0.35)--(axis cs:1,4.65);
\node[tinytext,anchor=south west,inner sep=1pt] at (axis cs:1.25,4.68) {{CMC ($1\times$)}};

{c_all_tex}

\addplot[only marks,mark=diamond*,mark size=1.85pt,mark options={{fill=morange,draw=white,line width=0.35pt}}] coordinates {{{" ".join(sus_rows_tex)}}};
\addplot[only marks,mark=star,mark size=2.65pt,mark options={{solid,fill=mteal,draw=mteal!65!black,line width=0.45pt}}] coordinates {{{" ".join(ldis_rows_tex)}}};
{c_lbls_str}
\end{{axis}}
\node[eq] at (11.55,2.04) {{$\mathrm{{VRF}}=\mathrm{{Var}}_{{\mathrm{{CMC}}}}/\mathrm{{Var}}_{{\tilde{{\mathbb{{P}}}}}},\quad\mathrm{{ESS}}=(\sum w_i)^2/(N\sum w_i^2)$}};

% --- ESS (%) Column ---
\node[tinytext,anchor=south,inner sep=1pt] at (14.80,6.44) {{\textbf{{ESS (\%)}}}};
{ess_all_tex}
\draw[black!16,line width=0.35pt] (14.08,4.100)--(16.44,4.100) (14.08,4.830)--(16.44,4.830) (14.08,5.560)--(16.44,5.560);
\draw[wire,mgrey!80,line width=0.45pt] (14.08,3.26)--(14.08,6.40);
\draw[black!22,densely dotted,line width=0.40pt] (14.80,3.26)--(14.80,6.40);
\draw[black!35,line width=0.45pt] (15.52,3.26)--(15.52,6.40);
\draw[wire,black!55,line width=0.45pt] (14.08,3.26)--(15.52,3.26) (14.08,3.26)--(14.08,3.19) (14.80,3.26)--(14.80,3.19) (15.52,3.26)--(15.52,3.19);
\node[font=\fontsize{{6.4}}{{7.6}}\selectfont,anchor=north,inner sep=1pt] at (14.08,3.16) {{$0$}};
\node[font=\fontsize{{6.4}}{{7.6}}\selectfont,anchor=north,inner sep=1pt] at (14.80,3.16) {{$50$}};
\node[font=\fontsize{{6.4}}{{7.6}}\selectfont,anchor=north,inner sep=1pt] at (15.52,3.16) {{$100$}};

% ==================== DEDICATED PANEL LEGENDS ====================
\draw[black!22,line width=0.45pt] (0.12,1.64)--(16.39,1.64);
\draw[black!22,line width=0.40pt] (8.18,0.42)--(8.18,1.54);
{leg_tex_str}

% Bottom footer removed (caption owned by LaTeX)

\end{{pgfinterruptboundingbox}}
\useasboundingbox (0,0) rectangle (16.51,13.65);
\end{{tikzpicture}}
\end{{document}}
"""

    tex_dir = results_dir / "tex_preview"
    tex_dir.mkdir(parents=True, exist_ok=True)
    tex_path = tex_dir / "fig2_empirical_overview.tex"
    tex_path.write_text(tex_src, encoding="utf-8")

    pdflatex_bin = shutil.which("pdflatex")
    if pdflatex_bin is None:
        candidate = Path(r"D:\texlive\2026\bin\windows\pdflatex.exe")
        if candidate.exists():
            pdflatex_bin = str(candidate)
    if pdflatex_bin is None:
        raise RuntimeError("pdflatex executable not found on PATH or D:\\texlive\\2026\\bin\\windows")

    env = dict(os.environ)
    tex_bin = str(Path(pdflatex_bin).parent)
    if tex_bin not in env.get("PATH", ""):
        env["PATH"] = f"{tex_bin};{env.get('PATH', '')}"

    res = subprocess.run(
        [pdflatex_bin, "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
        cwd=str(tex_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"pdflatex failed on {tex_path}:\n{res.stdout[-2500:]}\n{res.stderr[-1000:]}")

    compiled_pdf = tex_dir / "fig2_empirical_overview.pdf"
    pdf_path = out_dir / "fig2_empirical_overview.pdf"
    png_path = out_dir / "fig2_empirical_overview.png"
    shutil.copy2(compiled_pdf, pdf_path)

    doc = fitz.open(str(pdf_path))
    try:
        pg = doc[0]
        rect = pg.rect
        if abs(float(rect.width) - 468.0) > 1.5:
            raise RuntimeError(f"Expected 468.0 pt (6.50 in) width for {pdf_path}, got {rect.width:.2f} pt")
        bad_t3 = [f for f in pg.get_fonts() if "Type3" in str(f[2]) or "type3" in str(f[3]).lower()]
        if bad_t3:
            raise RuntimeError(f"Disallowed Type3 fonts in {pdf_path}: {bad_t3}")
        mat = fitz.Matrix(300.0 / 72.0, 300.0 / 72.0)
        pix = pg.get_pixmap(matrix=mat, alpha=False)
        pix.save(str(png_path))
    finally:
        doc.close()

    print(f"Saved Digit-Free Figure 2: {pdf_path} and {png_path}")


def main() -> None:
    results_dir = ROOT_DIR / "results"
    out_dir = results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    tail_data, is_cert, (lat_lo, lat_hi) = _load_b1_b4_tail_metrics(results_dir)
    generate_fig1_architecture(results_dir, out_dir, lat_lo, lat_hi)
    generate_fig2_empirical(results_dir, out_dir, tail_data, is_cert)


if __name__ == "__main__":
    main()
