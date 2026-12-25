"""Generate one positioning figure and two deep mechanism figures for the paper."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))


def _open_dot(cx: float, cy: float, r: float = 0.062) -> str:
    return rf"\filldraw[fill=white,draw=black,line width=0.58pt] ({cx:.2f},{cy:.2f}) circle ({r:.3f}cm);"


def generate_positioning_figure(results_dir: Path, out_dir: Path) -> None:
    """Generate an austere top-to-bottom chronological TikZ matrix-tree (zero boxes, zero Harvey balls)."""
    h_cm = 18.05
    lines: list[str] = []

    # ---- Column x-geometry (total width = 16.51 cm) ----
    x_ax = 2.44
    x_s1, x_s2, x_s3 = 2.74, 7.38, 12.02
    w_s1, w_s2, w_s3 = 4.22, 4.22, 4.16

    # ---- Top header band (booktabs-style single horizontal rule) ----
    y_hdr = 17.96
    y_rule = 16.84
    lines.append(
        rf"\node[anchor=north west,align=left,inner sep=0pt,text width=2.26cm] at (0.04,{y_hdr:.2f}) "
        r"{{\fontsize{8.0}{9.1}\selectfont\textbf{Chronology}}\\[1.5pt]{\fontsize{6.85}{7.8}\selectfont Year \& guiding\\milestone}};"
    )
    lines.append(
        rf"\node[anchor=north west,align=left,inner sep=0pt,text width=4.36cm] at ({x_s1:.2f},{y_hdr:.2f}) "
        r"{{\fontsize{8.0}{9.1}\selectfont\textbf{Rare-event path sampling}}\\[1.5pt]{\fontsize{6.85}{7.8}\selectfont Accurate single-query tails; restarts per\\parameter or horizon, no arrival density}};"
    )
    lines.append(
        rf"\node[anchor=north west,align=left,inner sep=0pt,text width=4.36cm] at ({x_s2:.2f},{y_hdr:.2f}) "
        r"{{\fontsize{8.0}{9.1}\selectfont\textbf{Parametric neural operators}}\\[1.5pt]{\fontsize{6.85}{7.8}\selectfont Fast multi-query reuse; probability-space\\loss and gradients vanish in deep tails}};"
    )
    lines.append(
        rf"\node[anchor=north west,align=left,inner sep=0pt,text width=4.34cm] at ({x_s3:.2f},{y_hdr:.2f}) "
        r"{{\fontsize{8.0}{9.1}\selectfont\textbf{Optimal control \& log-potentials}}\\[1.5pt]{\fontsize{6.85}{7.8}\selectfont Unit-scale action gradients; fixed\\instance, global sheets tie exit walls}};"
    )
    lines.append(rf"\draw[black,line width=0.62pt] (0.04,{y_rule:.2f}) -- (16.44,{y_rule:.2f});")

    # ---- Vertical chronological spine & parallel stream tracks ----
    lines.append(rf"\draw[black,line width=0.60pt] ({x_ax:.2f},16.60) -- ({x_ax:.2f},2.08);")
    lines.append(rf"\draw[black,densely dashed,line width=0.58pt,-Latex] ({x_ax:.2f},2.08) -- ({x_ax:.2f},0.22);")

    # Parallel axis-break slashes (//) on the vertical spine at multi-year jumps
    for by in (16.09, 15.35, 14.48, 11.55):
        lines.append(rf"\fill[white] ({x_ax - 0.12:.2f},{by - 0.09:.2f}) rectangle ({x_ax + 0.12:.2f},{by + 0.09:.2f});")
        lines.append(rf"\draw[black,line width=0.50pt] ({x_ax - 0.10:.2f},{by - 0.07:.2f}) -- ({x_ax + 0.10:.2f},{by + 0.01:.2f});")
        lines.append(rf"\draw[black,line width=0.50pt] ({x_ax - 0.10:.2f},{by - 0.01:.2f}) -- ({x_ax + 0.10:.2f},{by + 0.07:.2f});")

    # Three vertical stream tracks starting at their true historical birth years
    y_conv_top = 6.20
    lines.append(rf"\draw[black,line width=0.56pt] ({x_s1:.2f},16.46) -- ({x_s1:.2f},{y_conv_top:.2f});")
    lines.append(rf"\draw[black,line width=0.56pt] ({x_s2:.2f},11.16) -- ({x_s2:.2f},{y_conv_top:.2f});")
    lines.append(rf"\draw[black,line width=0.56pt] ({x_s3:.2f},15.72) -- ({x_s3:.2f},{y_conv_top:.2f});")

    # ---- 11 Strictly aligned historical era rows ----
    rows = [
        (
            16.46, "1940", "Barrier escape law",
            r"Kramers (1940): analytical escape rate in the stationary low-noise limit.",
            None,
            None,
        ),
        (
            15.72, "1967", "Short-time scaling",
            None,
            None,
            r"Varadhan (1967): short-time squared-distance law (singular exit corner).",
        ),
        (
            14.98, "1977", "Logarithmic exit PDE",
            None,
            None,
            r"Fleming (1977); Fleming \& Soner (2006): Cole--Hopf log-potential exit equation (exponential wall sensitivity).",
        ),
        (
            13.98, "2000--01", r"Boundary shift \& splitting",
            r"Gobet (2000); Au \& Beck (2001): half-step killed-diffusion shift and subset simulation level splitting (single-query).",
            None,
            None,
        ),
        (
            12.96, "2007--09", r"Cloning \& control sums",
            r"C\'erou \& Guyader (2007): adaptive multilevel trajectory cloning along scalar scores (per-query).",
            None,
            r"Dupuis \& Wang (2007); Todorov (2009): subsolution importance sampling; exponential control sums.",
        ),
        (
            11.94, "2012", "Action instantons",
            r"Freidlin \& Wentzell (2012): instanton corridors (asymptotic, fixed dynamics).",
            None,
            None,
        ),
        (
            11.16, "2020--21", r"Operators \& log-variance",
            r"Uribe et al.\ (2021): cross-entropy directional mixtures (re-fits proposal density per query).",
            r"Lu et al.; Wang et al.\ (2021): DeepONet and physics-informed operators (unweighted tail collapse).",
            r"Darbon et al.\ (2020); N\"usken \& Richter (2021): zero-noise log-sum-exp nets; single-query log-variance control.",
        ),
        (
            10.14, "2022--23", r"Hard walls \& failure PINNs",
            None,
            r"Sukumar \& Srivastava; Garg et al.\ (2022): exact wall distance, rollout floors; Gao et al.\ (2023) failure PINNs.",
            r"Zhang et al.\ (2022); Ben Hammouda et al.\ (2023): Koopman terminal tilting and single-query controlled sampling.",
        ),
        (
            9.12, "2024", r"Absorbing fields \& Doob",
            r"Jacques-Dumas et al.\ (2024): trajectory splitting with learned score transfer across nearby parameters.",
            r"Wang et al.\ (2024): parametric absorbing-probability operator (PIPE) and residual nets (linear scale).",
            r"Du et al.; Hartmann \& Richter; Shi et al.\ (2024): Doob paths, variance bounds, single-probe stochastic traces.",
        ),
        (
            8.10, "2025", r"Residual tilting \& scores",
            None,
            r"Huang et al.; Wang et al.\ (2025): linear-scale operator sampling (DONIS) and hard-constrained splines.",
            r"Hu et al.\ (2025); Gao (2025): unbounded Fokker--Planck score networks; spectral cross-entropy finite-noise gap.",
        ),
        (
            7.08, "2026", r"Hybrid splitting \& tails",
            r"Gong \& Cheung; Arief et al.\ (2026): operator-assisted subset simulation and certified sampling (single-query).",
            r"Wang et al.; Song et al.\ (2026): measure-pushforward and autoregressive reliability operators (moderate tails).",
            r"Hammar et al.; Ben Hammouda et al.; Le et al.\ (2026): Doob diagnostics, tensor-train tilting, L\'evy tail operators.",
        ),
    ]

    for y_t, yr_lbl, mile_lbl, s1_txt, s2_txt, s3_txt in rows:
        lines.append(rf"\draw[black!15,line width=0.28pt] ({x_ax + 0.08:.2f},{y_t:.2f}) -- (16.44,{y_t:.2f});")
        lines.append(rf"\draw[black,line width=0.50pt] ({x_ax - 0.08:.2f},{y_t:.2f}) -- ({x_ax + 0.08:.2f},{y_t:.2f});")
        lines.append(
            rf"\node[anchor=north west,align=left,inner sep=0pt,text width=2.26cm,font=\fontsize{{7.05}}{{8.0}}\selectfont] "
            rf"at (0.04,{y_t + 0.14:.2f}) {{\textbf{{{yr_lbl}}}\\{mile_lbl}}};"
        )
        for x_sk, w_sk, txt in ((x_s1, w_s1, s1_txt), (x_s2, w_s2, s2_txt), (x_s3, w_s3, s3_txt)):
            if txt is None:
                continue
            lines.append(_open_dot(x_sk, y_t, r=0.062))
            lines.append(
                rf"\node[anchor=north west,align=left,inner sep=0pt,text width={w_sk:.2f}cm,font=\fontsize{{7.05}}{{8.0}}\selectfont] "
                rf"at ({x_sk + 0.17:.2f},{y_t + 0.14:.2f}) {{{txt}}};"
            )

    # ---- Symmetric convergence into single focal node (This work) ----
    y_hub = 5.62
    lines.append(
        rf"\draw[black,line width=0.62pt] ({x_s1:.2f},{y_conv_top:.2f}) .. controls ({x_s1:.2f},5.80) and ({x_s2:.2f},5.98) .. ({x_s2:.2f},{y_hub:.2f});"
    )
    lines.append(rf"\draw[black,line width=0.62pt] ({x_s2:.2f},{y_conv_top:.2f}) -- ({x_s2:.2f},{y_hub:.2f});")
    lines.append(
        rf"\draw[black,line width=0.62pt] ({x_s3:.2f},{y_conv_top:.2f}) .. controls ({x_s3:.2f},5.80) and ({x_s2:.2f},5.98) .. ({x_s2:.2f},{y_hub:.2f});"
    )
    lines.append(rf"\fill[mteal] ({x_s2:.2f},{y_hub:.2f}) circle (0.095cm);")

    # ---- Row 12: This work (LD-PI-DeepONet & -CR) ----
    lines.append(rf"\draw[black,line width=0.50pt] ({x_ax - 0.08:.2f},5.24) -- ({x_ax + 0.08:.2f},5.24);")
    lines.append(
        r"\node[anchor=north west,align=left,inner sep=0pt,text width=2.26cm,font=\fontsize{7.05}{8.0}\selectfont] "
        r"at (0.04,5.38) {\textbf{This work}\\Amortized action \&\\multi-face sampling};"
    )
    lines.append(
        rf"\node[anchor=north west,align=left,inner sep=0pt,text width=13.62cm,font=\fontsize{{7.55}}{{8.55}}\selectfont] "
        rf"at ({x_s1:.2f},5.38) "
        r"{\textbf{LD-PI-DeepONet \& LD-PI-DeepONet-CR:} one amortized log-potential operator across parameters, noise, and horizons};"
    )
    lines.append(
        rf"\node[anchor=north west,align=left,inner sep=0pt,text width=6.62cm,font=\fontsize{{7.05}}{{8.0}}\selectfont] "
        rf"at ({x_s1:.2f},4.96) "
        r"{\textbf{(i) Exact wall factorization \& short-time matching:} hard absorbing distance factor removes wall-error blow-up, paired with inverse-Gaussian targets closing three-term error bounds.\\[2.6pt]"
        r"\textbf{(ii) Exit-face partition mixture (-CR):} face-weighted log-potentials decouple competing walls, return rollout-free face shares and sub-densities, and lift multi-face variance floors.\\[2.6pt]"
        r"\textbf{(iii) Split trunk \& corridor refinement:} gated monotone--Fourier trunk trained along live Doob--Girsanov transition paths.};"
    )
    lines.append(
        r"\node[anchor=north west,align=left,inner sep=0pt,text width=6.66cm,font=\fontsize{7.05}{8.0}\selectfont] "
        r"at (9.69,4.96) "
        r"{\textbf{(iv) Split Rademacher stochastic trace:} double-sampled directional Hessian projections with detached weights remove single-probe squared-residual curvature bias at constant sweep count.\\[2.8pt]"
        r"\textbf{(v) Dual-mode reliability inference:} sub-millisecond rollout-free screening with arrival-time densities; borderline queries escalate to discrete-chain unbiased Girsanov importance sampling with half-step shift and symmetric stepping.};"
    )

    # ---- Symmetric outgoing dashed bifurcation to Future extensions ----
    y_out, y_fan, y_arr, y_fut = 2.18, 1.80, 1.46, 1.38
    lines.append(rf"\draw[black,densely dashed,line width=0.52pt] ({x_s2:.2f},{y_out:.2f}) -- ({x_s2:.2f},{y_fan:.2f});")
    lines.append(rf"\draw[black,densely dashed,line width=0.52pt] ({x_s1:.2f},{y_fan:.2f}) -- ({x_s3:.2f},{y_fan:.2f});")
    for x_sk in (x_s1, x_s2, x_s3):
        lines.append(rf"\draw[black,densely dashed,line width=0.52pt,-Latex] ({x_sk:.2f},{y_fan:.2f}) -- ({x_sk:.2f},{y_arr:.2f});")
        lines.append(_open_dot(x_sk, y_fut, r=0.062))

    # ---- Row 13: Future extensions ----
    lines.append(rf"\draw[black,line width=0.50pt] ({x_ax - 0.08:.2f},{y_fut:.2f}) -- ({x_ax + 0.08:.2f},{y_fut:.2f});")
    lines.append(
        r"\node[anchor=north west,align=left,inner sep=0pt,text width=2.26cm,font=\fontsize{7.05}{8.0}\selectfont] "
        rf"at (0.04,{y_fut + 0.14:.2f}) "
        r"{\textbf{Future extensions}\\Jumps, 3D geometry\\\& latent coordinates};"
    )
    future_cols = [
        (x_s1, w_s1, r"\textbf{Nonlocal L\'evy jump-diffusions}\\Integro-differential log-potentials and compensated jump-measure tilting."),
        (x_s2, w_s2, r"\textbf{Complex 3D domains \& corners}\\Signed-distance geometry operators, corner stepping, and reflection bounds."),
        (x_s3, w_s3, r"\textbf{Unstructured high-D dynamics}\\Joint collective-coordinate discovery and continuous latent exit symmetries."),
    ]
    for x_sk, w_sk, flbl in future_cols:
        lines.append(
            rf"\node[anchor=north west,align=left,inner sep=0pt,text width={w_sk:.2f}cm,font=\fontsize{{7.05}}{{8.0}}\selectfont] "
            rf"at ({x_sk + 0.17:.2f},{y_fut + 0.14:.2f}) {{{flbl}}};"
        )

    body_tex = "\n".join(lines)
    tex_src = _tikz_preamble(h_cm) + rf"""
\begin{{document}}
\noindent\begin{{tikzpicture}}[x=1cm,y=1cm]
\useasboundingbox (0,0) rectangle (16.51,{h_cm:.2f});
{body_tex}
\end{{tikzpicture}}
\end{{document}}
"""
    pdf_path, png_path = _compile_tikz_figure(tex_src, "fig_positioning_landscape", results_dir, out_dir)
    print(f"Saved Positioning Figure: {pdf_path} and {png_path}")


def _compile_tikz_figure(
    tex_src: str,
    stem: str,
    results_dir: Path,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Compile a native LaTeX TikZ/PGFPlots figure at exact 6.50 in width and render 300 dpi PNG."""
    import os
    import shutil
    import subprocess
    import fitz

    tex_dir = results_dir / "tex_preview"
    tex_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_path = tex_dir / f"{stem}.tex"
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

    compiled_pdf = tex_dir / f"{stem}.pdf"
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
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

    return pdf_path, png_path


def _tikz_math_size_floor() -> str:
    """Enforce >= 5.20 pt math script/scriptscript sizes across all TikZ font sizes."""
    ds_specs = [
        ("5.2", "5.2", "5.2"), ("5.3", "5.2", "5.2"), ("5.4", "5.2", "5.2"),
        ("5.5", "5.2", "5.2"), ("5.6", "5.2", "5.2"), ("5.65", "5.2", "5.2"), ("5.7", "5.2", "5.2"),
        ("5.8", "5.2", "5.2"), ("5.9", "5.2", "5.2"), ("6.0", "5.3", "5.2"),
        ("6.1", "5.3", "5.2"), ("6.2", "5.3", "5.2"), ("6.3", "5.3", "5.2"),
        ("6.4", "5.4", "5.2"), ("6.5", "5.4", "5.2"), ("6.6", "5.4", "5.2"),
        ("6.7", "5.4", "5.2"), ("6.8", "5.5", "5.2"), ("6.9", "5.5", "5.2"),
        ("7.0", "5.5", "5.2"), ("7.1", "5.6", "5.2"), ("7.2", "5.6", "5.2"),
        ("7.3", "5.6", "5.2"), ("7.4", "5.6", "5.2"), ("7.5", "5.7", "5.2"),
        ("7.6", "5.7", "5.2"), ("7.8", "5.7", "5.2"), ("8.0", "6.0", "5.3"),
        ("8.1", "6.0", "5.3"), ("8.2", "6.0", "5.3"), ("8.4", "6.0", "5.3"),
        ("8.5", "6.0", "5.3"), ("8.8", "6.4", "5.5"), ("8.9", "6.4", "5.5"),
        ("9.0", "6.4", "5.5"), ("9.2", "6.4", "5.5"), ("9.5", "6.6", "5.6"),
        ("10.0", "7.0", "5.8"),
    ]
    decls = "\n  ".join(f"\\DeclareMathSizes{{{d}}}{{{d}}}{{{s}}}{{{ss}}}%" for d, s, ss in ds_specs)
    return "\\makeatletter\n\\AtBeginDocument{%\n  " + decls + "\n}\n\\makeatother\n"


def _tikz_preamble(height_cm: float) -> str:
    """Return consistent Times+newtxmath TikZ/PGFPlots preamble with main.tex grammar + scientific palette."""
    math_floor = _tikz_math_size_floor()
    return rf"""\documentclass{{article}}
\usepackage[paperwidth=16.51cm,paperheight={height_cm:.2f}cm,margin=0pt]{{geometry}}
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
\definecolor{{mcaption}}{{HTML}}{{444444}}
\definecolor{{mamber}}{{HTML}}{{444444}}
\definecolor{{mgrid}}{{HTML}}{{E8EAEC}}

\tikzset{{
  every picture/.style={{font=\fontsize{{8.1}}{{9.8}}\selectfont,>=Latex}},
  every node/.style={{font=\fontsize{{8.1}}{{9.8}}\selectfont,inner sep=1.4pt}},
  head/.style={{font=\fontsize{{9.0}}{{10.8}}\selectfont\bfseries,anchor=west}},
  tinytext/.style={{font=\fontsize{{6.9}}{{8.4}}\selectfont}},
  eq/.style={{font=\fontsize{{7.3}}{{8.9}}\selectfont,align=center}},
  wire/.style={{draw=black,line width=.52pt}},
  arr/.style={{->,black,line width=.65pt}},
  mathaxis/.style={{->,black,line width=.54pt}},
  fwbox/.style={{draw=black,line width=.54pt,fill=white,align=center,font=\fontsize{{7.2}}{{9.6}}\selectfont,inner xsep=1.8mm,inner ysep=1.2mm}},
}}
\pgfplotsset{{
  mresult/.style={{
    scale only axis,anchor=south west,axis lines*=left,
    axis line style={{black,line width=.58pt}},
    tick align=outside,tick style={{black,line width=.50pt}},
    major tick length=2.2pt,minor tick num=0,scaled ticks=false,
    tick label style={{font=\fontsize{{7.0}}{{8.4}}\selectfont}},
    label style={{font=\fontsize{{7.6}}{{9.0}}\selectfont}},
    ymajorgrids=true,xmajorgrids=false,
    grid style={{mgrid,line width=.38pt}},
    unbounded coords=jump,clip=true,
  }}
}}
"""


# ---------------------------------------------------------------------------
# Figure 4: Mechanism 1 - Cole-Hopf Rescue, IG-IC Regularization & Theorem 1
# ---------------------------------------------------------------------------
def generate_mechanism_cole_hopf_ic(results_dir: Path, out_dir: Path) -> None:
    """Generate native LaTeX TikZ/PGFPlots Mechanism 1 figure (exact 6.50 in width)."""
    m1_data = np.load(results_dir / "milestone1_plot_data.npz")
    x_prof = m1_data["vprof_x"]
    v_exact = m1_data["vprof_v_exact"][3]
    eps_ref = float(m1_data["conv_xi"][2])
    pf_exact = np.exp(-np.clip(v_exact, 0.0, 40.0) / max(eps_ref, 1e-6))

    dv_dx = np.abs(np.gradient(v_exact, x_prof))
    dp_dx = np.abs(np.gradient(pf_exact, x_prof))
    mask_a = (x_prof >= -1.52) & (x_prof <= 0.0)
    idx_cand = np.where(mask_a)[0]
    pick_idx = sorted(set(idx_cand[::3].tolist()) | {int(idx_cand[0]), int(idx_cand[-1])})
    x_sub = x_prof[pick_idx]
    dv_sub = np.clip(dv_dx[pick_idx], 3e-7, 20.0)
    dp_sub = np.clip(dp_dx[pick_idx], 3e-7, 20.0)

    def _coords(xs: np.ndarray, ys: np.ndarray) -> str:
        return " ".join(f"({float(xv):.4f},{float(yv):.6g})" for xv, yv in zip(xs, ys))

    coords_dv = _coords(x_sub, dv_sub)
    coords_dp = _coords(x_sub, dp_sub)

    # Closed basin gradient-gap ribbon on [-1.20, -0.60] matching (b-right) erfc ribbon
    dv_clip = np.clip(dv_dx, 3e-7, 20.0)
    dp_clip = np.clip(dp_dx, 3e-7, 20.0)
    x_rib = np.concatenate(([-1.20], x_sub[(x_sub > -1.20) & (x_sub < -0.60)], [-0.60]))
    dv_rib = np.interp(x_rib, x_prof, dv_clip)
    dp_rib = np.interp(x_rib, x_prof, dp_clip)
    rib_pts = [f"({float(xv):.4f},{float(yv):.6g})" for xv, yv in zip(x_rib, dv_rib)] + [
        f"({float(xv):.4f},{float(yv):.6g})" for xv, yv in zip(x_rib[::-1], dp_rib[::-1])
    ]
    coords_grad_ribbon = " ".join(rib_pts)

    # Place caliper at left of [-1.2,-0.6] so anchor=west badge stays inside basin band
    x_cal = -1.14
    idx_cal = int(np.argmin(np.abs(x_prof - x_cal)))
    x_cal_actual = float(x_prof[idx_cal])
    dv_cal = float(dv_dx[idx_cal])
    dp_cal = max(float(dp_dx[idx_cal]), 5e-7)
    y_cal_mid = math.sqrt(dv_cal * dp_cal)

    # Analytical curves for Panel a-left so tangent-slope triangle sits cleanly on V(x)
    s_grid = np.linspace(0.0, 1.0, 49)
    x_al = 0.62 + 2.62 * s_grid
    v_al = 9.22 + 2.48 * (1.0 - s_grid ** 1.75)
    pf_al = 9.24 + 2.52 * np.exp(-9.0 * (1.0 - s_grid))
    coords_al_v = _coords(x_al, v_al)
    coords_al_p = _coords(x_al, pf_al)

    # Exact tangent triangle on V(x) between s=0.36 and s=0.54 (well left of steep P_f rise)
    s1_tri, s2_tri = 0.36, 0.54
    xt1 = 0.62 + 2.62 * s1_tri
    yt1 = 9.22 + 2.48 * (1.0 - s1_tri ** 1.75)
    xt2 = 0.62 + 2.62 * s2_tri
    yt2 = 9.22 + 2.48 * (1.0 - s2_tri ** 1.75)
    dx_tri, dy_tri = xt2 - xt1, yt2 - yt1

    # Exact Cole-Hopf lift endpoints at x = 1.10 (open P_f dot -> filled V dot)
    x_lift = 1.10
    s_lift = (x_lift - 0.62) / 2.62
    y_v_lift = 9.22 + 2.48 * (1.0 - s_lift ** 1.75)
    y_pf_lift = 9.24 + 2.52 * math.exp(-9.0 * (1.0 - s_lift))

    # Analytical IG-IC curves vs Varadhan action (Panel b)
    z_grid = np.linspace(0.02, 5.80, 95)
    vn_norm = -0.25  # v_n * sqrt(t0 / eps)
    v_ig_vals: list[float] = []
    v_var_vals: list[float] = []
    w_val_scaled: list[float] = []
    for z in z_grid:
        arg1 = -float(z) + vn_norm
        arg2 = -float(z) - vn_norm
        phi1 = 0.5 * math.erfc(-arg1 / math.sqrt(2.0))
        phi2 = 0.5 * math.erfc(-arg2 / math.sqrt(2.0))
        p_ig = phi1 + math.exp(min(2.0 * float(z) * vn_norm, 40.0)) * phi2
        v_ov_eps = -math.log(max(p_ig, 1e-300))
        v_ig_vals.append(v_ov_eps)
        v_var_vals.append(0.5 * float(z) * float(z))
        w_val = 1.0 / (1.0 + (max(v_ov_eps - 10.0, 0.0) ** 2) / 16.0)
        w_val_scaled.append(20.0 * w_val)

    coords_vig = _coords(z_grid, np.array(v_ig_vals))
    coords_var = _coords(z_grid, np.array(v_var_vals))
    coords_wval = _coords(z_grid, np.array(w_val_scaled))
    idx_cut = int(np.argmin(np.abs(np.array(v_ig_vals) - 10.0)))
    z_cut = float(z_grid[idx_cut])
    ribbon_pts = [
        f"({float(z_grid[i]):.4f},{float(v_ig_vals[i]):.6g})"
        for i in range(idx_cut + 1)
    ] + [
        f"({float(z_grid[i]):.4f},{float(v_var_vals[i]):.6g})"
        for i in range(idx_cut, -1, -1)
    ]
    coords_erfc_ribbon = " ".join(ribbon_pts)

    # Prefactor gap caliper at z_gap = 2.40 (V_IG / eps vs d_n^2 / (2 eps t0))
    idx_gap = int(np.argmin(np.abs(z_grid - 2.40)))
    z_gap = float(z_grid[idx_gap])
    y_gap_hi = float(v_ig_vals[idx_gap])
    y_gap_lo = float(v_var_vals[idx_gap])

    # Exact parametric 3D oblique tube cross-sections along c-top Bezier tube
    def _cubic_bezier(p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float], t: float) -> tuple[float, float]:
        mt = 1.0 - t
        return (
            mt**3 * p0[0] + 3.0 * mt**2 * t * p1[0] + 3.0 * mt * t**2 * p2[0] + t**3 * p3[0],
            mt**3 * p0[1] + 3.0 * mt**2 * t * p1[1] + 3.0 * mt * t**2 * p2[1] + t**3 * p3[1],
        )

    def _oblique_ellipse_arcs(
        u_pt: tuple[float, float],
        l_pt: tuple[float, float],
        minor_ratio: float = 0.34,
        n_half: int = 33,
    ) -> tuple[str, str]:
        """Return (front_solid_coords, back_dashed_coords) for a 3D oblique tube cross-section."""
        mx, my = 0.5 * (u_pt[0] + l_pt[0]), 0.5 * (u_pt[1] + l_pt[1])
        rx, ry = 0.5 * (u_pt[0] - l_pt[0]), 0.5 * (u_pt[1] - l_pt[1])
        tx, ty = ry * minor_ratio, -rx * minor_ratio
        if tx < 0.0:
            tx, ty = -tx, -ty
        thetas_front = np.linspace(-0.5 * math.pi, 0.5 * math.pi, n_half)
        thetas_back = np.linspace(0.5 * math.pi, 1.5 * math.pi, n_half)
        front_pts = " ".join(
            f"({mx + rx * math.cos(th) + tx * math.sin(th):.4f},{my + ry * math.cos(th) + ty * math.sin(th):.4f})"
            for th in thetas_front
        )
        back_pts = " ".join(
            f"({mx + rx * math.cos(th) + tx * math.sin(th):.4f},{my + ry * math.cos(th) + ty * math.sin(th):.4f})"
            for th in thetas_back
        )
        return front_pts, back_pts

    u_p0, u_p1, u_p2, u_p3 = (9.12, 8.32), (10.75, 8.55), (12.05, 9.65), (12.92, 11.65)
    l_p0, l_p1, l_p2, l_p3 = (9.12, 8.10), (11.15, 8.25), (12.85, 9.32), (13.68, 11.65)
    e1_front, e1_back = _oblique_ellipse_arcs(_cubic_bezier(u_p0, u_p1, u_p2, u_p3, 0.36), _cubic_bezier(l_p0, l_p1, l_p2, l_p3, 0.34), minor_ratio=0.36)
    e2_front, e2_back = _oblique_ellipse_arcs(_cubic_bezier(u_p0, u_p1, u_p2, u_p3, 0.68), _cubic_bezier(l_p0, l_p1, l_p2, l_p3, 0.66), minor_ratio=0.34)
    thetas_exit_front = np.linspace(math.pi, 2.0 * math.pi, 33)
    thetas_exit_back = np.linspace(0.0, math.pi, 33)
    exit_front = " ".join(f"({13.30 + 0.38 * math.cos(th):.4f},{11.65 + 0.09 * math.sin(th):.4f})" for th in thetas_exit_front)
    exit_back = " ".join(f"({13.30 + 0.38 * math.cos(th):.4f},{11.65 + 0.09 * math.sin(th):.4f})" for th in thetas_exit_back)

    h_cm = 13.50
    tex_src = _tikz_preamble(h_cm) + rf"""
\begin{{document}}
\noindent\begin{{tikzpicture}}[x=1cm,y=1cm]
\begin{{pgfinterruptboundingbox}}

% ==================== PANEL (a): COLE-HOPF RESCUE ====================
\node[head] at (0.12,13.10) {{(a) Cole--Hopf gradient rescue}};

% --- a-left: Cole-Hopf lift schematic (P_f -> V) ---
\draw[mathaxis] (0.56,9.22)--(3.56,9.22);
\draw[mathaxis] (0.56,9.22)--(0.56,12.32);
\node[tinytext,anchor=south west,inner sep=1pt] at (0.56,12.32) {{Dual scale ($V,\,P_f$)}};

% Basin dashed boundary lines (pure white canvas)
\draw[mgrey,densely dotted,line width=0.48pt] (0.96,9.22)--(0.96,12.02) (2.22,9.22)--(2.22,12.02);

% Absorbing wall dD
\draw[wire,black!80,line width=0.65pt] (3.24,9.22)--(3.24,12.02);
\node[tinytext,fill=white,inner sep=0.4pt] at (0.80,8.98) {{$x_{{\mathrm{{eq}}}}$}};
\node[tinytext] at (3.24,8.98) {{$\partial D$}};
\draw[wire] (0.80,9.22)--(0.80,9.13);

% Basin end-tick interval caliper below axis + dotted projection drops
\draw[mgrey,densely dotted,line width=0.42pt] (0.96,9.22)--(0.96,8.66) (2.22,9.22)--(2.22,8.66);
\draw[wire,black!75,line width=0.60pt] (0.96,8.66)--(2.22,8.66);
\draw[wire,black!75,line width=0.52pt] (0.96,8.56)--(0.96,8.76) (2.22,8.56)--(2.22,8.76);
\node[tinytext] at (1.59,8.44) {{basin}};

% Underflow floor and flat Pf curve
\draw[black!45,densely dotted,line width=0.45pt] (0.56,9.45)--(3.24,9.45);
\draw[morange,line width=1.15pt] plot coordinates {{{coords_al_p}}};
\draw[fill=white,draw=morange,line width=0.65pt] (3.24,{float(pf_al[-1]):.4f}) circle[radius=1.35pt];
\node[tinytext,fill=white,fill opacity=0.88,text opacity=1,inner sep=0.5pt,anchor=east] at (3.04,11.72) {{$P_f|_{{\partial D}}=1$}};
\node[tinytext,fill=white,inner sep=0.4pt] at (1.85,9.64) {{$P_f\sim e^{{-V/\varepsilon}}$}};

% Smooth Cole-Hopf log potential V curve + tangent-slope right-angle triangle
\draw[mteal,line width=1.25pt] plot coordinates {{{coords_al_v}}};
\draw[fill=mamber,draw=mteal!75!black,line width=0.55pt] (3.24,9.22) circle[radius=1.35pt];
\node[tinytext,anchor=south west] at (0.62,11.90) {{$V = -\varepsilon\log P_f$}};
\node[tinytext] at (3.56,9.34) {{$x$}};

% Slope triangle on V(x) + dashed tangent chord extension
\draw[mteal!65,densely dashed,line width=0.50pt] ({xt1 - 0.25*dx_tri:.4f},{yt1 - 0.25*dy_tri:.4f})--({xt2 + 0.25*dx_tri:.4f},{yt2 + 0.25*dy_tri:.4f});
\draw[wire,mteal!85!black] ({xt1:.4f},{yt1:.4f})--({xt1:.4f},{yt2:.4f})--({xt2:.4f},{yt2:.4f});
\draw[wire,mteal!85!black] ({xt1:.4f},{yt2+0.11:.4f})--({xt1+0.11:.4f},{yt2+0.11:.4f})--({xt1+0.11:.4f},{yt2:.4f});
\fill[mteal!80!black] ({xt1:.4f},{yt1:.4f}) circle[radius=1.1pt] ({xt2:.4f},{yt2:.4f}) circle[radius=1.1pt];
\node[tinytext,fill=white,inner sep=0.4pt,anchor=south west] at ({xt1 + 0.12:.4f},{yt1 - 0.10:.4f}) {{$\nabla_x V = \mathcal{{O}}(1)$}};

% Vertical point-to-point Cole-Hopf lift operator + projected y-axis ticks
\draw[mgrey,densely dotted,line width=0.45pt] (0.56,{y_pf_lift:.4f})--({x_lift:.4f},{y_pf_lift:.4f});
\draw[mgrey,densely dotted,line width=0.45pt] (0.56,{y_v_lift:.4f})--({x_lift:.4f},{y_v_lift:.4f});
\draw[wire,mteal!85!black] (0.49,{y_v_lift:.4f})--(0.56,{y_v_lift:.4f});
\draw[wire,morange!85!black] (0.49,{y_pf_lift:.4f})--(0.56,{y_pf_lift:.4f});
\node[tinytext,anchor=east,inner sep=0.6pt] at (0.47,{y_v_lift:.4f}) {{$V$}};
\node[tinytext,anchor=east,inner sep=0.6pt] at (0.47,{y_pf_lift:.4f}) {{$P_f$}};
\draw[arr,mamber,densely dashed,line width=0.72pt] ({x_lift:.4f},{y_pf_lift + 0.055:.4f})--({x_lift:.4f},{y_v_lift - 0.055:.4f});
\draw[fill=white,draw=morange,line width=0.68pt] ({x_lift:.4f},{y_pf_lift:.4f}) circle[radius=1.35pt];
\draw[fill=mteal,draw=white,line width=0.45pt] ({x_lift:.4f},{y_v_lift:.4f}) circle[radius=1.40pt];
\node[tinytext,fill=white,inner sep=0.8pt,anchor=west] at (1.16,10.32) {{$-\varepsilon\log(\cdot)$}};

% --- a-right: Semi-log gradient rescue plot ---
\node[tinytext,anchor=south west,inner sep=1pt] at (4.92,12.24) {{$|\partial_x(\cdot)|$}};
\node[tinytext,anchor=south east,inner sep=1pt] at (7.94,12.24) {{$\varepsilon \ll 1$}};
\begin{{axis}}[mresult,at={{(4.92cm,9.22cm)}},width=3.02cm,height=2.93cm,
  ymode=log,xmin=-1.52,xmax=0.05,ymin=2.5e-7,ymax=35,
  xtick={{-1.2,-0.6,0}},xticklabels={{$x_-$,$x_+$,$\partial D$}},
  ytick={{1e-6,1e0}},yticklabels={{$e^{{-V/\varepsilon}}$,$\mathcal{{O}}(1)$}},
  xlabel={{State $x\in D$}},
  xlabel style={{at={{(axis description cs:.5,-.15)}},anchor=north}}]
\draw[mgrey,densely dotted,line width=0.45pt] (axis cs:-1.20,2.5e-7)--(axis cs:-1.20,35);
\draw[mgrey,densely dotted,line width=0.45pt] (axis cs:-0.60,2.5e-7)--(axis cs:-0.60,35);
\draw[black!80,line width=0.58pt] (axis cs:0.0,2.5e-7)--(axis cs:0.0,35);
\node[tinytext] at (axis cs:-0.90,12) {{basin}};

\addplot[mteal,line width=1.15pt] coordinates {{{coords_dv}}};
\addplot[morange,densely dashed,line width=1.00pt] coordinates {{{coords_dp}}};

\node[tinytext,anchor=south west] at (axis cs:-1.46,0.65) {{$|\partial_x V|$}};
\node[tinytext,fill=white,inner sep=0.4pt,anchor=north] at (axis cs:-1.18,2.2e-6) {{$|\partial_x P_f|$}};

% Vertical gradient gain caliper with horizontal end-ticks and open/filled endpoint dots
\draw[wire,mamber,line width=0.58pt] (axis cs:{x_cal_actual - 0.05:.4f},{dp_cal:.6g})--(axis cs:{x_cal_actual + 0.05:.4f},{dp_cal:.6g}) (axis cs:{x_cal_actual - 0.05:.4f},{dv_cal:.6g})--(axis cs:{x_cal_actual + 0.05:.4f},{dv_cal:.6g});
\draw[<->,mamber,line width=0.72pt] (axis cs:{x_cal_actual:.4f},{dp_cal * 1.55:.6g})--(axis cs:{x_cal_actual:.4f},{dv_cal * 0.68:.6g});
\draw[fill=white,draw=morange,line width=0.65pt] (axis cs:{x_cal_actual:.4f},{dp_cal:.6g}) circle[radius=1.35pt];
\draw[fill=mteal,draw=white,line width=0.45pt] (axis cs:{x_cal_actual:.4f},{dv_cal:.6g}) circle[radius=1.35pt];
\node[tinytext,fill=white,inner sep=0.4pt,anchor=west] at (axis cs:{x_cal_actual + 0.03:.4f},{y_cal_mid:.6g}) {{$\varepsilon\,e^{{V/\varepsilon}}$}};
\end{{axis}}

% Equation (a) + interpretive micro-note
\node[eq] at (4.07,8.02) {{$\partial_t V - f\cdot\nabla_x V - \tfrac{{\varepsilon}}{{2}}\mathrm{{tr}}(D_\Sigma\nabla_x^2 V) + \tfrac{{1}}{{2}}\nabla_x V^\top D_\Sigma\nabla_x V=0,\quad V|_{{\partial D}}=0$}};
\node[font=\fontsize{{6.4}}{{7.7}}\selectfont] at (4.14,7.58) {{$\mathcal{{L}}_{{\mathrm{{BKE}}}}[P_f]=0 \mapsto \mathcal{{R}}_{{\mathrm{{HJB}}}}[V]=0$ keeps $\mathcal{{O}}(1)$ basin gradients; filled: $V$, open: $P_f$.}};


% ==================== PANEL (b): IG-IC REGULARIZATION ====================
\node[head] at (0.12,7.14) {{(b) Short-time IG-IC regularization}};

% --- b-left: Method-of-images reflection diagram (pure white canvas) ---
\draw[wire,black!80,line width=0.68pt] (2.02,3.26)--(2.02,6.28);
\draw[wire,mgrey,densely dashed] (2.20,3.26)--(2.20,6.28);

\node[tinytext] at (1.12,6.44) {{Domain $D$}};
\node[tinytext] at (2.11,6.44) {{$\partial D$}};
\node[tinytext] at (3.00,6.44) {{Image $D^\ast$}};

% Normal reflection chord with right-angle square at boundary + orthogonal foot + equal-segment ticks
\draw[mgrey,densely dotted,line width=0.50pt] (0.94,4.65)--(3.10,4.65);
\draw[wire,mgrey] (1.46,4.58)--(1.46,4.72) (2.58,4.58)--(2.58,4.72);
\draw[wire] (1.88,4.65)--(1.88,4.79)--(2.02,4.79);
\fill[black!75] (2.02,4.65) circle[radius=1.05pt];

% End-tick interval calipers for d_n on both sides of boundary
\draw[mgrey,densely dotted,line width=0.45pt] (0.94,3.78)--(0.94,4.65);
\draw[mgrey,densely dotted,line width=0.45pt] (3.10,3.78)--(3.10,4.65);
\draw[wire,line width=0.58pt] (0.94,3.78)--(1.98,3.78);
\draw[wire,line width=0.52pt] (0.94,3.69)--(0.94,3.87) (1.98,3.69)--(1.98,3.87);
\node[tinytext,below] at (1.46,3.72) {{$d_n$}};
\draw[wire,line width=0.58pt] (2.06,3.78)--(3.10,3.78);
\draw[wire,line width=0.52pt] (2.06,3.69)--(2.06,3.87) (3.10,3.69)--(3.10,3.87);
\node[tinytext,below] at (2.58,3.72) {{$d_n$}};

% Outward drift vector vbar_n, mirrored image drift -vbar_n, and unit normal n
\draw[arr,mamber,line width=0.80pt] (0.94,4.26)--(1.62,4.26);
\node[tinytext,below] at (1.36,4.22) {{$\bar{{v}}_n$}};
\draw[arr,mblue!80!black,densely dashed,line width=0.76pt] (3.10,4.26)--(2.42,4.26);
\node[tinytext,below] at (2.74,4.22) {{$-\bar{{v}}_n$}};
\draw[arr,morange!85!black,line width=0.72pt] (2.02,5.62)--(2.44,5.62);
\node[tinytext,anchor=north] at (2.40,5.56) {{$\mathbf{{n}}$}};

% Direct and reflected paths to boundary hit
\draw[mteal,line width=0.95pt] (0.94,4.65) .. controls (1.28,5.36) and (1.62,5.02) .. (2.02,5.62);
\draw[mblue,densely dashed,line width=0.95pt] (3.10,4.65) .. controls (2.76,5.36) and (2.42,5.02) .. (2.02,5.62);
\draw[fill=white,draw=mteal,line width=0.70pt] (0.94,4.65) circle[radius=1.5pt];
\node[tinytext,anchor=east] at (0.84,4.65) {{$x_0$}};
\draw[fill=white,draw=mblue,line width=0.70pt] (3.10,4.65) circle[radius=1.5pt];
\node[tinytext,anchor=west] at (3.20,4.65) {{$x_0^\ast$}};
\draw[fill=mamber,draw=black,line width=0.50pt] (2.02,5.62) circle[radius=1.35pt];
\node[tinytext,fill=white,fill opacity=0.88,text opacity=1,inner sep=0.6pt,anchor=east] at (1.78,5.78) {{$x_\tau\in\partial D$}};

\node[tinytext,align=center] at (3.08,6.00) {{$e^{{2d_n \bar{{v}}_n/\varepsilon}}$}};
\draw[wire,mblue!70,densely dotted] (2.94,5.82)--(2.66,5.32);
\node[tinytext,align=center] at (2.04,2.94) {{Reflection on $[0,t_0]$: $x_0^\ast = x_0 + 2 d_n\mathbf{{n}}$}};

% --- b-right: V_IG / eps vs Varadhan and w_valid,IC ---
\node[tinytext,anchor=south west,inner sep=1pt] at (4.55,6.30) {{$V_{{\mathrm{{IG}}}}/\varepsilon$}};
\node[tinytext,anchor=south east,inner sep=1pt] at (7.92,6.30) {{$w_{{\mathrm{{valid,IC}}}}$}};
\begin{{axis}}[mresult,at={{(4.55cm,3.26cm)}},width=3.37cm,height=2.96cm,
  xmin=0,xmax=5.8,ymin=0,ymax=24,
  xtick={{0,{z_cut:.3f}}},xticklabels={{$0$,$z_{{\mathrm{{cut}}}}$}},
  ytick={{0,10}},yticklabels={{$0$,$c_{{\mathrm{{cut}}}}$}},
  xlabel={{Normalized $d_n/\sqrt{{\varepsilon t_0}}$}},
  xlabel style={{at={{(axis description cs:.5,-.20)}},anchor=north}}]
\draw[mgrey,densely dotted,line width=0.50pt] (axis cs:0,10)--(axis cs:5.8,10);
\node[tinytext,fill=white,inner sep=0.7pt] at (axis cs:1.55,10.0) {{$V_{{\mathrm{{IG}}}}/\varepsilon = c_{{\mathrm{{cut}}}}$}};
\draw[mgrey,densely dashed,line width=0.50pt] (axis cs:{z_cut:.3f},0)--(axis cs:{z_cut:.3f},24);
\draw[black!75,line width=0.50pt] (axis cs:5.8,0)--(axis cs:5.8,24);
\draw[black!45,densely dotted,line width=0.45pt] (axis cs:{z_cut:.3f},20)--(axis cs:5.8,20);

\addplot[mteal,line width=1.15pt] coordinates {{{coords_vig}}};
\addplot[morange,densely dashed,line width=1.00pt] coordinates {{{coords_var}}};
\addplot[mblue,densely dotted,line width=1.05pt] coordinates {{{coords_wval}}};

% Prefactor gap caliper at z = 2.40 (erfc gap vs Varadhan, vertical end-tick idiom)
\draw[wire,mamber,line width=0.68pt] (axis cs:{z_gap:.3f},{y_gap_lo:.3f})--(axis cs:{z_gap:.3f},{y_gap_hi:.3f});
\draw[wire,mamber,line width=0.58pt] (axis cs:{z_gap - 0.12:.3f},{y_gap_lo:.3f})--(axis cs:{z_gap + 0.12:.3f},{y_gap_lo:.3f}) (axis cs:{z_gap - 0.12:.3f},{y_gap_hi:.3f})--(axis cs:{z_gap + 0.12:.3f},{y_gap_hi:.3f});
\draw[fill=white,draw=morange,line width=0.60pt] (axis cs:{z_gap:.3f},{y_gap_lo:.3f}) circle[radius=1.25pt];
\draw[fill=mteal,draw=white,line width=0.45pt] (axis cs:{z_gap:.3f},{y_gap_hi:.3f}) circle[radius=1.25pt];
\node[tinytext,fill=white,fill opacity=0.88,text opacity=1,inner sep=0.6pt,anchor=east] (erfcgap) at (axis cs:1.93,4.40) {{$\operatorname{{erfc}}$ gap}};
\draw[wire,mamber,densely dotted,line width=0.48pt] (erfcgap.east)--(axis cs:{z_gap:.3f},{0.5*(y_gap_lo + y_gap_hi):.3f});

% Cutoff threshold marker at (z_cut, 10)
\draw[fill=white,draw=black,line width=0.62pt] (axis cs:{z_cut:.3f},10) circle[radius=1.35pt];

\node[tinytext,anchor=east] at (axis cs:2.28,6.7) {{$V_{{\mathrm{{IG}}}}/\varepsilon$}};
\node[tinytext,anchor=west] at (axis cs:4.08,2.55) {{$\tfrac{{d_n^2}}{{2\varepsilon t_0}}$}};
\node[tinytext,fill=none,inner sep=1.0pt,anchor=west] at (axis cs:0.32,14.8) {{valid IC layer}};
\end{{axis}}
\draw[wire,black!75] (7.92,3.26)--(7.98,3.26) (7.92,5.7267)--(7.98,5.7267);
\node[tinytext,anchor=west,inner sep=0.6pt] at (8.00,3.26) {{$0$}};
\node[tinytext,anchor=west,inner sep=0.6pt] at (8.00,5.7267) {{$1$}};

% Equation (b) — shifted right & slightly tighter so leading V is never clipped
\node[font=\fontsize{{5.1}}{{6.4}}\selectfont,align=center] at (4.18,1.86) {{$V_{{\mathrm{{IG}}}}(d_n,\bar{{v}}_n,t_0)=-\varepsilon\log\!\Big[\Phi_{{\mathcal{{N}}}}\!\Big(\tfrac{{-d_n+\bar{{v}}_n t_0}}{{\sqrt{{\varepsilon t_0}}}}\Big)+e^{{\frac{{2d_n \bar{{v}}_n}}{{\varepsilon}}}}\Phi_{{\mathcal{{N}}}}\!\Big(\tfrac{{-d_n-\bar{{v}}_n t_0}}{{\sqrt{{\varepsilon t_0}}}}\Big)\Big]\;(\sigma_n{{=}}1)$}};


% ==================== PANEL (c): THEOREM 1 IDENTITY & VARIANCE COLLAPSE ====================
\node[head] at (8.42,13.10) {{(c) Pathwise identity \& Mode~B variance (Thms.~1--2)}};

% --- c-top: Space-time Girsanov tube ---
\draw[mathaxis] (9.12,7.62)--(15.96,7.62) node[below left,tinytext,inner sep=1pt] at (15.96,7.58) {{$s$}};
\draw[mathaxis] (9.12,7.62)--(9.12,11.92);
\node[tinytext,anchor=east,inner sep=1pt] at (9.02,11.78) {{$x \in D$}};

% Time horizon s=T and ticks
\draw[mgrey,densely dashed,line width=0.52pt] (15.10,7.62)--(15.10,11.65);
\node[tinytext] at (9.12,7.38) {{$0$}};
\node[tinytext] at (13.30,7.38) {{$\tau_D$}};
\node[tinytext] at (15.10,7.38) {{$T$}};
\draw[wire] (13.30,7.62)--(13.30,7.52);
\draw[wire] (15.10,7.62)--(15.10,7.52);

% Absorbing wall dD and FPFT density f_tau_D(s)
\draw[wire,black!85,line width=0.68pt] (9.12,11.65)--(15.10,11.65);
\node[tinytext] at (10.05,11.98) {{$\partial D$}};

% FPFT density along wall
\draw[mteal,line width=0.95pt] (11.55,11.65)
  .. controls (12.35,11.69) and (12.82,12.30) .. (13.30,12.30)
  .. controls (13.78,12.30) and (14.28,11.71) .. (15.05,11.65);
\draw[mteal!65,densely dotted,line width=0.48pt] (13.30,11.65)--(13.30,12.30);
\node[tinytext,anchor=west] at (13.95,12.22) {{$f_{{\tau_D}}(s)$}};

% Controlled P_tilde exit tube (pure white interior, crisp dashed tube walls)
\draw[mteal!75,densely dashed,line width=0.52pt]
  (9.12,8.32) .. controls (10.75,8.55) and (12.05,9.65) .. (12.92,11.65);
\draw[mteal!75,densely dashed,line width=0.52pt]
  (9.12,8.10) .. controls (11.15,8.25) and (12.85,9.32) .. (13.68,11.65);

% 3D oblique elliptical tube cross-sections + exit footprint on dD (fig:math_projection idiom)
\draw[mteal!55,densely dashed,line width=0.52pt] plot coordinates {{{e1_back}}};
\draw[mteal!80,line width=0.68pt] plot coordinates {{{e1_front}}};
\draw[mteal!55,densely dashed,line width=0.52pt] plot coordinates {{{e2_back}}};
\draw[mteal!80,line width=0.68pt] plot coordinates {{{e2_front}}};
\draw[mteal!55,densely dashed,line width=0.55pt] plot coordinates {{{exit_back}}};
\draw[mteal!85,line width=0.72pt] plot coordinates {{{exit_front}}};

% Controlled paths and control arrows
\draw[mteal,line width=1.05pt]
  (9.12,8.21) .. controls (10.85,8.42) and (12.40,9.55) .. (13.30,11.65);
\node[tinytext,anchor=south,inner sep=0.4pt] at (10.10,8.82) {{$\tilde{{X}}_s$}};
\draw[mteal!75,line width=0.72pt]
  (9.12,8.21) .. controls (10.65,8.35) and (12.10,9.70) .. (13.10,11.65);
\draw[arr,mamber,line width=0.82pt] (11.25,8.92)--(11.90,9.40);
\draw[arr,mamber,line width=0.82pt] (12.35,9.86)--(12.82,10.52);
\node[tinytext,anchor=west] at (12.70,9.92) {{$\sqrt{{\varepsilon}}\Sigma\hat{{u}}_s$}};
\node[tinytext,anchor=west] at (13.78,10.55) {{$\tilde{{\mathbb{{P}}}}$ tube}};

% On-tube HJB residual integral pointer
\node[tinytext,anchor=south] (rhjb) at (10.86,10.02) {{$\tfrac{{1}}{{\varepsilon}}\!\int_0^{{\tau_\eta}}\!\mathcal{{R}}_{{\mathrm{{HJB}}}}\,\mathrm{{d}}s$}};
\draw[wire,mteal!80!black,densely dotted] (rhjb.south)--(11.35,9.26);

% Uncontrolled P trajectory (trapped)
\draw[mgrey,line width=0.85pt]
  (9.12,8.21)
  .. controls (10.35,7.92) and (11.45,8.52) .. (12.55,8.12)
  .. controls (13.55,7.85) and (14.40,8.42) .. (15.10,8.22);
\node[tinytext,anchor=north] at (14.18,8.08) {{$\mathbb{{P}}$ (trapped)}};

% Off-tube collocation miss & boundary discrepancy (orange consistent with rejected outliers)
\node[tinytext,morange!75!black] at (9.52,11.12) {{$\times$}};
\node[tinytext,morange!75!black] at (10.05,10.72) {{$\times$}};
\node[tinytext,morange!75!black] at (9.42,10.66) {{$\times$}};
\node[tinytext,anchor=west] at (9.68,11.12) {{off-tube miss}};
\draw[fill=white,draw=mteal,line width=0.70pt] (9.12,8.21) circle[radius=1.5pt];
\node[tinytext,anchor=east] at (9.02,8.21) {{$x_0$}};
\draw[fill=white,draw=morange,line width=0.75pt] (13.30,11.65) circle[radius=1.65pt];
\node[tinytext,anchor=west] at (13.45,11.38) {{$\delta_{{\mathrm{{BC}}}}/\varepsilon$}};
\draw[mgrey,densely dotted,line width=0.45pt] (13.30,7.62)--(13.30,11.65);
\draw[wire] (13.18,7.62)--(13.18,7.74)--(13.30,7.74);

% --- Vertical projection bridge ---
\draw[arr,mteal!85!black,line width=0.85pt] (12.40,7.22)--(12.40,6.32);
\node[tinytext,fill=white,fill opacity=1.0,text opacity=1.0,inner sep=1.8pt] at (12.40,6.78) {{$\delta_{{\mathrm{{BC}}}},\delta_{{\mathrm{{IC}}}}\to 0,\;\overline{{\mathcal{{R}}}}_{{\mathrm{{HJB}}}}\to 0$ on tube}};

% --- c-bottom: Variance collapse on log(Y_hat) ---
\draw[mathaxis] (9.12,3.38)--(15.96,3.38);
\node[tinytext,anchor=north east] at (15.96,3.26) {{$\log\hat{{Y}}$}};
\draw[mathaxis] (9.12,3.38)--(9.12,6.04);
\node[tinytext,anchor=south west,inner sep=1pt] at (9.12,6.04) {{Density}};

% Skewed soft-BC distribution (pure white interior)
\draw[morange,densely dashed,line width=1.05pt] (9.45,3.38)
  .. controls (10.05,3.44) and (10.62,4.70) .. (11.18,4.70)
  .. controls (11.82,4.70) and (12.85,3.54) .. (14.65,3.38);
\draw[morange!70,densely dotted,line width=0.48pt] (11.18,3.38)--(11.18,4.70);
\draw[fill=white,draw=morange,line width=0.68pt] (11.18,3.38) circle[radius=1.35pt];
\node[tinytext,align=center,anchor=south] at (11.05,4.88) {{Unregularized / soft BC\\($\mathrm{{Var}}_{{\tilde{{\mathbb{{P}}}}}} > 0$)}};

% Dirac spike at log Pf(x0, T) + density collapse ray
\draw[arr,mteal!80!black,densely dashed,line width=0.68pt] (12.42,4.35)--(13.52,4.35);
\node[tinytext] at (12.97,4.52) {{collapse}};
\draw[mteal,line width=1.45pt] (13.65,3.38)--(13.65,5.66);
\draw[fill=mteal,draw=white,line width=0.50pt] (13.65,5.66) circle[radius=1.7pt];
\draw[fill=mteal,draw=white,line width=0.45pt] (13.65,3.38) circle[radius=1.35pt];
\draw[wire] (13.65,3.38)--(13.65,3.26);
\node[tinytext] at (13.65,3.08) {{$\log P_f(x_0,T)$}};
\node[tinytext,align=center,anchor=south] at (14.48,5.44) {{Doob limit ($\tilde{{p}}_{{\mathrm{{hit}}}}{{=}}1$)\\($\mathrm{{Var}}_{{\tilde{{\mathbb{{P}}}}}}(\hat{{Y}})=0$)}};

% End-tick spread caliper below log Y_hat axis + vertical projection drops (Corollaries 1-2)
\draw[morange!55,densely dotted,line width=0.45pt] (9.48,3.38)--(9.48,2.62) (14.62,3.38)--(14.62,2.62);
\draw[wire,morange!85!black,line width=0.60pt] (9.48,2.62)--(14.62,2.62);
\draw[wire,morange!85!black,line width=0.52pt] (9.48,2.53)--(9.48,2.71) (14.62,2.53)--(14.62,2.71);
\node[tinytext] at (12.05,2.40) {{hit log-spread $\mathcal{{E}}_{{\tau_D}}^{{\mathrm{{hit}}}}$ (Thm.~2b)}};

% Equation (c): 3-Term Truncated [t_min, T] Identity (Theorem 1, Eqs. 9-10)
\node[font=\fontsize{{5.25}}{{6.4}}\selectfont] at (12.42,1.86) {{$\mathcal{{E}}_{{\tau_\eta}} = \tfrac{{1}}{{\varepsilon}}\big(\delta_{{\mathrm{{BC}}}}\mathbf{{1}}_{{\{{\tau_D\le T-\eta\}}}}+\delta_{{\mathrm{{IC}}}}\mathbf{{1}}_{{\{{\tau_D>T-\eta\}}}}\big) + \tfrac{{1}}{{\varepsilon}}\!\int_0^{{\tau_\eta}}\!\mathcal{{R}}_{{\mathrm{{HJB}}}}\,\mathrm{{d}}s + \delta_{{\mathrm{{LT}}}},\;\; \tfrac{{P_f}}{{\hat{{P}}_f}} = \mathbb{{E}}_{{\tilde{{\mathbb{{P}}}}}}[e^{{\mathcal{{E}}_{{\tau_\eta}}}}]$}};

% ==================== FULL-WIDTH BOOKTABS FOOTER ====================
\draw[wire,line width=0.60pt] (0.12,1.32)--(16.39,1.32);
\node[font=\fontsize{{5.35}}{{6.6}}\selectfont,align=center] at (8.255,0.86) {{Thm.~1 ($\tau_\eta{{=}}\tau_D{{\wedge}}(T{{-}}\eta)$): $\mathbb{{E}}_{{\tilde{{\mathbb{{P}}}}}}[\mathcal{{E}}_{{\tau_\eta}}] \le \log(P_f/\hat{{P}}_f) \le \mathbb{{E}}_{{\mathbb{{P}}^\ast}}[\mathcal{{E}}_{{\tau_\eta}}]$;\quad Thm.~2 ($\hat{{Y}}{{=}}\mathbf{{1}}_{{\{{\tau_D\le T\}}}}L_{{\tau_D}}$): $\mathbb{{E}}_{{\tilde{{\mathbb{{P}}}}}}[\hat{{Y}}^2]/P_f^2 = \tfrac{{1}}{{\tilde{{p}}_{{\mathrm{{hit}}}}}}\,\mathbb{{E}}[e^{{2\mathcal{{E}}_{{\tau_D}}^{{\mathrm{{hit}}}}}}\!\mid\!\tau_D{{\le}}T]/\mathbb{{E}}[e^{{\mathcal{{E}}_{{\tau_D}}^{{\mathrm{{hit}}}}}}\!\mid\!\tau_D{{\le}}T]^2 \ge 1/\tilde{{p}}_{{\mathrm{{hit}}}}$ ($\to 1$ as $\eta{{\downarrow}}0$).}};
% Bottom footer removed (caption owned by LaTeX)

\end{{pgfinterruptboundingbox}}
\useasboundingbox (0,0) rectangle (16.51,{h_cm:.2f});
\end{{tikzpicture}}
\end{{document}}
"""

    pdf_path, png_path = _compile_tikz_figure(tex_src, "fig_mech_cole_hopf_ic", results_dir, out_dir)
    print(f"Saved Mechanism 1 Figure: {pdf_path} and {png_path}")


# ---------------------------------------------------------------------------
# Figure 5: Mechanism 2 - Caustic Cancellation, 4+4 STDE & Corridor Training
# ---------------------------------------------------------------------------
def generate_mechanism_caustic_stde_tube(results_dir: Path, out_dir: Path) -> None:
    """Generate native LaTeX TikZ/PGFPlots Mechanism 2 figure (exact 6.50 in width)."""
    _ = results_dir

    # Analytical caustic cross-section & mirror variance curves (Panel a)
    xs_c = np.linspace(-1.0, 1.0, 65)
    eps_c = 0.20
    v1 = 0.56 - 0.36 * xs_c - 0.06 * xs_c ** 2
    v2 = 0.56 + 0.36 * xs_c - 0.06 * xs_c ** 2
    v_lse = -eps_c * np.log(0.5 * np.exp(-v1 / eps_c) + 0.5 * np.exp(-v2 / eps_c))
    g1 = np.exp(-v1 / eps_c) / (np.exp(-v1 / eps_c) + np.exp(-v2 / eps_c))
    g2 = 1.0 - g1

    def _map_caustic_top(x_arr: np.ndarray, val_arr: np.ndarray) -> str:
        pts = [f"({2.20 + 1.45 * float(x):.4f},{10.22 + 2.10 * float(y):.4f})" for x, y in zip(x_arr, val_arr)]
        return " ".join(pts)

    def _map_caustic_wt(x_arr: np.ndarray, val_arr: np.ndarray) -> str:
        pts = [f"({2.20 + 1.45 * float(x):.4f},{8.50 + 0.92 * float(y):.4f})" for x, y in zip(x_arr, val_arr)]
        return " ".join(pts)

    path_v1 = _map_caustic_top(xs_c, v1)
    path_v2 = _map_caustic_top(xs_c, v2)
    path_vlse = _map_caustic_top(xs_c, v_lse)
    path_g1 = _map_caustic_wt(xs_c, g1)
    path_g2 = _map_caustic_wt(xs_c, g2)

    y_kink = 10.22 + 2.10 * 0.56
    y_lse0 = 10.22 + 2.10 * float(v_lse[32])
    x_tail_c = 0.78
    v1_tail_c = 0.56 - 0.36 * x_tail_c - 0.06 * x_tail_c ** 2
    v2_tail_c = 0.56 + 0.36 * x_tail_c - 0.06 * x_tail_c ** 2
    vlse_tail_c = float(-eps_c * np.log(0.5 * np.exp(-v1_tail_c / eps_c) + 0.5 * np.exp(-v2_tail_c / eps_c)))
    x_cal_c = 2.20 + 1.45 * x_tail_c
    y_v1_tail = 10.22 + 2.10 * v1_tail_c
    y_vlse_tail = 10.22 + 2.10 * vlse_tail_c
    y_cal_mid_c = 0.5 * (y_v1_tail + y_vlse_tail)

    # Exact Boltzmann gradient variance: 0.5 * gamma1 * gamma2 * |dv1 - dv2|^2
    dv1 = -0.36 - 0.12 * xs_c
    dv2 = +0.36 - 0.12 * xs_c
    half_var = 0.5 * g1 * g2 * (dv1 - dv2) ** 2
    var_norm = half_var / max(float(np.max(half_var)), 1e-8)

    # Compact width [5.00..7.16] around x_center=6.08 leaves clean bare axis on right for x-x_c
    pts_pos = " ".join(f"({6.08 + 1.08 * float(x):.4f},{10.35 + 1.02 * float(vn):.4f})" for x, vn in zip(xs_c, var_norm))
    pts_neg = " ".join(f"({6.08 + 1.08 * float(x):.4f},{10.35 - 1.02 * float(vn):.4f})" for x, vn in zip(xs_c, var_norm))

    # 3D oblique elliptical cross-sections inside Panel (c) action-gated corridor B_tube
    def _corridor_bezier(p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float], t: float) -> tuple[float, float]:
        mt = 1.0 - t
        return (
            mt**3 * p0[0] + 3.0 * mt**2 * t * p1[0] + 3.0 * mt * t**2 * p2[0] + t**3 * p3[0],
            mt**3 * p0[1] + 3.0 * mt**2 * t * p1[1] + 3.0 * mt * t**2 * p2[1] + t**3 * p3[1],
        )

    def _corridor_ellipse(u_pt: tuple[float, float], l_pt: tuple[float, float], minor_ratio: float = 0.36, n_half: int = 29) -> tuple[str, str]:
        mx, my = 0.5 * (u_pt[0] + l_pt[0]), 0.5 * (u_pt[1] + l_pt[1])
        rx, ry = 0.5 * (u_pt[0] - l_pt[0]), 0.5 * (u_pt[1] - l_pt[1])
        tx, ty = ry * minor_ratio, -rx * minor_ratio
        if tx < 0.0:
            tx, ty = -tx, -ty
        th_f = np.linspace(-0.5 * math.pi, 0.5 * math.pi, n_half)
        th_b = np.linspace(0.5 * math.pi, 1.5 * math.pi, n_half)
        f_pts = " ".join(f"({mx + rx * math.cos(th) + tx * math.sin(th):.4f},{my + ry * math.cos(th) + ty * math.sin(th):.4f})" for th in th_f)
        b_pts = " ".join(f"({mx + rx * math.cos(th) + tx * math.sin(th):.4f},{my + ry * math.cos(th) + ty * math.sin(th):.4f})" for th in th_b)
        return f_pts, b_pts

    cu0, cu1, cu2, cu3 = (10.36, 3.88), (11.68, 4.00), (13.12, 4.24), (14.55, 4.50)
    cl0, cl1, cl2, cl3 = (10.36, 3.48), (11.68, 3.52), (13.12, 3.66), (14.55, 3.84)
    ce1_f, ce1_b = _corridor_ellipse(_corridor_bezier(cu0, cu1, cu2, cu3, 0.34), _corridor_bezier(cl0, cl1, cl2, cl3, 0.34))
    ce2_f, ce2_b = _corridor_ellipse(_corridor_bezier(cu0, cu1, cu2, cu3, 0.72), _corridor_bezier(cl0, cl1, cl2, cl3, 0.72))
    th_ef = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 29)
    th_eb = np.linspace(0.5 * math.pi, 1.5 * math.pi, 29)
    ce_wall_f = " ".join(f"({14.55 + 0.06 * math.cos(th):.4f},{4.17 + 0.33 * math.sin(th):.4f})" for th in th_ef)
    ce_wall_b = " ".join(f"({14.55 + 0.06 * math.cos(th):.4f},{4.17 + 0.33 * math.sin(th):.4f})" for th in th_eb)

    h_cm = 13.50
    tex_src = _tikz_preamble(h_cm) + rf"""
\begin{{document}}
\noindent\begin{{tikzpicture}}[x=1cm,y=1cm]
\begin{{pgfinterruptboundingbox}}

% ==================== PANEL (a): CAUSTIC VARIANCE CANCELLATION ====================
\node[head] at (0.12,13.10) {{(a) Caustic variance cancellation (Prop.~1)}};

% --- a-left: Intersecting sheets V1, V2 -> smooth Boltzmann LSE + weights ---
\draw[mathaxis] (0.62,10.22)--(3.86,10.22);
\draw[mathaxis] (0.62,10.22)--(0.62,12.42);
\node[tinytext,anchor=south west,inner sep=1pt] at (0.54,12.48) {{Value sheets}};
\draw[wire] (0.56,{y_kink:.4f})--(0.62,{y_kink:.4f});
\draw[mgrey,densely dotted,line width=0.48pt] (2.20,8.50)--(2.20,12.16);
\draw[mgrey,densely dotted,line width=0.45pt] (0.62,{y_kink:.4f})--(2.20,{y_kink:.4f});

\draw[mblue,densely dashed,line width=1.00pt] plot coordinates {{{path_v1}}};
\draw[morange,densely dashed,line width=1.00pt] plot coordinates {{{path_v2}}};
\draw[mteal,line width=1.25pt] plot coordinates {{{path_vlse}}};

% Smooth LSE tangency dot at caustic x_c = 2.20 + tail +eps*log(2) offset caliper at x_cal_c
\draw[fill=mteal,draw=white,line width=0.45pt] (2.20,{y_lse0:.4f}) circle[radius=1.35pt];
\draw[wire,mamber,line width=0.68pt] ({x_cal_c:.4f},{y_v1_tail:.4f})--({x_cal_c:.4f},{y_vlse_tail:.4f});
\draw[wire,mamber,line width=0.58pt] ({x_cal_c - 0.08:.4f},{y_v1_tail:.4f})--({x_cal_c + 0.08:.4f},{y_v1_tail:.4f}) ({x_cal_c - 0.08:.4f},{y_vlse_tail:.4f})--({x_cal_c + 0.08:.4f},{y_vlse_tail:.4f});
\draw[fill=white,draw=black,line width=0.62pt] ({x_cal_c:.4f},{y_v1_tail:.4f}) circle[radius=1.35pt];
\draw[fill=mteal,draw=white,line width=0.45pt] ({x_cal_c:.4f},{y_vlse_tail:.4f}) circle[radius=1.35pt];
\draw[<->,black!75,line width=0.52pt] (2.20,{y_kink:.4f}) ++(42:0.32cm) arc[start angle=42,end angle=138,radius=0.32cm];
\node[tinytext,fill=white,inner sep=0.5pt] at (2.20,11.90) {{$\Delta\nabla V$}};
\node[tinytext,fill=white,inner sep=0.6pt,anchor=west] at ({x_cal_c + 0.09:.4f},{y_cal_mid_c:.4f}) {{$+\varepsilon\log 2$}};
\node[tinytext,anchor=south] at (0.98,12.02) {{$V_1$}};
\node[tinytext,anchor=south] at (3.42,12.02) {{$V_2$}};
\node[tinytext] at (2.20,10.88) {{$\hat{{V}}_\Phi$ (LSE)}};
\node[tinytext] at (2.34,12.24) {{Caustic $\mathcal{{C}}$}};

% Softmax weight strip below + colliding characteristics
\draw[mathaxis] (0.62,8.50)--(3.86,8.50);
\draw[mathaxis] (0.62,8.50)--(0.62,9.66);
\node[tinytext,anchor=south west,inner sep=1pt] at (0.62,9.66) {{$\gamma_m(x)$}};
\draw[mgrey,densely dotted,line width=0.45pt] (0.62,8.96)--(2.20,8.96);
\draw[wire] (0.56,8.50)--(0.62,8.50) (0.56,9.42)--(0.62,9.42);
\node[tinytext,anchor=east] at (0.55,8.50) {{$0$}};
\node[tinytext,anchor=east] at (0.55,9.42) {{$1$}};
\draw[mblue,line width=0.95pt] plot coordinates {{{path_g1}}};
\draw[morange,line width=0.95pt] plot coordinates {{{path_g2}}};
\draw[fill=white,draw=black,line width=0.60pt] (2.20,8.96) circle[radius=1.35pt];
\node[tinytext,fill=white,fill opacity=0.88,text opacity=1,inner sep=0.6pt,anchor=west] at (2.34,9.10) {{$\tfrac{{1}}{{2}}$}};
\draw[arr,mblue!80!black,line width=0.68pt] (0.95,8.28)--(1.96,8.28);
\draw[arr,morange!80!black,line width=0.68pt] (3.45,8.28)--(2.44,8.28);
\node[tinytext,fill=white,inner sep=0.6pt] at (2.20,8.28) {{$x_c$}};
\node[tinytext] at (2.20,8.02) {{colliding characteristics}};

% --- a-right: Mirror variance cancellation bells ---
\draw[mathaxis] (4.72,10.35)--(8.00,10.35);
\node[tinytext,anchor=east,inner sep=0.6pt] at (4.67,10.35) {{$0$}};
\node[tinytext,anchor=south east,inner sep=1pt] at (8.00,10.44) {{$x-x_c$}};
\draw[mathaxis] (6.08,9.12)--(6.08,11.62);
\node[tinytext,anchor=south west,inner sep=1pt] at (4.72,12.42) {{Variance balance}};

\draw[mblue,line width=1.05pt] plot coordinates {{{pts_pos}}};
\draw[morange,line width=1.05pt] plot coordinates {{{pts_neg}}};
\draw[mteal,line width=1.35pt] (4.94,10.35)--(7.22,10.35);
\draw[fill=mteal,draw=white,line width=0.35pt] (6.08,10.35) circle[radius=1.25pt];
\draw[fill=mblue,draw=white,line width=0.40pt] (6.08,11.37) circle[radius=1.25pt];
\draw[fill=morange,draw=white,line width=0.40pt] (6.08,9.33) circle[radius=1.25pt];
\draw[wire,mblue!85!black,line width=0.55pt] (6.00,11.37)--(6.16,11.37);
\draw[wire,morange!85!black,line width=0.55pt] (6.00,9.33)--(6.16,9.33);
\node[tinytext] at (6.36,10.74) {{$+$}};
\node[tinytext] at (6.36,9.96) {{$-$}};

\node[tinytext,align=center,anchor=south] at (6.08,11.68) {{$+\tfrac{{1}}{{2}}\operatorname{{Var}}_\gamma(\Sigma^\top\nabla V)$\\(viscous Laplacian)}};
\node[tinytext,align=center,anchor=north] at (6.08,9.06) {{$-\tfrac{{1}}{{2}}\operatorname{{Var}}_\gamma(\Sigma^\top\nabla V)$\\(quadratic control)}};
\node[tinytext,fill=white,inner sep=1pt,anchor=east] at (5.16,10.34) {{$\text{{sum}}\equiv 0$}};
\node[tinytext] at (6.08,8.02) {{Filled: smooth LSE; open: sheet tail / $\gamma=\tfrac{{1}}{{2}}$.}};

% Equation (a)
\node[eq] at (4.07,7.46) {{$\mathcal{{R}}_{{\mathrm{{HJB}}}}[\hat{{V}}_\Phi] = \sum_{{m=1}}^M \gamma_m\mathcal{{R}}_{{\mathrm{{HJB}}}}[V_m] + \tfrac{{1}}{{2}}\operatorname{{Var}}_\gamma(\Sigma^\top\nabla V) - \tfrac{{1}}{{2}}\operatorname{{Var}}_\gamma(\Sigma^\top\nabla V)$}};


% ==================== PANEL (b): SPLIT RADEMACHER-SIGMA STDE ====================
\node[head] at (8.42,13.10) {{(b) Conditionally unbiased split STDE (Prop.~2)}};

% --- b-left: Orthogonal split Rademacher probe lattice + 1D bias-shift axis (frameless) ---
\node[font=\fontsize{{6.9}}{{10.2}}\selectfont,align=center,text width=3.74cm] (adj) at (10.38,12.22) {{Adjoint $\nabla_x\hat{{V}}_\Phi$, $\;\boldsymbol{{\eta}}\in\{{\pm 1\}}^q$\\$\mathbb{{E}}[(\Sigma\boldsymbol{{\eta}})(\Sigma\boldsymbol{{\eta}})^\top]=D_\Sigma$}};

% Bank A: bipolar Rademacher focal probes (frameless)
\node[font=\fontsize{{6.2}}{{7.4}}\selectfont] at (9.13,11.08) {{Bank $A$ ($K/2$)}};
\node[font=\fontsize{{6.1}}{{7.3}}\selectfont] at (9.13,10.76) {{$\mathbf{{v}}\!=\!\Sigma\boldsymbol{{\eta}}\;(Z^{{(A)}})$}};
\draw[mgrey!75,line width=0.42pt] (8.48,10.42)--(9.78,10.42);
\foreach \xp/\dy in {{8.64/0.13,8.97/-0.13,9.30/0.13,9.63/-0.13}}{{
  \draw[mteal!85!black,line width=0.68pt] (\xp,10.42)--(\xp,{{10.42+\dy}});
  \draw[fill=mteal,draw=white,line width=0.35pt] (\xp,{{10.42+\dy}}) circle[radius=1.05pt];
}}

% Center orthogonality divider
\draw[mgrey,densely dotted,line width=0.52pt] (10.38,10.18)--(10.38,11.28);
\node[tinytext,fill=white,inner sep=0.6pt] at (10.38,10.88) {{$\perp$}};
\node[font=\fontsize{{6.0}}{{7.2}}\selectfont,fill=white,inner sep=0.4pt] at (10.38,10.50) {{indep.}};

% Bank B: bipolar Rademacher charcoal probes (frameless)
\node[font=\fontsize{{6.2}}{{7.4}}\selectfont] at (11.63,11.08) {{Bank $B$ ($K/2$)}};
\node[font=\fontsize{{6.1}}{{7.3}}\selectfont] at (11.63,10.76) {{$\mathbf{{v}}\!=\!\Sigma\boldsymbol{{\eta}}\;(Z^{{(B)}})$}};
\draw[mgrey!75,line width=0.42pt] (10.98,10.42)--(12.28,10.42);
\foreach \xp/\dy in {{11.12/-0.13,11.45/0.13,11.78/0.13,12.11/-0.13}}{{
  \draw[mamber!85!black,line width=0.68pt] (\xp,10.42)--(\xp,{{10.42+\dy}});
  \draw[fill=mamber,draw=white,line width=0.35pt] (\xp,{{10.42+\dy}}) circle[radius=1.05pt];
}}

% Split routing into probes -> bilinear Jet2 product
\draw[arr] (adj.south) -- ++(0,-0.20) -| (9.13,11.30);
\draw[arr] (adj.south) -- ++(0,-0.20) -| (11.63,11.30);

\node[font=\fontsize{{6.9}}{{10.2}}\selectfont,align=center,text width=3.74cm] (unb) at (10.38,9.38) {{$\mathrm{{Jet}}_2\!\implies\!\mathcal{{R}}_{{K/2}}^{{(A)}}\mathcal{{R}}_{{K/2}}^{{(B)}}$\\Unbiased: $\mathbb{{E}}[\cdot]=\mathcal{{R}}_{{\mathrm{{HJB}}}}^2$}};
\draw[arr,mteal!85!black] (9.13,10.18)--(9.13,9.74);
\draw[arr,mamber!85!black] (11.63,10.18)--(11.63,9.74);

% 1D expectation comparison axis (unbiased filled dot vs biased open dot)
\draw[mathaxis] (8.62,8.24)--(12.16,8.24);
\draw[arr,morange!85!black,densely dashed,line width=0.70pt] (9.62,8.24)--(11.10,8.24);
\draw[fill=mteal,draw=white,line width=0.45pt] (9.42,8.24) circle[radius=1.55pt];
\draw[fill=white,draw=morange,line width=0.72pt] (11.30,8.24) circle[radius=1.55pt];
\node[tinytext,anchor=south] at (9.42,8.36) {{$\mathcal{{R}}_{{\mathrm{{HJB}}}}^2$}};
\node[tinytext,anchor=south] at (11.30,8.36) {{$\mathcal{{R}}^2+\mathrm{{Var}}$}};
\draw[morange!55,densely dotted,line width=0.45pt] (9.42,8.24)--(9.42,8.00) (11.30,8.24)--(11.30,8.00);
\draw[wire,morange!85!black,line width=0.58pt] (9.42,8.00)--(11.30,8.00);
\draw[wire,morange!85!black,line width=0.50pt] (9.42,7.92)--(9.42,8.08) (11.30,7.92)--(11.30,8.08);
\node[tinytext] at (10.36,7.86) {{single-batch $\mathrm{{Var}}(\mathcal{{R}}_K)$ bias}};

% --- b-right: PGFPlots JVP asymptotic scaling ---
\node[tinytext,anchor=south west,inner sep=1pt] at (13.06,12.24) {{$\mathrm{{Jet}}_2$ trace calls}};
\begin{{axis}}[mresult,at={{(13.06cm,8.56cm)}},width=3.20cm,height=3.50cm,
  xmin=0,xmax=53,ymin=0,ymax=55,
  xtick={{8,46}},xticklabels={{$K$,$d$}},
  ytick={{8,46}},yticklabels={{$K$,$d$}},
  xlabel={{Dimension $d$}},
  xlabel style={{at={{(axis description cs:.5,-.12)}},anchor=north}}]
\draw[mgrey,densely dotted,line width=0.45pt] (axis cs:8,0)--(axis cs:8,8)--(axis cs:0,8);
\draw[mgrey,densely dotted,line width=0.45pt] (axis cs:46,0)--(axis cs:46,8) (axis cs:0,46)--(axis cs:46,46);
\addplot[morange,densely dashed,line width=1.05pt] coordinates {{(1,1)(50,50)}};
\addplot[mteal,line width=1.20pt] coordinates {{(1,8)(50,8)}};
\draw[fill=white,draw=black,line width=0.65pt] (axis cs:8,8) circle[radius=1.55pt];
\node[tinytext,fill=white,fill opacity=0.94,text opacity=1,inner sep=0.6pt,anchor=west] at (axis cs:2.2,12.8) {{$d=K$}};

% Speedup caliper at dimension d=46 with horizontal end-ticks and open/filled endpoint dots
\draw[wire,mamber,line width=0.58pt] (axis cs:44.5,46)--(axis cs:47.5,46) (axis cs:44.5,8)--(axis cs:47.5,8);
\draw[<->,mamber,line width=0.72pt] (axis cs:46,10.5)--(axis cs:46,43.5);
\draw[fill=white,draw=morange,line width=0.65pt] (axis cs:46,46) circle[radius=1.35pt];
\draw[fill=mteal,draw=white,line width=0.45pt] (axis cs:46,8) circle[radius=1.35pt];
\node[tinytext,fill=white,inner sep=0.8pt,align=right,anchor=east] at (axis cs:44.5,22.0) {{$d/K\times$ fewer\\sweeps}};

\node[tinytext,anchor=south east] at (axis cs:38,39) {{Autograd $d$ sweeps}};
\node[tinytext,anchor=north] at (axis cs:29.5,6.6) {{Split STDE $K$ sweeps}};
\end{{axis}}

% Equation (b)
\node[eq] at (12.40,7.40) {{$\mathbb{{E}}_{{Z^{{(A)}}\perp Z^{{(B)}}}}\big[\mathcal{{R}}_{{K/2}}(Z^{{(A)}})\,\mathcal{{R}}_{{K/2}}(Z^{{(B)}})\big]=\mathcal{{R}}_{{\mathrm{{HJB}}}}^2$}};


% ==================== PANEL (c): TWO-PHASE CORRIDOR TRAINING ====================
\node[head] at (0.12,6.60) {{(c) Two-phase corridor curriculum \& multi-horizon foliation}};

% Phase I | Phase II boundary marker
\draw[mgrey,densely dotted,line width=0.55pt] (2.66,2.46)--(2.66,6.08);
\node[tinytext,anchor=west] at (0.18,6.06) {{Phase I}};
\node[tinytext,anchor=west] at (2.84,6.06) {{Phase II: closed-loop corridor refresh}};

% Stage 1: Warm-Up (frameless open typography, explicit spacing -> ov=0)
\node[tinytext,align=center] (p1h) at (1.30,4.30) {{\textbf{{Warm-Up}}}};
\node[tinytext,align=center] (p1m) at (1.30,3.90) {{Global $\mu_0$ + IG-IC}};
\node[tinytext,align=center] (p1b) at (1.30,3.46) {{initializes $\Phi^{{(0)}}$}};

% Stage 2: Convex Mixture Junction (+)
\draw[wire,fill=white] (4.08,3.90) circle[radius=0.28cm];
\node[eq] at (4.08,3.90) {{$+$}};
\draw[arr,mblue!85!black] (2.48,3.90)--(3.78,3.90);
\node[tinytext,anchor=south,fill=white,inner sep=0.4pt] at (3.22,4.04) {{$1-\alpha_{{\mathrm{{tube}}}}$}};

% Stage 3: Tilted Multi-Horizon Foliation Slabs (t1, t2, T)
\fill[white]  (5.18,2.84)--(5.96,2.84)--(6.48,4.74)--(5.70,4.74)--cycle;
\draw[black!45,line width=0.48pt] (5.18,2.84)--(5.96,2.84)--(6.48,4.74)--(5.70,4.74)--cycle;
\fill[white]  (6.62,2.84)--(7.40,2.84)--(7.92,4.74)--(7.14,4.74)--cycle;
\draw[black!45,line width=0.48pt] (6.62,2.84)--(7.40,2.84)--(7.92,4.74)--(7.14,4.74)--cycle;
\fill[white] (8.06,2.84)--(8.84,2.84)--(9.36,4.74)--(8.58,4.74)--cycle;
\draw[black!45,line width=0.48pt] (8.06,2.84)--(8.84,2.84)--(9.36,4.74)--(8.58,4.74)--cycle;

% Horizon axis beneath foliation slabs
\draw[mathaxis] (4.92,2.68)--(9.52,2.68);
\node[tinytext,anchor=west,inner sep=1pt] at (9.55,2.68) {{$t$}};
\draw[wire] (5.58,2.68)--(5.58,2.60) (7.02,2.68)--(7.02,2.60) (8.46,2.68)--(8.46,2.60);
\node[tinytext] at (5.58,2.44) {{$t_1$ ($w_1$)}};
\node[tinytext] at (7.02,2.44) {{$t_2$ ($w_2$)}};
\node[tinytext] at (8.46,2.44) {{$T$ ($w_3$)}};

% Controlled Girsanov trajectories crossing foliation slabs + slab intersection dots
\draw[arr,mteal,line width=1.00pt] (4.38,3.90)--(5.24,3.90)
  .. controls (6.28,3.96) and (7.48,4.14) .. (9.52,4.34);
\draw[arr,mteal!75,line width=0.80pt] (5.04,3.52)
  .. controls (6.22,3.58) and (7.62,3.70) .. (9.52,3.78);
\foreach \px/\py in {{5.86/3.95,7.32/4.11,8.78/4.27,5.76/3.57,7.22/3.68,8.68/3.75}}{{
  \draw[fill=mteal,draw=white,line width=0.35pt] (\px,\py) circle[radius=1.20pt];
}}
\node[tinytext,anchor=south] at (7.36,4.90) {{Girsanov flow $\tilde{{f}} = f - D_\Sigma\nabla_x\hat{{V}}_{{\Phi^{{(k)}}}}$}};

% Stage 4: Action-gated corridor B_tube + boundary hit density (frameless, pure white)
\draw[mteal,densely dashed,line width=0.60pt]
  (10.36,3.88) .. controls (11.68,4.00) and (13.12,4.24) .. (14.55,4.50);
\draw[mteal,densely dashed,line width=0.60pt]
  (10.36,3.48) .. controls (11.68,3.52) and (13.12,3.66) .. (14.55,3.84);
\draw[mteal!55,densely dashed,line width=0.48pt] plot coordinates {{{ce1_b}}};
\draw[mteal!80,line width=0.64pt] plot coordinates {{{ce1_f}}};
\draw[mteal!55,densely dashed,line width=0.48pt] plot coordinates {{{ce2_b}}};
\draw[mteal!80,line width=0.64pt] plot coordinates {{{ce2_f}}};
\draw[mteal!55,densely dashed,line width=0.50pt] plot coordinates {{{ce_wall_b}}};
\draw[mteal!85,line width=0.70pt] plot coordinates {{{ce_wall_f}}};

% Accepted corridor dots inside tube
\foreach \px/\py in {{10.80/3.68,11.38/3.74,11.98/3.84,12.62/3.92,13.18/4.01,13.86/4.11,14.24/4.17}}{{
  \draw[fill=mteal,draw=white,line width=0.35pt] (\px,\py) circle[radius=1.25pt];
}}
% Rejected high-action outliers outside tube
\foreach \px/\py in {{13.55/4.58,14.18/4.67,11.90/3.04,13.05/3.08,14.05/3.22}}{{
  \node[tinytext,black!55] at (\px,\py) {{$\times$}};
}}
\node[tinytext,anchor=west] at (10.46,4.60) {{rejected ($\hat{{V}}_\Phi/\varepsilon > c_{{\max}}$)}};
\node[tinytext,fill=white,fill opacity=0.92,text opacity=1,inner sep=0.8pt] (vgate) at (11.38,3.06) {{$\hat{{V}}_\Phi/\varepsilon = c_{{\max}}$}};
\draw[wire,mteal!80!black,densely dotted] (vgate.north)--(11.66,3.54);
\node[tinytext,anchor=south] at (12.46,2.44) {{Corridor $\mathcal{{B}}_{{\mathrm{{tube}}}}$ ($\hat{{V}}_\Phi/\varepsilon \leq c_{{\max}}$, geom.-aware)}};

% Clean boundary wall dD and hit density bell on right (no hatch, no grey fill)
\draw[wire,black!85,line width=0.68pt] (14.55,2.76)--(14.55,4.84);
\draw[mteal,line width=0.95pt] (14.55,3.42) .. controls (14.66,3.72) and (15.72,3.94) .. (15.72,4.17)
  .. controls (15.72,4.40) and (14.66,4.62) .. (14.55,4.84);
\draw[mteal!65,densely dotted,line width=0.48pt] (14.55,4.17)--(15.72,4.17);
\draw[wire,mteal!75!black] (14.55,4.27)--(14.65,4.27)--(14.65,4.17);
\node[tinytext,anchor=south] at (14.55,4.88) {{$\partial D$}};
\node[tinytext,anchor=west] at (14.76,3.12) {{exit density}};

% Direct horizontal handoff arrow from slabs into corridor mouth
\draw[arr,mteal,line width=0.88pt] (9.58,3.68)--(10.30,3.68);
\node[tinytext,anchor=south,inner sep=0.6pt] at (9.94,3.82) {{$\tilde{{X}}_{{t_j}}$}};

% Overhead Closed-Loop Live Feedback Arc (matches code: live parameters harvest B_tube)
\node[tinytext,fill=white,inner xsep=1.2mm,inner ysep=0.6mm] (ema) at (8.60,5.72) {{live $\Phi^{{(k)}}$ rollout}};
\draw[arr,mamber,densely dashed,line width=0.82pt] (12.46,4.86) |- (ema.east);
\draw[arr,mamber,densely dashed,line width=0.82pt] (ema.west) -| (4.08,4.20);
\node[tinytext,anchor=west] at (4.22,5.56) {{$\alpha_{{\mathrm{{tube}}}}\in(0,1)$}};
\node[tinytext,anchor=west] at (12.58,5.32) {{refresh}};

% Equation (c)
\node[eq] at (8.255,1.84) {{$\mu^{{(k+1)}} = (1-\alpha_{{\mathrm{{tube}}}})\mu_0 + \alpha_{{\mathrm{{tube}}}}\,\mathcal{{B}}_{{\mathrm{{tube}}}}\!\big(\Phi^{{(k)}};\,\hat{{V}}_\Phi/\varepsilon \leq c_{{\max}}\big),\qquad \sum_j w_j = 1$}};

% ==================== FULL-WIDTH BOOKTABS SUMMARY ====================
\draw[wire,line width=0.65pt] (0.12,1.36)--(16.39,1.36);
\node[tinytext] at (2.84,1.16) {{\textbf{{(a) Caustic LSE}}}};
\node[tinytext] at (8.255,1.16) {{\textbf{{(b) Split STDE}}}};
\node[tinytext] at (13.67,1.16) {{\textbf{{(c) Live Corridor}}}};
\draw[wire,line width=0.38pt] (0.12,0.96)--(16.39,0.96);
\node[tinytext] at (2.84,0.70) {{$\operatorname{{Var}}_\gamma(\Sigma^\top\nabla V)$ cancels (Prop.~1)}};
\node[tinytext] at (8.255,0.70) {{$\mathbb{{E}}[\mathcal{{R}}_{{K/2}}^{{(A)}}\mathcal{{R}}_{{K/2}}^{{(B)}}]=\mathcal{{R}}_{{\mathrm{{HJB}}}}^2$, $K$ sweeps}};
\node[tinytext] at (13.67,0.70) {{$\hat{{V}}_\Phi/\varepsilon\leq c_{{\max}}$, $\alpha_{{\mathrm{{tube}}}}\in(0,1)$, $\{{t_j,w_j\}}$}};
% Bottom footer removed (caption owned by LaTeX)

\end{{pgfinterruptboundingbox}}
\useasboundingbox (0,0) rectangle (16.51,{h_cm:.2f});
\end{{tikzpicture}}
\end{{document}}
"""

    pdf_path, png_path = _compile_tikz_figure(tex_src, "fig_mech_caustic_stde_tube", results_dir, out_dir)
    print(f"Saved Mechanism 2 Figure: {pdf_path} and {png_path}")


def main() -> None:
    results_dir = ROOT_DIR / "results"
    out_dir = results_dir / "figures"
    generate_positioning_figure(results_dir, out_dir)
    generate_mechanism_cole_hopf_ic(results_dir, out_dir)
    generate_mechanism_caustic_stde_tube(results_dir, out_dir)


if __name__ == "__main__":
    main()
