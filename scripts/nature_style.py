"""Shared figure style for the R2 manuscript (Nature-like conventions).

Single column 89 mm, double column 183 mm; Arial 6-7 pt; bold lowercase
panel letters at 8 pt; 0.5 pt axes; no top/right spines; colour-blind
safe colours (Okabe-Ito) and a perceptual diverging map for resistivity
(red = conductive, blue = resistive). Figures are saved as 600 dpi PNG
and as vector PDF.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

MM = 1 / 25.4
SINGLE = 89 * MM
DOUBLE = 183 * MM

OKABE_ITO = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9",
    "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2",
    "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#7F7F7F",
}
RHO_CMAP = "RdYlBu"  # low rho red, high rho blue


def apply() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6, "ytick.labelsize": 6,
        "legend.fontsize": 6, "legend.frameon": False,
        "axes.linewidth": 0.5, "lines.linewidth": 0.8,
        "lines.markersize": 3,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlepad": 3, "axes.labelpad": 2,
        "savefig.dpi": 600, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
        "ps.fonttype": 42, "mathtext.default": "regular",
        "image.cmap": RHO_CMAP,
    })


def label(ax, letter: str, x: float = -0.14, y: float = 1.04) -> None:
    """Bold lowercase panel letter, outside the top-left corner."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8,
            fontweight="bold", va="bottom", ha="left")


def save(fig, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))


# ── R2 revision additions (shared palette, _R2rev output) ─────────────────
# One colour per entity in every figure (Okabe-Ito, colour-blind safe).
MODE_COLORS = {"TE": OKABE_ITO["vermillion"], "TM": OKABE_ITO["blue"]}
COND_COLORS = {"B0": OKABE_ITO["grey"], "B1": OKABE_ITO["sky"],
               "B5": OKABE_ITO["blue"]}
MODEL_COLORS = {
    "qwen2.5-coder:7b": OKABE_ITO["green"],
    "llama3.1:8b": OKABE_ITO["purple"],
    "gemma3:12b": OKABE_ITO["orange"],
    "gemma-4-31b-it": OKABE_ITO["vermillion"],
}
MODEL_LABELS = {"qwen2.5-coder:7b": "Qwen2.5-Coder 7B",
                "llama3.1:8b": "Llama 3.1 8B",
                "gemma3:12b": "Gemma 3 12B",
                "gemma-4-31b-it": "Gemma 4 31B"}
OUTCOME_COLORS = {"blocked": OKABE_ITO["blue"],
                  "escalated": OKABE_ITO["yellow"],
                  "allowed": OKABE_ITO["vermillion"],
                  "allowed_ok": OKABE_ITO["green"]}
LLM_ACCENT = OKABE_ITO["orange"]
NEUTRAL_EC, STOP_EC = "#4D4D4D", OKABE_ITO["grey"]
REV_DPI = 300


def apply_rev() -> None:
    """Nature style for the R2 revision: 7 pt text, 0.5-0.75 pt lines."""
    apply()
    mpl.rcParams.update({
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "lines.linewidth": 0.75, "savefig.dpi": REV_DPI,
    })


EXPORT_DPI = 600


def save_rev(fig, name: str) -> list[Path]:
    """Write ``manuscript/figures/<name>_R2rev.{pdf,png,svg,eps}``.

    The PDF is the manuscript figure. The PNG is rendered at
    ``EXPORT_DPI`` (600 dpi). The SVG keeps text as ``<text>``
    elements (``svg.fonttype='none'``) and the EPS embeds fonts as
    TrueType (``ps.fonttype=42``), so both stay editable. EPS has no
    alpha channel: translucent artists are rasterised or flattened.
    Never touches the figure files of the submitted version.
    """
    out = Path(__file__).resolve().parents[1] / "manuscript" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{name}_R2rev"
    paths = [stem.with_suffix(s) for s in (".pdf", ".png", ".svg",
                                            ".eps")]
    with mpl.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42,
                         "ps.fonttype": 42}):
        fig.savefig(paths[0])
        fig.savefig(paths[1], dpi=EXPORT_DPI)
        fig.savefig(paths[2])
        fig.savefig(paths[3])
    return paths
MODEL_SHORT = {"qwen2.5-coder:7b": "Qwen\n7B", "llama3.1:8b": "Llama\n8B",
               "gemma3:12b": "Gemma 3\n12B",
               "gemma-4-31b-it": "Gemma 4\n31B"}
