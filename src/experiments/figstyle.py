"""
Shared minimalist, print-safe (black-and-white-friendly) figure style for all
manuscript figures. Series are distinguished by grayscale shade + marker shape
+ line style + hatching rather than by colour, so the figures read well in
grayscale and look consistent across the paper.
"""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- global rcParams (call apply() once per module) -------------------------
RC = {
    "figure.dpi": 120, "savefig.dpi": 400, "font.size": 9.5,
    # Elsevier: Arial/Helvetica in figures; embed as TrueType
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    # mathtext ($R^2$, t ha$^{-1}$, $f_1$, ...) also in Arial: the guide allows only
    # Arial, Courier, Times and Symbol in artwork
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "mathtext.default": "it",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#333333", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "#000000", "grid.alpha": 0.10, "grid.linewidth": 0.5,
    "savefig.bbox": "tight",
}


def apply():
    plt.rcParams.update(RC)


# ---- ink / neutral tones ----------------------------------------------------
INK = "#1a1a1a"   # near-black for text, axes, reference lines
MUT = "#666666"   # muted grey for secondary annotation

# ---- methods: order, grayscale shade, marker shape+size, display name -------
METHOD_ORDER = ["CF-Verify-NSGA2", "CF-Verify-NSGA3", "CF-Verify-MOEAD",
                "MOC", "Wachter", "Random", "Ours-noPlaus", "Ours-noEnv"]

# grayscale shades chosen so legend-adjacent and spatially-overlapping pairs
# ({Wachter, Ours-noEnv}, {CF-Verify-NSGA2, Ours-noPlaus}) contrast clearly
MCOL = {
    "CF-Verify-NSGA2": "#111111",
    "CF-Verify-NSGA3": "#7d7d7d",
    "CF-Verify-MOEAD": "#4a4a4a",
    "MOC":             "#9e9e9e",
    "Wachter":         "#2b2b2b",
    "Random":          "#c4c4c4",
    "Ours-noPlaus":    "#5f5f5f",
    "Ours-noEnv":      "#8a8a8a",
}

# distinct marker shape + size per method (so overlapping points stay legible)
MARK = {
    "CF-Verify-NSGA2": ("o", 110), "CF-Verify-NSGA3": ("s", 110),
    "CF-Verify-MOEAD": ("^", 130), "MOC": ("D", 95), "Wachter": ("X", 190),
    "Random": ("P", 150), "Ours-noPlaus": ("v", 130), "Ours-noEnv": ("*", 300),
}

# consistent publication display names (one CF-Verify family; no separate "Ours")
DISPLAY = {"Ours-noPlaus": "CF-Verify ($-$plaus)", "Ours-noEnv": "CF-Verify ($-$env)"}

# grayscale ramps for grouped/among-category bars
TWO_SERIES = ["#c4c4c4", "#4a4a4a"]           # e.g. validity@model vs @sim
THREE_SERIES = ["#c4c4c4", "#7d7d7d", "#2b2b2b"]
HATCH_TWO = [None, "///"]                       # extra B&W cue for grouped bars


def order(methods):
    s = set(methods)
    return [m for m in METHOD_ORDER if m in s]


def disp(m):
    return DISPLAY.get(m, m)
