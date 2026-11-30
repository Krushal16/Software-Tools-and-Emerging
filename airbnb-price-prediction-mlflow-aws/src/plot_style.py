"""Shared chart colours and style so all figures look consistent."""
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

PRIMARY = "#257de0"     # main colour for single-series charts
ACCENT = "#f47230"      # highlight colour (for example the best model)
NEUTRAL = "#9c9c9c"     # reference lines and less important marks
TEXT = "#191919"

# One-hue blue ramp for magnitude (light = low, dark = high)
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "price_blues", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
# Blue <-> grey <-> red for values that can be negative or positive (correlations)
DIVERGING = LinearSegmentedColormap.from_list("corr", ["#1757ac", "#84b9f3", "#efefef", "#f39a9b", "#c22d2e"])


def apply_style():
    """Light grid and readable font sizes."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 120,
        "savefig.bbox": "tight",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.edgecolor": "#cccccc",
        "grid.color": "#e6e6e6",
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        # Treat "$" as a normal character (prices), not as the start of a math formula
        "text.parse_math": False,
    })
