"""Draw the three report figures.

Usage: python runner/make_figures.py          (needs matplotlib)
Offline only. The two charts are counted from the final logs in results/real/.

Writes to results/figures/, each as .pdf (for LaTeX) and .png (for a quick look):
    fig1_one_case       how one case runs, with P041 as the example
    fig2_recovery       Recovery@2 for both models and both schema settings
    fig3_error_types    Recovery@2 by error type, hidden schema only
Figures are 5.5 inches wide, the text width of the NeurIPS template.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runner"))
from cases import load_jsonl  # noqa: E402
from feedback import CONDITIONS  # noqa: E402

OUT = ROOT / "results" / "figures"
WIDTH = 5.5
COLORS = {"generic": "#f47230", "concise": "#257de0", "verbose": "#00b894"}
MODELS = {"gpt-4.1-mini": "GPT-4.1 mini", "gpt-4.1": "GPT-4.1"}
SCHEMAS = {"final_v1": "Visible schema", "final_v1_hidden": "Hidden schema"}
ERROR_TYPES = {"missing_required": "Missing field", "wrong_type": "Wrong type", "invalid_enum": "Invalid value"}
INK, MUTED, LINE, PANEL = "#191919", "#666666", "#d9d9d9", "#f6f6f6"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": MUTED,
    "axes.edgecolor": LINE, "axes.linewidth": 0.6, "pdf.fonttype": 42,
})


def recovered(data: str, model: str, condition: str, error_type: str | None = None) -> tuple[int, int]:
    """(recovered runs, all runs) within two tries."""
    rows = [r for r in load_jsonl(ROOT / "results" / "real" / f"{data}_{model}.jsonl")
            if r["condition"] == condition and error_type in (None, r["error_type"])]
    return sum(r["status"] == "recovered" for r in rows), len(rows)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"wrote {name}.pdf and {name}.png")


# charts

def style_axis(ax) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="y", color=LINE, linewidth=0.5)
    ax.set_axisbelow(True)


def draw_bars(ax, groups: list, heights: dict, labels: dict) -> None:
    """One group of three bars per entry in groups."""
    width = 0.25
    for i, condition in enumerate(CONDITIONS):
        for g, _ in enumerate(groups):
            x = g + (i - 1) * (width + 0.02)
            ax.bar(x, heights[condition][g], width, color=COLORS[condition],
                   label=condition.capitalize() if g == 0 else None)
            ax.annotate(labels[condition][g], (x, heights[condition][g]), (0, 2.5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7, color=INK,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
    ax.set_xticks(range(len(groups)), groups)
    ax.set_xlim(-0.55, len(groups) - 0.45)


def add_legend(fig, ax) -> None:
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=3, frameon=False, handlelength=1, handleheight=1,
               columnspacing=1.8)


def recovery_figure() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.3), sharey=True)
    for ax, (data, title) in zip(axes, SCHEMAS.items()):
        counts = {c: [recovered(data, m, c)[0] for m in MODELS] for c in CONDITIONS}
        draw_bars(ax, list(MODELS.values()), counts, counts)
        ax.set_title(title, fontsize=8.5, fontweight="bold")
        ax.set_ylim(0, 72)
        ax.set_yticks([0, 20, 40, 60])
        style_axis(ax)
    axes[0].set_ylabel("Cases recovered (of 65)")
    add_legend(fig, axes[0])
    fig.subplots_adjust(left=0.09, right=0.99, top=0.80, bottom=0.10, wspace=0.08)
    save(fig, "fig2_recovery")


def error_type_figure() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), sharey=True)
    for ax, (model, title) in zip(axes, MODELS.items()):
        results = {c: [recovered("final_v1_hidden", model, c, e) for e in ERROR_TYPES] for c in CONDITIONS}
        totals = [n for _, n in results["generic"]]
        draw_bars(ax, [f"{name}\n(n = {n})" for name, n in zip(ERROR_TYPES.values(), totals)],
                  {c: [100 * k / n for k, n in results[c]] for c in CONDITIONS},
                  {c: [str(k) for k, _ in results[c]] for c in CONDITIONS})
        ax.set_title(title, fontsize=8.5, fontweight="bold")
        ax.set_ylim(0, 111)
        ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        style_axis(ax)
    axes[0].set_ylabel("Cases recovered")
    add_legend(fig, axes[0])
    fig.subplots_adjust(left=0.10, right=0.99, top=0.81, bottom=0.16, wspace=0.08)
    save(fig, "fig3_error_types")


# diagram

def box(ax, x, y, w, h, title, lines=(), edge="#9c9c9c") -> None:
    """Rounded box with a bold title and small lines under it; (x, y) is the lower left corner.

    A line that starts with * is drawn bold (the field that gets broken).
    """
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                facecolor="white", edgecolor=edge, linewidth=0.9))
    step = 0.135
    top = y + h / 2 + step * len(lines) / 2
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK)
    for i, line in enumerate(lines, 1):
        ax.text(x + w / 2, top - i * step, line.lstrip("*"), ha="center", va="center", fontsize=6.5, color=INK,
                fontweight="bold" if line.startswith("*") else "normal")


def arrow(ax, *points, label=None, at=None) -> None:
    """Line through the points with an arrow head at the end."""
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color=MUTED, linewidth=0.9, solid_capstyle="butt")
    ax.annotate("", points[-1], points[-2], arrowprops={"arrowstyle": "-|>", "color": MUTED, "linewidth": 0.9,
                                                        "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7})
    if label:
        ax.text(*at, label, ha="center", va="center", fontsize=6.5, color=MUTED)


def diagram_figure() -> None:
    height = 3.60
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, height)
    ax.axis("off")

    # top row: building the case
    ax.text(0.05, 3.47, "Question: \"Find the price of a used Gibson Les Paul guitar in excellent condition in the Chicago area.\"",
            ha="left", va="center", fontsize=7, color=MUTED)
    box(ax, 0.05, 2.60, 1.55, 0.68, "Correct call (BFCL)", ["model: Gibson Les Paul", "*condition: Excellent", "location: Chicago"])
    box(ax, 1.98, 2.60, 1.55, 0.68, "Break one field", ["model: Gibson Les Paul", "*condition: Mint", "location: Chicago"])
    box(ax, 3.91, 2.60, 1.54, 0.68, "Schema check fails", ["Mint is not one of", "Poor, Good, Excellent"])
    arrow(ax, (1.60, 2.94), (1.98, 2.94))
    arrow(ax, (3.53, 2.94), (3.91, 2.94))

    # middle row: the only thing that differs between runs
    ax.add_patch(FancyBboxPatch((0.05, 1.42), 5.40, 0.90, boxstyle="round,pad=0,rounding_size=0.05",
                                facecolor=PANEL, edgecolor="none"))
    ax.text(0.15, 2.20, "One error message per run (the only difference between conditions)", ha="left", va="center",
            fontsize=7, color=MUTED)
    messages = {
        "generic": ["Tool call failed.", "Please try again."],
        "concise": ["Invalid value. Field: condition.", "Allowed: Poor, Good, Excellent. ..."],
        "verbose": ["The same facts as concise,", "in full sentences"],
    }
    for (condition, lines), x, w in zip(messages.items(), (0.15, 1.62, 3.71), (1.37, 1.99, 1.64)):
        box(ax, x, 1.50, w, 0.57, condition.capitalize(), lines, edge=COLORS[condition])
    arrow(ax, (4.68, 2.60), (4.68, 2.32))

    # bottom row: repair loop
    box(ax, 0.05, 0.42, 1.20, 0.62, "Model tries again", ["sees the visible or", "the hidden schema"])
    box(ax, 1.55, 0.42, 1.15, 0.62, "Schema check", ["always against", "the full schema"])
    box(ax, 3.08, 0.42, 1.05, 0.62, "Answer check", ["against the", "BFCL answers"])
    box(ax, 4.74, 0.78, 0.71, 0.26, "Recovered")
    box(ax, 4.74, 0.42, 0.71, 0.26, "Failed")
    arrow(ax, (0.65, 1.42), (0.65, 1.04))
    arrow(ax, (1.25, 0.73), (1.55, 0.73))
    arrow(ax, (2.70, 0.73), (3.08, 0.73), label="pass", at=(2.88, 0.81))
    arrow(ax, (4.13, 0.91), (4.74, 0.91), label="match", at=(4.42, 0.99))
    arrow(ax, (4.13, 0.55), (4.74, 0.55), label="no match", at=(4.42, 0.63))
    arrow(ax, (2.125, 1.04), (2.125, 1.42), label="fail on 1st try: new message, same style", at=(3.10, 1.23))
    arrow(ax, (2.125, 0.42), (2.125, 0.20), (5.095, 0.20), (5.095, 0.42), label="fail on 2nd try: no tries left", at=(3.61, 0.11))
    save(fig, "fig1_one_case")


if __name__ == "__main__":
    diagram_figure()
    recovery_figure()
    error_type_figure()
