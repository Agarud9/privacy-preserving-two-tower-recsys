"""Academic 300 DPI Matplotlib visualizations for Chapter 4 thesis figures.

Reads exclusively from ``results/metrics.json`` and saves both PNG (300 DPI)
and vector PDF figures into ``results/figures/`` following the minimalist
academic style rules in ``AGENTS.md``:
- White background, serif typography (DejaVu Serif).
- Dark charcoal/gray palette with at most two muted accent colors
  (steel blue ``#2B5B84`` for DP-SGD variants and muted burgundy ``#A63A50``
  for the hybrid defense variant).
- Clear Polish labels, legends, and subtle dashed helper grids.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

matplotlib.use("Agg")

# Palette: dark charcoal/gray + at most 2 muted accents (steel blue & burgundy)
COLOR_CHARCOAL = "#1F2933"
COLOR_SLATE = "#616E7C"
COLOR_BLUE = "#2B5B84"
COLOR_BURGUNDY = "#A63A50"
COLOR_GRID = "#D9E2EC"

VARIANT_STYLES: Dict[str, Dict[str, Any]] = {
    "baseline": {
        "label": "Wariant bazowy (baseline)",
        "short_label": "Baseline",
        "color": COLOR_CHARCOAL,
        "linestyle": "-",
        "marker": "o",
        "linewidth": 2.0,
        "alpha": 1.0,
    },
    "minimization": {
        "label": "Minimalizacja danych",
        "short_label": "Minimalizacja",
        "color": COLOR_SLATE,
        "linestyle": "--",
        "marker": "s",
        "linewidth": 1.8,
        "alpha": 0.95,
    },
    "dp_eps_8": {
        "label": "DP-SGD (ε ≈ 8)",
        "short_label": "DP-SGD (ε ≈ 8)",
        "color": COLOR_BLUE,
        "linestyle": "-",
        "marker": "^",
        "linewidth": 1.8,
        "alpha": 0.55,
    },
    "dp_eps_3": {
        "label": "DP-SGD (ε ≈ 3)",
        "short_label": "DP-SGD (ε ≈ 3)",
        "color": COLOR_BLUE,
        "linestyle": "-.",
        "marker": "v",
        "linewidth": 1.8,
        "alpha": 0.80,
    },
    "dp_eps_1": {
        "label": "DP-SGD (ε ≈ 1)",
        "short_label": "DP-SGD (ε ≈ 1)",
        "color": COLOR_BLUE,
        "linestyle": ":",
        "marker": "D",
        "linewidth": 2.0,
        "alpha": 1.0,
    },
    "hybrid_min_dp3": {
        "label": "Hybryda: Min. + DP-SGD (ε ≈ 3)",
        "short_label": "Hybryda (Min. + ε ≈ 3)",
        "color": COLOR_BURGUNDY,
        "linestyle": (0, (5, 2, 1, 2)),
        "marker": "*",
        "linewidth": 2.1,
        "alpha": 1.0,
    },
}


def _fmt_pl(value: float, decimals: int = 3) -> str:
    """Format a floating-point number with a Polish decimal comma."""
    return f"{value:.{decimals}f}".replace(".", ",")


def _pl_tick_formatter(decimals: int = 2) -> mticker.FuncFormatter:
    """Return a Matplotlib tick formatter using Polish decimal commas."""
    return mticker.FuncFormatter(
        lambda val, _pos: f"{val:.{decimals}f}".replace(".", ",")
    )


def _configure_academic_style() -> None:
    """Configure Matplotlib global rcParams for minimalist thesis figures."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.8,
            "axes.edgecolor": COLOR_CHARCOAL,
            "axes.linewidth": 0.8,
            "xtick.color": COLOR_CHARCOAL,
            "ytick.color": COLOR_CHARCOAL,
            "text.color": COLOR_CHARCOAL,
            "grid.color": COLOR_GRID,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.9,
        }
    )


def _compute_smart_offsets(
    points: Dict[str, Tuple[float, float]],
    x_span: float,
    y_span: float,
) -> Dict[str, Tuple[float, float]]:
    """Assign clean annotation offsets (in points) avoiding label collisions."""
    names = list(points.keys())
    # Default candidate offsets in display points (dx, dy)
    candidate_offsets = [
        (10, 10),
        (-10, 12),
        (10, -16),
        (-10, -18),
        (14, 0),
        (-14, 0),
        (12, 22),
        (-12, -26),
    ]
    placed_norm: list[Tuple[float, float]] = []
    chosen: Dict[str, Tuple[float, float]] = {}

    # Sort by x ascending so placement is deterministic and tidy
    for name in sorted(names, key=lambda k: (points[k][0], points[k][1])):
        px, py = points[name]
        best_off = candidate_offsets[0]
        best_score = -1e9
        for dx, dy in candidate_offsets:
            # Approximate label anchor in normalized data units
            lx = px + (dx / 320.0) * max(x_span, 0.05)
            ly = py + (dy / 220.0) * max(y_span, 0.05)

            # Maximize minimum distance from all points and previously placed labels
            min_dist_pts = min(
                np.hypot(
                    (lx - ox) / max(x_span, 0.05),
                    (ly - oy) / max(y_span, 0.05),
                )
                for ox, oy in points.values()
            )
            min_dist_lbls = (
                min(
                    np.hypot(
                        (lx - ox) / max(x_span, 0.05),
                        (ly - oy) / max(y_span, 0.05),
                    )
                    for ox, oy in placed_norm
                )
                if placed_norm
                else 1.0
            )
            score = min(min_dist_pts, min_dist_lbls * 0.9)
            if score > best_score:
                best_score = score
                best_off = (dx, dy)

        chosen[name] = best_off
        placed_norm.append(
            (
                px + (best_off[0] / 320.0) * max(x_span, 0.05),
                py + (best_off[1] / 220.0) * max(y_span, 0.05),
            )
        )
    return chosen


def plot_tradeoff_ndcg_vs_mia(
    experiments: Dict[str, Any],
    figures_dir: Path,
) -> Tuple[Path, Path]:
    """Generate the NDCG@10 vs MIA_AUC privacy-utility trade-off figure."""
    _configure_academic_style()
    fig, ax = plt.subplots(figsize=(7.6, 5.2))

    # Connect baseline -> DP-SGD trajectory to visualize privacy-utility frontier
    dp_path = ["baseline", "dp_eps_8", "dp_eps_3", "dp_eps_1"]
    dp_x = [experiments[k]["MIA_AUC"] for k in dp_path if k in experiments]
    dp_y = [experiments[k]["NDCG@10"] for k in dp_path if k in experiments]
    if len(dp_x) >= 2:
        ax.plot(
            dp_x,
            dp_y,
            color=COLOR_BLUE,
            linestyle=":",
            linewidth=1.3,
            alpha=0.7,
            zorder=2,
            label="Ścieżka regulacji budżetu ε (DP-SGD)",
        )

    points: Dict[str, Tuple[float, float]] = {}
    for name, exp in experiments.items():
        style = VARIANT_STYLES[name]
        x_val = float(exp["MIA_AUC"])
        y_val = float(exp["NDCG@10"])
        points[name] = (x_val, y_val)

        marker_size = 135 if style["marker"] == "*" else 85
        eps = exp.get("epsilon")
        if name == "hybrid_min_dp3" and eps is not None:
            legend_lbl = f"Hybryda: Min. + DP-SGD (ε = {_fmt_pl(eps, 2)})"
        elif eps is not None:
            legend_lbl = f"DP-SGD (ε = {_fmt_pl(eps, 2)})"
        else:
            legend_lbl = style["label"]

        ax.scatter(
            x_val,
            y_val,
            s=marker_size,
            color=style["color"],
            marker=style["marker"],
            alpha=style["alpha"],
            edgecolors=COLOR_CHARCOAL,
            linewidths=0.7,
            zorder=4,
            label=legend_lbl,
        )

    # Vertical reference line at random-guessing MIA_AUC = 0.50
    ax.axvline(
        x=0.5,
        color=COLOR_SLATE,
        linestyle="--",
        linewidth=1.1,
        alpha=0.85,
        zorder=1,
    )

    xs = [p[0] for p in points.values()] + [0.5]
    ys = [p[1] for p in points.values()]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_pad = max(0.045, (x_max - x_min) * 0.14)
    y_pad = max(0.022, (y_max - y_min) * 0.22)

    ax.set_xlim(x_min - x_pad * 0.75, x_max + x_pad * 0.9)
    ax.set_ylim(max(0.0, y_min - y_pad * 1.45), y_max + y_pad * 1.05)

    ax.text(
        0.5 + 0.005,
        ax.get_ylim()[1] - (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.12,
        "Poziom losowy\n(AUC = 0,50)",
        fontsize=8.3,
        color=COLOR_SLATE,
        va="top",
        ha="left",
    )

    # Clean, non-overlapping deterministic annotation offsets (dx, dy in pts)
    preferred_offsets: Dict[str, Tuple[float, float, str]] = {
        "baseline": (-10, -24, "right"),
        "minimization": (10, -18, "left"),
        "dp_eps_8": (-6, 30, "center"),
        "dp_eps_3": (48, 6, "left"),
        "dp_eps_1": (28, -16, "left"),
        "hybrid_min_dp3": (-22, -40, "left"),
    }
    fallback_offsets = _compute_smart_offsets(
        points=points,
        x_span=ax.get_xlim()[1] - ax.get_xlim()[0],
        y_span=ax.get_ylim()[1] - ax.get_ylim()[0],
    )
    for name, (px, py) in points.items():
        style = VARIANT_STYLES[name]
        if name in preferred_offsets:
            dx, dy, ha = preferred_offsets[name]
        else:
            dx, dy = fallback_offsets[name]
            ha = "left" if dx >= 0 else "right"
        va = "bottom" if dy >= 0 else "top"
        ax.annotate(
            style["short_label"],
            xy=(px, py),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.6,
            color=COLOR_CHARCOAL,
            ha=ha,
            va=va,
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.85,
            },
            arrowprops={
                "arrowstyle": "-",
                "color": COLOR_SLATE,
                "lw": 0.65,
                "alpha": 0.75,
            },
        )

    ax.set_xlabel("Podatność na atak MIA – ROC-AUC (klasyfikator modeli cieni)")
    ax.set_ylabel("Jakość rekomendacji – NDCG@10")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(0.1))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.02))
    ax.xaxis.set_major_formatter(_pl_tick_formatter(1))
    ax.yaxis.set_major_formatter(_pl_tick_formatter(2))
    ax.set_title(
        "Kompromis prywatność–użyteczność: NDCG@10 względem MIA ROC-AUC",
        pad=12,
    )
    ax.grid(True, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="best",
        frameon=True,
        facecolor="white",
        edgecolor=COLOR_GRID,
        framealpha=0.95,
    )

    figures_dir.mkdir(parents=True, exist_ok=True)
    png_path = figures_dir / "tradeoff_ndcg_vs_mia.png"
    pdf_path = figures_dir / "tradeoff_ndcg_vs_mia.pdf"
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def plot_mia_roc_curves(
    experiments: Dict[str, Any],
    figures_dir: Path,
) -> Tuple[Path, Path]:
    """Generate side-by-side ROC comparison for loss-based and shadow MIA."""
    _configure_academic_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.0), sharey=True)

    panel_specs = [
        (
            axes[0],
            "loss_mia",
            "(a) Atak oparty na funkcji straty (Loss-based)",
        ),
        (
            axes[1],
            "shadow_mia",
            "(b) Atak klasyfikatorem modeli cieni (Shadow)",
        ),
    ]

    for ax, attack_key, panel_title in panel_specs:
        ax.plot(
            [0.0, 1.0],
            [0.0, 1.0],
            color="#9AA5B1",
            linestyle="--",
            linewidth=1.0,
            label="Klasyfikator losowy (AUC = 0,500)",
            zorder=1,
        )

        for name, exp in experiments.items():
            style = VARIANT_STYLES[name]
            mia_data = exp[attack_key]
            fpr = np.asarray(mia_data["fpr"], dtype=float)
            tpr = np.asarray(mia_data["tpr"], dtype=float)
            auc_val = float(mia_data["roc_auc"])

            eps = exp.get("epsilon")
            if name == "hybrid_min_dp3" and eps is not None:
                lbl = (
                    f"Hybryda (Min. + ε = {_fmt_pl(eps, 1)}) "
                    f"[AUC = {_fmt_pl(auc_val, 3)}]"
                )
            elif eps is not None:
                lbl = (
                    f"DP-SGD (ε = {_fmt_pl(eps, 1)}) "
                    f"[AUC = {_fmt_pl(auc_val, 3)}]"
                )
            else:
                lbl = f"{style['short_label']} [AUC = {_fmt_pl(auc_val, 3)}]"

            ax.plot(
                fpr,
                tpr,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=style["linewidth"],
                alpha=style["alpha"],
                label=lbl,
                zorder=3,
            )

        ax.set_title(panel_title, pad=10)
        ax.set_xlabel("Odsetek fałszywie pozytywnych (FPR)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.xaxis.set_major_formatter(_pl_tick_formatter(1))
        ax.yaxis.set_major_formatter(_pl_tick_formatter(1))
        ax.grid(True, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            loc="lower right",
            frameon=True,
            facecolor="white",
            edgecolor=COLOR_GRID,
            framealpha=0.95,
            fontsize=8.2,
        )

    axes[0].set_ylabel("Odsetek prawdziwie pozytywnych (TPR)")
    fig.suptitle(
        "Porównanie krzywych ROC ataków wnioskowania o przynależności (MIA)",
        fontsize=12.5,
        y=0.99,
    )

    figures_dir.mkdir(parents=True, exist_ok=True)
    png_path = figures_dir / "mia_roc_curves.png"
    pdf_path = figures_dir / "mia_roc_curves.pdf"
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def generate_all_plots(
    metrics_path: Path = Path("results/metrics.json"),
    figures_dir: Path = Path("results/figures"),
) -> None:
    """Load real experiment results from ``metrics.json`` and save all plots."""
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    experiments = payload["experiments"]
    plot_tradeoff_ndcg_vs_mia(experiments, figures_dir)
    plot_mia_roc_curves(experiments, figures_dir)


if __name__ == "__main__":
    generate_all_plots()
