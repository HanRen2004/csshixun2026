"""从四张最终实验表的结构化 CSV 生成可复现的汇报图。"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd


MODULE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = MODULE_ROOT / "docs" / "final_experiment_table" / "data"
DEFAULT_OUTPUT_DIR = MODULE_ROOT / "docs" / "final_experiment_table" / "figures"

METHOD_ORDER = [
    "Direct",
    "Reflexion Repair",
    "Best-of-N",
    "adaptive",
    "Self-Consistency-3",
    "Tree of Thoughts",
    "STAR-CG v1",
    "STAR-CG v2",
    "STAR-CG v2.1",
]

METHOD_MARKERS = {
    "Direct": "o",
    "Reflexion Repair": "s",
    "Best-of-N": "^",
    "adaptive": "D",
    "Self-Consistency-3": "P",
    "Tree of Thoughts": "X",
    "STAR-CG v1": "v",
    "STAR-CG v2": "h",
    "STAR-CG v2.1": "*",
}

FAMILY_COLORS = {
    "Direct": "#5F6368",
    "Repair": "#2A6FBB",
    "Search": "#D97706",
    "Adaptive": "#2A9D6F",
    "STAR-CG": "#C23B4A",
}

ANNOTATION_OFFSETS = {
    ("MBPP-full-257", "Best-of-N"): (5, -12),
    ("MBPP-full-257", "Self-Consistency-3"): (5, 5),
    ("MBPP-full-257", "STAR-CG v1"): (5, -3),
    ("HumanEval+100", "Best-of-N"): (5, -13),
    ("HumanEval+100", "Self-Consistency-3"): (5, 8),
    ("HumanEval+100", "Tree of Thoughts"): (-8, 6),
}

CATEGORY_COLORS = {
    "Analysis and routing": "#2A6FBB",
    "Selection and safety": "#C23B4A",
    "Candidate generation": "#2A9D6F",
    "Prompt guidance": "#D69E2E",
}

RADAR_METHOD_COLORS = {
    "Direct": "#5F6368",
    "Tree of Thoughts": "#D97706",
    "STAR-CG v1": "#2A6FBB",
    "STAR-CG v2": "#2A9D6F",
    "STAR-CG v2.1": "#C23B4A",
}


def configure_style() -> None:
    """选择可用中文字体并统一论文/汇报图的基础样式。"""
    available = {item.name for item in font_manager.fontManager.ttflist}
    preferred = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial"]
    font = next((name for name in preferred if name in available), "DejaVu Sans")
    plt.rcParams.update(
        {
            "font.family": font,
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFAFA",
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    """同时保存 300 DPI PNG 与矢量 PDF，并释放 Matplotlib 对象。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def pareto_frontier(frame: pd.DataFrame) -> pd.DataFrame:
    """Return points that are not dominated on lower tokens and higher Pass@1."""
    frontier: list[pd.Series] = []
    for _, candidate in frame.sort_values("tokens").iterrows():
        dominated = any(
            other["tokens"] <= candidate["tokens"]
            and other["pass_at_1"] >= candidate["pass_at_1"]
            and (
                other["tokens"] < candidate["tokens"]
                or other["pass_at_1"] > candidate["pass_at_1"]
            )
            for _, other in frame.iterrows()
        )
        if not dominated:
            frontier.append(candidate)
    return pd.DataFrame(frontier).sort_values("tokens")


def plot_iid_pareto(data_dir: Path, output_dir: Path) -> None:
    """绘制 IID Pass@1、Token 和耗时三变量 Pareto 散点图。"""
    frame = pd.read_csv(data_dir / "iid.csv")
    datasets = ["MBPP-full-257", "HumanEval+100"]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.5), sharey=False)

    for ax, dataset in zip(axes, datasets, strict=True):
        subset = frame[frame["dataset"] == dataset].copy()
        # 气泡面积编码耗时；平方根缩放避免最慢方法完全遮挡其他点。
        min_elapsed = subset["elapsed_seconds"].min()
        bubble_sizes = 85 + 230 * np.sqrt(subset["elapsed_seconds"] / min_elapsed - 1)

        for (_, row), size in zip(subset.iterrows(), bubble_sizes, strict=True):
            ax.scatter(
                row["tokens"],
                row["pass_at_1"],
                s=size,
                marker=METHOD_MARKERS[row["method"]],
                color=FAMILY_COLORS[row["family"]],
                edgecolor="white",
                linewidth=0.9,
                alpha=0.92,
                zorder=3,
            )
            offset = ANNOTATION_OFFSETS.get((dataset, row["method"]), (5, 5))
            if row["method"] == "Tree of Thoughts":
                offset = (-8, 6)
            ax.annotate(
                row["method"],
                (row["tokens"], row["pass_at_1"]),
                xytext=offset,
                textcoords="offset points",
                fontsize=7.5,
                ha="right" if offset[0] < 0 else "left",
            )

        # 虚线只连接“更少 Token 且更高 Pass@1”意义下的非支配点。
        frontier = pareto_frontier(subset)
        ax.plot(
            frontier["tokens"],
            frontier["pass_at_1"],
            color="#1B4332",
            linestyle="--",
            linewidth=1.6,
            marker="o",
            markersize=3,
            label="Pareto frontier",
            zorder=2,
        )
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: f"{value / 1000:.0f}k"))
        ax.grid(True, which="major", color="#D9D9D9", linewidth=0.7, alpha=0.8)
        ax.set_title(dataset)
        ax.set_xlabel("Total generated tokens (log scale)")
        ax.set_ylabel("Pass@1 (%)")
        ax.legend(loc="lower right", frameon=False)

    fig.suptitle("IID Quality-Cost Pareto Comparison", fontsize=16, fontweight="bold", y=1.02)
    fig.text(
        0.5,
        -0.02,
        "Bubble size represents elapsed time; upper-left indicates better quality-cost efficiency.",
        ha="center",
        fontsize=9,
        color="#4A4A4A",
    )
    fig.tight_layout()
    save_figure(fig, output_dir, "iid_quality_cost_pareto")


def plot_model_method_heatmap(data_dir: Path, output_dir: Path) -> None:
    """绘制模型—方法 Pass@1 热力图，并标注相对 Direct 的绝对增益。"""
    frame = pd.read_csv(data_dir / "model_method.csv").set_index("method")
    frame = frame.loc[METHOD_ORDER]
    direct = frame.loc["Direct"]
    # 每列独立减去该模型的 Direct，防止把模型训练收益误计为推理收益。
    gains = frame.subtract(direct, axis="columns")
    values = frame.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(13.2, 7.2))
    image = ax.imshow(values, cmap="RdYlGn", aspect="auto", vmin=0, vmax=55)
    ax.set_xticks(np.arange(frame.shape[1]), labels=frame.columns)
    ax.set_yticks(np.arange(frame.shape[0]), labels=frame.index)
    ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False, length=0)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="left", rotation_mode="anchor")

    for row in range(frame.shape[0]):
        for col in range(frame.shape[1]):
            value = values[row, col]
            gain = gains.iloc[row, col]
            gain_text = "baseline" if row == 0 else f"+{gain:.2f}"
            color = "white" if value < 12 or value > 48 else "#202020"
            weight = "bold" if row == frame.shape[0] - 1 else "normal"
            ax.text(
                col,
                row,
                f"{value:.2f}\n{gain_text}",
                ha="center",
                va="center",
                fontsize=7.4,
                color=color,
                fontweight=weight,
            )

    ax.set_title("Model-Method Pass@1 Heatmap", pad=44, fontsize=16)
    ax.set_xlabel("Model checkpoint", labelpad=14)
    ax.set_ylabel("Inference method")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.025)
    colorbar.set_label("Pass@1 (%)")
    fig.text(
        0.5,
        0.015,
        "Cell format: Pass@1 and absolute gain over Direct on the same model.",
        ha="center",
        fontsize=9,
        color="#4A4A4A",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    save_figure(fig, output_dir, "model_method_pass_at_1_heatmap")


def plot_ablation_contribution(data_dir: Path, output_dir: Path) -> None:
    """组合展示组件移除后的 Pass@1 降幅与 Regression 风险。"""
    frame = pd.read_csv(data_dir / "ablation.csv")
    frame["pass_drop"] = -frame["delta_pass_at_1"]
    frame = frame.sort_values("pass_drop", ascending=True)
    colors = [CATEGORY_COLORS[value] for value in frame["category"]]

    fig, ax = plt.subplots(figsize=(11.6, 6.8))
    bars = ax.barh(frame["mode"], frame["pass_drop"], color=colors, height=0.66)
    ax.set_xlabel("Pass@1 drop after removing component (percentage points)")
    ax.set_ylabel("Ablation setting")
    ax.set_xlim(0, max(frame["pass_drop"]) * 1.16)
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.7, alpha=0.8)
    ax.set_title("Ablation Contribution and Regression Risk", fontsize=16, pad=14)

    for bar, value in zip(bars, frame["pass_drop"], strict=True):
        ax.text(
            bar.get_width() + 0.09,
            bar.get_y() + bar.get_height() / 2,
            f"-{value:.2f}",
            va="center",
            fontsize=8.5,
            color="#303030",
        )

    # 第二横轴只编码非零回退次数，与左轴的质量贡献保持不同量纲。
    risk_ax = ax.twiny()
    nonzero_risk = frame[frame["regression"] > 0]
    risk_ax.scatter(
        nonzero_risk["regression"],
        nonzero_risk.index.map(lambda index: frame.index.get_loc(index)),
        marker="D",
        s=48,
        color="#7B2CBF",
        edgecolor="white",
        linewidth=0.8,
        label="Regression count (>0)",
        zorder=4,
    )
    risk_ax.set_xlim(-0.35, max(frame["regression"].max(), 1) + 0.8)
    risk_ax.set_xlabel("Regression count", color="#7B2CBF", labelpad=9)
    risk_ax.tick_params(axis="x", colors="#7B2CBF")
    risk_ax.spines["top"].set_visible(True)
    risk_ax.spines["top"].set_color("#7B2CBF")

    category_handles = [
        plt.Rectangle((0, 0), 1, 1, color=color, label=label)
        for label, color in CATEGORY_COLORS.items()
    ]
    risk_handle = plt.Line2D(
        [0], [0], marker="D", color="none", markerfacecolor="#7B2CBF",
        markeredgecolor="white", markersize=7, label="Regression count (>0)"
    )
    ax.legend(
        handles=category_handles + [risk_handle],
        loc="lower right",
        frameon=False,
        ncol=2,
    )
    fig.text(
        0.5,
        0.015,
        "Longer bars indicate larger quality contribution; purple diamonds mark nonzero safety regressions.",
        ha="center",
        fontsize=9,
        color="#4A4A4A",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_figure(fig, output_dir, "ablation_contribution_regression")


def plot_effect_cost_radar(data_dir: Path, output_dir: Path) -> None:
    """绘制代表性方法的质量、Token 效率和时间效率归一化雷达图。"""
    frame = pd.read_csv(data_dir / "iid.csv")
    methods = ["Direct", "Tree of Thoughts", "STAR-CG v1", "STAR-CG v2", "STAR-CG v2.1"]
    subset = frame[
        (frame["dataset"] == "MBPP-full-257") & frame["method"].isin(methods)
    ].set_index("method").loc[methods]

    scores = pd.DataFrame(index=methods)
    quality_metrics = {
        "Pass@1": "pass_at_1",
        "Avg Test Pass": "avg_test_pass",
        "Syntax Pass": "syntax_pass",
    }
    # 质量使用“当前值/最大值”，成本使用“最小值/当前值”，统一为越高越好。
    for label, column in quality_metrics.items():
        scores[label] = subset[column] / subset[column].max() * 100
    scores["Token efficiency"] = subset["tokens"].min() / subset["tokens"] * 100
    scores["Time efficiency"] = subset["elapsed_seconds"].min() / subset["elapsed_seconds"] * 100
    # 保存归一化中间值，确保报告中的雷达面积能够被独立复核。
    scores.to_csv(data_dir / "radar_normalized_scores.csv", encoding="utf-8-sig", float_format="%.4f")

    labels = list(scores.columns)
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    closed_angles = np.concatenate([angles, [angles[0]]])

    fig, ax = plt.subplots(figsize=(10.8, 8.2), subplot_kw={"projection": "polar"})
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles, labels=labels)
    ax.tick_params(axis="x", pad=13, labelsize=10)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], color="#666666", fontsize=8)
    ax.set_rlabel_position(18)
    ax.grid(color="#CFCFCF", linewidth=0.8, alpha=0.85)
    ax.spines["polar"].set_color("#BDBDBD")

    for method in methods:
        values = scores.loc[method].to_numpy(dtype=float)
        closed_values = np.concatenate([values, [values[0]]])
        color = RADAR_METHOD_COLORS[method]
        linewidth = 2.5 if method == "STAR-CG v2.1" else 1.8
        marker = "*" if method == "STAR-CG v2.1" else "o"
        markersize = 8 if method == "STAR-CG v2.1" else 4.5
        ax.plot(
            closed_angles,
            closed_values,
            color=color,
            linewidth=linewidth,
            marker=marker,
            markersize=markersize,
            label=method,
            zorder=3,
        )
        ax.fill(
            closed_angles,
            closed_values,
            color=color,
            alpha=0.10 if method == "STAR-CG v2.1" else 0.025,
            zorder=2,
        )

    ax.set_title(
        "MBPP-full-257 Effectiveness-Efficiency Profile",
        fontsize=16,
        fontweight="bold",
        pad=28,
    )
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.13, 0.52),
        frameon=False,
        title="Method",
        title_fontsize=9,
    )
    fig.text(
        0.5,
        0.035,
        "Quality score = metric / best metric x 100; efficiency score = minimum cost / method cost x 100.",
        ha="center",
        fontsize=9,
        color="#4A4A4A",
    )
    fig.text(
        0.5,
        0.012,
        "All dimensions are relative scores where 100 is best; radar area is descriptive rather than a primary metric.",
        ha="center",
        fontsize=8.5,
        color="#666666",
    )
    fig.tight_layout(rect=(0.02, 0.075, 0.88, 0.98))
    save_figure(fig, output_dir, "mbpp_effect_cost_radar")


def parse_args() -> argparse.Namespace:
    """解析结构化数据目录与图片输出目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    """使用统一样式依次生成四类图的 PNG/PDF 文件。"""
    args = parse_args()
    configure_style()
    plot_iid_pareto(args.data_dir, args.output_dir)
    plot_model_method_heatmap(args.data_dir, args.output_dir)
    plot_ablation_contribution(args.data_dir, args.output_dir)
    plot_effect_cost_radar(args.data_dir, args.output_dir)
    print(f"Generated eight figure files in {args.output_dir}")


if __name__ == "__main__":
    main()
