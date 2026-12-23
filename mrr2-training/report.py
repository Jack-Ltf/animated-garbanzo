"""Rebuild Figure 3 and Table 2 from the files of a single run."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator
import numpy as np


MODELS = ("WTC-MobResNet", "ResNet", "ShuffleNet")
TITLE = "Performance comparison of WTC-MobResNet, ResNet, and ShuffleNet."
NOTE = "Latency is the mean inference time per batch of 512 windows (FP32)."
STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9, "figure.facecolor": "white", "axes.facecolor": "white",
    "pdf.fonttype": 42, "axes.linewidth": .6, "axes.edgecolor": "#495158",
    "axes.formatter.useoffset": False, "legend.framealpha": .94,
}
PANELS = (
    ("BCE Loss (log scale)", (("train_bce", "Train Loss", "#15769b"), ("val_bce", "Val Loss", "#d63838"))),
    ("Accuracy", (("train_acc", "Train ACC", "#15769b"), ("val_acc", "Val ACC", "#d63838"))),
    ("Score", (("val_pod", "Val POD", "#348653"), ("val_far", "Val FAR", "#d67f08"))),
    ("CSI", (("val_csi", "Val CSI", "#9351aa"),)),
)
# Metric, key, display precision, larger-is-better
ROWS = (
    ("CSI", "csi", 4, True), ("POD", "pod", 4, True), ("FAR", "far", 4, False),
    ("Parameters (M)", "parameters", 3, False), ("Latency (ms)", "latency_ms", 3, False),
)


def smooth_display(values):
    """Symmetric 15-point Gaussian, sigma=3, replicate endpoints of each valid span."""
    values = np.asarray(values, dtype=float)
    result = np.full(values.shape, np.nan)
    kernel = np.exp(-.5 * (np.arange(-7, 8) / 3.) ** 2)
    kernel /= kernel.sum()
    valid = np.isfinite(values)
    changes = np.diff(np.r_[False, valid, False].astype(int))
    for start, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
        padded = np.pad(values[start:end], 7, mode="edge")
        result[start:end] = np.convolve(padded, kernel, mode="valid")
    return result


def _number(value):
    if value is None or str(value).strip().lower() in {"", "none", "null", "na", "nan"}:
        return math.nan
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Infinite value in input record")
    return value


def read_history(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path}: empty history")
    epochs = [int(row["epoch"]) for row in rows]
    if epochs != list(range(1, len(rows) + 1)) or len(rows) > 120:
        raise ValueError(f"{path}: expected consecutive epochs from 1 to at most 120")
    series = {key: np.array([_number(row[key]) for row in rows])
              for _, curves in PANELS for key, _, _ in curves}
    return np.asarray(epochs), series


def _save_pair(fig, stem):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(stem.with_suffix(suffix), dpi=600, facecolor="white")


def plot_history(history_path, figure_stem):
    """Only reads the CSV. No model, device or test output is required."""
    epochs, series = read_history(history_path)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(7.05, 4.55))
        try:
            fig.subplots_adjust(left=.105, right=.98, bottom=.16, top=.97, hspace=.87, wspace=.35)
            for i, (axis, (ylabel, curves)) in enumerate(zip(axes.flat, PANELS)):
                axis.set(xlabel="Epoch", ylabel=ylabel, xlim=(0, 120), xticks=np.arange(0, 121, 20))
                axis.set_axisbelow(True)
                axis.grid(True, color="#dadfe3", linewidth=.5)
                if i == 0:
                    axis.set_yscale("log")
                    axis.yaxis.set_major_locator(LogLocator(base=10, subs=(1., 2., 5.)))
                    axis.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3g}"))
                raw_for_scale = []
                zero_loss = False
                for key, label, color in curves:
                    raw = series[key]
                    if i == 0 and np.any(raw < 0):
                        raise ValueError(f"{history_path}: negative BCE in {key}")
                    raw_for_scale.extend(raw[np.isfinite(raw) & ((raw > 0) if i == 0 else True)])
                    if i == 0 and np.any(raw == 0):
                        zero_loss = True
                    smoothed = smooth_display(raw)
                    if i == 0:
                        smoothed[smoothed <= 0] = np.nan
                    axis.plot(epochs, smoothed, color=color, label=label, lw=1.25,
                              marker="." if len(epochs) == 1 else None)
                if raw_for_scale:
                    # Include unsmoothed extremes when setting limits, even for narrow spikes.
                    axis.update_datalim([(epochs[0], min(raw_for_scale)), (epochs[-1], max(raw_for_scale))])
                    axis.autoscale_view(scalex=False)
                if zero_loss or not raw_for_scale:
                    note = "Zero BCE cannot appear on a log axis." if zero_loss else "No defined values"
                    axis.text(.02, .04, note, fontsize=7, transform=axis.transAxes)
                axis.legend(loc="best", fontsize=7.5, borderpad=.32, fancybox=False)
                axis.text(.5, -.40, f"({chr(97+i)})", transform=axis.transAxes,
                          ha="center", va="top", fontsize=9)
            _save_pair(fig, figure_stem)
        finally:
            plt.close(fig)


def format_rows(results):
    """Return displayed text and the indices of all optima at that precision."""
    display = []
    for metric, key, precision, higher in ROWS:
        values = [_number(results[name][key]) for name in MODELS]
        if key == "parameters":
            values = [v / 1_000_000 for v in values]
        cells = [format(value, f".{precision}f") if math.isfinite(value) else "NA"
                 for value in values]
        eligible = [float(value) for value in cells if value != "NA"]
        best = set()
        if eligible:
            optimum = (max if higher else min)(eligible)
            best = {i for i, value in enumerate(cells) if value != "NA" and float(value) == optimum}
        display.append((metric, cells, best))
    return display


def write_tables(run_dir, results):
    run_dir = Path(run_dir)
    display = format_rows(results)
    with (run_dir / "Table2.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Metric", *MODELS])
        writer.writerows([label, *cells] for label, cells, _ in display)
    keys = ["tp", "fp", "tn", "fn", "acc", "csi", "pod", "far", "parameters", "latency_ms"]
    with (run_dir / "Table2_raw.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", *keys])
        for name in MODELS:
            writer.writerow([name, *["NA" if not math.isfinite(_number(results[name][key]))
                                     else results[name][key] for key in keys]])

    lines = [r"% Requires \usepackage{booktabs,graphicx}",
             r"\begin{table}[tb]", r"\centering", rf"\caption{{{TITLE}}}",
             r"\label{tab:mrr2-models}", r"\resizebox{\columnwidth}{!}{%",
             r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"Metric & \shortstack{WTC-\\MobResNet} & ResNet & ShuffleNet \\", r"\midrule"]
    for label, cells, best in display:
        values = [rf"\textbf{{{cell}}}" if i in best else cell for i, cell in enumerate(cells)]
        lines.append(" & ".join([label, *values]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\par\smallskip",
                  r"\parbox{\columnwidth}{\footnotesize " + NOTE +
                  " NA denotes an undefined metric (zero denominator).}", r"\end{table}"])
    (run_dir / "Table2.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with plt.rc_context(STYLE):
        fig, axis = plt.subplots(figsize=(3.55, 2.24))
        try:
            fig.subplots_adjust(left=.025, right=.975, top=.98, bottom=.025)
            axis.set(xlim=(0, 1), ylim=(0, 1))
            axis.axis("off")
            axis.text(0, .99, "Table 2.  Performance comparison of WTC-MobResNet,\n"
                      "ResNet, and ShuffleNet.", va="top", fontsize=8.2)
            axis.hlines([.80, .628, .227], 0, 1, colors="black", linewidths=[.8, .45, .8])
            positions = (0., .44, .69, .89)
            for j, label in enumerate(("Metric", "WTC-\nMobResNet", "ResNet", "ShuffleNet")):
                axis.text(positions[j], .712, label, ha="left" if j == 0 else "center",
                          va="center", fontsize=8)
            for k, (label, cells, best) in enumerate(display):
                y = .586 - k * .078
                axis.text(0., y, label, va="center", fontsize=7.9)
                for j, value in enumerate(cells):
                    axis.text(positions[j + 1], y, value, va="center", ha="center", fontsize=7.9,
                              weight="bold" if j in best else "normal")
            axis.text(0, .186, "Latency is the mean inference time per batch of 512 windows\n"
                      "(FP32). NA denotes an undefined metric (zero denominator).",
                      va="top", fontsize=7.1)
            _save_pair(fig, run_dir / "Table2")
        finally:
            plt.close(fig)


def report(run_dir):
    """Export three figures and the single-column table from completed evaluations."""
    run_dir = Path(run_dir)
    results = {name: json.loads((run_dir / name / "test.json").read_text(encoding="utf-8"))
               for name in MODELS}
    for name in MODELS:
        stem = "Figure3" if name == MODELS[0] else f"Figure3_{name}"
        plot_history(run_dir / name / "history.csv", run_dir / stem)
    write_tables(run_dir, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path, help="path to one model's history.csv")
    parser.add_argument("--figure", required=True, type=Path, help="output stem for .pdf and .png")
    args = parser.parse_args()
    plot_history(args.history, args.figure)
