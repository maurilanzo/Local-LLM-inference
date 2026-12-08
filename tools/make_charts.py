#!/usr/bin/env python3
"""Regenerate every chart in the repo from the CSV files next to it.   python3 tools/make_charts.py"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3, fixed order
MUTED, TEXT, TEXT2, GRID = "#b9c3cf", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False,
})


def rows(path):
    with open(ROOT / path, newline="") as f:
        return list(csv.DictReader(f))


def title(fig, text):
    fig.suptitle(text, x=0.015, ha="left", fontsize=12, fontweight="bold", color=TEXT)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(ROOT / path, dpi=160)
    plt.close(fig)
    print("wrote", path)


def qwen4_quality_vs_size():
    data = rows("llm/qwen4-35b-a3b/results/variants.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    styles = {"explored": (MUTED, "explored variants"), "published": (AQUA, "published file"),
              "delivered": (ORANGE, "delivered builds")}
    for role, (color, label) in styles.items():
        pts = [r for r in data if r["role"] == role]
        ax.scatter([int(r["part1_mib"]) / 1024 for r in pts], [float(r["kl_wiki"]) for r in pts],
                   s=70 if role != "explored" else 40, color=color, edgecolor="white", linewidth=2,
                   label=label, zorder=3)
    labels = {"published": "published", "fast_v3": "fast v3", "quality_qa": "quality",
              "iq1m_0-15": "IQ1_M on early layers", "q0": "late layers IQ3_XXS"}
    for r in data:
        if r["variant"] in labels:
            ax.annotate(labels[r["variant"]], (int(r["part1_mib"]) / 1024, float(r["kl_wiki"])),
                        xytext=(7, 4), textcoords="offset points", fontsize=9, color=TEXT)
    ax.set_xlim(9.1, 12.0)
    ax.axvline(10922 / 1024, color=TEXT2, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(10922 / 1024 + 0.03, 0.43, "Metal limit\n(all on GPU)", fontsize=8, color=TEXT2, va="top")
    ax.set_xlabel("model size, GiB (part 1, without the shared n-gram table)")
    ax.set_ylabel("KL divergence vs reference (lower is better)")
    title(fig, "Qwen4-35B-A3B: quality per GiB of every variant tried")
    ax.legend(loc="upper right")
    save(fig, "llm/qwen4-35b-a3b/results/quality_vs_size.png")


def qwen4_layer_sensitivity():
    data = rows("llm/qwen4-35b-a3b/results/layer_sensitivity.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    gains = [float(r["kl_gain_vs_base"]) for r in data]
    ax.bar([r["layers"] for r in data], gains, color=BLUE, width=0.62, zorder=3)
    ax.set_xlabel("layers whose experts go IQ2_XXS -> IQ3_XXS (+384 MiB each)")
    ax.set_ylabel("KL reduction")
    ax.grid(axis="x", visible=False)
    title(fig, "Qwen4: the last 16 layers are worth 3-6x more bits than the first 16")
    save(fig, "llm/qwen4-35b-a3b/results/layer_sensitivity.png")


def qwen4_speed_steps():
    data = rows("llm/qwen4-35b-a3b/results/speed_steps.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    names = [r["step"] for r in data][::-1]
    vals = [float(r["tok_s"]) for r in data][::-1]
    ax.barh(names, vals, color=BLUE, height=0.55, zorder=3)
    for y, v in enumerate(vals):
        ax.text(v + 0.3, y, f"{v:.1f}", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0, 37)
    ax.set_xlabel("generation speed, tokens/s (MacBook Air M4, 16 GB)")
    title(fig, "Qwen4 fast build: +22% from recipe and Metal kernels")
    ax.grid(axis="y", visible=False)
    save(fig, "llm/qwen4-35b-a3b/results/speed_steps.png")


def inkling_recipes():
    data = rows("llm/inkling-2-mini/results/recipes.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    styles = {"explored": (MUTED, "explored recipes"), "automatic": (AQUA, "llama.cpp automatic (--target-size)"),
              "delivered": (ORANGE, "delivered builds")}
    for role, (color, label) in styles.items():
        pts = [r for r in data if r["role"] == role]
        ax.scatter([float(r["gib"]) for r in pts], [float(r["kl_chat"]) for r in pts],
                   s=70 if role != "explored" else 40, color=color, edgecolor="white", linewidth=2,
                   label=label, zorder=3)
    labels = {"h1_final": "fast", "q1_quality": "quality", "t1_target976": "automatic",
              "f2_loopboth_a6": "ours, same size"}
    for r in data:
        if r["variant"] in labels:
            ax.annotate(labels[r["variant"]], (float(r["gib"]), float(r["kl_chat"])),
                        xytext=(7, 4), textcoords="offset points", fontsize=9, color=TEXT)
    ax.set_xlabel("model size, GiB")
    ax.set_ylabel("KL divergence vs Q8_0 on chat text")
    title(fig, "Inkling-2-Mini: hand-made recipes vs automatic type selection")
    ax.legend(loc="upper right")
    save(fig, "llm/inkling-2-mini/results/recipes.png")


def image_timings():
    data = [r for r in rows("image/image-editing/results/timings.csv") if r["measured"] == "yes"]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    names, vals, colors = [], [], []
    for r in data[::-1]:
        refs = f", {r['reference_images']} ref @ {r['ref_px']} px" if r["reference_images"] != "0" else ""
        names.append(f"{r['model'].split(' (')[0]}, {r['steps']} steps, {r['output_px']} px{refs}")
        vals.append(float(r["minutes"]))
        colors.append(ORANGE if r["model"].startswith("Krea") else BLUE)
    ax.barh(names, vals, color=colors, height=0.55, zorder=3)
    for y, v in enumerate(vals):
        ax.text(v + 0.3, y, f"{v:.0f} min", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0, 30)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ORANGE, label="Krea 2 Turbo"), Patch(color=BLUE, label="other models")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1.2, columnspacing=1.2)
    ax.set_xlabel("minutes per edited image (M4 GPU, MPS)")
    title(fig, "Image editing on a 16 GB MacBook Air")
    ax.grid(axis="y", visible=False)
    save(fig, "image/image-editing/results/timings.png")


if __name__ == "__main__":
    qwen4_quality_vs_size()
    qwen4_layer_sensitivity()
    qwen4_speed_steps()
    inkling_recipes()
    image_timings()
