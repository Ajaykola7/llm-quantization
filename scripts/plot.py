"""The figure in the README, from results/quantization.json.

    python3 scripts/plot.py        (after quantize.py)
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
FAMILIES = (("largest inputs first", "GPTQ, largest inputs first", "#f29900", "D", True), ("GPTQ", "GPTQ", "#d93025", "^", True),
            ("AWQ", "AWQ", "#1a73e8", "s", True), ("round to nearest", "Round to nearest", "#5f6368", "o", True),
            ("one scale per row", "Round to nearest, one scale per row", "#5f6368", "o", False),
            ("one scale per matrix", "Round to nearest, one scale per matrix", "#5f6368", "x", False))
LAYERS = {"attention.qkv": "attention:\nqueries, keys,\nvalues", "attention.out": "attention:\noutput", "ffn.gate": "feed-forward:\ninput",
          "ffn.down": "feed-forward:\noutput"}


def family(name):
    """Which series a weights-only row belongs to: grouped rows make lines, one scale per row or matrix stand alone."""
    for key, label, colour, marker, grouped in FAMILIES:
        if name.endswith(key):
            return label, colour, marker, grouped
    raise ValueError(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results/quantization.json")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/overview.png")
    arguments = parser.parse_args()
    results = json.loads(arguments.results.read_text())
    rows = results["rows"]
    weights = {n: r for n, r in rows.items() if "activations" not in n and "floats" not in n}
    both = {n: r for n, r in rows.items() if "activations" in n}
    figure, (size, acts, peaks) = plt.subplots(1, 3, figsize=(18.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.15, 0.8]}, constrained_layout=True)
    lines = {}
    for name, row in weights.items():
        lines.setdefault(family(name), []).append((row["bits_per_parameter"], row["kl"]))
    for (label, colour, marker, grouped), points in sorted(lines.items(), key=lambda item: not item[0][3]):
        points.sort()
        size.plot(*zip(*points), marker=marker, ls="-" if grouped and len(points) > 1 else "", color=colour, lw=1.6, ms=7, label=label,
                  markerfacecolor=colour if grouped or marker == "x" else "white", markeredgewidth=1.6)
    size.set_xscale("log", base=2)
    size.set_yscale("log")
    ticks = sorted({r["bits_per_parameter"] for n, r in weights.items() if "groups" in n}) + [8]
    size.set_xticks(ticks)
    size.set_xticklabels([f"{t:.2g}" for t in ticks])
    size.minorticks_off()
    size.set_xlabel("bits per parameter, counting scales and offsets (32 before quantization)")
    size.set_ylabel("divergence from the full model's predictions (nats per token)")
    size.set_title("Weights only: damage against size")
    size.legend(frameon=False, fontsize=9, title="groups of 128 weights (64 at 2 bits) unless named", title_fontsize=9)
    names = list(both)
    y = np.arange(len(names))
    values = [both[n]["kl"] for n in names]
    acts.barh(y, values, color=["#1a73e8" if "SmoothQuant" in n else "#188038" if "per token" in n else "#5f6368" for n in names])
    for i, n in enumerate(names):
        acts.text(values[i], i, f"  perplexity {both[n]['perplexity']:.2f}", va="center", fontsize=9)
    acts.set_yticks(y)
    acts.set_yticklabels([n.replace(" weights and activations, ", " weights and activations,\n").replace(" activations, scale", " activations,\nscale") for n in names], fontsize=8.5)
    acts.invert_yaxis()
    acts.set_xscale("log")
    acts.set_xlim(min(values) / 2, max(values) * 30)
    acts.set_xlabel(f"divergence from the full model (its perplexity: {rows['32-bit floats']['perplexity']:.2f})")
    acts.set_title("Quantizing the activations too")
    kinds = [k for k in LAYERS if k in results["outliers"]]
    peaks.bar(range(len(kinds)), [results["outliers"][k] for k in kinds], color="#9aa0a6")
    peaks.set_xticks(range(len(kinds)))
    peaks.set_xticklabels([LAYERS[k] for k in kinds], fontsize=8)
    peaks.set_ylabel("largest input channel / typical input channel")
    peaks.set_title("Why one scale per tensor fails")
    for axis in (size, acts, peaks):
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=125, metadata={"Software": None})


if __name__ == "__main__":
    main()
