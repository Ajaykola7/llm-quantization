"""Quantize the trained model every way in the README and score each result.

    python3 quantize.py            (after train.py; about 10 minutes on a laptop CPU)

Calibration uses 128 windows of 256 tokens from the training stories; scoring uses 400 windows (102,400 tokens) of
the validation stories, which neither training nor calibration saw. Writes results/quantization.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import time

import numpy as np
import torch

from quant import apply, data
from quant.methods import Scheme
from quant.model import load

ROOT = pathlib.Path(__file__).resolve().parent
EIGHT = Scheme(8, symmetric=True)
ROWS = [
    ("32-bit floats", None, None, {}),
    ("16-bit floats (bfloat16)", "bf16", None, {}),
    ("8-bit, one scale per matrix", "rtn", Scheme(8, symmetric=True, per_tensor=True), {}),
    ("8-bit, one scale per row", "rtn", EIGHT, {}),
    ("4-bit, one scale per row", "rtn", Scheme(4), {}),
    ("4-bit, groups of 128, round to nearest", "rtn", Scheme(4, 128), {}),
    ("4-bit, groups of 128, AWQ", "awq", Scheme(4, 128), {}),
    ("4-bit, groups of 128, GPTQ", "gptq", Scheme(4, 128), {}),
    ("3-bit, groups of 128, round to nearest", "rtn", Scheme(3, 128), {}),
    ("3-bit, groups of 128, AWQ", "awq", Scheme(3, 128), {}),
    ("3-bit, groups of 128, GPTQ", "gptq", Scheme(3, 128), {}),
    ("3-bit, groups of 128, GPTQ, largest inputs first", "gptq", Scheme(3, 128), {"act_order": True}),
    ("2-bit, groups of 64, round to nearest", "rtn", Scheme(2, 64), {}),
    ("2-bit, groups of 64, GPTQ", "gptq", Scheme(2, 64), {}),
    ("8-bit weights and activations, one scale per tensor", "rtn", EIGHT, {"activation_bits": 8}),
    ("8-bit weights and activations, SmoothQuant", "smooth", EIGHT, {"activation_bits": 8}),
    ("8-bit weights and activations, scale per token", "rtn", EIGHT, {"activation_bits": 8, "activation": "dynamic"}),
    ("8-bit weights, 4-bit activations, scale per token", "rtn", EIGHT, {"activation_bits": 4, "activation": "dynamic"}),
]


def windows(tokens, count, context, start=0, rng=None):
    if rng is None:
        begins = start + np.arange(count) * context
    else:
        begins = rng.integers(0, len(tokens) - context - 1, count)
    return torch.from_numpy(np.stack([tokens[b:b + context + 1].astype(np.int64) for b in begins]))


def weight_bits(model, scheme):
    """Average bits per parameter over the whole model, counting scales, zero points, the 8-bit embedding and norms."""
    total = bits = 0
    for name, p in model.named_parameters():
        n = p.numel()
        if name == "embed.weight":
            bits += n * EIGHT.bits_per_weight(p.shape)
        elif p.dim() == 2:
            bits += n * scheme.bits_per_weight(p.shape)
        else:
            bits += n * 16
        total += n
    return bits / total


def outliers(model, calibration):
    """How much larger the largest input channel is than the typical one, for each kind of linear layer."""
    out = {}
    for k in range(len(model.blocks)):
        inputs = apply.collect(model, calibration, apply._named(model, k))
        for name, x in inputs.items():
            peak = x.abs().amax(0)
            out.setdefault(name.split(".", 2)[2], []).append(float(peak.max() / peak.median()))
    return {k: float(np.mean(v)) for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=pathlib.Path, default=data.DATA)
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args()
    torch.manual_seed(0)
    _, folder = data.prepare(arguments.data)
    reference = load(ROOT / "weights/model.pt")[0]
    context = reference.config.context
    calibration = windows(data.tokens(folder, "train"), 128, context, rng=np.random.default_rng(0))[:, :-1]
    valid = windows(data.tokens(folder, "valid"), 400, context)
    results = {"parameters": sum(p.numel() for p in reference.parameters()), "outliers": outliers(reference, calibration), "rows": {}}
    print("largest input channel / median:", {k: round(v, 1) for k, v in results["outliers"].items()}, flush=True)
    for name, method, scheme, options in ROWS:
        begin = time.time()
        if method is None:
            model, bits = copy.deepcopy(reference), 32.0
        elif method == "bf16":
            model, bits = copy.deepcopy(reference).bfloat16().float(), 16.0
        else:
            model, chosen = apply.quantize(reference, method, scheme, calibration, **options)
            apply.quantize_embedding(model)
            bits = weight_bits(reference, scheme)
        seconds = time.time() - begin
        row = {"bits_per_parameter": bits, "seconds": seconds, **apply.score(model, reference, valid, arguments.device)}
        if method not in (None, "bf16"):
            row["file_megabytes"] = apply.stored_bytes(model) / 1e6
        if method == "awq":
            row["alpha"] = float(np.mean(list(chosen.values())))
        results["rows"][name] = row
        print(f"{name}: {bits:.2f} bits, perplexity {row['perplexity']:.3f}, KL {row['kl']:.4f}, agreement {100 * row['agreement']:.1f}%, "
              f"{seconds:.0f} s" + (f", {row['file_megabytes']:.1f} MB" if "file_megabytes" in row else ""), flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/quantization.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
