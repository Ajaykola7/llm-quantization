"""Weight quantization: round to nearest, GPTQ and AWQ; activation quantization with and without SmoothQuant.

A weight matrix W has shape (outputs, inputs). Each row is cut into groups of `group` inputs (or kept whole, group=None)
and every group gets its own scale, a 16-bit float, and zero point. Scales are rounded to 16 bits before any weight is
rounded, so what is computed here is exactly what a stored model holds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Scheme:
    bits: int
    group: int | None = None         # inputs per scale; None for one scale per output row
    symmetric: bool = False          # symmetric grids have no zero point
    per_tensor: bool = False         # one scale for the whole matrix

    @property
    def levels(self):
        return 2 ** self.bits

    def bits_per_weight(self, shape):
        """Including the scales (16 bits) and zero points (`bits` bits) that the weights need."""
        rows, columns = shape
        grids = 1 if self.per_tensor else rows * (columns // self.group if self.group else 1)
        return self.bits + grids * (16 + (0 if self.symmetric else self.bits)) / (rows * columns)


def grid(w, scheme):
    """(scale, zero), each (rows, groups): the grid w is rounded onto."""
    w = w.double()
    rows, columns = w.shape
    parts = w.reshape(rows, -1, scheme.group) if scheme.group else w.reshape(rows, 1, columns)
    if scheme.per_tensor:
        parts = w.reshape(1, 1, -1)
    if scheme.symmetric:
        top = parts.abs().amax(-1)
        scale, zero = (top / (scheme.levels // 2 - 1)).clamp(min=1e-6).half().double(), torch.zeros_like(top)
    else:
        low, high = parts.amin(-1).clamp(max=0), parts.amax(-1).clamp(min=0)
        scale = ((high - low) / (scheme.levels - 1)).clamp(min=1e-6).half().double()
        zero = torch.round(-low / scale)
    if scheme.per_tensor:
        scale, zero = scale.expand(rows, 1), zero.expand(rows, 1)
    return scale, zero


def _spread(x, columns, group):
    """(rows, groups) to (rows, columns): every column gets its group's value."""
    return x.repeat_interleave(group, 1) if group else x.expand(-1, columns)


def codes(w, scale, zero, scheme):
    columns = w.shape[1]
    group = scheme.group if (scheme.group and not scheme.per_tensor) else None
    s, z = _spread(scale, columns, group), _spread(zero, columns, group)
    if scheme.symmetric:
        top = scheme.levels // 2 - 1
        return torch.clamp(torch.round(w.double() / s), -top, top)
    return torch.clamp(torch.round(w.double() / s) + z, 0, scheme.levels - 1)


def dequantize(q, scale, zero, scheme):
    columns = q.shape[1]
    group = scheme.group if (scheme.group and not scheme.per_tensor) else None
    s, z = _spread(scale, columns, group), _spread(zero, columns, group)
    return (q - z) * s


def round_to_nearest(w, scheme):
    scale, zero = grid(w, scheme)
    return dequantize(codes(w, scale, zero, scheme), scale, zero, scheme).to(w.dtype)


def gptq(w, hessian, scheme, damp=0.01, block=128, act_order=False):
    """GPTQ (Frantar et al., 2023): quantize one input column at a time, and push each column's rounding error onto
    the columns not yet quantized, in the way that least increases the error of the layer's output on the calibration
    inputs, whose second moment is `hessian` (inputs x inputs). The grids are fixed from the original weights first.
    act_order quantizes the columns with the largest inputs first."""
    W = w.double().clone()
    H = hessian.double().clone()
    n = W.shape[1]
    scale, zero = grid(W, scheme)
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    order = torch.argsort(torch.diag(H), descending=True) if act_order else torch.arange(n)
    W, H = W[:, order], H[order][:, order]
    H += damp * torch.mean(torch.diag(H)) * torch.eye(n, dtype=H.dtype)
    inverse = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    group = scheme.group if (scheme.group and not scheme.per_tensor) else None
    column_scale = _spread(scale, n, group)[:, order]
    column_zero = _spread(zero, n, group)[:, order]
    top = scheme.levels // 2 - 1
    Q = torch.zeros_like(W)
    for a in range(0, n, block):
        b = min(a + block, n)
        part, errors, Hp = W[:, a:b].clone(), torch.zeros_like(W[:, a:b]), inverse[a:b, a:b]
        for i in range(b - a):
            s, z = column_scale[:, a + i], column_zero[:, a + i]
            if scheme.symmetric:
                q = torch.clamp(torch.round(part[:, i] / s), -top, top) * s
            else:
                q = (torch.clamp(torch.round(part[:, i] / s) + z, 0, scheme.levels - 1) - z) * s
            Q[:, a + i] = q
            error = (part[:, i] - q) / Hp[i, i]
            part[:, i:] -= error[:, None] * Hp[i, i:][None, :]
            errors[:, i] = error
        W[:, b:] -= errors @ inverse[a:b, b:]
    return Q[:, torch.argsort(order)].to(w.dtype)


def awq(w, inputs, scheme, steps=20):
    """AWQ (Lin et al., 2024): scale input channel j of the weights up by s_j = mean|x_j|^alpha before rounding (and its
    input down by the same), so that the weights that meet large inputs are rounded more finely. alpha is chosen from
    0 (plain rounding) to 1 by the error of the layer's output on calibration inputs (tokens x inputs).
    Returns (effective weight, chosen alpha)."""
    x = inputs.double()
    size = x.abs().mean(0).clamp(min=1e-8)
    target = x @ w.double().T
    best = None
    for alpha in np.linspace(0, 1, steps + 1):
        s = size ** alpha
        s = s / torch.sqrt(s.max() * s.min())
        effective = round_to_nearest(w.double() * s, scheme) / s
        error = torch.mean((x @ effective.T - target) ** 2).item()
        if best is None or error < best[0]:
            best = (error, effective, float(alpha))
    return best[1].to(w.dtype), best[2]


def fake_activations(x, bits, scale=None):
    """Round activations to `bits`-bit integers: with one static scale (from calibration) or, if scale is None, one
    scale per token computed on the fly."""
    top = 2 ** (bits - 1) - 1
    if scale is None:
        scale = x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / top
    return torch.clamp(torch.round(x / scale), -top, top) * scale


def smoothing(input_peak, weight, alpha=0.5):
    """SmoothQuant (Xiao et al., 2023): s_j = max|x_j|^alpha / max|w_j|^(1 - alpha). Dividing inputs by s and multiplying
    weights by s leaves the product unchanged, and moves the hard-to-quantize outliers from activations to weights."""
    w_peak = weight.abs().amax(0).clamp(min=1e-8)
    return (input_peak.clamp(min=1e-8) ** alpha / w_peak ** (1 - alpha)).clamp(min=1e-5)


def pack(q, bits):
    """Unsigned integer codes, any shape, to the fewest bytes (bit-packed, little-endian)."""
    values = q.reshape(-1).to(torch.int64).numpy().astype(np.uint16)
    planes = ((values[:, None] >> np.arange(bits)) & 1).astype(np.uint8)
    return np.packbits(planes.reshape(-1), bitorder="little")


def unpack(data, bits, count):
    planes = np.unpackbits(data, bitorder="little")[:count * bits].reshape(count, bits).astype(np.int64)
    return torch.from_numpy((planes << np.arange(bits)).sum(1))
