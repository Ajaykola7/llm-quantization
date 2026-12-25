"""Quantizing a whole model: calibration, replacing every linear layer, saving the packed result, and scoring it."""

from __future__ import annotations

import copy
import io

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import methods
from .methods import Scheme

PARTS = ("attention.qkv", "attention.out", "ffn.gate", "ffn.up", "ffn.down")
EMBEDDING = Scheme(8, symmetric=True)                      # the tied embedding stays at 8 bits in every low-bit model


class QuantLinear(nn.Module):
    """A linear layer whose weight is kept as packed integer codes. y = (x / input_scale) @ dequantize(codes)', with
    the input optionally rounded to integers first (activation quantization)."""

    def __init__(self, weight, scheme, input_scale=None, activation_bits=None, activation_scale=None, grid=None):
        """weight is rounded onto `grid` (by default its own); weights that already lie on that grid stay exact."""
        super().__init__()
        self.scheme, self.shape = scheme, tuple(weight.shape)
        scale, zero = methods.grid(weight, scheme) if grid is None else grid
        q = methods.codes(weight, scale, zero, scheme)
        offset = 0 if not scheme.symmetric else scheme.levels // 2 - 1
        self.register_buffer("packed", torch.from_numpy(methods.pack(q + offset, scheme.bits)))
        self.register_buffer("scale", scale[:1].half() if scheme.per_tensor else scale.half())
        self.register_buffer("zero", zero.to(torch.uint8))
        self.register_buffer("input_scale", None if input_scale is None else input_scale.float())
        self.activation_bits, self.activation_scale = activation_bits, activation_scale
        self._weight = None

    def weight(self):
        if self._weight is None or self._weight.device != self.packed.device:
            count = self.shape[0] * self.shape[1]
            offset = 0 if not self.scheme.symmetric else self.scheme.levels // 2 - 1
            q = methods.unpack(self.packed.cpu().numpy(), self.scheme.bits, count).reshape(self.shape).double() - offset
            scale = self.scale.double().expand(self.shape[0], -1) if self.scheme.per_tensor else self.scale.double()
            w = methods.dequantize(q, scale, self.zero.double().expand_as(scale), self.scheme).float()
            self._weight = w.to(self.packed.device)
        return self._weight

    def forward(self, x):
        if self.input_scale is not None:
            x = x / self.input_scale
        if self.activation_bits:
            x = methods.fake_activations(x, self.activation_bits, self.activation_scale)
        return F.linear(x, self.weight())


def _named(model, k):
    return [(f"blocks.{k}.{p}", model.blocks[k].get_submodule(p)) for p in PARTS]


@torch.no_grad()
def collect(model, tokens, targets, batch=32):
    """Inputs (tokens x features) reaching each named linear layer while the model reads the calibration tokens."""
    seen, hooks = {name: [] for name, _ in targets}, []
    for name, layer in targets:
        hooks.append(layer.register_forward_pre_hook(lambda m, args, name=name: seen[name].append(args[0].reshape(-1, args[0].shape[-1]).cpu())))
    try:
        for start in range(0, len(tokens), batch):
            model(tokens[start:start + batch])
    finally:
        for h in hooks:
            h.remove()
    return {name: torch.cat(x) for name, x in seen.items()}


def _set(model, name, layer):
    parent, child = name.rsplit(".", 1)
    setattr(model.get_submodule(parent), child, layer)


def quantize(model, method, scheme, calibration=None, activation_bits=None, activation="static", alpha=0.5, act_order=False):
    """A quantized copy of the model. method: "rtn", "gptq", "awq" or "smooth" (SmoothQuant, for activation quantization).
    Blocks are done in order, each calibrated on what the already-quantized blocks before it pass on."""
    model = copy.deepcopy(model).cpu().eval()
    chosen = {}
    for k in range(len(model.blocks)):
        targets = _named(model, k)
        inputs = collect(model, calibration, targets) if calibration is not None else {}
        for name, layer in targets:
            w = layer.weight.data
            x = inputs.get(name)
            input_scale, grid, matrix = None, None, w                 # matrix: what QuantLinear rounds and stores
            if method == "gptq":
                xd = x.double()
                matrix = methods.gptq(w, xd.T @ xd / len(xd), scheme, act_order=act_order)
                grid = methods.grid(w, scheme)                         # GPTQ's choices lie on the original weights' grid
            elif method == "awq":
                pick = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[:4096]]
                chosen[name] = methods.awq(w, pick, scheme)[1]
                s = x.abs().mean(0).clamp(min=1e-8) ** chosen[name]
                input_scale = s / torch.sqrt(s.max() * s.min())
                matrix = w * input_scale
            elif method == "smooth":
                input_scale = methods.smoothing(x.abs().amax(0), w, alpha)
                matrix = w * input_scale
            elif method != "rtn":
                raise ValueError(method)
            static = None
            if activation_bits and activation == "static":
                seen = x / input_scale if input_scale is not None else x
                static = seen.abs().max().item() / (2 ** (activation_bits - 1) - 1)
            _set(model, name, QuantLinear(matrix, scheme, input_scale, activation_bits, static, grid))
    return model, chosen


def quantize_embedding(model):
    """Round the tied embedding to 8 bits per row (in place); it serves as the output layer too."""
    with torch.no_grad():
        model.embed.weight.copy_(methods.round_to_nearest(model.embed.weight, EMBEDDING))
    return model


def stored_bytes(model):
    """Bytes of a file holding everything the model needs: packed codes, 16-bit scales, 8-bit embedding, 16-bit norms."""
    state = {}
    for name, value in model.state_dict().items():
        if name == "embed.weight":
            scale, zero = methods.grid(value, EMBEDDING)
            state[name] = (torch.from_numpy(methods.pack(methods.codes(value, scale, zero, EMBEDDING) + 127, 8)), scale.half())
        elif value.is_floating_point() and value.dtype == torch.float32:
            state[name] = value.half()
        else:
            state[name] = value
    buffer = io.BytesIO()
    torch.save(state, buffer)
    return buffer.tell()


@torch.no_grad()
def score(model, reference, windows, device, batch=32):
    """Validation cross-entropy, and how far the model's predictions are from the unquantized model's: mean KL
    divergence (reference to model) and how often the most likely next token is the same."""
    model, reference = model.to(device).eval(), reference.to(device).eval()
    loss = kl = agree = count = 0.0
    for start in range(0, len(windows), batch):
        rows = windows[start:start + batch].to(device)
        x, y = rows[:, :-1], rows[:, 1:]
        logits, ref = model(x)[0].float(), reference(x)[0].float()
        logp, ref_logp = logits.log_softmax(-1), ref.log_softmax(-1)
        loss += F.nll_loss(logp.reshape(-1, logp.shape[-1]), y.reshape(-1), reduction="sum").item()
        kl += (ref_logp.exp() * (ref_logp - logp)).sum(-1).sum().item()
        agree += (logits.argmax(-1) == ref.argmax(-1)).sum().item()
        count += y.numel()
    for layer in model.modules():
        if isinstance(layer, QuantLinear):
            layer._weight = None
    return {"loss": loss / count, "perplexity": float(np.exp(loss / count)), "kl": kl / count, "agreement": agree / count}
