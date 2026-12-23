r"""Round-to-nearest (RTN) group-wise weight quantization.

Symmetric uniform quantization of a real tensor \(w\) with bit-width \(b\):

    qmax = 2^{b-1} - 1
    s    = max(|w|) / qmax                  (scale, per group)
    q    = clip(round(w / s), -qmax, qmax)
    \hat{w} = q * s

Asymmetric quantization maps [min(w), max(w)] onto {0, ..., 2^b - 1}:

    s    = (max(w) - min(w)) / (2^b - 1)
    z    = clip(round(-min(w) / s), 0, 2^b - 1)
    q    = clip(round(w / s) + z, 0, 2^b - 1)
    \hat{w} = (q - z) * s

Group-wise quantization splits the reduction dimension into contiguous
blocks of length `group_size` and computes an independent scale (and
optional zero-point) for each block. This is the standard RTN baseline
used by GPTQ and AWQ papers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn


SKIP_MODULE_NAMES = ("lm_head", "embed_tokens", "wte", "embed_out")


@dataclass
class QuantizedTensor:
    """Packed integer weights plus per-group affine parameters."""

    q: torch.Tensor
    scale: torch.Tensor
    zero_point: torch.Tensor | None
    bits: int
    group_size: int
    symmetric: bool
    orig_shape: tuple[int, ...]
    padded_in_features: int

    def nbytes(self) -> int:
        total = self.q.numel() * self.q.element_size()
        total += self.scale.numel() * self.scale.element_size()
        if self.zero_point is not None:
            total += self.zero_point.numel() * self.zero_point.element_size()
        return int(total)


def _qrange(bits: int, symmetric: bool) -> tuple[int, int]:
    if bits < 2 or bits > 8:
        raise ValueError(f"bits must be in [2, 8], got {bits}")
    if symmetric:
        qmax = (1 << (bits - 1)) - 1
        return -qmax, qmax
    return 0, (1 << bits) - 1


def _reshape_groups(weight: torch.Tensor, group_size: int) -> tuple[torch.Tensor, int]:
    if weight.ndim != 2:
        raise ValueError(f"expected a 2-D weight matrix, got shape {tuple(weight.shape)}")
    out_features, in_features = weight.shape
    if group_size <= 0:
        group_size = in_features
    pad = (group_size - (in_features % group_size)) % group_size
    if pad:
        weight = torch.nn.functional.pad(weight, (0, pad))
    grouped = weight.view(out_features, -1, group_size)
    return grouped, pad


def quantize_rtn(
    weight: torch.Tensor,
    bits: int = 8,
    group_size: int = 128,
    symmetric: bool = True,
) -> tuple[torch.Tensor, QuantizedTensor]:
    """Quantize a 2-D weight and return (dequantized_weight, packed_state)."""
    orig_dtype = weight.dtype
    w = weight.detach().to(dtype=torch.float32)
    grouped, pad = _reshape_groups(w, group_size)
    qmin, qmax = _qrange(bits, symmetric)

    if symmetric:
        max_abs = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = max_abs / float(qmax)
        q = torch.round(grouped / scale).clamp(qmin, qmax)
        dequant = q * scale
        zero_point = None
    else:
        w_min = grouped.amin(dim=-1, keepdim=True)
        w_max = grouped.amax(dim=-1, keepdim=True)
        scale = ((w_max - w_min) / float(qmax - qmin)).clamp_min(1e-8)
        zero_point = torch.round(-w_min / scale).clamp(qmin, qmax)
        q = torch.round(grouped / scale + zero_point).clamp(qmin, qmax)
        dequant = (q - zero_point) * scale

    out_features, in_features = weight.shape
    dequant = dequant.reshape(out_features, -1)[:, :in_features]
    q_store = q.reshape(out_features, -1)
    if bits == 4:
        q_store = pack_int4(q_store.to(torch.int16), signed=symmetric)
    elif bits == 8:
        q_store = q_store.to(torch.int8)
    else:
        q_store = q_store.to(torch.int16)

    state = QuantizedTensor(
        q=q_store.cpu(),
        scale=scale.squeeze(-1).cpu(),
        zero_point=None if zero_point is None else zero_point.squeeze(-1).cpu(),
        bits=bits,
        group_size=group_size if group_size > 0 else in_features,
        symmetric=symmetric,
        orig_shape=(out_features, in_features),
        padded_in_features=in_features + pad,
    )
    return dequant.to(dtype=orig_dtype), state


def pack_int4(q: torch.Tensor, signed: bool = True) -> torch.Tensor:
    """Pack signed or unsigned 4-bit values two-per-byte along the last dim."""
    flat = q.reshape(-1).to(torch.int16)
    if flat.numel() % 2 == 1:
        flat = torch.cat([flat, torch.zeros(1, dtype=torch.int16)])
    if signed:
        nibbles = (flat + 8).clamp(0, 15).to(torch.uint8)
    else:
        nibbles = flat.clamp(0, 15).to(torch.uint8)
    packed = nibbles[0::2] | (nibbles[1::2] << 4)
    return packed.contiguous()


def unpack_int4(packed: torch.Tensor, numel: int, signed: bool = True) -> torch.Tensor:
    packed = packed.reshape(-1).to(torch.uint8)
    low = packed & 0x0F
    high = packed >> 4
    nibbles = torch.empty(packed.numel() * 2, dtype=torch.uint8)
    nibbles[0::2] = low
    nibbles[1::2] = high
    values = nibbles[:numel].to(torch.int16)
    if signed:
        values = values - 8
    return values


def dequantize_tensor(state: QuantizedTensor) -> torch.Tensor:
    out_features, in_features = state.orig_shape
    padded = state.padded_in_features
    n_groups = padded // state.group_size
    if state.bits == 4:
        q_flat = unpack_int4(state.q, out_features * padded, signed=state.symmetric)
        q = q_flat.view(out_features, n_groups, state.group_size).to(torch.float32)
    else:
        q = state.q.view(out_features, n_groups, state.group_size).to(torch.float32)
    scale = state.scale.view(out_features, n_groups, 1).to(torch.float32)
    if state.symmetric:
        dequant = q * scale
    else:
        if state.zero_point is None:
            raise ValueError("asymmetric state is missing zero_point")
        zp = state.zero_point.view(out_features, n_groups, 1).to(torch.float32)
        dequant = (q - zp) * scale
    return dequant.reshape(out_features, padded)[:, :in_features]


def _should_quantize(name: str, module: nn.Module, skip_names: Iterable[str]) -> bool:
    if not isinstance(module, nn.Linear):
        return False
    lowered = name.lower()
    return not any(skip in lowered for skip in skip_names)


def apply_rtn_to_model(
    model: nn.Module,
    bits: int = 8,
    group_size: int = 128,
    symmetric: bool = True,
    skip_names: Iterable[str] = SKIP_MODULE_NAMES,
) -> dict[str, float | int]:
    """Fake-quantize Linear weights in place and return size statistics.

    Fake quantization writes dequantized values back into the floating-point
    weights so a standard FP kernel can measure quality. Packed size is
    computed from the integer tensors and scales, not from the live weights.
    """
    packed_bytes = 0
    fp_bytes = 0
    n_quantized = 0
    n_skipped = 0
    sq_err = 0.0
    n_weights = 0
    linear_param_ids: set[int] = set()

    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        weight = module.weight.data
        linear_param_ids.add(id(module.weight))
        fp_bytes += weight.numel() * weight.element_size()
        if module.bias is not None:
            linear_param_ids.add(id(module.bias))
            fp_bytes += module.bias.numel() * module.bias.element_size()
        if not _should_quantize(name, module, skip_names):
            packed_bytes += weight.numel() * weight.element_size()
            if module.bias is not None:
                packed_bytes += module.bias.numel() * module.bias.element_size()
            n_skipped += 1
            continue
        dequant, state = quantize_rtn(
            weight, bits=bits, group_size=group_size, symmetric=symmetric
        )
        diff = (dequant.float() - weight.float()).reshape(-1)
        sq_err += float(torch.dot(diff, diff).item())
        n_weights += weight.numel()
        module.weight.data.copy_(dequant.to(dtype=weight.dtype))
        packed_bytes += state.nbytes()
        if module.bias is not None:
            packed_bytes += module.bias.numel() * module.bias.element_size()
        n_quantized += 1

    other_bytes = 0
    seen: set[int] = set()
    for param in model.parameters():
        if id(param) in linear_param_ids or id(param) in seen:
            continue
        seen.add(id(param))
        other_bytes += param.numel() * param.element_size()

    rmse = (sq_err / n_weights) ** 0.5 if n_weights else 0.0
    return {
        "linear_layers_quantized": n_quantized,
        "linear_layers_skipped": n_skipped,
        "fp_linear_bytes": fp_bytes,
        "packed_linear_bytes": packed_bytes,
        "unquantized_param_bytes": other_bytes,
        "estimated_packed_bytes": packed_bytes + other_bytes,
        "weight_rmse": rmse,
    }
