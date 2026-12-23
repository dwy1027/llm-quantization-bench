import math

import torch
from torch import nn

from llm_quant_bench.rtn import (
    apply_rtn_to_model,
    dequantize_tensor,
    pack_int4,
    quantize_rtn,
    unpack_int4,
)


def test_symmetric_int8_error_bounded_by_half_scale():
    torch.manual_seed(0)
    weight = torch.randn(16, 128)
    dequant, state = quantize_rtn(weight, bits=8, group_size=32, symmetric=True)
    grouped = weight.view(16, 4, 32)
    scale = state.scale.view(16, 4, 1)
    err = (dequant.view(16, 4, 32) - grouped).abs()
    assert torch.all(err <= scale / 2 + 1e-5)
    restored = dequantize_tensor(state)
    assert torch.allclose(restored, dequant.float(), atol=1e-5)


def test_int4_pack_roundtrip_signed():
    q = torch.tensor([-8, -1, 0, 7, 3, -4], dtype=torch.int16)
    packed = pack_int4(q, signed=True)
    unpacked = unpack_int4(packed, numel=q.numel(), signed=True)
    assert torch.equal(unpacked, q)


def test_int4_groupwise_roundtrip():
    torch.manual_seed(1)
    weight = torch.randn(8, 64)
    dequant, state = quantize_rtn(weight, bits=4, group_size=16, symmetric=True)
    restored = dequantize_tensor(state)
    assert restored.shape == weight.shape
    assert torch.allclose(restored, dequant.float(), atol=1e-5)
    # INT4 reconstruction error should be larger than INT8 on the same tensor.
    dequant8, _ = quantize_rtn(weight, bits=8, group_size=16, symmetric=True)
    mse4 = torch.mean((dequant.float() - weight) ** 2).item()
    mse8 = torch.mean((dequant8.float() - weight) ** 2).item()
    assert mse4 > mse8


def test_asymmetric_covers_range():
    weight = torch.linspace(-1.0, 3.0, steps=32).view(2, 16)
    dequant, state = quantize_rtn(weight, bits=4, group_size=16, symmetric=False)
    assert state.zero_point is not None
    restored = dequantize_tensor(state)
    assert torch.allclose(restored, dequant.float(), atol=1e-5)
    assert dequant.min() >= weight.min() - 0.3
    assert dequant.max() <= weight.max() + 0.3


def test_padding_when_group_does_not_divide():
    weight = torch.randn(4, 30)
    dequant, state = quantize_rtn(weight, bits=8, group_size=16, symmetric=True)
    assert dequant.shape == weight.shape
    restored = dequantize_tensor(state)
    assert torch.allclose(restored, dequant.float(), atol=1e-5)


def test_apply_rtn_skips_lm_head_and_reduces_packed_size():
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(10, 8)
            self.fc = nn.Linear(8, 8, bias=False)
            self.lm_head = nn.Linear(8, 10, bias=False)

        def forward(self, x):
            return self.lm_head(self.fc(x))

    torch.manual_seed(2)
    model = Tiny()
    original = model.fc.weight.detach().clone()
    stats = apply_rtn_to_model(model, bits=4, group_size=4, symmetric=True)
    assert stats["linear_layers_quantized"] == 1
    assert stats["linear_layers_skipped"] == 1
    assert stats["packed_linear_bytes"] < stats["fp_linear_bytes"]
    assert stats["estimated_packed_bytes"] >= stats["packed_linear_bytes"]
    assert not torch.equal(model.fc.weight, original)
    assert stats["weight_rmse"] >= 0
    assert math.isfinite(stats["weight_rmse"])
