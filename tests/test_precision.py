import pytest
import torch

from trainkit.utils import autocast_dtype, resolve_precision

CPU = torch.device("cpu")
CUDA = torch.device("cuda")


def test_cpu_auto_is_fp32():
    assert resolve_precision("auto", CPU) == "fp32"


def test_cpu_fp16_falls_back_to_bf16():
    with pytest.warns(UserWarning):
        assert resolve_precision("fp16", CPU) == "bf16"


@pytest.mark.parametrize(("bf16_supported", "expected"), [(True, "bf16"), (False, "fp16")])
def test_gpu_auto_prefers_bf16(monkeypatch, bf16_supported, expected):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: bf16_supported)
    assert resolve_precision("auto", CUDA) == expected


def test_gpu_without_bf16_falls_back_to_fp16(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    with pytest.warns(UserWarning):
        assert resolve_precision("bf16", CUDA) == "fp16"


def test_unknown_precision_raises():
    with pytest.raises(ValueError):
        resolve_precision("fp8", CPU)


def test_autocast_dtypes():
    assert autocast_dtype("bf16") == torch.bfloat16
    assert autocast_dtype("fp16") == torch.float16
    assert autocast_dtype("fp32") is None
