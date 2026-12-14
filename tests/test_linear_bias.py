import importlib.util
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _ensure_torch_available():
    try:
        import torch
        import torch.nn as nn

        return torch, nn, False
    except ImportError:
        torch_mod = types.ModuleType("torch")
        nn_mod = types.ModuleType("torch.nn")

        class _Module:
            pass

        class _Conv2d(_Module):
            pass

        class _ConvTranspose2d(_Module):
            pass

        class _BatchNorm2d(_Module):
            pass

        class _MaxPool2d(_Module):
            pass

        class _AvgPool2d(_Module):
            pass

        class _ReLU(_Module):
            pass

        class _ReLU6(_Module):
            pass

        class _PReLU(_Module):
            pass

        class _ELU(_Module):
            pass

        class _LeakyReLU(_Module):
            pass

        class _Upsample(_Module):
            pass

        class _Softmax(_Module):
            pass

        class _Bilinear(_Module):
            pass

        class _Linear(_Module):
            def __init__(self, in_features, out_features, bias=True):
                self.in_features = in_features
                self.out_features = out_features
                self.bias = object() if bias else None

        class _FakeTensor:
            def __init__(self, shape):
                self._shape = tuple(shape)

            def size(self):
                return self._shape

        nn_mod.Module = _Module
        nn_mod.Conv2d = _Conv2d
        nn_mod.ConvTranspose2d = _ConvTranspose2d
        nn_mod.BatchNorm2d = _BatchNorm2d
        nn_mod.MaxPool2d = _MaxPool2d
        nn_mod.AvgPool2d = _AvgPool2d
        nn_mod.ReLU = _ReLU
        nn_mod.ReLU6 = _ReLU6
        nn_mod.PReLU = _PReLU
        nn_mod.ELU = _ELU
        nn_mod.LeakyReLU = _LeakyReLU
        nn_mod.Upsample = _Upsample
        nn_mod.Softmax = _Softmax
        nn_mod.Bilinear = _Bilinear
        nn_mod.Linear = _Linear
        torch_mod.nn = nn_mod
        torch_mod.zeros = lambda *shape: _FakeTensor(shape)
        return torch_mod, nn_mod, True


def _load_compute_modules():
    torch_mod, nn_mod, is_stub = _ensure_torch_available()
    prev_torch = sys.modules.get("torch")
    prev_nn = sys.modules.get("torch.nn")
    if is_stub:
        sys.modules["torch"] = torch_mod
        sys.modules["torch.nn"] = nn_mod
    try:
        madd_spec = importlib.util.spec_from_file_location(
            "torchstat_compute_madd", REPO_ROOT / "torchstat/compute_madd.py"
        )
        madd_mod = importlib.util.module_from_spec(madd_spec)
        madd_spec.loader.exec_module(madd_mod)

        flops_spec = importlib.util.spec_from_file_location(
            "torchstat_compute_flops", REPO_ROOT / "torchstat/compute_flops.py"
        )
        flops_mod = importlib.util.module_from_spec(flops_spec)
        flops_spec.loader.exec_module(flops_mod)
        return torch_mod, nn_mod, madd_mod, flops_mod
    finally:
        if is_stub:
            if prev_torch is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = prev_torch
            if prev_nn is None:
                sys.modules.pop("torch.nn", None)
            else:
                sys.modules["torch.nn"] = prev_nn


def test_linear_madd_accounts_for_bias():
    torch_mod, nn_mod, madd_mod, _ = _load_compute_modules()
    inp = torch_mod.zeros(1, 12)
    out = torch_mod.zeros(1, 3)

    linear_no_bias = nn_mod.Linear(12, 3, bias=False)
    linear_with_bias = nn_mod.Linear(12, 3, bias=True)

    assert madd_mod.compute_Linear_madd(linear_no_bias, inp, out) == 69
    assert madd_mod.compute_Linear_madd(linear_with_bias, inp, out) == 72


def test_linear_flops_accounts_for_bias():
    torch_mod, nn_mod, _, flops_mod = _load_compute_modules()
    inp = torch_mod.zeros(2, 12)
    out = torch_mod.zeros(2, 3)

    linear_no_bias = nn_mod.Linear(12, 3, bias=False)
    linear_with_bias = nn_mod.Linear(12, 3, bias=True)

    assert flops_mod.compute_Linear_flops(linear_no_bias, inp, out) == 72
    assert flops_mod.compute_Linear_flops(linear_with_bias, inp, out) == 78
