import importlib
import math
import sys
import types
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def _build_torch_stub():
    torch_mod = types.ModuleType("torch")
    nn_mod = types.ModuleType("torch.nn")

    class _FakeSize(tuple):
        def __getitem__(self, item):
            res = super().__getitem__(item)
            return _FakeSize(res) if isinstance(item, slice) else res

        def numel(self):
            return math.prod(self)

    class _FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr)
            self.requires_grad = True

        @property
        def data(self):
            return self

        def size(self):
            return _FakeSize(self._arr.shape)

        def numel(self):
            return int(self._arr.size)

        def detach(self):
            return self

        def numpy(self):
            return self._arr

        def int(self):
            return _FakeTensor(self._arr.astype(np.int32))

        def long(self):
            return _FakeTensor(self._arr.astype(np.int64))

        def float(self):
            return _FakeTensor(self._arr.astype(np.float32))

    class _Module:
        def __init__(self):
            self._parameters = {}
            self._buffers = {}
            self._modules = {}

        def children(self):
            return iter(self._modules.values())

        def parameters(self):
            return [p for p in self._parameters.values() if p is not None]

        def modules(self):
            yield self
            for child in self._modules.values():
                yield from child.modules()

        def apply(self, fn):
            for child in self._modules.values():
                child.apply(fn)
            fn(self)
            return self

        def register_buffer(self, name, tensor):
            self._buffers[name] = tensor
            setattr(self, name, tensor)

        def eval(self):
            return self

        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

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

    class _Linear(_Module):
        def __init__(self, in_features, out_features, bias=True):
            super().__init__()
            weight = _FakeTensor(
                np.zeros((out_features, in_features), dtype=np.float32)
            )
            self._parameters["weight"] = weight
            if bias:
                self._parameters["bias"] = _FakeTensor(
                    np.zeros((out_features,), dtype=np.float32)
                )
            else:
                self._parameters["bias"] = None
            self.bias = self._parameters["bias"]

        def forward(self, x):
            batch = x.size()[0]
            out_features = self._parameters["weight"].size()[0]
            return _FakeTensor(np.zeros((batch, out_features), dtype=np.float32))

    class _Bilinear(_Module):
        pass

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
    nn_mod.Linear = _Linear
    nn_mod.Bilinear = _Bilinear

    torch_mod.nn = nn_mod
    torch_mod.zeros = lambda *shape: _FakeTensor(np.zeros(shape, dtype=np.float32))
    torch_mod.rand = lambda *shape: _FakeTensor(np.zeros(shape, dtype=np.float32))
    torch_mod.from_numpy = lambda arr: _FakeTensor(arr)
    torch_mod.numel = lambda tensor: int(tensor.numpy().size)
    return torch_mod, nn_mod


def test_model_hook_without_np_long(monkeypatch):
    if str(REPO_ROOT) not in sys.path:
        monkeypatch.syspath_prepend(str(REPO_ROOT))

    try:
        import torch
        import torch.nn as nn
    except ImportError:
        torch, nn = _build_torch_stub()
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setitem(sys.modules, "torch.nn", nn)
        for mod_name in list(sys.modules):
            if mod_name == "torchstat" or mod_name.startswith("torchstat."):
                monkeypatch.delitem(sys.modules, mod_name, raising=False)

    model_hook_mod = importlib.import_module("torchstat.model_hook")

    class _IsolatedLinear(nn.Linear):
        pass

    class _TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = _IsolatedLinear(4, 2, bias=True)
            self._modules["fc"] = self.fc

        def forward(self, x):
            return self.fc(x)

    # Simulate NumPy 1.24-1.26 where np.long was removed.
    monkeypatch.delattr(np, "long", raising=False)

    orig_call = _IsolatedLinear.__call__
    try:
        model = _TinyModel()
        model_hook_mod.ModelHook(model, (4,))
        assert int(model.fc.parameter_quantity.numpy()[0]) == 10
        assert model.fc.parameter_quantity.numpy().dtype == np.int64
    finally:
        _IsolatedLinear.__call__ = orig_call
