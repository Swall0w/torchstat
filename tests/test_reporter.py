import importlib.util
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module(name, rel_path):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reporter = _load_module("torchstat_reporter", "torchstat/reporter.py")
stat_tree = _load_module("torchstat_stat_tree", "torchstat/stat_tree.py")


def _make_node(name, mread, mwrite):
    node = stat_tree.StatNode(name=name)
    node.input_shape = [3, 4, 4]
    node.output_shape = [8, 4, 4]
    node.parameter_quantity = 10
    node.inference_memory = 0.25
    node.MAdd = 100
    node.Flops = 50
    node.duration = 0.5
    node.Memory = [mread, mwrite]
    return node


def test_report_format_total_mem_read_and_write(monkeypatch):
    if not hasattr(pd.DataFrame, "append"):
        monkeypatch.setattr(
            pd.DataFrame,
            "append",
            lambda self, other: pd.concat([self, other.to_frame().T]),
            raising=False,
        )

    nodes = [
        _make_node("layer1", mread=1000, mwrite=2000),
        _make_node("layer2", mread=3000, mwrite=4000),
    ]
    report = reporter.report_format(nodes)
    lines = report.splitlines()
    header_line = lines[0]
    total_line = next(line for line in lines if line.startswith("total"))
    tokens = total_line.split()
    # Trailing columns: MemRead(B), MemWrite(B), duration[%], MemR+W(B)
    assert "MemRead(B)" in header_line and "MemWrite(B)" in header_line
    mem_read_total = float(tokens[-4])
    mem_write_total = float(tokens[-3])
    mem_rw_total = float(tokens[-1])

    assert mem_read_total == 4000.0
    assert mem_write_total == 6000.0
    assert mem_rw_total == 10000.0
