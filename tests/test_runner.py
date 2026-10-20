import json

import numpy as np
import yaml

from swi.runner import run


def write_config(tmp_path, cfg):
    d = tmp_path / "run1"
    d.mkdir()
    path = d / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_flow_run_writes_results_and_fields(tmp_path):
    path = write_config(tmp_path, {
        "problem": "flow",
        "mesh": {"dimension": 2, "lengths": [100.0, 20.0], "cells": [8, 2]},
        "conductivity": {"type": "uniform", "value": 1e-3},
        "boundary": {"head": {"left": 5.0, "right": 2.0}},
    })
    summary, run_dir = run(path)
    data = json.loads((run_dir / "results.json").read_text())
    assert abs(data["summary"]["head_max"] - 5.0) < 1e-9
    assert abs(data["summary"]["head_min"] - 2.0) < 1e-9
    assert {"dolfinx", "git_commit", "config_sha256", "wall_seconds"} <= set(data["meta"])
    assert "head" in np.load(run_dir / "output" / "fields.npz")


def test_transport_run_reports_error_against_ogata_banks(tmp_path):
    path = write_config(tmp_path, {
        "problem": "transport_1d",
        "mesh": {"dimension": 1, "lengths": [10.0], "cells": [200]},
        "transport": {"v": 1.0, "D": 0.002, "t_end": 5.0, "nsteps": 200, "theta": 0.5, "supg": True},
    })
    summary, run_dir = run(path)
    assert summary["l2_error_vs_ogata_banks"] < 0.05
    assert abs(summary["courant"] - 0.5) < 1e-12

def test_mixed_flow_run_reports_conservation(tmp_path):
    path = write_config(tmp_path, {
        "problem": "flow", "formulation": "mixed",
        "mesh": {"dimension": 2, "lengths": [10.0, 2.0], "cells": [10, 2]},
        "conductivity": {"type": "layers_x", "interfaces": [5.0], "values": [1.0, 0.1]},
        "boundary": {"head": {"left": 1.0, "right": 0.0}},
    })
    summary, run_dir = run(path)
    assert summary["max_cell_imbalance"] < 1e-10
    assert summary["normal_flux_jump"] < 1e-10
    assert (run_dir / "results.json").exists()