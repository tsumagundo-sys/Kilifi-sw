import argparse
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import dolfinx

from swi.analytic import ogata_banks
from swi.config import load_config
from swi.flow import solve_flow
from swi.transport1d import solve_transient_ad_1d
from swi.mixed import solve_flow_mixed
from swi.upconing import make_upconing, pumped_series

def _git_state():
    here = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, cwd=here, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                    text=True, cwd=here, timeout=10).stdout.strip())
        return commit or "unknown", dirty
    except Exception:
        return "unknown", None


def _run_flow(cfg):
    if cfg.get("formulation", "galerkin") == "mixed":
        res = solve_flow_mixed(cfg)
        summary = {
            "formulation": "mixed (RT x DG0)",
            "n_cells": res["n_cells"], "n_dofs": res["n_dofs"],
            "head_min": float(res["head_cell"].min()),
            "head_max": float(res["head_cell"].max()),
            **res["mass_balance"],
        }
        return summary, {"midpoints": res["midpoints"], "head_cell": res["head_cell"]}
    res = solve_flow(cfg)
    h = res["h"]
    summary = {"n_cells": res["n_cells"], "n_dofs": res["n_dofs"],
               "head_min": float(h.min()), "head_max": float(h.max())}
    return summary, {"coords": res["coords"], "head": h}

def _run_transport_1d(cfg):
    m, t = cfg["mesh"], cfg["transport"]
    n, L = m["cells"][0], m["lengths"][0]
    x, c = solve_transient_ad_1d(n, t["nsteps"], L=L, v=t["v"], D=t["D"], t_end=t["t_end"],
                                 theta=t["theta"], supg=t["supg"], c_in=t["c_in"])
    exact = ogata_banks(x, t["t_end"], t["v"], t["D"], c0=t["c_in"])
    h, dt = L / n, t["t_end"] / t["nsteps"]
    summary = {
        "l2_error_vs_ogata_banks": float(np.sqrt(h * np.sum((c - exact) ** 2))),
        "c_min": float(c.min()), "c_max": float(c.max()),
        "courant": float(t["v"] * dt / h),
        "mesh_peclet": float(t["v"] * h / (2.0 * t["D"])),
    }
    return summary, {"x": x, "c": c, "c_exact": exact}


def _run_upconing(cfg):
    m, u = cfg["mesh"], cfg["upconing"]
    sim = make_upconing(nr=m["cells"][0], nz=m["cells"][1],
                        K=u["K"], por=u["por"], D=u["D"], eps=u["eps"],
                        b=m["lengths"][1], zi=u["zi"], z1=u["z1"], z2=u["z2"],
                        rw=u["rw"], R=m["lengths"][0], Qw=u["Qw"])
    snapshots = np.linspace(0.0, u["t_end_days"], 21)
    times, pumped_c, converged = pumped_series(
        sim, snapshots, dt0=u["dt_days"], dt_max=u["dt_max_days"],
        growth=u["growth"], omega=u["omega"], tol=u["tol"], maxit=u["maxit"])
    summary = {
        "n_cells": int(sim.domain.topology.index_map(sim.domain.topology.dim).size_global),
        "n_steps": len(sim.history),
        "t_end_days": float(times[-1]),
        "final_pumped_c": float(pumped_c[-1]),
        "all_picard_converged": bool(converged),
        "max_salt_residual": float(max((abs(h["salt_residual"]) for h in sim.history), default=0.0)),
        "max_water_imbalance": float(max((h["water_imbalance"] for h in sim.history), default=0.0)),
    }
    return summary, {"t_days": times, "pumped_c": pumped_c}


PROBLEMS = {"flow": _run_flow, "transport_1d": _run_transport_1d, "upconing": _run_upconing}


def run(config_path):
    """Run the problem described by config_path. Writes results.json beside it and arrays to output/."""
    config_path = Path(config_path).resolve()
    cfg = load_config(config_path)
    run_dir = config_path.parent
    out_dir = run_dir / "output"
    out_dir.mkdir(exist_ok=True)

    t0 = time.perf_counter()
    summary, fields = PROBLEMS[cfg["problem"]](cfg)
    wall = time.perf_counter() - t0

    np.savez(out_dir / "fields.npz", **fields)
    commit, dirty = _git_state()
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest()[:16],
        "git_commit": commit,
        "git_dirty": dirty,
        "python": platform.python_version(),
        "dolfinx": dolfinx.__version__,
        "numpy": np.__version__,
        "wall_seconds": round(wall, 3),
    }
    (run_dir / "results.json").write_text(json.dumps({"summary": summary, "meta": meta}, indent=2))
    return summary, run_dir


def main():
    parser = argparse.ArgumentParser(description="Run a configured problem.")
    parser.add_argument("config", help="path to a config.yaml")
    args = parser.parse_args()
    summary, run_dir = run(args.config)
    print(json.dumps(summary, indent=2))
    print(f"Results written to {run_dir / 'results.json'}")


if __name__ == "__main__":
    main()