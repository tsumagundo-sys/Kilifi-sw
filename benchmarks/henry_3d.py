import argparse
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swi.henry import (make_henry, make_henry3d, run_to_steady, compare_with_reference,
                       water_fluxes, y_spread, toe_on_bottom)

parser = argparse.ArgumentParser()
parser.add_argument("--nx", type=int, default=16)
parser.add_argument("--nz", type=int, default=8)
parser.add_argument("--ny", type=int, default=2)
parser.add_argument("--dt", type=float, default=0.025)
parser.add_argument("--tmax", type=float, default=1.2)
args = parser.parse_args()
Path("results").mkdir(exist_ok=True)

runs = {}
for label, builder in (("2D", lambda: make_henry(args.nx, args.nz)),
                       ("3D", lambda: make_henry3d(args.nx, args.nz, args.ny))):
    sim = builder()
    t0 = time.time()
    history, reached = run_to_steady(sim, args.dt, tmax=args.tmax, report=5)
    runs[label] = (sim, history, reached, time.time() - t0)

print(f"\nHenry problem, {args.nx} x {args.nz} cells per section (3D: slab of {args.ny} cells in y)")
print(f"{'':>4} {'steady':>7} {'t (d)':>6} {'steps':>6} {'iters med/max':>14} {'wall s':>7}")
for label, (sim, history, reached, wall) in runs.items():
    its = [h["iterations"] for h in history]
    print(f"{label:>4} {str(reached):>7} {sim.t:6.3f} {len(history):6d} {int(np.median(its)):>7d}/{max(its):<6d} {wall:7.0f}")

sim3 = runs["3D"][0]
fl = water_fluxes(sim3)
q_total = sim3.params["inflow"] * sim3.width
print(f"\n3D water: left face {fl['left']:.6f}, sea face {fl['right']:.6f} (expected {q_total:.6f} each way)")
print(f"3D largest salt-balance residual: {max(abs(h['salt_residual']) for h in runs['3D'][1]):.1e}")
print(f"3D spread of c across y (zero if perfectly extruded): {y_spread(sim3):.3e}")

comp = {k: compare_with_reference(v[0]) for k, v in runs.items()}
print("\nIsochlor toes on the bottom, sampled at MODFLOW 6 cell centres:")
print(f"{'level':>6} {'2D':>8} {'3D':>8} {'3D-2D':>8} {'MODFLOW':>8}")
for lvl in (0.25, 0.5, 0.75):
    t2, t3 = comp["2D"]["ours"][lvl]["toe_bottom_x"], comp["3D"]["ours"][lvl]["toe_bottom_x"]
    tr = comp["2D"]["reference"][lvl]["toe_bottom_x"]
    print(f"{lvl:6.2f} {t2:8.3f} {t3:8.3f} {t3 - t2:8.3f} {tr:8.3f}")
print(f"field rms against MODFLOW: 2D {comp['2D']['rms']:.4f}, 3D {comp['3D']['rms']:.4f}")
print(f"field rms 3D vs 2D (same sampling points): "
      f"{np.sqrt(np.mean((comp['3D']['ours_grid'] - comp['2D']['ours_grid']) ** 2)):.4f}")

x, z = comp["3D"]["x"], comp["3D"]["z"]
fig, ax = plt.subplots(figsize=(8, 4))
cf = ax.contourf(x, z, comp["3D"]["ours_grid"], levels=np.linspace(0, 1, 21), cmap="viridis")
ax.contour(x, z, comp["3D"]["ours_grid"], levels=[0.25, 0.5, 0.75], colors="w", linewidths=1.6)
ax.contour(x, z, comp["2D"]["ours_grid"], levels=[0.25, 0.5, 0.75], colors="c", linewidths=1.2, linestyles=":")
ax.contour(x, z, comp["3D"]["c_ref"], levels=[0.25, 0.5, 0.75], colors="r", linewidths=1.0, linestyles="--")
ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)")
ax.set_title("3D slab (white), 2D (cyan dotted), MODFLOW 6 (red dashed)")
fig.colorbar(cf, label="normalised concentration")
plt.savefig(f"results/henry_3d_{args.nx}x{args.nz}.png", dpi=150, bbox_inches="tight")