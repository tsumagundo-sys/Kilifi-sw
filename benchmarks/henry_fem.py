import argparse
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swi.henry import make_henry, run_to_steady, compare_with_reference, water_fluxes

parser = argparse.ArgumentParser()
parser.add_argument("--nx", type=int, default=40)
parser.add_argument("--ny", type=int, default=20)
parser.add_argument("--diagonal", default="crossed", choices=["crossed", "right"])
parser.add_argument("--dt", type=float, default=0.01)
parser.add_argument("--tmax", type=float, default=1.5)
args = parser.parse_args()

tag = f"{args.nx}x{args.ny}_{args.diagonal}_dt{args.dt}"
Path("results").mkdir(exist_ok=True)
sim = make_henry(args.nx, args.ny, args.diagonal)
print(f"Henry problem, {args.nx} x {args.ny} cells ({args.diagonal} diagonals), dt = {args.dt} days")
t0 = time.time()
history, reached = run_to_steady(sim, args.dt, tmax=args.tmax, report=5)
wall = time.time() - t0

comp = compare_with_reference(sim)
fl = water_fluxes(sim)
its = [h["iterations"] for h in history]
fmt = lambda v: "  none" if v is None else f"{v:6.3f}"

print(f"\nreached steady state: {reached} at t = {sim.t:.3f} d after {len(history)} steps ({wall:.0f} s)")
print(f"Picard iterations per step: median {int(np.median(its))}, max {max(its)}; "
      f"unconverged steps: {sum(not h['converged'] for h in history)}")
print(f"water: through the left face {fl['left']:.6f}, through the sea face {fl['right']:.6f}")
print(f"largest salt-balance residual: {max(abs(h['salt_residual']) for h in history):.1e}")
print(f"\nagainst the MODFLOW 6 reference (sampled at its cell centres):")
print(f"  field difference: max {comp['max_abs']:.3f}, rms {comp['rms']:.4f}")
print(f"  {'isochlor':>9} {'toe: ours':>10} {'reference':>10} {'diff %':>7}   {'mid-depth x: ours':>18} {'ref':>7}   {'sea face z: ours':>17} {'ref':>7}")
for lvl in (0.25, 0.5, 0.75):
    o, r = comp["ours"][lvl], comp["reference"][lvl]
    d = 100 * (o["toe_bottom_x"] - r["toe_bottom_x"]) / r["toe_bottom_x"] if o["toe_bottom_x"] else float("nan")
    print(f"  {lvl:9.2f} {fmt(o['toe_bottom_x']):>10} {fmt(r['toe_bottom_x']):>10} {d:7.2f}   "
          f"{fmt(o['mid_depth_x']):>18} {fmt(r['mid_depth_x']):>7}   {fmt(o['sea_face_z']):>17} {fmt(r['sea_face_z']):>7}")

toe_o, toe_r = comp["ours"][0.5]["toe_bottom_x"], comp["reference"][0.5]["toe_bottom_x"]
print("\ncriteria (toe of the 0.5 isochlor within 2% of 1.196; field rms < 0.02; balances closed):")
print("  toe within 2%:   ", "PASS" if toe_o and abs(toe_o - toe_r) / toe_r <= 0.02 else "CHECK")
print("  field rms < 0.02:", "PASS" if comp["rms"] < 0.02 else "CHECK")
print("  water balance:   ", "PASS" if abs(fl["left"] + fl["right"]) < 1e-6 * 5.7024 else "CHECK")

x, z = comp["x"], comp["z"]
fig, ax = plt.subplots(figsize=(8, 4))
cf = ax.contourf(x, z, comp["ours_grid"], levels=np.linspace(0, 1, 21), cmap="viridis")
ax.contour(x, z, comp["ours_grid"], levels=[0.25, 0.5, 0.75], colors="w", linewidths=1.4)
ax.contour(x, z, comp["c_ref"], levels=[0.25, 0.5, 0.75], colors="r", linewidths=1.2, linestyles="--")
ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)")
ax.set_title(f"Henry: this solver (white) vs MODFLOW 6 (red dashed), {args.nx}x{args.ny}")
fig.colorbar(cf, label="normalised concentration")
plt.savefig(f"results/henry_fem_{tag}.png", dpi=150, bbox_inches="tight")
np.savez(f"results/henry_fem_{tag}.npz", c=comp["ours_grid"], x=x, z=z)