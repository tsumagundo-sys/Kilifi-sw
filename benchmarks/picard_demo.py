import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swi.coupled import make_slumping_box

EPS = 0.0245

print(f"{'dt (days)':>10} {'omega':>6}   Picard iterations in each of the first 3 steps")
for dt in (0.001, 0.002, 0.005):
    for omega in (1.0, 0.7, 0.5):
        sim = make_slumping_box(EPS)
        its = []
        for _ in range(3):
            info = sim.advance(dt, omega=omega, tol=1e-7, maxit=60)
            its.append(f"{info['iterations']}" + ("" if info["converged"] else "*"))
        print(f"{dt:10.3f} {omega:6.1f}   {'  '.join(its)}")
print("* = hit the iteration limit without converging")

# the log of one run, and a picture of the slumped salt
sim = make_slumping_box(EPS)
for _ in range(8):
    sim.advance(0.002, tol=1e-7, maxit=60)
print("\nResidual history of step 1:", ["%.1e" % r for r in sim.history[0]["residuals"]])
print("Iterations per step:", [h["iterations"] for h in sim.history])
print("Largest salt-balance residual:", max(abs(h["salt_residual"]) for h in sim.history))
print("Largest water imbalance:      ", max(h["water_imbalance"] for h in sim.history))

xy = sim.V.tabulate_dof_coordinates()
fig, ax = plt.subplots(figsize=(7, 3.6))
cf = ax.tricontourf(xy[:, 0], xy[:, 1], sim.c.x.array, levels=np.linspace(0, 1, 21), cmap="viridis")
ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)")
ax.set_title("Salt after 8 steps of 0.002 days (started in the left half)")
fig.colorbar(cf, label="normalised concentration")
plt.savefig("results/picard_slump.png", dpi=150, bbox_inches="tight")