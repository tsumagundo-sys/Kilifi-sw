import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ufl
from swi.mixed import solve_manufactured, solve_p1_laplace, normal_flux_jump

ns = [8, 16, 32, 64, 128]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))

for kind, style in [("sine", "o-"), ("harmonic", "s-")]:
    res = [solve_manufactured(kind, n) for n in ns]
    hs = 1.0 / np.array(ns)
    eq = np.array([r["err_q"] for r in res])
    eh = np.array([r["err_h"] for r in res])
    ax[0].loglog(hs, eq, style, label=f"flux error ({kind})")
    ax[0].loglog(hs, eh, style, mfc="none", label=f"head error ({kind})")

    print(f"\n{kind}")
    print(f"{'n':>5} {'flux err':>11} {'rate':>6} {'head err':>11} {'rate':>6} "
          f"{'cell imbalance':>15} {'RT jump':>10} {'P1 jump':>10}")
    for i, (n, r) in enumerate(zip(ns, res)):
        rq = f"{np.log(eq[i-1]/eq[i])/np.log(2):.2f}" if i else "-"
        rh = f"{np.log(eh[i-1]/eh[i])/np.log(2):.2f}" if i else "-"
        p1 = "-"
        if kind == "harmonic":
            u1 = solve_p1_laplace(r["domain"], lambda x: np.exp(np.pi * x[0]) * np.sin(np.pi * x[1]))
            p1 = f"{normal_flux_jump(r['domain'], -ufl.grad(u1)):.2e}"
        mb = r["mass_balance"]
        print(f"{n:5d} {eq[i]:11.3e} {rq:>6} {eh[i]:11.3e} {rh:>6} "
              f"{mb['max_cell_imbalance']:15.2e} {mb['normal_flux_jump']:10.1e} {p1:>10}")

hs = 1.0 / np.array(ns)
ax[0].loglog(hs, 0.3 * hs, "k--", label="slope 1")
ax[0].set_xlabel("h"); ax[0].set_ylabel("L2 error"); ax[0].legend(fontsize=7)
ax[0].set_title("Mixed RT x DG0 convergence"); ax[0].grid(True, which="both", alpha=0.3)

# right panel: normal-flux jump, P1 vs RT, harmonic problem
rt_j, p1_j = [], []
for n in ns[:4]:
    r = solve_manufactured("harmonic", n)
    u1 = solve_p1_laplace(r["domain"], lambda x: np.exp(np.pi * x[0]) * np.sin(np.pi * x[1]))
    rt_j.append(max(r["mass_balance"]["normal_flux_jump"], 1e-17))
    p1_j.append(normal_flux_jump(r["domain"], -ufl.grad(u1)))
ax[1].loglog(1.0 / np.array(ns[:4]), p1_j, "o-", label="P1 gradient flux")
ax[1].loglog(1.0 / np.array(ns[:4]), rt_j, "s-", label="RT flux (plotted at least 1e-17)")
ax[1].set_xlabel("h"); ax[1].set_ylabel("L2 norm of normal-flux jump")
ax[1].set_title("Flux continuity across edges"); ax[1].legend(); ax[1].grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.savefig("results/mixed_flow.png", dpi=150)