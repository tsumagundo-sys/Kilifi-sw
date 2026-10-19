import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from swi.poisson import convergence_study

ns = [8, 16, 32, 64, 128]
hs, errs, rates, slope = convergence_study(ns)

print(f"{'h':>10} {'L2 error':>14} {'local rate':>12}")
for i, (h, e) in enumerate(zip(hs, errs)):
    r = f"{rates[i-1]:.3f}" if i > 0 else "-"
    print(f"{h:10.5f} {e:14.6e} {r:>12}")
print(f"\nFitted slope: {slope:.3f}  (expected 2.0)")

plt.figure(figsize=(5, 4))
plt.loglog(hs, errs, "o-", label="P1 L2 error")
plt.loglog(hs, errs[0] * (hs / hs[0]) ** 2, "k--", label="slope 2")
plt.xlabel("h"); plt.ylabel("L2 error")
plt.grid(True, which="both", alpha=0.3)
plt.legend(); plt.title(f"Poisson convergence (slope {slope:.2f})")
plt.tight_layout()
plt.savefig("results/poisson_convergence.png", dpi=150)