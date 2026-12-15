"""Verify the Bayesian optimization code: (a) it is called by the pipeline,
(b) a standalone GP+EI loop with the same kernel converges on a known function."""
import functools, collections, runpy, sys, os
import numpy as np
from scipy.stats import norm
from scipy.linalg import cho_factor, cho_solve

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

# ---- (a) Runtime probe: count calls into the project's BO classes ----
import ptd_gnn.drc_resolver as dr
counts = collections.Counter()
for cls_name in ["GaussianProcessBO", "JointBayesianWhitespaceOptimizer"]:
    cls = getattr(dr, cls_name, None)
    if cls is None:
        print(f"[probe] class {cls_name} not found in drc_resolver.py")
        continue
    for name, fn in list(vars(cls).items()):
        if callable(fn) and not name.startswith("__"):
            def wrap(f, label):
                @functools.wraps(f)
                def w(*a, **k):
                    counts[label] += 1
                    return f(*a, **k)
                return w
            setattr(cls, name, wrap(fn, f"{cls_name}.{name}"))

print("[probe] running tests/benchmark_ablation.py with call counting...")
runpy.run_path(os.path.join(ROOT, "tests", "benchmark_ablation.py"), run_name="__main__")
print("\n[probe] BO call counts:")
if counts:
    for k, v in counts.most_common():
        print(f"  {k}: {v}")
else:
    print("  NONE. The BO code was not called by the benchmark.")

# ---- (b) Standalone GP + Expected Improvement on a known 1-D function ----
def matern52(X1, X2, ls=0.2, sf=1.0):
    d = np.abs(X1[:, None] - X2[None, :]) / ls
    s5 = np.sqrt(5) * d
    return sf**2 * (1 + s5 + 5 * d**2 / 3) * np.exp(-s5)

f = lambda x: np.sin(3 * x) + x**2 - 0.7 * x          # true minimum on [0,2]
grid = np.linspace(0, 2, 400)
true_min = f(grid).min()

rng = np.random.default_rng(0)
X = rng.uniform(0, 2, 3)
Y = f(X)
noise = 1e-6
for it in range(15):
    K = matern52(X, X) + noise * np.eye(len(X))
    c = cho_factor(K)
    alpha = cho_solve(c, Y)
    Ks = matern52(grid, X)
    mu = Ks @ alpha
    v = cho_solve(c, Ks.T)
    var = np.maximum(1.0 - np.sum(Ks * v.T, axis=1), 1e-12)
    sd = np.sqrt(var)
    best = Y.min()
    z = (best - mu) / sd
    ei = (best - mu) * norm.cdf(z) + sd * norm.pdf(z)
    x_next = grid[np.argmax(ei)]
    X = np.append(X, x_next)
    Y = np.append(Y, f(x_next))

print(f"\n[GP-EI check] true min={true_min:.4f}, best found={Y.min():.4f}, "
      f"gap={Y.min() - true_min:.4f} after {len(Y)} evaluations")
print("[GP-EI check] PASS" if Y.min() - true_min < 0.01 else "[GP-EI check] FAIL")
