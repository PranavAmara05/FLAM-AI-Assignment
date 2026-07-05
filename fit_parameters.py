"""
Parameter estimation for FlamApp AI Assignment.
Finds theta, M, X from xy_data.csv points on a parametric curve.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize, brute


def load_data(path="xy_data.csv"):
    df = pd.read_csv(path)
    return df["x"].values, df["y"].values


def rotate(x, y, theta, X):
    """Rotate (x-X, y-42) by -theta to get (u, v) coordinates."""
    dx = x - X
    dy = y - 42
    u = dx * np.cos(theta) + dy * np.sin(theta)
    v = -dx * np.sin(theta) + dy * np.cos(theta)
    return u, v


def fit_M(u, v):
    """Given sorted u and corresponding v, find best M."""
    idx = np.argsort(u)
    u_s = u[idx]
    v_s = v[idx]

    def l1_err(M):
        pred = np.exp(M * np.abs(u_s)) * np.sin(0.3 * u_s)
        return np.sum(np.abs(v_s - pred))

    result = minimize(l1_err, 0.0, method="Nelder-Mead",
                      options={"maxiter": 5000, "xatol": 1e-14, "fatol": 1e-14})
    return result.x[0], result.fun, u_s, v_s


def objective(params, x, y):
    theta, X = params
    if abs(theta) > np.deg2rad(50) or X < 0 or X > 100:
        return 1e10

    u, v = rotate(x, y, theta, X)
    if u.min() < 5.5 or u.max() > 60.5:
        return 1e8

    _, err, _, _ = fit_M(u, v)
    return err


def main():
    x, y = load_data()

    print("Step 1: Grid search over theta and X...")
    theta_range = slice(0.01, np.deg2rad(49.99), complex(0, 50))
    X_range = slice(1, 99, complex(0, 100))
    result = brute(lambda p: objective([p[0], p[1]], x, y),
                   [theta_range, X_range], finish=None)
    theta0, X0 = result

    print(f"  Grid best: theta={theta0:.6f} rad, X={X0:.4f}")

    print("Step 2: Refine with Nelder-Mead...")
    result = minimize(objective, [theta0, X0], args=(x, y),
                      method="Nelder-Mead",
                      options={"maxiter": 50000, "xatol": 1e-12, "fatol": 1e-12})
    theta_opt, X_opt = result.x

    print("Step 3: Find optimal M...")
    u, v = rotate(x, y, theta_opt, X_opt)
    M_opt, l1_err, u_s, v_s = fit_M(u, v)

    pr = np.exp(M_opt * np.abs(u_s)) * np.sin(0.3 * u_s)
    l1_v = np.sum(np.abs(v_s - pr))

    print("\n" + "=" * 55)
    print("FINAL RESULTS")
    print("=" * 55)
    print(f"  theta = {theta_opt:.10f} rad = {np.rad2deg(theta_opt):.10f} deg")
    print(f"  M     = {M_opt:.10f}")
    print(f"  X     = {X_opt:.10f}")
    print(f"  L1 error (v-space) : {l1_v:.4f}")
    print(f"  u range            : [{u.min():.4f}, {u.max():.4f}]")
    print("=" * 55)

    print("\n--- Latex for submission ---")
    latex = (
        f"\\left(t*\\cos({theta_opt:.6f})-e^{{{M_opt:.6f}\\left|t\\right|}}"
        f"\\cdot\\sin(0.3t)\\sin({theta_opt:.6f})+{X_opt:.6f},"
        f"42+"
        f"t*\\sin({theta_opt:.6f})+e^{{{M_opt:.6f}\\left|t\\right|}}"
        f"\\cdot\\sin(0.3t)\\cos({theta_opt:.6f})\\right)"
    )
    print(latex)

    print("\n--- Desmos equations ---")
    print(f"x(t)=t*cos({theta_opt:.6f})-e^({M_opt:.6f}*|t|)*sin(0.3t)*sin({theta_opt:.6f})+{X_opt:.6f}")
    print(f"y(t)=42+t*sin({theta_opt:.6f})+e^({M_opt:.6f}*|t|)*sin(0.3t)*cos({theta_opt:.6f})")


if __name__ == "__main__":
    main()
