import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize, brute
import warnings
warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')

df = pd.read_csv('xy_data.csv')
x = df['x'].values
y = df['y'].values
n = len(x)

def compute_uv(theta, X):
    u = (x - X) * np.cos(theta) + (y - 42) * np.sin(theta)
    v = -(x - X) * np.sin(theta) + (y - 42) * np.cos(theta)
    return u, v

def full_err(params):
    theta, X = params
    if abs(theta) > np.deg2rad(50) or X < 0 or X > 100:
        return 1e10
    u, v = compute_uv(theta, X)
    if u.min() < 5.5 or u.max() > 60.5:
        return 1e8 + abs(u.min()-6) + abs(u.max()-60)
    idx = np.argsort(u)
    u_s = u[idx]
    v_s = v[idx]
    def err_M(M):
        pred = np.exp(M * np.abs(u_s)) * np.sin(0.3 * u_s)
        return np.sum(np.abs(v_s - pred))
    r = minimize(err_M, 0.0, method='Nelder-Mead', options={'maxiter': 5000, 'xatol': 1e-14, 'fatol': 1e-14})
    return r.fun

print("Brute-force grid over theta and X...")
theta_range = slice(0.01, np.deg2rad(49.99), complex(0, 50))
X_range = slice(1, 99, complex(0, 100))
result = brute(lambda p: full_err([p[0], p[1]]),
               [theta_range, X_range], finish=None)
theta0, X0 = result
print(f"Grid best: theta={theta0:.6f} rad, X={X0:.4f}")

print("Refining with Nelder-Mead...")
result = minimize(full_err, [theta0, X0], method='Nelder-Mead',
                  options={'maxiter': 50000, 'xatol': 1e-12, 'fatol': 1e-12})
theta_opt, X_opt = result.x

u_opt, v_opt = compute_uv(theta_opt, X_opt)
idx = np.argsort(u_opt)
u_s = u_opt[idx]
v_s = v_opt[idx]
def err_M_only(M):
    pred = np.exp(M * np.abs(u_s)) * np.sin(0.3 * u_s)
    return np.sum(np.abs(v_s - pred))

print("Optimizing M...")
rM = minimize(err_M_only, 0.01, method='Nelder-Mead', options={'maxiter': 50000, 'xatol': 1e-14, 'fatol': 1e-14})
rM2 = minimize(err_M_only, rM.x[0], method='BFGS', options={'gtol': 1e-12})
M_opt = rM2.x[0]

pred_v = np.exp(M_opt * np.abs(u_s)) * np.sin(0.3 * u_s)
l1_err = np.sum(np.abs(v_s - pred_v))

print(f"\n{'='*50}")
print(f"FINAL RESULTS")
print(f"{'='*50}")
print(f"theta = {theta_opt:.10f} rad = {np.rad2deg(theta_opt):.10f} deg")
print(f"M     = {M_opt:.10f}")
print(f"X     = {X_opt:.10f}")
print(f"L1 error (v-space): {l1_err:.4f}")
print(f"MAE (v-space): {l1_err/n:.6f}")
print(f"u range: [{u_opt.min():.4f}, {u_opt.max():.4f}]")
print(f"{'='*50}")

print(f"\nDesmos equation string (copy this):")
print(f"x(t)=t*cos({theta_opt:.6f})-e^({M_opt:.6f}*|t|)*sin(0.3t)*sin({theta_opt:.6f})+{X_opt:.6f}")
print(f"y(t)=42+t*sin({theta_opt:.6f})+e^({M_opt:.6f}*|t|)*sin(0.3t)*cos({theta_opt:.6f})")

print(f"\nLatex submission format:")
latex = (f"\\left(t*\\cos({theta_opt:.6f})-e^{{{M_opt:.6f}\\left|t\\right|}}"
         f"\\cdot\\sin(0.3t)\\sin({theta_opt:.6f})+{X_opt:.6f},"
         f"42+"
         f"t*\\sin({theta_opt:.6f})+e^{{{M_opt:.6f}\\left|t\\right|}}"
         f"\\cdot\\sin(0.3t)\\cos({theta_opt:.6f})\\right)")
print(latex)
