# FlamApp AI - Research & Development Assignment

## Problem

Find the unknown variables (θ, M, X) in the given parametric curve equations:

```
x(t) = t * cos(θ) - e^(M|t|) * sin(0.3t) * sin(θ) + X
y(t) = 42 + t * sin(θ) + e^(M|t|) * sin(0.3t) * cos(θ)
```

**Given parameter ranges:**
- 0° < θ < 50°
- -0.05 < M < 0.05
- 0 < X < 100
- 6 < t < 60

**Dataset:** 1500 (x, y) points sampled on the curve (`xy_data.csv`)

---

## Solution

### Approach

The parametric curve can be understood as a **rotation by angle θ** of the vector `(t, e^(M|t|) * sin(0.3t))`, followed by a translation by `(X, 42)`:

```
[x - X,  y - 42]^T = R(θ) * [t,  e^(M|t|) * sin(0.3t)]^T
```

where R(θ) is the rotation matrix.

This geometric insight leads to a two-step optimization:

1. **Find θ and X**: Transform data into rotated coordinates `(u, v)` where:
   ```
   u = (x - X) * cos(θ) + (y - 42) * sin(θ)
   v = -(x - X) * sin(θ) + (y - 42) * cos(θ)
   ```
   
   For the correct (θ, X), u ≈ t (spans [6, 60]) and v ≈ e^(M|t|)·sin(0.3t).
   
   A grid search + Nelder-Mead refinement minimizes the error between v and
   e^(M|u|)·sin(0.3u) after sorting by u.

2. **Find M**: With (θ, X) fixed, optimize M by minimizing L1 error between
   observed v and predicted e^(M|u|)·sin(0.3u).

### Results

| Variable | Value |
|----------|-------|
| **θ** | **π/6 = 0.5235987756 rad (30°)** |
| **M** | **0.03** |
| **X** | **55** |

The parameters converged to exact rational/trigonometric values (θ = π/6, M = 0.03, X = 55), confirming they are the true underlying parameters.

### Accuracy

| Metric | Value |
|--------|-------|
| L1 total distance (x,y space) | 0.2444 |
| Mean distance per point | 0.000163 |
| Max deviation | 0.000475 |
| L1 error (v-space) | 0.0038 |
| MAE (v-space) | 0.000003 |

### Desmos Verification

Open the Desmos calculator and paste the equations:
[https://www.desmos.com/calculator/rfj91yrxob](https://www.desmos.com/calculator/rfj91yrxob)

```
x(t) = t*cos(0.523599) - e^(0.03*|t|)*sin(0.3t)*sin(0.523599) + 55
y(t) = 42 + t*sin(0.523599) + e^(0.03*|t|)*sin(0.3t)*cos(0.523599)
```

### Latex Submission

```
\left(t*\cos(0.523599)-e^{0.03\left|t\right|}\cdot\sin(0.3t)\sin(0.523599)+55,
42+t*\sin(0.523599)+e^{0.03\left|t\right|}\cdot\sin(0.3t)\cos(0.523599)\right)
```

## Files

| File | Description |
|------|-------------|
| `xy_data.csv` | Given dataset of 1500 (x, y) points on the curve |
| `fit_parameters.py` | Python script for parameter estimation |
| `README.md` | This file - explanation and results |
