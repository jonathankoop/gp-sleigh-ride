# GP Sleigh Ride

A 2D endless jump-and-run sleigh ride game powered by real-time **Gaussian Process (GP) regression and posterior sampling**.

## How to Play

Open `index.html` directly in any modern browser (no build step or server needed), or serve it locally with:

```bash
python3 -m http.server 8000
```

Then visit `http://localhost:8000`.

### Controls
- **Jump / Double-Jump (Reindeer Boost):** `Space`, `↑`, `W`, or click/tap the snow
- **Duck / Fast-Dive:** `↓` or `S`
- **Switch Kernels In-Game:** `1`–`6` (or click any kernel chip on the bottom dock)
- **Tune Hyperparameters Drawer:** `H` or `Tab`
- **Redraw Data:** `D`
- **Draw Posterior Sample:** `N`
- **Auto-Fit (Max LML):** `A`
- **Edit Points Mode:** `E`
- **Fullscreen:** `F` (or click **⛶ Fullscreen**)
- **Pause / Mute / Restart:** `P`, `M`, `R`

## Gaussian Process Features
- **6 Kernels:** RBF (Squared Exponential), Matérn 3/2, Matérn 1/2 (Ornstein-Uhlenbeck), Periodic, Locally Periodic, and Rational Quadratic.
- **Interactive Hyperparameters:** Adjust lengthscale $\ell$, signal std $\sigma_f$, noise std $\sigma_n$, data spacing $\Delta x$, and kernel-specific parameters ($p$ or $\alpha$) live—even mid-ride.
- **Redraw Data & Edit Points:** Click **Redraw Data** to sample a brand-new set of noisy terrain observations $(x_i, y_i)$, or toggle **Edit Points** to click directly on the canvas to add/remove observations.
- **Posterior Mean vs. Posterior Sample:** Ride smoothly on $\mu(x)$ or switch to a live Cholesky sample $f(x) \sim \mathcal{GP}(\mu, \Sigma)$ and click **Draw Posterior Sample** to sample new curves from the same posterior.
- **Auto-Fit (Max LML):** Optimizes hyperparameters to maximize the exact Log Marginal Likelihood $\log p(\mathbf{y} \mid X, \theta)$.
- **2σ Uncertainty Gifts:** Sparse data widens the $\pm 2\sigma(x)$ band and spawns high-value cyan `2σ` bonus gifts!
