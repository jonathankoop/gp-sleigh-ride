/**
 * Gaussian Process Regression & Posterior Sampling Engine
 * Pure JavaScript implementation with exact Cholesky decomposition,
 * 6 kernels, posterior sampling, and Log Marginal Likelihood (LML) auto-fitting.
 */

(function (global) {
const KERNELS = {
  rbf: {
    id: 'rbf',
    name: 'RBF (Squared Exp)',
    shortName: 'RBF',
    formula: 'σ_f² · exp(-r² / 2ℓ²)',
    description: 'Infinitely smooth rolling snow hills',
    extraParam: null,
    fn(x1, x2, p) {
      const r = x1 - x2;
      const sf2 = p.signalStd * p.signalStd;
      const l2 = p.lengthscale * p.lengthscale;
      return sf2 * Math.exp(-(r * r) / (2 * l2));
    },
  },
  matern32: {
    id: 'matern32',
    name: 'Matérn 3/2',
    shortName: 'Matérn 3/2',
    formula: 'σ_f²(1 + √3r/ℓ)exp(-√3r/ℓ)',
    description: 'Once-differentiable alpine ridges',
    extraParam: null,
    fn(x1, x2, p) {
      const r = Math.abs(x1 - x2);
      const sf2 = p.signalStd * p.signalStd;
      const s = (Math.sqrt(3) * r) / p.lengthscale;
      return sf2 * (1 + s) * Math.exp(-s);
    },
  },
  matern12: {
    id: 'matern12',
    name: 'Matérn 1/2 (OU)',
    shortName: 'Matérn 1/2',
    formula: 'σ_f² · exp(-|r| / ℓ)',
    description: 'Rough, jagged mogul slopes',
    extraParam: null,
    fn(x1, x2, p) {
      const r = Math.abs(x1 - x2);
      const sf2 = p.signalStd * p.signalStd;
      return sf2 * Math.exp(-r / p.lengthscale);
    },
  },
  periodic: {
    id: 'periodic',
    name: 'Periodic',
    shortName: 'Periodic',
    formula: 'σ_f² · exp(-2sin²(πr/p)/ℓ²)',
    description: 'Rhythmic repeating rollercoaster hills',
    extraParam: { key: 'period', label: 'Period (p)', min: 1.5, max: 10.0, step: 0.1, defaultVal: 4.5 },
    fn(x1, x2, p) {
      const r = Math.abs(x1 - x2);
      const sf2 = p.signalStd * p.signalStd;
      const s = Math.sin((Math.PI * r) / p.period);
      return sf2 * Math.exp((-2 * s * s) / (p.lengthscale * p.lengthscale));
    },
  },
  locallyPeriodic: {
    id: 'locallyPeriodic',
    name: 'Locally Periodic',
    shortName: 'Loc. Periodic',
    formula: 'Periodic(p, ℓ) × RBF(3ℓ)',
    description: 'Evolving waves that shift over distance',
    extraParam: { key: 'period', label: 'Period (p)', min: 1.5, max: 10.0, step: 0.1, defaultVal: 4.0 },
    fn(x1, x2, p) {
      const r = Math.abs(x1 - x2);
      const sf2 = p.signalStd * p.signalStd;
      const s = Math.sin((Math.PI * r) / p.period);
      const per = Math.exp((-2 * s * s) / (p.lengthscale * p.lengthscale));
      const decayL = p.lengthscale * 3.0;
      const rbf = Math.exp(-(r * r) / (2 * decayL * decayL));
      return sf2 * per * rbf;
    },
  },
  rationalQuadratic: {
    id: 'rationalQuadratic',
    name: 'Rational Quadratic',
    shortName: 'Rat. Quad',
    formula: 'σ_f²(1 + r² / 2αℓ²)^(-α)',
    description: 'Multi-scale blend of gentle valleys & bumps',
    extraParam: { key: 'alpha', label: 'Scale Mix (α)', min: 0.2, max: 5.0, step: 0.1, defaultVal: 1.0 },
    fn(x1, x2, p) {
      const r = x1 - x2;
      const sf2 = p.signalStd * p.signalStd;
      const alpha = Math.max(0.1, p.alpha);
      const denom = 2 * alpha * p.lengthscale * p.lengthscale;
      return sf2 * Math.pow(1 + (r * r) / denom, -alpha);
    },
  },
};

/**
 * Seeded PRNG (Mulberry32) so posterior draws stay smooth under hyperparameter tweaks
 * via the reparameterization trick (fixed standard normal noise z).
 */
function createRng(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Box-Muller standard normal draw */
function randn(rng) {
  let u = 0;
  let v = 0;
  while (u <= 1e-12) u = rng();
  while (v <= 1e-12) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

/**
 * Cholesky decomposition of symmetric positive-definite matrix A (flat Float64Array n x n).
 * Returns lower-triangular L (flat Float64Array) such that L * L^T = A + jitter * I.
 */
function cholesky(A, n, initialJitter = 1e-6) {
  const L = new Float64Array(n * n);
  let jitter = initialJitter;

  for (let attempt = 0; attempt < 7; attempt++) {
    L.fill(0);
    let ok = true;
    for (let i = 0; i < n; i++) {
      const rowI = i * n;
      for (let j = 0; j <= i; j++) {
        const rowJ = j * n;
        let sum = A[rowI + j];
        if (i === j) sum += jitter;
        for (let k = 0; k < j; k++) {
          sum -= L[rowI + k] * L[rowJ + k];
        }
        if (i === j) {
          if (sum <= 1e-12 || !Number.isFinite(sum)) {
            ok = false;
            break;
          }
          L[rowI + j] = Math.sqrt(sum);
        } else {
          L[rowI + j] = sum / L[rowJ + j];
        }
      }
      if (!ok) break;
    }
    if (ok) return L;
    jitter *= 10;
  }

  // Fallback diagonal
  L.fill(0);
  for (let i = 0; i < n; i++) {
    L[i * n + i] = Math.sqrt(Math.max(1e-4, A[i * n + i] + jitter));
  }
  return L;
}

/** Solve L * x = b for lower-triangular L */
function solveLower(L, b, n) {
  const x = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let sum = b[i];
    const row = i * n;
    for (let k = 0; k < i; k++) {
      sum -= L[row + k] * x[k];
    }
    x[i] = sum / L[row + i];
  }
  return x;
}

/** Solve L^T * x = b for lower-triangular L */
function solveUpperFromLower(L, b, n) {
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let sum = b[i];
    for (let k = i + 1; k < n; k++) {
      sum -= L[k * n + i] * x[k];
    }
    x[i] = sum / L[i * n + i];
  }
  return x;
}

/**
 * Exact Gaussian Process posterior on query points xs given training data (trainX, trainY).
 * Optional per-point noise array trainNoiseStd (falls back to params.noiseStd).
 */
function fitGPPosterior(trainX, trainY, xs, params, options = {}) {
  const kernel = KERNELS[params.kernel] || KERNELS.rbf;
  const n = trainX.length;
  const m = xs.length;
  const trainNoiseStd = options.trainNoiseStd || null;
  const computeSamples = options.computeSamples !== false;
  const numGhosts = options.numGhosts ?? 3;
  const sampleSeed = options.sampleSeed ?? 42;

  const mean = new Float64Array(m);
  const std = new Float64Array(m);

  // Prior-only path if no training points
  if (n === 0) {
    const Kss = new Float64Array(m * m);
    for (let i = 0; i < m; i++) {
      for (let j = 0; j <= i; j++) {
        const val = kernel.fn(xs[i], xs[j], params);
        Kss[i * m + j] = val;
        Kss[j * m + i] = val;
      }
      std[i] = Math.sqrt(Math.max(1e-8, Kss[i * m + i]));
    }
    let sample = new Float64Array(m);
    const ghosts = [];
    if (computeSamples) {
      const Lpost = cholesky(Kss, m, 1e-5);
      const rng = createRng(sampleSeed);
      sample = drawFromCholesky(mean, Lpost, m, rng);
      for (let g = 0; g < numGhosts; g++) {
        ghosts.push(drawFromCholesky(mean, Lpost, m, rng));
      }
    }
    return { mean, std, sample, ghosts, lml: 0 };
  }

  // 1. Build K_XX + sigma_n^2 I
  const K = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      const val = kernel.fn(trainX[i], trainX[j], params);
      K[i * n + j] = val;
      K[j * n + i] = val;
    }
    const ns = trainNoiseStd ? trainNoiseStd[i] : params.noiseStd;
    K[i * n + i] += ns * ns;
  }

  const L = cholesky(K, n, 1e-6);

  // 2. alpha = K^-1 y
  const tmpY = solveLower(L, trainY, n);
  const alpha = solveUpperFromLower(L, tmpY, n);

  // 3. Log Marginal Likelihood: -0.5 y^T alpha - sum(log(diag(L))) - 0.5 n log(2pi)
  let dataFit = 0;
  let logDet = 0;
  for (let i = 0; i < n; i++) {
    dataFit += trainY[i] * alpha[i];
    logDet += Math.log(Math.max(1e-12, L[i * n + i]));
  }
  const lml = -0.5 * dataFit - logDet - 0.5 * n * Math.log(2 * Math.PI);

  // 4. Cross covariance K_xX (m x n) and V = L^-1 K_Xx (stored column-wise: m columns of length n)
  const V = new Float64Array(m * n);
  const kVec = new Float64Array(n);

  for (let q = 0; q < m; q++) {
    const xq = xs[q];
    let mu = 0;
    for (let i = 0; i < n; i++) {
      const kv = kernel.fn(xq, trainX[i], params);
      kVec[i] = kv;
      mu += kv * alpha[i];
    }
    mean[q] = mu;

    // Solve L * v = kVec
    const vCol = solveLower(L, kVec, n);
    let vNorm2 = 0;
    const base = q * n;
    for (let i = 0; i < n; i++) {
      const vi = vCol[i];
      V[base + i] = vi;
      vNorm2 += vi * vi;
    }
    const kssDiag = kernel.fn(xq, xq, params);
    const variance = Math.max(1e-6, kssDiag - vNorm2);
    std[q] = Math.sqrt(variance);
  }

  // 5. Posterior covariance & samples (if requested)
  let sample = mean.slice();
  const ghosts = [];

  if (computeSamples) {
    const Sigma = new Float64Array(m * m);
    for (let i = 0; i < m; i++) {
      const baseI = i * n;
      for (let j = 0; j <= i; j++) {
        const baseJ = j * n;
        let dot = 0;
        for (let k = 0; k < n; k++) {
          dot += V[baseI + k] * V[baseJ + k];
        }
        const cov = kernel.fn(xs[i], xs[j], params) - dot;
        Sigma[i * m + j] = cov;
        Sigma[j * m + i] = cov;
      }
    }
    const Lpost = cholesky(Sigma, m, 1e-5);
    const rng = createRng(sampleSeed);
    sample = drawFromCholesky(mean, Lpost, m, rng);
    for (let g = 0; g < numGhosts; g++) {
      ghosts.push(drawFromCholesky(mean, Lpost, m, rng));
    }
  }

  return { mean, std, sample, ghosts, lml };
}

function drawFromCholesky(mean, L, m, rng) {
  const z = new Float64Array(m);
  for (let i = 0; i < m; i++) z[i] = randn(rng);

  const out = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    let sum = mean[i];
    const row = i * m;
    for (let k = 0; k <= i; k++) {
      sum += L[row + k] * z[k];
    }
    out[i] = sum;
  }
  return out;
}

/**
 * Compute only Log Marginal Likelihood for fast hyperparameter optimization.
 */
function computeLML(trainX, trainY, params) {
  const n = trainX.length;
  if (n < 2) return -Infinity;
  const kernel = KERNELS[params.kernel] || KERNELS.rbf;
  const K = new Float64Array(n * n);
  const ns2 = params.noiseStd * params.noiseStd;

  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      const val = kernel.fn(trainX[i], trainX[j], params);
      K[i * n + j] = val;
      K[j * n + i] = val;
    }
    K[i * n + i] += ns2;
  }

  const L = cholesky(K, n, 1e-6);
  const tmpY = solveLower(L, trainY, n);
  const alpha = solveUpperFromLower(L, tmpY, n);

  let dataFit = 0;
  let logDet = 0;
  for (let i = 0; i < n; i++) {
    dataFit += trainY[i] * alpha[i];
    logDet += Math.log(Math.max(1e-12, L[i * n + i]));
  }
  return -0.5 * dataFit - logDet - 0.5 * n * Math.log(2 * Math.PI);
}

/**
 * Auto-Fit hyperparameters by maximizing Log Marginal Likelihood
 * using coarse grid search + coordinate refinement.
 */
function optimizeHyperparameters(trainX, trainY, currentParams) {
  if (trainX.length < 3) return { ...currentParams };

  let bestParams = { ...currentParams };
  let bestLml = computeLML(trainX, trainY, bestParams);

  const lengthscales = [0.6, 1.0, 1.5, 2.2, 3.2, 4.2];
  const signalStds = [0.5, 0.85, 1.25, 1.7];
  const noiseStds = [0.1, 0.25, 0.45, 0.75];

  const kernelMeta = KERNELS[currentParams.kernel] || KERNELS.rbf;
  const extraVals = kernelMeta.extraParam
    ? kernelMeta.extraParam.key === 'period'
      ? [2.5, 4.0, 6.0, 8.0]
      : [0.4, 1.0, 2.5, 4.5]
    : [null];

  // Coarse grid
  for (const l of lengthscales) {
    for (const sf of signalStds) {
      for (const sn of noiseStds) {
        for (const ev of extraVals) {
          const cand = { ...currentParams, lengthscale: l, signalStd: sf, noiseStd: sn };
          if (ev !== null && kernelMeta.extraParam) {
            cand[kernelMeta.extraParam.key] = ev;
          }
          const lml = computeLML(trainX, trainY, cand);
          if (lml > bestLml) {
            bestLml = lml;
            bestParams = cand;
          }
        }
      }
    }
  }

  // Local coordinate refinement
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const steps = [
    { key: 'lengthscale', delta: 0.25, min: 0.4, max: 4.5 },
    { key: 'signalStd', delta: 0.15, min: 0.3, max: 2.2 },
    { key: 'noiseStd', delta: 0.08, min: 0.05, max: 1.2 },
  ];
  if (kernelMeta.extraParam) {
    steps.push({
      key: kernelMeta.extraParam.key,
      delta: kernelMeta.extraParam.key === 'period' ? 0.4 : 0.3,
      min: kernelMeta.extraParam.min,
      max: kernelMeta.extraParam.max,
    });
  }

  for (let round = 0; round < 3; round++) {
    const scale = Math.pow(0.5, round);
    for (const st of steps) {
      for (const dir of [-1, 1]) {
        const cand = {
          ...bestParams,
          [st.key]: Number(clamp(bestParams[st.key] + dir * st.delta * scale, st.min, st.max).toFixed(2)),
        };
        const lml = computeLML(trainX, trainY, cand);
        if (lml > bestLml) {
          bestLml = lml;
          bestParams = cand;
        }
      }
    }
  }

  return bestParams;
}

/**
 * Generate synthetic winter hill observations (x, y) over [xStart, xEnd]
 * using a random mixture of smooth waves + noise so any kernel has interesting structure to fit.
 */
function generateDataPoints(xStart, xEnd, spacing, seed, existingPoints = []) {
  const rng = createRng(seed);
  // Latent hill generator parameters derived from seed
  const f1 = 0.28 + rng() * 0.25;
  const f2 = 0.65 + rng() * 0.45;
  const f3 = 1.25 + rng() * 0.5;
  const p1 = rng() * Math.PI * 2;
  const p2 = rng() * Math.PI * 2;
  const p3 = rng() * Math.PI * 2;
  const a1 = 0.55 + rng() * 0.55;
  const a2 = 0.3 + rng() * 0.4;
  const a3 = 0.15 + rng() * 0.25;

  const obsRng = createRng((seed ^ Math.floor(xStart * 1009 + 17)) >>> 0);
  const pts = existingPoints.slice();
  let x = xStart;
  while (x <= xEnd) {
    const jitterX = (obsRng() - 0.5) * spacing * 0.45;
    const px = x + jitterX;
    const trueY =
      a1 * Math.sin(f1 * px + p1) +
      a2 * Math.cos(f2 * px + p2) +
      a3 * Math.sin(f3 * px + p3);
    const obsNoise = randn(obsRng) * 0.28;
    const py = Math.max(-2.1, Math.min(2.1, trueY + obsNoise));
    pts.push({ x: px, y: py });
    x += spacing;
  }

  pts.sort((a, b) => a.x - b.x);
  return pts;
}

global.GPEngine = {
  KERNELS,
  createRng,
  randn,
  cholesky,
  fitGPPosterior,
  computeLML,
  optimizeHyperparameters,
  generateDataPoints,
};
})(window);
