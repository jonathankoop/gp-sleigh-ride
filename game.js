const {
  KERNELS,
  fitGPPosterior,
  optimizeHyperparameters,
  generateDataPoints,
  createRng,
} = window.GPEngine;

const KERNEL_IDS = Object.keys(KERNELS);

// ============================================================================
// Web Audio Festive Retro Synthesizer
// ============================================================================
class SoundFX {
  constructor() {
    this.ctx = null;
    this.muted = false;
  }
  ensure() {
    if (this.muted) return null;
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC) this.ctx = new AC();
    }
    if (this.ctx && this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }
  tone(freq, dur, type = 'sine', vol = 0.08, slideTo = null, delay = 0) {
    const ctx = this.ensure();
    if (!ctx) return;
    const now = ctx.currentTime + delay;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, now);
    if (slideTo !== null) {
      osc.frequency.exponentialRampToValueAtTime(Math.max(40, slideTo), now + dur);
    }
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(vol, now + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + dur + 0.02);
  }
  jump(isDouble = false) {
    if (isDouble) {
      this.tone(520, 0.12, 'triangle', 0.08, 880);
      this.tone(784, 0.14, 'sine', 0.06, 1174, 0.04);
    } else {
      this.tone(260, 0.14, 'triangle', 0.09, 520);
    }
  }
  gift(combo = 1, bonus = false) {
    const base = 523.25 * Math.pow(1.06, Math.min(combo - 1, 10));
    this.tone(base, 0.12, 'sine', 0.09);
    this.tone(base * 1.25, 0.16, 'triangle', 0.08, null, 0.055);
    if (bonus) this.tone(base * 1.5, 0.22, 'sine', 0.09, null, 0.11);
  }
  milestone() {
    [523.25, 659.25, 783.99, 1046.5].forEach((f, i) => {
      this.tone(f, 0.14, 'triangle', 0.07, null, i * 0.065);
    });
  }
  crash() {
    this.tone(180, 0.26, 'sawtooth', 0.11, 55);
    this.tone(110, 0.3, 'square', 0.07, 40, 0.03);
  }
  refit() {
    this.tone(440, 0.07, 'sine', 0.04, 620);
  }
}

// ============================================================================
// Infinite GP Terrain Manager
// ============================================================================
class GPTerrain {
  constructor() {
    this.gridStep = 0.25;
    this.dataSeed = Math.floor(Math.random() * 1e9);
    this.sampleSeed = 1927;
    this.dataSpacing = 2.1;

    this.params = {
      kernel: 'rbf',
      lengthscale: 1.6,
      signalStd: 1.05,
      noiseStd: 0.25,
      period: 4.5,
      alpha: 1.0,
    };

    this.rideMode = 'mean';
    this.dataPoints = [];
    this.maxDataX = -4;
    this.startX = -3;
    this.mean = [];
    this.std = [];
    this.sample = [];
    this.ghosts = [[], [], []];
    this.lml = 0;

    this.redrawData();
  }

  redrawData(originX = 0) {
    this.dataSeed = Math.floor(Math.random() * 1e9) + 1;
    this.dataPoints = [];
    this.maxDataX = originX - 6;
    this.ensureDataUpTo(originX + 46);
    this.refitFrom(originX - 4, originX + 34);
  }

  resamplePosterior(originX = 0) {
    this.sampleSeed = (this.sampleSeed * 1664525 + 1013904223) >>> 0;
    this.refitFrom(originX - 4, originX + 34);
  }

  ensureDataUpTo(targetX) {
    if (this.maxDataX >= targetX) return;
    const chunkStart = this.maxDataX + this.dataSpacing;
    const chunkEnd = targetX + 14;
    this.dataPoints = generateDataPoints(
      chunkStart,
      chunkEnd,
      this.dataSpacing,
      this.dataSeed,
      this.dataPoints
    );
    this.maxDataX = chunkEnd;
  }

  addUserPoint(x, y, camX) {
    const idx = this.dataPoints.findIndex((p) => Math.hypot(p.x - x, p.y - y) < 0.45);
    if (idx !== -1) {
      this.dataPoints.splice(idx, 1);
    } else {
      this.dataPoints.push({
        x,
        y: Math.max(-2.4, Math.min(2.4, y)),
        userAdded: true,
      });
      this.dataPoints.sort((a, b) => a.x - b.x);
    }
    this.refitFrom(camX - 4, camX + 34);
  }

  getVisibleTrainData(xMin, xMax) {
    const trainX = [];
    const trainY = [];
    for (let i = 0; i < this.dataPoints.length; i++) {
      const p = this.dataPoints[i];
      if (p.x >= xMin && p.x <= xMax) {
        trainX.push(p.x);
        trainY.push(p.y);
      }
    }
    return { trainX, trainY };
  }

  autoFit(camX) {
    const { trainX, trainY } = this.getVisibleTrainData(camX - 4, camX + 28);
    if (trainX.length < 3) return this.params;
    this.params = optimizeHyperparameters(trainX, trainY, this.params);
    this.refitFrom(camX - 4, camX + 34);
    return this.params;
  }

  refitFrom(xStart, xEnd) {
    this.ensureDataUpTo(xEnd + 12);
    const alignedStart = Math.floor(xStart / this.gridStep) * this.gridStep;
    const count = Math.ceil((xEnd - alignedStart) / this.gridStep) + 1;
    const xs = new Float64Array(count);
    for (let i = 0; i < count; i++) {
      xs[i] = alignedStart + i * this.gridStep;
    }

    const { trainX, trainY } = this.getVisibleTrainData(alignedStart - 8, xEnd + 8);
    const res = fitGPPosterior(trainX, trainY, xs, this.params, {
      computeSamples: true,
      numGhosts: 3,
      sampleSeed: this.sampleSeed,
    });

    this.startX = alignedStart;
    this.mean = Array.from(res.mean);
    this.std = Array.from(res.std);
    this.sample = Array.from(res.sample);
    this.ghosts = res.ghosts.map((g) => Array.from(g));
    this.lml = res.lml;
  }

  get endX() {
    return this.startX + (this.mean.length - 1) * this.gridStep;
  }

  extendIfNeeded(sleighX) {
    const pruneBefore = sleighX - 20;
    if (this.dataPoints.length > 70 && this.dataPoints[0].x < pruneBefore) {
      let cut = 0;
      while (cut < this.dataPoints.length && this.dataPoints[cut].x < pruneBefore) cut++;
      if (cut > 0) this.dataPoints.splice(0, cut);
    }

    if (this.startX < sleighX - 12 && this.mean.length > 100) {
      const drop = Math.floor((sleighX - 9 - this.startX) / this.gridStep);
      if (drop > 0 && drop < this.mean.length - 24) {
        this.startX += drop * this.gridStep;
        this.mean.splice(0, drop);
        this.std.splice(0, drop);
        this.sample.splice(0, drop);
        for (let g = 0; g < this.ghosts.length; g++) this.ghosts[g].splice(0, drop);
      }
    }

    if (this.endX > sleighX + 24) return;

    const chunkLen = 10;
    const overlapSteps = 4;
    const newSteps = Math.round(chunkLen / this.gridStep);
    const oldEndX = this.endX;
    const chunkStartX = oldEndX - overlapSteps * this.gridStep;
    const totalSteps = overlapSteps + newSteps;

    this.ensureDataUpTo(oldEndX + chunkLen + 12);

    const xs = new Float64Array(totalSteps + 1);
    for (let i = 0; i <= totalSteps; i++) xs[i] = chunkStartX + i * this.gridStep;

    const { trainX, trainY } = this.getVisibleTrainData(chunkStartX - 8, oldEndX + chunkLen + 8);
    const baseRes = fitGPPosterior(trainX, trainY, xs, this.params, { computeSamples: false });

    const pinX = trainX.slice();
    const pinY = trainY.slice();
    const pinNoise = new Array(trainX.length).fill(this.params.noiseStd);
    const lastIdx = this.sample.length - 1;
    for (const off of [2, 1, 0]) {
      const idx = Math.max(0, lastIdx - off);
      pinX.push(this.startX + idx * this.gridStep);
      pinY.push(this.sample[idx]);
      pinNoise.push(0.006);
    }

    const chunkSeed = (this.sampleSeed ^ Math.floor(oldEndX * 997)) >>> 0;
    const sampRes = fitGPPosterior(pinX, pinY, xs, this.params, {
      trainNoiseStd: pinNoise,
      computeSamples: true,
      numGhosts: 3,
      sampleSeed: chunkSeed,
    });

    const oldLen = this.mean.length;
    for (let i = 0; i <= overlapSteps; i++) {
      const idx = oldLen - 1 - overlapSteps + i;
      if (idx >= 0 && idx < oldLen) {
        const t = i / overlapSteps;
        const w = t * t * (3 - 2 * t);
        this.mean[idx] = this.mean[idx] * (1 - w) + baseRes.mean[i] * w;
        this.std[idx] = this.std[idx] * (1 - w) + baseRes.std[i] * w;
      }
    }

    for (let i = overlapSteps + 1; i <= totalSteps; i++) {
      this.mean.push(baseRes.mean[i]);
      this.std.push(baseRes.std[i]);
      this.sample.push(sampRes.sample[i]);
      for (let g = 0; g < 3; g++) this.ghosts[g].push(sampRes.ghosts[g][i]);
    }
    this.lml = baseRes.lml;
  }

  sampleArray(arr, x) {
    if (arr.length === 0) return 0;
    const fIdx = (x - this.startX) / this.gridStep;
    const i0 = Math.floor(fIdx);
    if (i0 <= 0) return arr[0];
    if (i0 >= arr.length - 1) return arr[arr.length - 1];
    const t = fIdx - i0;
    const p0 = arr[Math.max(0, i0 - 1)];
    const p1 = arr[i0];
    const p2 = arr[Math.min(arr.length - 1, i0 + 1)];
    const p3 = arr[Math.min(arr.length - 1, i0 + 2)];
    const t2 = t * t;
    const t3 = t2 * t;
    return (
      0.5 *
      (2 * p1 +
        (-p0 + p2) * t +
        (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
        (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
    );
  }

  getMean(x) { return this.sampleArray(this.mean, x); }
  getStd(x) { return Math.max(0.02, this.sampleArray(this.std, x)); }
  getSurfaceY(x) { return this.sampleArray(this.rideMode === 'sample' ? this.sample : this.mean, x); }
  getSlope(x) {
    const eps = 0.06;
    return (this.getSurfaceY(x + eps) - this.getSurfaceY(x - eps)) / (2 * eps);
  }
}

// ============================================================================
// Main Fullscreen Sleigh Ride Game
// ============================================================================
class SleighGame {
  constructor() {
    this.canvas = document.getElementById('gameCanvas');
    this.ctx = this.canvas.getContext('2d');
    this.sfx = new SoundFX();
    this.terrain = new GPTerrain();

    this.pxPerUnitX = 76;
    this.pxPerUnitY = 66;
    this.isMobile = false;
    this.starSprite = null;
    this.starSpriteR = 0;
    this.skySprite = null;
    this.snowGrad = null;
    this._hudCache = { dist: '', gifts: -1, score: -1, best: -1, lml: '', formula: '' };
    // Reusable typed buffers for single-pass GP curve rendering
    this._bufCap = 256;
    this._bufSX = new Float32Array(256);
    this._bufMeanY = new Float32Array(256);
    this._bufSurfY = new Float32Array(256);
    this._bufStdPx = new Float32Array(256);

    this.state = 'ready';
    this.editDataMode = false;
    this.drawerOpen = false;
    this.showBand = true;
    this.showGhosts = true;
    this.showData = true;
    this.toastBanner = null;

    this.bestScore = 0;
    try { this.bestScore = Number(localStorage.getItem('gp_sleigh_best') || 0); } catch (_) {}

    this.initEntities();
    this.initSnowflakes();
    this.bindUI();
    this.bindInputs();
    this.resize();
    this.updateHUD();
    this.syncControlsFromParams();

    // Hide touch controls initially while in ready state
    this.updateOverlay();
    this.lastTime = performance.now();
    requestAnimationFrame((t) => this.loop(t));
  }

  initEntities() {
    this.sleigh = {
      x: 0,
      y: this.terrain.getSurfaceY(0),
      vy: 0,
      speed: 4.5,
      grounded: true,
      ducking: false,
      jumpsLeft: 2,
      coyoteTimer: 0,
      jumpBuffer: 0,
      angle: 0,
      invulnTimer: 0,
      scarfPhase: 0,
    };
    this.camX = -2.6;
    this.distance = 0;
    this.giftsCollected = 0;
    this.giftPoints = 0;
    this.combo = 0;
    this.comboTimer = 0;
    this.nextMilestone = 250;
    this.oliebolIntroSpawned = false;
    this.shakeTimer = 0;

    this.obstacles = [];
    this.throwers = [];
    this.oliebollen = [];
    this.gifts = [];
    this.particles = [];
    this.popups = [];
    this.nextSpawnX = 7.5;
    this.spawnAhead(36);
  }

  initSnowflakes() {
    const rng = createRng(1927);
    this.snowflakes = Array.from({ length: 90 }, () => ({
      x: rng(),
      y: rng(),
      r: 1.1 + rng() * 2.4,
      vx: -0.018 - rng() * 0.035,
      vy: 0.035 + rng() * 0.075,
      alpha: 0.35 + rng() * 0.5,
    }));
    this.stars = Array.from({ length: 45 }, () => ({
      x: rng(),
      y: rng() * 0.5,
      r: 0.6 + rng() * 1.3,
      twinkle: rng() * Math.PI * 2,
    }));
    // Hanging cotton-ball strands echoing the office photo
    this.cottonStrands = [0.055, 0.14, 0.87, 0.945].map((xFrac, idx) => ({
      xFrac,
      balls: Array.from({ length: 6 + (idx % 2) }, (_, k) => ({
        yFrac: 0.08 + k * 0.095 + (idx % 2) * 0.03,
        r: 4.5 + ((k + idx) % 3) * 1.4,
        phase: idx * 1.7 + k * 0.6,
      })),
    }));
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    this.isMobile =
      (window.matchMedia && window.matchMedia('(pointer: coarse)').matches) ||
      rect.width < 768;
    const maxDpr = this.isMobile ? 1.5 : 2;
    const dpr = Math.min(window.devicePixelRatio || 1, maxDpr);
    this.w = rect.width;
    this.h = rect.height;
    this.dpr = dpr;
    this.canvas.width = Math.round(this.w * dpr);
    this.canvas.height = Math.round(this.h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Responsive scale so iPhone portrait, landscape & desktop all have comfortable sightlines
    const isPortrait = this.h > this.w;
    this.pxPerUnitX = isPortrait
      ? Math.max(44, Math.min(64, this.w / 7.8))
      : Math.max(52, Math.min(92, this.w / 14.5));
    this.pxPerUnitY = Math.max(42, Math.min(80, this.h / 9.2));

    this.buildStaticSprites();
  }

  /** Pre-render static sky backdrop & 14-point paper star sprite ONCE on resize (huge iOS Safari FPS win!) */
  buildStaticSprites() {
    const w = Math.max(1, Math.round(this.w));
    const h = Math.max(1, Math.round(this.h));

    // 1. Pre-rendered sky gradient + skylight blue & warm amber glows
    const skyCanvas = document.createElement('canvas');
    skyCanvas.width = w;
    skyCanvas.height = h;
    const sctx = skyCanvas.getContext('2d');
    const skyGrad = sctx.createLinearGradient(0, 0, w * 0.45, h);
    skyGrad.addColorStop(0, '#d2e6fa');
    skyGrad.addColorStop(0.45, '#fdf3e2');
    skyGrad.addColorStop(1, '#fae0b8');
    sctx.fillStyle = skyGrad;
    sctx.fillRect(0, 0, w, h);

    const blueGlow = sctx.createRadialGradient(w * 0.12, 0, 10, w * 0.12, 0, w * 0.36);
    blueGlow.addColorStop(0, 'rgba(37, 130, 230, 0.22)');
    blueGlow.addColorStop(1, 'rgba(37, 130, 230, 0)');
    sctx.fillStyle = blueGlow;
    sctx.fillRect(0, 0, w * 0.55, h * 0.48);

    const amberGlow = sctx.createRadialGradient(w * 0.78, h * 0.12, 12, w * 0.78, h * 0.12, w * 0.44);
    amberGlow.addColorStop(0, 'rgba(245, 158, 11, 0.24)');
    amberGlow.addColorStop(0.5, 'rgba(253, 224, 150, 0.14)');
    amberGlow.addColorStop(1, 'rgba(253, 224, 150, 0)');
    sctx.fillStyle = amberGlow;
    sctx.fillRect(w * 0.2, 0, w * 0.8, h * 0.62);
    this.skySprite = skyCanvas;

    // 2. Cached snow fill gradient
    const snowGrad = this.ctx.createLinearGradient(0, h * 0.36, 0, h);
    snowGrad.addColorStop(0, 'rgba(255, 252, 245, 0.48)');
    snowGrad.addColorStop(0.35, 'rgba(253, 241, 220, 0.24)');
    snowGrad.addColorStop(1, 'rgba(217, 119, 6, 0.05)');
    this.snowGrad = snowGrad;

    // 3. Pre-render the exact 14-point backlit accordion paper star to an offscreen sprite!
    const R = Math.min(84, Math.max(42, h * (this.isMobile ? 0.11 : 0.14)));
    this.starSpriteR = R;
    const pad = Math.ceil(R * 2.05);
    const size = pad * 2;
    const dpr = this.dpr || 1;
    const starCanvas = document.createElement('canvas');
    starCanvas.width = Math.round(size * dpr);
    starCanvas.height = Math.round(size * dpr);
    const ctx = starCanvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.translate(pad, pad);

    const halo = ctx.createRadialGradient(0, 0, R * 0.15, 0, 0, R * 1.9);
    halo.addColorStop(0, 'rgba(255, 248, 196, 0.88)');
    halo.addColorStop(0.45, 'rgba(245, 180, 40, 0.32)');
    halo.addColorStop(1, 'rgba(245, 180, 40, 0)');
    ctx.fillStyle = halo;
    ctx.beginPath(); ctx.arc(0, 0, R * 1.9, 0, Math.PI * 2); ctx.fill();

    const innerR = R * 0.48;
    const pts = 14;
    const step = (Math.PI * 2) / pts;
    const half = step * 0.5;

    ctx.save();
    ctx.shadowColor = 'rgba(92, 62, 18, 0.28)';
    ctx.shadowBlur = 12;
    ctx.shadowOffsetY = 4;
    ctx.beginPath();
    for (let i = 0; i < pts; i++) {
      const aLeft = -Math.PI / 2 + i * step;
      const aMid = aLeft + half;
      const lx = Math.cos(aLeft) * innerR, ly = Math.sin(aLeft) * innerR;
      const tipX = Math.cos(aMid) * R, tipY = Math.sin(aMid) * R;
      if (i === 0) ctx.moveTo(lx, ly); else ctx.lineTo(lx, ly);
      ctx.lineTo(tipX, tipY);
    }
    ctx.closePath();
    ctx.fillStyle = '#e8cc6a';
    ctx.fill();
    ctx.restore();

    for (let i = 0; i < pts; i++) {
      const aLeft = -Math.PI / 2 + i * step;
      const aMid = aLeft + half;
      const aRight = aLeft + step;
      const tipX = Math.cos(aMid) * R, tipY = Math.sin(aMid) * R;
      const lx = Math.cos(aLeft) * innerR, ly = Math.sin(aLeft) * innerR;
      const rx = Math.cos(aRight) * innerR, ry = Math.sin(aRight) * innerR;
      const topBias = 0.5 - 0.5 * Math.sin(aMid);

      const gradL = ctx.createLinearGradient(0, 0, tipX, tipY);
      gradL.addColorStop(0, '#fffdf0');
      gradL.addColorStop(0.28, '#fce277');
      gradL.addColorStop(0.7, topBias > 0.45 ? '#e6c453' : '#dbb746');
      gradL.addColorStop(1, '#c49d32');
      ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(lx, ly); ctx.lineTo(tipX, tipY); ctx.closePath();
      ctx.fillStyle = gradL; ctx.fill();

      const gradR = ctx.createLinearGradient(0, 0, tipX, tipY);
      gradR.addColorStop(0, '#fef09b');
      gradR.addColorStop(0.28, '#e2be4e');
      gradR.addColorStop(0.7, '#c7a034');
      gradR.addColorStop(1, '#a98222');
      ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(tipX, tipY); ctx.lineTo(rx, ry); ctx.closePath();
      ctx.fillStyle = gradR; ctx.fill();

      ctx.strokeStyle = 'rgba(130, 96, 28, 0.62)'; ctx.lineWidth = 0.9;
      ctx.beginPath(); ctx.moveTo(lx, ly); ctx.lineTo(tipX, tipY); ctx.lineTo(rx, ry); ctx.stroke();

      ctx.strokeStyle = 'rgba(116, 84, 22, 0.58)'; ctx.lineWidth = 1.05;
      ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(tipX, tipY); ctx.stroke();

      ctx.fillStyle = 'rgba(105, 76, 18, 0.45)';
      for (let d = 0.24; d <= 0.84; d += 0.12) {
        ctx.beginPath(); ctx.arc(tipX * d, tipY * d, 0.75, 0, Math.PI * 2); ctx.fill();
      }
    }

    for (let i = 0; i < pts; i++) {
      const aVal = -Math.PI / 2 + i * step;
      const vx = Math.cos(aVal) * innerR, vy = Math.sin(aVal) * innerR;
      const vGrad = ctx.createLinearGradient(0, 0, vx, vy);
      vGrad.addColorStop(0, '#ffffff');
      vGrad.addColorStop(0.65, 'rgba(255, 250, 205, 0.92)');
      vGrad.addColorStop(1, 'rgba(255, 244, 170, 0.45)');
      ctx.strokeStyle = vGrad; ctx.lineWidth = 1.65;
      ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(vx, vy); ctx.stroke();
    }

    const coreGlow = ctx.createRadialGradient(0, 0, 0.5, 0, 0, R * 0.24);
    coreGlow.addColorStop(0, '#ffffff');
    coreGlow.addColorStop(0.35, 'rgba(255, 250, 200, 0.72)');
    coreGlow.addColorStop(1, 'rgba(255, 240, 150, 0)');
    ctx.fillStyle = coreGlow; ctx.beginPath(); ctx.arc(0, 0, R * 0.24, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.arc(0, 0, Math.max(2.4, R * 0.045), 0, Math.PI * 2); ctx.fill();

    this.starSprite = starCanvas;
    this.starSpriteSize = size;
  }

  worldToScreenX(wx) {
    return (wx - this.camX) * this.pxPerUnitX;
  }

  worldToScreenY(wy) {
    // Keep horizon slightly above bottom dock so hills stay centered in the open sky
    const baseline = this.h * 0.58;
    return baseline - wy * this.pxPerUnitY;
  }

  screenToWorld(sx, sy) {
    const baseline = this.h * 0.58;
    return {
      x: sx / this.pxPerUnitX + this.camX,
      y: (baseline - sy) / this.pxPerUnitY,
    };
  }

  get totalScore() {
    return Math.floor(this.distance) + this.giftPoints;
  }

  showToast(text, color = '#38bdf8') {
    this.toastBanner = { text, color, timer: 1.6 };
  }

  setDrawerOpen(open) {
    this.drawerOpen = open;
    document.getElementById('gpDrawer').classList.toggle('hidden', !open);
    document.getElementById('btnToggleDrawer').classList.toggle('active', open);
    this.updateOverlay();
  }

  toggleFullscreen() {
    const root = document.getElementById('gameRoot') || document.documentElement;
    if (!document.fullscreenElement) {
      if (root.requestFullscreen) {
        root.requestFullscreen().catch(() => {});
      }
    } else if (document.exitFullscreen) {
      document.exitFullscreen().catch(() => {});
    }
  }

  startRun() {
    if (this.state === 'gameover') {
      this.resetRun(false);
    }
    this.state = 'playing';
    this.editDataMode = false;
    this.updateOverlay();
    this.updateEditButton();
  }

  resetRun(redrawNewData = false) {
    if (redrawNewData) {
      this.terrain.redrawData(0);
    } else {
      this.terrain.refitFrom(-4, 34);
    }
    this.initEntities();
    this.state = 'playing';
    this.updateOverlay();
    this.updateHUD();
  }

  togglePause() {
    if (this.state === 'playing') {
      this.state = 'paused';
      this.updateOverlay();
    } else if (this.state === 'paused') {
      this.state = 'playing';
      this.editDataMode = false;
      this.updateOverlay();
      this.updateEditButton();
    }
  }

  triggerJump() {
    if (this.state === 'ready' || this.state === 'gameover') {
      this.startRun();
      return;
    }
    if (this.state !== 'playing') return;
    this.sleigh.jumpBuffer = 0.11;
  }

  executeJump(isDouble) {
    this.sleigh.vy = isDouble ? 7.9 : 8.8;
    this.sleigh.grounded = false;
    this.sleigh.coyoteTimer = 0;
    this.sleigh.jumpBuffer = 0;
    this.sleigh.jumpsLeft = isDouble ? 0 : 1;
    this.sfx.jump(isDouble);

    const sx = this.worldToScreenX(this.sleigh.x);
    const sy = this.worldToScreenY(this.sleigh.y);
    const color = isDouble ? '#f59e0b' : '#38bdf8';
    for (let i = 0; i < (isDouble ? 14 : 9); i++) {
      this.particles.push({
        x: sx - 10 + (Math.random() - 0.5) * 14,
        y: sy + (Math.random() - 0.5) * 6,
        vx: -40 - Math.random() * 90,
        vy: 10 + (Math.random() - 0.5) * 80,
        life: 0.35 + Math.random() * 0.25,
        maxLife: 0.6,
        r: isDouble ? 3.2 : 2.5,
        color,
      });
    }
  }

  spawnAhead(limitX) {
    while (this.nextSpawnX < limitX) {
      const x = this.nextSpawnX;
      const difficulty = Math.min(1, this.distance / 1200);
      const roll = Math.random();

      const oliebolUnlocked = this.totalScore >= 250;
      // Guarantee the very first Dutch Oliebollenkraam appears right after passing 250 points!
      const forceFirstStand = oliebolUnlocked && !this.oliebolIntroSpawned && x > this.sleigh.x + 7.5;

      if (forceFirstStand || (oliebolUnlocked && roll >= 0.74)) {
        // Extra Challenge (unlocked at 250+ pts): Typically Dutch Oliebollenkraam + Tilburger tossing an oliebol!
        this.oliebolIntroSpawned = true;
        this.throwers.push({
          x: x + 1.6,
          thrown: false,
          throwAnim: 0,
          seed: Math.floor(Math.random() * 1000),
        });
        // Bonus gift along the jump arc over the incoming oliebol
        this.gifts.push({
          x: x - 0.8,
          offsetY: 1.45,
          collected: false,
          bonus: false,
          colorIdx: 1,
          bobPhase: Math.random() * Math.PI * 2,
        });
      } else if (roll < (oliebolUnlocked ? 0.32 : 0.44)) {
        this.obstacles.push({
          type: 'tree',
          x,
          height: 0.92 + Math.random() * 0.32,
          width: 0.46,
          offsetY: 0,
        });
        for (let k = -1; k <= 1; k++) {
          this.gifts.push({
            x: x + k * 0.85,
            offsetY: 1.55 - Math.abs(k) * 0.32,
            collected: false,
            bonus: false,
            colorIdx: Math.floor(Math.random() * 3),
            bobPhase: Math.random() * Math.PI * 2,
          });
        }
      } else if (roll < (oliebolUnlocked ? 0.54 : 0.72)) {
        this.obstacles.push({
          type: 'snowman',
          x,
          height: 0.95,
          width: 0.52,
          offsetY: 0,
        });
        const sigma = this.terrain.getStd(x + 1.8);
        this.gifts.push({
          x: x + 1.8,
          offsetY: Math.max(1.15, Math.min(2.6, 1.35 * sigma + 0.7)),
          collected: false,
          bonus: sigma > 0.42,
          colorIdx: 1,
          bobPhase: Math.random() * Math.PI * 2,
        });
      } else {
        // Swooping Seagull — flies safely above the sleigh when riding on the snow,
        // acting as a mid-air hazard if you jump up into it!
        this.obstacles.push({
          type: 'seagull',
          x,
          height: 0.44,
          width: 0.68,
          offsetY: 1.24,
          wingPhase: Math.random() * Math.PI * 2,
        });
        // Ground-level gifts directly beneath the seagull to reward staying low!
        this.gifts.push({
          x: x - 0.4,
          offsetY: 0.32,
          collected: false,
          bonus: false,
          colorIdx: 2,
          bobPhase: Math.random() * Math.PI * 2,
        });
        this.gifts.push({
          x: x + 0.4,
          offsetY: 0.32,
          collected: false,
          bonus: false,
          colorIdx: 0,
          bobPhase: Math.random() * Math.PI * 2,
        });
      }

      if (Math.random() < 0.55) {
        const gx = x + 2.7 + Math.random() * 1.1;
        const sigma = this.terrain.getStd(gx);
        const isHighUnc = sigma > 0.45;
        this.gifts.push({
          x: gx,
          offsetY: isHighUnc ? Math.min(2.7, 1.6 * sigma + 0.65) : 0.45 + Math.random() * 0.7,
          collected: false,
          bonus: isHighUnc,
          colorIdx: Math.floor(Math.random() * 3),
          bobPhase: Math.random() * Math.PI * 2,
        });
      }

      const minGap = 4.6 - difficulty * 1.05;
      const maxGap = 7.4 - difficulty * 1.5;
      this.nextSpawnX += minGap + Math.random() * (maxGap - minGap);
    }
  }

  onTerrainMutated() {
    const surfY = this.terrain.getSurfaceY(this.sleigh.x);
    if (this.sleigh.y < surfY) {
      this.sleigh.y = surfY;
      this.sleigh.vy = Math.max(0, this.sleigh.vy);
      this.sleigh.grounded = true;
    } else if (this.state !== 'playing') {
      this.sleigh.y = surfY;
    }
    if (this.state === 'playing') {
      this.sleigh.invulnTimer = Math.max(this.sleigh.invulnTimer, 0.75);
    }
    this.updateHUD();
  }

  selectKernel(kernelId) {
    if (!KERNELS[kernelId]) return;
    this.terrain.params.kernel = kernelId;
    this.syncControlsFromParams();
    this.terrain.refitFrom(this.camX - 3, this.camX + 34);
    this.onTerrainMutated();
    this.sfx.refit();
    this.showToast(`Kernel: ${KERNELS[kernelId].name}`, '#38bdf8');
  }

  update(dt) {
    for (const s of this.snowflakes) {
      s.x += (s.vx - (this.state === 'playing' ? 0.08 : 0)) * dt;
      s.y += s.vy * dt;
      if (s.x < 0) s.x += 1;
      if (s.y > 1) {
        s.y = 0;
        s.x = Math.random();
      }
    }

    for (let i = this.particles.length - 1; i >= 0; i--) {
      const p = this.particles[i];
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.vy += 220 * dt;
      p.life -= dt;
      if (p.life <= 0) this.particles.splice(i, 1);
    }
    for (let i = this.popups.length - 1; i >= 0; i--) {
      const pop = this.popups[i];
      pop.y -= 36 * dt;
      pop.life -= dt;
      if (pop.life <= 0) this.popups.splice(i, 1);
    }
    if (this.shakeTimer > 0) this.shakeTimer = Math.max(0, this.shakeTimer - dt);
    if (this.toastBanner) {
      this.toastBanner.timer -= dt;
      if (this.toastBanner.timer <= 0) this.toastBanner = null;
    }

    if (this.state !== 'playing') {
      const slope = this.terrain.getSlope(this.sleigh.x);
      this.sleigh.angle = Math.max(-0.5, Math.min(0.5, -Math.atan(slope)));
      this.sleigh.scarfPhase += dt * 4;
      return;
    }

    this.sleigh.speed = Math.min(8.4, 4.5 + this.distance * 0.0022);
    const dx = this.sleigh.speed * dt;
    this.sleigh.x += dx;
    this.distance += dx * 2.5;
    this.camX = this.sleigh.x - 2.6;
    this.sleigh.scarfPhase += dt * (7 + this.sleigh.speed);

    if (this.sleigh.invulnTimer > 0) {
      this.sleigh.invulnTimer = Math.max(0, this.sleigh.invulnTimer - dt);
    }
    if (this.comboTimer > 0) {
      this.comboTimer -= dt;
      if (this.comboTimer <= 0) this.combo = 0;
    }

    this.terrain.extendIfNeeded(this.sleigh.x);
    this.spawnAhead(this.sleigh.x + 36);

    if (this.distance >= this.nextMilestone) {
      this.sfx.milestone();
      const tiuMilestones = [
        'Oude Warande',
        'Cobbenhagen',
        'Esplanade',
        'Cube Ridge',
        'Understanding Society',
        'Montesquieu',
      ];
      const tag = tiuMilestones[(Math.round(this.nextMilestone / 250) - 1) % tiuMilestones.length];
      this.showToast(`✨ ${this.nextMilestone}m · ${tag} ✨`, '#b45309');
      this.nextMilestone += 250;
    }

    if (this.sleigh.grounded) {
      this.sleigh.coyoteTimer = 0.095;
      this.sleigh.jumpsLeft = 2;
    } else {
      this.sleigh.coyoteTimer = Math.max(0, this.sleigh.coyoteTimer - dt);
    }

    if (this.sleigh.jumpBuffer > 0) {
      this.sleigh.jumpBuffer = Math.max(0, this.sleigh.jumpBuffer - dt);
      if (this.sleigh.coyoteTimer > 0) this.executeJump(false);
      else if (this.sleigh.jumpsLeft > 0) this.executeJump(true);
    }

    const gravity = this.sleigh.ducking && !this.sleigh.grounded ? -44 : -24.5;
    this.sleigh.vy += gravity * dt;
    this.sleigh.y += this.sleigh.vy * dt;

    const surfY = this.terrain.getSurfaceY(this.sleigh.x);
    const slope = this.terrain.getSlope(this.sleigh.x);

    if (this.sleigh.y <= surfY) {
      this.sleigh.y = surfY;
      this.sleigh.vy = 0;
      this.sleigh.grounded = true;
      if (Math.random() < 0.45) {
        this.particles.push({
          x: this.worldToScreenX(this.sleigh.x) - 16,
          y: this.worldToScreenY(this.sleigh.y) - 2,
          vx: -38 - Math.random() * 48,
          vy: -16 - Math.random() * 38,
          life: 0.28 + Math.random() * 0.2,
          maxLife: 0.48,
          r: 1.8 + Math.random() * 1.6,
          color: '#7dd3fc',
        });
      }
    } else {
      this.sleigh.grounded = false;
    }

    const targetAngle = this.sleigh.grounded
      ? Math.max(-0.58, Math.min(0.58, -Math.atan(slope)))
      : Math.max(-0.42, Math.min(0.35, -this.sleigh.vy * 0.045));
    this.sleigh.angle += (targetAngle - this.sleigh.angle) * Math.min(1, dt * 14);

    // Gifts
    const sleighCenterY = this.sleigh.y + (this.sleigh.ducking ? 0.26 : 0.42);
    for (let i = this.gifts.length - 1; i >= 0; i--) {
      const g = this.gifts[i];
      if (g.x < this.camX - 4) {
        this.gifts.splice(i, 1);
        continue;
      }
      if (g.collected) continue;
      const gy = this.terrain.getSurfaceY(g.x) + g.offsetY;
      if (Math.hypot(g.x - this.sleigh.x, gy - sleighCenterY) < 0.78) {
        g.collected = true;
        this.giftsCollected++;
        this.combo = Math.min(8, this.combo + 1);
        this.comboTimer = 3.2;
        const pts = (g.bonus ? 40 : 15) * this.combo;
        this.giftPoints += pts;
        this.sfx.gift(this.combo, g.bonus);

        const sx = this.worldToScreenX(g.x);
        const sy = this.worldToScreenY(gy);
        this.popups.push({
          x: sx,
          y: sy - 10,
          text: g.bonus ? `+${pts} (2σ!)` : `+${pts}`,
          color: g.bonus ? '#0284c7' : '#d97706',
          life: 0.85,
        });
        for (let k = 0; k < 12; k++) {
          const ang = (Math.PI * 2 * k) / 12 + Math.random() * 0.3;
          const spd = 45 + Math.random() * 85;
          this.particles.push({
            x: sx,
            y: sy,
            vx: Math.cos(ang) * spd,
            vy: Math.sin(ang) * spd - 30,
            life: 0.45 + Math.random() * 0.25,
            maxLife: 0.7,
            r: 2.6,
            color: g.bonus ? '#38bdf8' : ['#f43f5e', '#fbbf24', '#34d399'][k % 3],
          });
        }
      }
    }

    // Helper: highest terrain point near a seagull so it NEVER dips into downhill slopes
    const getSeagullBaseY = (ox) =>
      Math.max(
        this.terrain.getSurfaceY(ox - 0.8),
        this.terrain.getSurfaceY(ox),
        this.terrain.getSurfaceY(ox + 0.8)
      );

    // Obstacles
    const sLeft = this.sleigh.x - 0.34;
    const sRight = this.sleigh.x + 0.34;
    const sBottom = this.sleigh.y + 0.06;
    const sTop = this.sleigh.y + (this.sleigh.ducking && this.sleigh.grounded ? 0.44 : 0.74);

    for (let i = this.obstacles.length - 1; i >= 0; i--) {
      const o = this.obstacles[i];
      if (o.x < this.camX - 4) {
        this.obstacles.splice(i, 1);
        continue;
      }
      if (o.type === 'seagull') o.wingPhase += dt * 9;
      if (this.sleigh.invulnTimer > 0) continue;

      if (o.type === 'seagull') {
        // Seagulls fly overhead — never hit when riding grounded on the snow!
        if (this.sleigh.grounded) continue;
        const gullY = getSeagullBaseY(o.x) + o.offsetY;
        const oHalfW = o.width * 0.40;
        const oBottom = gullY - o.height * 0.42;
        const oTop = gullY + o.height * 0.42;
        if (sRight > o.x - oHalfW && sLeft < o.x + oHalfW && sTop > oBottom && sBottom < oTop) {
          this.handleCrash();
          break;
        }
      } else {
        const baseY = this.terrain.getSurfaceY(o.x) + o.offsetY;
        const oHalfW = o.width * 0.42;
        if (
          sRight > o.x - oHalfW &&
          sLeft < o.x + oHalfW &&
          sTop > baseY + 0.04 &&
          sBottom < baseY + o.height * 0.86
        ) {
          this.handleCrash();
          break;
        }
      }
    }

    // Tilburg Oliebol-Throwers: telegraph & lob powdered-sugar oliebollen toward Santa!
    for (let i = this.throwers.length - 1; i >= 0; i--) {
      const th = this.throwers[i];
      if (th.x < this.camX - 4) {
        this.throwers.splice(i, 1);
        continue;
      }
      const distAhead = th.x - this.sleigh.x;
      if (!th.thrown && distAhead <= 7.8 && distAhead > 2.2) {
        th.thrown = true;
        th.throwAnim = 1.0;
        const flightT = 1.15;
        const targetX = this.sleigh.x + this.sleigh.speed * flightT;
        const startY = this.terrain.getSurfaceY(th.x) + 0.72;
        const targetY = this.terrain.getSurfaceY(targetX) + 0.42;
        const projG = -11.5;
        const vx = (targetX - th.x) / flightT;
        const vy = (targetY - startY - 0.5 * projG * flightT * flightT) / flightT;

        this.oliebollen.push({
          x: th.x - 0.15,
          y: startY,
          vx,
          vy,
          g: projG,
          rot: 0,
          trail: [],
        });
        this.sfx.tone(330, 0.09, 'triangle', 0.06, 520);
      }
      if (th.throwAnim > 0) th.throwAnim = Math.max(0, th.throwAnim - dt * 2.2);
    }

    // Update flying Oliebollen projectiles (parabolic arc + powdered-sugar trail + collision)
    for (let i = this.oliebollen.length - 1; i >= 0; i--) {
      const ob = this.oliebollen[i];
      ob.vy += ob.g * dt;
      ob.x += ob.vx * dt;
      ob.y += ob.vy * dt;
      ob.rot -= dt * 7;

      // Record faint powdered-sugar arc trail
      ob.trail.push({ x: ob.x, y: ob.y });
      if (ob.trail.length > 16) ob.trail.shift();

      if (Math.random() < 0.55) {
        this.particles.push({
          x: this.worldToScreenX(ob.x),
          y: this.worldToScreenY(ob.y),
          vx: (Math.random() - 0.5) * 24,
          vy: -12 + Math.random() * 20,
          life: 0.25 + Math.random() * 0.2,
          maxLife: 0.45,
          r: 1.5 + Math.random() * 1.4,
          color: '#ffffff',
        });
      }

      // Splatter into powdered sugar if it lands on the snow
      const groundY = this.terrain.getSurfaceY(ob.x);
      if (ob.y <= groundY + 0.14 || ob.x < this.camX - 3) {
        const sx = this.worldToScreenX(ob.x);
        const sy = this.worldToScreenY(Math.max(ob.y, groundY));
        for (let k = 0; k < 10; k++) {
          this.particles.push({
            x: sx,
            y: sy,
            vx: (Math.random() - 0.5) * 90,
            vy: -30 - Math.random() * 65,
            life: 0.35 + Math.random() * 0.25,
            maxLife: 0.6,
            r: 2.2,
            color: k % 3 === 0 ? '#b45309' : '#ffffff',
          });
        }
        this.oliebollen.splice(i, 1);
        continue;
      }

      // Collision check against sleigh
      if (this.sleigh.invulnTimer <= 0 && this.state === 'playing') {
        const obR = 0.22;
        const closestX = Math.max(sLeft, Math.min(ob.x, sRight));
        const closestY = Math.max(sBottom, Math.min(ob.y, sTop));
        if (Math.hypot(ob.x - closestX, ob.y - closestY) < obR) {
          this.oliebollen.splice(i, 1);
          this.handleCrash();
          break;
        }
      }
    }

    this.updateHUD();
  }

  handleCrash() {
    this.state = 'gameover';
    this.shakeTimer = 0.35;
    this.sfx.crash();

    const sx = this.worldToScreenX(this.sleigh.x);
    const sy = this.worldToScreenY(this.sleigh.y + 0.3);
    for (let k = 0; k < 24; k++) {
      const ang = Math.random() * Math.PI * 2;
      const spd = 60 + Math.random() * 140;
      this.particles.push({
        x: sx,
        y: sy,
        vx: Math.cos(ang) * spd,
        vy: Math.sin(ang) * spd - 40,
        life: 0.55 + Math.random() * 0.35,
        maxLife: 0.9,
        r: 2.5 + Math.random() * 2.5,
        color: k % 3 === 0 ? '#f43f5e' : '#e0f2fe',
      });
    }

    if (this.totalScore > this.bestScore) {
      this.bestScore = this.totalScore;
      try { localStorage.setItem('gp_sleigh_best', String(this.bestScore)); } catch (_) {}
    }
    this.updateHUD();
    this.updateOverlay();
  }

  // ==========================================================================
  // Rendering
  // ==========================================================================
  render(now) {
    const ctx = this.ctx;
    const w = this.w;
    const h = this.h;

    ctx.save();
    if (this.shakeTimer > 0) {
      const mag = this.shakeTimer * 18;
      ctx.translate((Math.random() - 0.5) * mag, (Math.random() - 0.5) * mag);
    }

    // 1. Draw pre-rendered warm amber & skylight-blue backdrop (zero per-frame gradient allocations!)
    if (this.skySprite) {
      ctx.drawImage(this.skySprite, 0, 0, w, h);
    } else {
      ctx.fillStyle = '#fdf3e2';
      ctx.fillRect(0, 0, w, h);
    }

    // Draped warm fairy lights & pre-rendered 14-point paper Advent star sprite
    this.drawFairyLights(ctx, w, h, now);
    this.drawPaperStar(ctx, w * 0.78, h * (this.isMobile ? 0.19 : 0.22), this.starSpriteR || 64, now);

    // Subtle Oude Warande woods & Tilburg campus skyline (Reitse Poort, Koopmans, Cobbenhagen, CUBE)
    this.drawParallaxMountains(ctx, w, h);
    this.drawSubtleGrid(ctx, w, h);

    // Single-pass GP curve sampling into typed buffers (cuts per-frame math ~8x!)
    const minWX = this.camX - 0.6;
    const maxWX = this.camX + w / this.pxPerUnitX + 0.8;
    const stepX = this.isMobile ? 0.18 : 0.12;
    const nPts = Math.ceil((maxWX - minWX) / stepX) + 1;
    if (nPts > this._bufCap) {
      this._bufCap = nPts + 32;
      this._bufSX = new Float32Array(this._bufCap);
      this._bufMeanY = new Float32Array(this._bufCap);
      this._bufSurfY = new Float32Array(this._bufCap);
      this._bufStdPx = new Float32Array(this._bufCap);
    }
    const bufSX = this._bufSX;
    const bufMeanY = this._bufMeanY;
    const bufSurfY = this._bufSurfY;
    const bufStdPx = this._bufStdPx;
    const isSampleMode = this.terrain.rideMode === 'sample';

    for (let i = 0; i < nPts; i++) {
      const wx = minWX + i * stepX;
      const mu = this.terrain.getMean(wx);
      const surf = isSampleMode ? this.terrain.getSurfaceY(wx) : mu;
      bufSX[i] = this.worldToScreenX(wx);
      bufMeanY[i] = this.worldToScreenY(mu);
      bufSurfY[i] = this.worldToScreenY(surf);
      bufStdPx[i] = this.terrain.getStd(wx) * this.pxPerUnitY;
    }

    // 95% (±2σ) and 68% (±1σ) Nested Confidence Bands using cached points
    if (this.showBand) {
      ctx.beginPath();
      ctx.moveTo(bufSX[0], bufMeanY[0] - 2 * bufStdPx[0]);
      for (let i = 1; i < nPts; i++) ctx.lineTo(bufSX[i], bufMeanY[i] - 2 * bufStdPx[i]);
      for (let i = nPts - 1; i >= 0; i--) ctx.lineTo(bufSX[i], bufMeanY[i] + 2 * bufStdPx[i]);
      ctx.closePath();
      ctx.fillStyle = 'rgba(29, 111, 214, 0.12)';
      ctx.fill();

      ctx.beginPath();
      ctx.moveTo(bufSX[0], bufMeanY[0] - bufStdPx[0]);
      for (let i = 1; i < nPts; i++) ctx.lineTo(bufSX[i], bufMeanY[i] - bufStdPx[i]);
      for (let i = nPts - 1; i >= 0; i--) ctx.lineTo(bufSX[i], bufMeanY[i] + bufStdPx[i]);
      ctx.closePath();
      ctx.fillStyle = 'rgba(20, 89, 168, 0.15)';
      ctx.fill();

      ctx.strokeStyle = 'rgba(20, 89, 168, 0.48)';
      ctx.lineWidth = 1.2;
      ctx.setLineDash([5, 4]);
      for (const sign of [-2, 2]) {
        ctx.beginPath();
        ctx.moveTo(bufSX[0], bufMeanY[0] + sign * bufStdPx[0]);
        for (let i = 1; i < nPts; i++) ctx.lineTo(bufSX[i], bufMeanY[i] + sign * bufStdPx[i]);
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }

    // Ghost Posterior Samples
    if (this.showGhosts) {
      const ghostColors = [
        'rgba(217, 119, 6, 0.44)',
        'rgba(21, 128, 61, 0.36)',
        'rgba(79, 70, 229, 0.34)',
      ];
      const ghostCount = this.isMobile ? 2 : this.terrain.ghosts.length;
      for (let g = 0; g < ghostCount; g++) {
        const arr = this.terrain.ghosts[g];
        ctx.strokeStyle = ghostColors[g % ghostColors.length];
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        for (let i = 0; i < nPts; i++) {
          const sy = this.worldToScreenY(this.terrain.sampleArray(arr, minWX + i * stepX));
          if (i === 0) ctx.moveTo(bufSX[i], sy); else ctx.lineTo(bufSX[i], sy);
        }
        ctx.stroke();
      }
    }

    // Translucent Warm-Frost Glacier Fill below the GP Slope (cached gradient!)
    ctx.beginPath();
    ctx.moveTo(bufSX[0], h + 10);
    for (let i = 0; i < nPts; i++) ctx.lineTo(bufSX[i], bufSurfY[i]);
    ctx.lineTo(bufSX[nPts - 1], h + 10);
    ctx.closePath();
    ctx.fillStyle = this.snowGrad || 'rgba(255, 252, 245, 0.36)';
    ctx.fill();

    // Dashed Posterior Mean reference line when riding a random posterior sample f(x)
    if (isSampleMode) {
      ctx.strokeStyle = 'rgba(28, 36, 52, 0.48)';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([6, 5]);
      ctx.beginPath();
      ctx.moveTo(bufSX[0], bufMeanY[0]);
      for (let i = 1; i < nPts; i++) ctx.lineTo(bufSX[i], bufMeanY[i]);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Crisp Tilburg-Cobalt GP Rideable Curve with soft glow
    ctx.beginPath();
    ctx.moveTo(bufSX[0], bufSurfY[0]);
    for (let i = 1; i < nPts; i++) ctx.lineTo(bufSX[i], bufSurfY[i]);
    ctx.strokeStyle = 'rgba(20, 89, 168, 0.22)';
    ctx.lineWidth = 8;
    ctx.stroke();
    ctx.strokeStyle = '#1459a8';
    ctx.lineWidth = 3.2;
    ctx.stroke();

    // Inline Curve Callout Labels on right edge
    this.drawGPCallouts(ctx, w, maxWX - 0.9);

    // Data observations (x_i, y_i) in warm amber-orange with ±σ_n error bars
    if (this.showData) {
      const noisePx = this.terrain.params.noiseStd * this.pxPerUnitY;
      for (const p of this.terrain.dataPoints) {
        if (p.x < minWX - 0.5 || p.x > maxWX + 0.5) continue;
        const sx = this.worldToScreenX(p.x);
        const sy = this.worldToScreenY(p.y);
        const muY = this.worldToScreenY(this.terrain.getMean(p.x));

        ctx.strokeStyle = 'rgba(217, 119, 6, 0.5)';
        ctx.lineWidth = 1.2;
        ctx.setLineDash([2, 3]);
        ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(sx, muY); ctx.stroke();
        ctx.setLineDash([]);

        ctx.strokeStyle = p.userAdded ? 'rgba(190, 18, 60, 0.78)' : 'rgba(217, 119, 6, 0.72)';
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.moveTo(sx, sy - noisePx);
        ctx.lineTo(sx, sy + noisePx);
        ctx.moveTo(sx - 4, sy - noisePx);
        ctx.lineTo(sx + 4, sy - noisePx);
        ctx.moveTo(sx - 4, sy + noisePx);
        ctx.lineTo(sx + 4, sy + noisePx);
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(sx, sy, p.userAdded ? 6 : 4.8, 0, Math.PI * 2);
        ctx.fillStyle = p.userAdded ? '#be123c' : '#d97706';
        ctx.fill();
        ctx.lineWidth = 1.8;
        ctx.strokeStyle = '#fffbeb';
        ctx.stroke();
      }
    }

    // Decorative background cameos (Tilburg carnival-scarf spectators, Dutch bikes & Oude Warande squirrels)
    this.drawCampusProps(ctx, minWX, maxWX, now);

    // Gifts
    for (const g of this.gifts) {
      if (g.collected || g.x < minWX - 1 || g.x > maxWX + 1) continue;
      const wy = this.terrain.getSurfaceY(g.x) + g.offsetY + Math.sin(now * 0.005 + g.bobPhase) * 0.08;
      this.drawGift(ctx, this.worldToScreenX(g.x), this.worldToScreenY(wy), g, now);
    }

    // Tilburg Oliebol-Throwers standing on the slope (clearly holding oliebollen!)
    for (const th of this.throwers) {
      if (th.x < minWX - 1 || th.x > maxWX + 1) continue;
      const sx = this.worldToScreenX(th.x);
      const sy = this.worldToScreenY(this.terrain.getSurfaceY(th.x));
      this.drawOliebolThrower(ctx, sx, sy, th, now);
    }

    // Obstacles (trees, snowmen, and seagulls positioned consistently above local terrain)
    for (const o of this.obstacles) {
      if (o.x < minWX - 1 || o.x > maxWX + 1) continue;
      const sx = this.worldToScreenX(o.x);
      if (o.type === 'seagull') {
        const localBase = Math.max(
          this.terrain.getSurfaceY(o.x - 0.8),
          this.terrain.getSurfaceY(o.x),
          this.terrain.getSurfaceY(o.x + 0.8)
        );
        this.drawSeagull(ctx, sx, this.worldToScreenY(localBase + o.offsetY), o.wingPhase);
      } else {
        const sy = this.worldToScreenY(this.terrain.getSurfaceY(o.x) + o.offsetY);
        if (o.type === 'tree') this.drawPineTree(ctx, sx, sy, o.height * this.pxPerUnitY);
        else if (o.type === 'snowman') this.drawSnowman(ctx, sx, sy, o.height * this.pxPerUnitY);
      }
    }

    // Flying powdered-sugar Oliebollen projectiles
    for (const ob of this.oliebollen) {
      this.drawOliebol(ctx, ob);
    }

    this.drawSleigh(ctx);

    // Fast particle & snowfall rendering (rects avoid costly per-particle arc tessellation on iOS Safari)
    for (const p of this.particles) {
      ctx.globalAlpha = Math.max(0, p.life / p.maxLife);
      ctx.fillStyle = p.color;
      const d = p.r * 2;
      ctx.fillRect(p.x - p.r, p.y - p.r, d, d);
    }
    ctx.globalAlpha = 1;

    ctx.font = '700 13px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    for (const pop of this.popups) {
      ctx.globalAlpha = Math.min(1, pop.life * 1.4);
      ctx.fillStyle = pop.color;
      ctx.fillText(pop.text, pop.x, pop.y);
    }
    ctx.globalAlpha = 1;

    const flakeLimit = this.isMobile ? 42 : this.snowflakes.length;
    ctx.fillStyle = 'rgba(255, 253, 248, 0.72)';
    for (let i = 0; i < flakeLimit; i++) {
      const s = this.snowflakes[i];
      const d = s.r * 1.9;
      ctx.fillRect(s.x * w, s.y * h, d, d);
    }

    // Subtle hanging cotton-snowball garlands on far left/right edges (desktop & wider viewports)
    if (!this.isMobile) {
      this.drawCottonGarlands(ctx, w, h, now);
    }

    if (this.toastBanner) {
      ctx.save();
      ctx.globalAlpha = Math.min(1, this.toastBanner.timer * 1.2);
      ctx.font = '700 16px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillStyle = this.toastBanner.color === '#38bdf8' ? '#0369a1' : this.toastBanner.color;
      ctx.fillText(this.toastBanner.text, w * 0.5, 76);
      ctx.restore();
    }

    if (this.combo >= 2 && this.state === 'playing') {
      ctx.save();
      ctx.font = '700 14px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textAlign = 'left';
      ctx.fillStyle = '#b45309';
      ctx.fillText(`COMBO x${this.combo}`, 16, 76);
      ctx.restore();
    }

    if (this.editDataMode) {
      ctx.save();
      ctx.font = '600 13px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillStyle = '#b45309';
      ctx.fillText(
        'Edit Points Mode: Click anywhere on the snow to add a data point (click an existing point to remove)',
        w * 0.5,
        76
      );
      ctx.restore();
    }

    ctx.restore();
  }

  drawAurora(ctx, w, h, now) {
    ctx.save();
    const grad = ctx.createLinearGradient(0, 0, w, h * 0.4);
    grad.addColorStop(0, 'rgba(52, 211, 153, 0.02)');
    grad.addColorStop(0.35, 'rgba(52, 211, 153, 0.12)');
    grad.addColorStop(0.65, 'rgba(56, 189, 248, 0.14)');
    grad.addColorStop(1, 'rgba(167, 139, 250, 0.04)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(0, h * 0.25);
    for (let x = 0; x <= w; x += 28) {
      const y = h * 0.15 + Math.sin(x * 0.008 + now * 0.0006) * 26 + Math.cos(x * 0.015 - now * 0.0004) * 14;
      ctx.lineTo(x, y);
    }
    ctx.lineTo(w, h * 0.42);
    ctx.lineTo(0, h * 0.42);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  /** Blit pre-rendered 14-point backlit accordion paper star sprite (0.05ms vs 15ms on iOS Safari!) */
  drawPaperStar(ctx, cx, cy, R, now) {
    if (!this.starSprite) return;
    ctx.save();
    ctx.translate(cx, cy);

    // Double dark-grey hanging cord descending straight into the 12-o'clock notch
    const innerR = R * 0.48;
    ctx.strokeStyle = 'rgba(58, 50, 42, 0.82)';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(-1.8, -cy - 10); ctx.lineTo(-0.9, -innerR + 2);
    ctx.moveTo(1.8, -cy - 10); ctx.lineTo(0.9, -innerR + 2);
    ctx.stroke();

    ctx.rotate(Math.sin(now * 0.00045) * 0.025);
    const half = this.starSpriteSize * 0.5;
    ctx.drawImage(this.starSprite, -half, -half, this.starSpriteSize, this.starSpriteSize);
    ctx.restore();
  }

  /** Delicate draped warm fairy lights across upper sky */
  drawFairyLights(ctx, w, h, now) {
    ctx.save();
    const yBase = 56;
    const segments = [
      { x0: 0, x1: w * 0.34, sag: 26 },
      { x0: w * 0.34, x1: w * 0.68, sag: 22 },
      { x0: w * 0.68, x1: w, sag: 28 },
    ];
    ctx.strokeStyle = 'rgba(120, 82, 42, 0.16)';
    ctx.lineWidth = 1;
    for (const seg of segments) {
      const xm = (seg.x0 + seg.x1) * 0.5;
      ctx.beginPath();
      ctx.moveTo(seg.x0, yBase);
      ctx.quadraticCurveTo(xm, yBase + seg.sag, seg.x1, yBase);
      ctx.stroke();

      const bulbs = 7;
      for (let i = 1; i < bulbs; i++) {
        const t = i / bulbs;
        const bx = (1 - t) * (1 - t) * seg.x0 + 2 * (1 - t) * t * xm + t * t * seg.x1;
        const by = (1 - t) * (1 - t) * yBase + 2 * (1 - t) * t * (yBase + seg.sag) + t * t * yBase;
        const glow = 0.45 + 0.4 * Math.sin(now * 0.003 + bx * 0.05);
        ctx.fillStyle = `rgba(251, 191, 36, ${(glow * 0.35).toFixed(2)})`;
        ctx.beginPath(); ctx.arc(bx, by, 5.5, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = `rgba(255, 251, 235, ${(0.55 + glow * 0.4).toFixed(2)})`;
        ctx.beginPath(); ctx.arc(bx, by, 1.9, 0, Math.PI * 2); ctx.fill();
      }
    }
    ctx.restore();
  }

  /** Soft hanging cotton-ball garlands at the edges echoing the photo */
  drawCottonGarlands(ctx, w, h, now) {
    if (!this.cottonStrands) return;
    ctx.save();
    for (const strand of this.cottonStrands) {
      const sx = strand.xFrac * w;
      ctx.strokeStyle = 'rgba(148, 128, 108, 0.14)';
      ctx.lineWidth = 0.9;
      ctx.beginPath();
      ctx.moveTo(sx, 0);
      ctx.lineTo(sx, h * 0.65);
      ctx.stroke();

      for (const b of strand.balls) {
        const sway = Math.sin(now * 0.0012 + b.phase) * 3;
        ctx.fillStyle = 'rgba(255, 252, 248, 0.38)';
        ctx.beginPath();
        ctx.arc(sx + sway, b.yFrac * h, b.r, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
  }

  /** Authentic Tilburg University skyline (no text labels):
   *  Main recurring centerpiece: Reitse Poort (Prof. Cobbenhagenlaan 125)
   *  Accompanied by Koopmans, Cobbenhagen, and CUBE buildings
   */
  drawParallaxMountains(ctx, w, h) {
    ctx.save();
    const span = 1280;
    const offset = ((this.camX * 22) % span + span) % span;
    const baseY = h * 0.65;

    // Gentle Oude Warande wooded horizon behind the buildings
    ctx.fillStyle = 'rgba(128, 154, 178, 0.26)';
    ctx.beginPath();
    ctx.moveTo(0, h);
    for (let x = -span; x <= w + span; x += span) {
      const px = x - offset;
      ctx.lineTo(px, baseY);
      ctx.lineTo(px + 95, baseY - 24);
      ctx.lineTo(px + 240, baseY - 14);
      ctx.lineTo(px + 420, baseY - 28);
      ctx.lineTo(px + 640, baseY - 16);
      ctx.lineTo(px + 850, baseY - 30);
      ctx.lineTo(px + 1060, baseY - 18);
      ctx.lineTo(px + span, baseY);
    }
    ctx.lineTo(w, h);
    ctx.closePath();
    ctx.fill();

    // Reitse Poort recurs twice per cycle as the main landmark, alternating with Koopmans / Cobbenhagen / CUBE
    for (let x = -span; x <= w + span; x += span) {
      const px = x - offset;
      this.drawReitsePoortBuilding(ctx, px + 55, baseY + 2, true);
      this.drawCobbenhagenBuilding(ctx, px + 365, baseY + 2);
      this.drawReitsePoortBuilding(ctx, px + 625, baseY + 2, false);
      this.drawKoopmansBuilding(ctx, px + 915, baseY + 2);
      this.drawCubeBuilding(ctx, px + 1145, baseY + 2);
    }
    ctx.restore();
  }

  /** Reitse Poort (RP, Prof. Cobbenhagenlaan 125) drawn in crisp 3/4 perspective angle
   *  matching Street View Photos 1 & 2 so its stepped projecting wings, wrapping white concrete
   *  & dark slatted louver bands, glass-block corners, dark canopy, and 3 flags are unmistakable!
   */
  drawReitsePoortBuilding(ctx, x, baseY, withTower) {
    ctx.save();
    ctx.globalAlpha = 0.84;

    // Helper: draw one 3-story angled wall plane (parallelogram from (x0,b0) to (x1,b1) of height bh)
    const drawAngledWall = (x0, b0, x1, b1, bh, shaded, hasStar, hasGlassBlockL, hasGlassBlockR) => {
      const floorH = bh / 3;
      const concreteCol = shaded ? '#bcc4ce' : '#e5e9ee';
      const concreteLine = shaded ? '#8f99a6' : '#b2bcc8';
      const louverBg = shaded ? '#18202c' : '#242e3d';
      const slatCol = shaded ? '#3b4656' : '#586578';
      const glassBg = shaded ? '#1b2636' : '#2d4159';
      const glassTint = shaded ? 'rgba(116, 146, 178, 0.36)' : 'rgba(164, 200, 232, 0.54)';

      const quad = (yTopFrac0, yBotFrac0) => {
        const dyTop = bh * yTopFrac0;
        const dyBot = bh * yBotFrac0;
        ctx.beginPath();
        ctx.moveTo(x0, b0 - dyTop);
        ctx.lineTo(x1, b1 - dyTop);
        ctx.lineTo(x1, b1 - dyBot);
        ctx.lineTo(x0, b0 - dyBot);
        ctx.closePath();
      };

      // Solid dark base backing
      quad(1, 0);
      ctx.fillStyle = '#1f2937';
      ctx.fill();

      for (let f = 0; f < 3; f++) {
        // f=0 top floor, f=2 ground floor (measured from top down)
        const topFrac = 1 - f / 3;
        const bandBot = topFrac - (0.37 / 3);
        const louverBot = bandBot - (0.21 / 3);
        const floorBot = 1 - (f + 1) / 3;

        // 1) Bold light speckled-grey concrete spandrel/parapet band
        quad(topFrac, bandBot);
        ctx.fillStyle = concreteCol;
        ctx.fill();
        ctx.strokeStyle = concreteLine;
        ctx.lineWidth = 0.7;
        ctx.beginPath();
        ctx.moveTo(x0, b0 - bh * bandBot);
        ctx.lineTo(x1, b1 - bh * bandBot);
        ctx.stroke();

        // 2) Signature dark charcoal horizontal slatted louver band
        quad(bandBot, louverBot);
        ctx.fillStyle = louverBg;
        ctx.fill();
        ctx.strokeStyle = slatCol;
        ctx.lineWidth = 0.85;
        for (const s of [0.32, 0.68]) {
          const sf = bandBot - (bandBot - louverBot) * s;
          ctx.beginPath();
          ctx.moveTo(x0, b0 - bh * sf);
          ctx.lineTo(x1, b1 - bh * sf);
          ctx.stroke();
        }

        // 3) Continuous dark-framed ribbon window band
        quad(louverBot, floorBot);
        ctx.fillStyle = glassBg;
        ctx.fill();
        quad(louverBot - 0.012, floorBot + 0.012);
        ctx.fillStyle = glassTint;
        ctx.fill();

        // Vertical window mullions + warm lit office bays
        const widthPx = Math.abs(x1 - x0);
        const cols = Math.max(3, Math.round(widthPx / 13));
        for (let c = 0; c < cols; c++) {
          const t0 = c / cols;
          const t1 = (c + 1) / cols;
          const mx0 = x0 + (x1 - x0) * t0, mb0 = b0 + (b1 - b0) * t0;
          const mx1 = x0 + (x1 - x0) * t1, mb1 = b0 + (b1 - b0) * t1;

          if (!shaded && ((f === 1 && c === 1) || (f === 0 && c === cols - 2) || (f === 2 && c === 2))) {
            ctx.beginPath();
            ctx.moveTo(mx0 + 0.8, mb0 - bh * (louverBot - 0.01));
            ctx.lineTo(mx1 - 0.8, mb1 - bh * (louverBot - 0.01));
            ctx.lineTo(mx1 - 0.8, mb1 - bh * (floorBot + 0.01));
            ctx.lineTo(mx0 + 0.8, mb0 - bh * (floorBot + 0.01));
            ctx.closePath();
            ctx.fillStyle = 'rgba(251, 191, 36, 0.74)';
            ctx.fill();
            if (hasStar && f === 1 && c === 1) {
              ctx.fillStyle = '#fffbeb';
              ctx.beginPath();
              ctx.arc((mx0 + mx1) * 0.5, (mb0 + mb1) * 0.5 - bh * ((louverBot + floorBot) * 0.5), 1.8, 0, Math.PI * 2);
              ctx.fill();
            }
          }
          if (c > 0) {
            ctx.strokeStyle = '#18202c';
            ctx.lineWidth = 1.1;
            ctx.beginPath();
            ctx.moveTo(mx0, mb0 - bh * louverBot);
            ctx.lineTo(mx0, mb0 - bh * floorBot);
            ctx.stroke();
          }
        }
      }

      // Ground-floor frosted glass-block corner piers (angled with the wall plane!)
      const gbTopFrac = 1 - (2 + 0.58) / 3;
      const drawCornerGlassBlock = (tStart, tEnd) => {
        const gx0 = x0 + (x1 - x0) * tStart, gb0 = b0 + (b1 - b0) * tStart;
        const gx1 = x0 + (x1 - x0) * tEnd, gb1 = b0 + (b1 - b0) * tEnd;
        ctx.beginPath();
        ctx.moveTo(gx0, gb0 - bh * gbTopFrac);
        ctx.lineTo(gx1, gb1 - bh * gbTopFrac);
        ctx.lineTo(gx1, gb1);
        ctx.lineTo(gx0, gb0);
        ctx.closePath();
        ctx.fillStyle = shaded ? '#c4ced8' : '#e2e8f0';
        ctx.fill();
        ctx.strokeStyle = 'rgba(71, 85, 105, 0.45)';
        ctx.lineWidth = 0.6;
        for (let r = 1; r <= 3; r++) {
          const rf = (gbTopFrac * r) / 4;
          ctx.beginPath();
          ctx.moveTo(gx0, gb0 - bh * rf);
          ctx.lineTo(gx1, gb1 - bh * rf);
          ctx.stroke();
        }
      };
      if (hasGlassBlockL) drawCornerGlassBlock(0, 0.14);
      if (hasGlassBlockR) drawCornerGlassBlock(0.86, 1);

      // Subtle roof parapet cap line
      ctx.strokeStyle = shaded ? '#94a3b8' : '#f1f5f9';
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.moveTo(x0, b0 - bh);
      ctx.lineTo(x1, b1 - bh);
      ctx.stroke();
    };

    // Optional taller 7-story Reitse Toren in elevated 3/4 perspective with visible flat roof
    if (withTower) {
      const tx = x + 158;
      const th = 104;
      const tTop = baseY - th;
      // Visible flat rooftop plane
      ctx.beginPath();
      ctx.moveTo(tx - 24, tTop - 6); ctx.lineTo(tx + 14, tTop - 14);
      ctx.lineTo(tx + 38, tTop - 8); ctx.lineTo(tx, tTop);
      ctx.closePath();
      ctx.fillStyle = '#cfd7e0'; ctx.fill();
      ctx.strokeStyle = '#94a3b8'; ctx.lineWidth = 1; ctx.stroke();
      // Left shaded face of Reitse Toren
      ctx.beginPath();
      ctx.moveTo(tx - 24, baseY - 6); ctx.lineTo(tx, baseY); ctx.lineTo(tx, tTop); ctx.lineTo(tx - 24, tTop - 6);
      ctx.closePath();
      ctx.fillStyle = '#b9c2cc'; ctx.fill();
      // Right lit face of Reitse Toren
      ctx.beginPath();
      ctx.moveTo(tx, baseY); ctx.lineTo(tx + 38, baseY - 8); ctx.lineTo(tx + 38, tTop - 8); ctx.lineTo(tx, tTop);
      ctx.closePath();
      ctx.fillStyle = '#dde2e7'; ctx.fill();
      // 7 angled horizontal dark window ribbons
      for (let f = 0; f < 7; f++) {
        const fy = tTop + 8 + f * 12.6;
        ctx.strokeStyle = '#2d3748';
        ctx.lineWidth = 5;
        ctx.beginPath();
        ctx.moveTo(tx - 22, fy - 5.5); ctx.lineTo(tx, fy); ctx.lineTo(tx + 35, fy - 7.5);
        ctx.stroke();
        ctx.strokeStyle = f % 3 === 1 ? 'rgba(253, 224, 130, 0.65)' : 'rgba(148, 178, 208, 0.42)';
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.moveTo(tx + 2, fy - 0.5); ctx.lineTo(tx + 33, fy - 7);
        ctx.stroke();
      }
      // Vertical pale concrete corner column at center edge
      ctx.fillStyle = '#e5e9ee';
      ctx.fillRect(tx - 2.5, tTop, 5, th);
    }

    // Helper: draw visible flat 3/4 perspective rooftop deck with crisp parapet rim
    const drawFlatRoof = (pLeft, pFront, pRight, pBack, shade) => {
      ctx.beginPath();
      ctx.moveTo(pLeft[0], pLeft[1]);
      ctx.lineTo(pFront[0], pFront[1]);
      ctx.lineTo(pRight[0], pRight[1]);
      ctx.lineTo(pBack[0], pBack[1]);
      ctx.closePath();
      ctx.fillStyle = shade;
      ctx.fill();
      ctx.strokeStyle = '#f1f5f9';
      ctx.lineWidth = 1.6;
      ctx.stroke();
      // Subtle inner gravel roof inset shadow
      ctx.strokeStyle = 'rgba(71, 85, 105, 0.28)';
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      ctx.moveTo(pLeft[0] + 4, pLeft[1] + 0.5);
      ctx.lineTo(pFront[0], pFront[1] - 2);
      ctx.lineTo(pRight[0] - 4, pRight[1] + 0.5);
      ctx.stroke();
    };

    // Visible flat roofs for all 3 stepped volumes (elevated 3/4 view matching Photos 1 & 2)
    drawFlatRoof([x, baseY - 63], [x + 36, baseY - 56], [x + 76, baseY - 65], [x + 40, baseY - 72], '#c9d2dc');
    drawFlatRoof([x + 62, baseY - 67], [x + 74, baseY - 63], [x + 106, baseY - 66], [x + 94, baseY - 71], '#bec8d3');
    drawFlatRoof([x + 100, baseY - 69], [x + 128, baseY - 60], [x + 204, baseY - 74], [x + 176, baseY - 83], '#d4dce4');

    // Subtle rooftop HVAC/skylight box on main flat roof
    ctx.fillStyle = '#94a3b8';
    ctx.fillRect(x + 144, baseY - 76, 14, 5);
    ctx.fillStyle = '#cbd5e1';
    ctx.fillRect(x + 144, baseY - 77.5, 14, 2);

    // 1) Left projecting wing (sharp 3/4 corner at x + 36, matching Photo 2 left side!)
    drawAngledWall(x, baseY - 7, x + 36, baseY, 56, true, false, true, true);
    drawAngledWall(x + 36, baseY, x + 76, baseY - 9, 56, false, false, true, false);

    // 2) Recessed center entrance bay tucked between the two projecting wings
    drawAngledWall(x + 74, baseY - 9, x + 106, baseY - 12, 54, true, false, false, false);

    // 3) Main forward-jutting Reitse Poort corner wing (iconic sharp 3/4 prow at x + 128, Photos 1 & 2!)
    drawAngledWall(x + 100, baseY - 7, x + 128, baseY + 2, 62, true, false, true, true);
    drawAngledWall(x + 128, baseY + 2, x + 204, baseY - 12, 62, false, true, true, true);

    // Sleek angled flat dark metal entrance canopy on slender posts in the recessed center bay (Photos 1 & 3)
    const cx0 = x + 64, cy0 = baseY - 22;
    const cx1 = x + 104, cy1 = baseY - 26;
    ctx.fillStyle = '#18202c';
    ctx.beginPath();
    ctx.moveTo(cx0, cy0); ctx.lineTo(cx1, cy1); ctx.lineTo(cx1 + 6, cy1 + 4); ctx.lineTo(cx0 + 6, cy0 + 4);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = '#18202c';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(cx0 + 8, cy0 + 3); ctx.lineTo(cx0 + 8, baseY - 4);
    ctx.moveTo(cx1 - 4, cy1 + 3); ctx.lineTo(cx1 - 4, baseY - 8);
    ctx.stroke();

    // 3 tall white vertical campus banner flags standing on the left lawn (Photos 1 & 2!)
    for (let fl = 0; fl < 3; fl++) {
      const fx = x + 18 + fl * 16;
      const fBase = baseY + 2 - fl * 2;
      ctx.strokeStyle = '#64748b';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(fx, fBase);
      ctx.lineTo(fx, fBase - 62);
      ctx.stroke();
      ctx.fillStyle = 'rgba(255, 255, 255, 0.92)';
      ctx.fillRect(fx + 1, fBase - 60, 6.8, 30);
      ctx.fillStyle = 'rgba(20, 89, 168, 0.58)';
      ctx.fillRect(fx + 2.5, fBase - 49, 3.8, 2.2);
      ctx.fillStyle = 'rgba(217, 119, 6, 0.58)';
      ctx.fillRect(fx + 3, fBase - 44, 2.6, 2.2);
    }

    // Low trimmed green front hedge following the angled frontage
    ctx.strokeStyle = 'rgba(63, 106, 56, 0.72)';
    ctx.lineWidth = 5;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(x - 4, baseY - 5);
    ctx.lineTo(x + 36, baseY + 2);
    ctx.lineTo(x + 128, baseY + 4);
    ctx.lineTo(x + 206, baseY - 10);
    ctx.stroke();

    ctx.restore();
  }

  /** Koopmans Building (Gebouw K): wide 10-floor white-banded slab on pilotis + stone shaft + stepped dark roof + 2-story wing */
  drawKoopmansBuilding(ctx, x, baseY) {
    ctx.save();
    ctx.globalAlpha = 0.62;
    const tw = 152;
    const th = 104;
    const topY = baseY - th;

    // Stepped dark-charcoal rooftop mechanical penthouse on right half (iconic curved/angled crown)
    ctx.fillStyle = '#475569';
    ctx.beginPath();
    ctx.moveTo(x + tw * 0.50, topY);
    ctx.lineTo(x + tw * 0.50, topY - 10);
    ctx.lineTo(x + tw * 0.68, topY - 10);
    ctx.quadraticCurveTo(x + tw * 0.78, topY - 13, x + tw * 0.87, topY - 9);
    ctx.lineTo(x + tw * 0.87, topY);
    ctx.closePath();
    ctx.fill();

    // Tiny subtle iconic blue sunburst emblem silhouette on left roof edge (no readable text)
    ctx.fillStyle = '#1459a8';
    ctx.beginPath();
    ctx.arc(x + 28, topY - 6, 3.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillRect(x + 10, topY - 7, 13, 2.2);
    ctx.fillRect(x + 33, topY - 7, 15, 2.2);

    // Recessed dark pilotis base
    ctx.fillStyle = '#334155';
    ctx.fillRect(x + 4, baseY - 11, tw - 8, 11);
    ctx.fillStyle = '#cbd5e1';
    for (let p = 0; p < 7; p++) {
      ctx.fillRect(x + 8 + p * 22, baseY - 11, 3, 11);
    }

    // Main crisp white/light-gray concrete tower slab
    ctx.fillStyle = '#eef2f6';
    ctx.fillRect(x, topY, tw, th - 10);

    // 10 tight uniform horizontal window ribbons with white spandrel bands & fine mullions
    const floors = 10;
    const floorH = (th - 16) / floors;
    for (let f = 0; f < floors; f++) {
      const fy = topY + 3 + f * floorH;
      ctx.fillStyle = '#3b4a5e';
      ctx.fillRect(x + 3, fy, tw - 6, floorH * 0.56);
      // Warm lit office bays scattered subtly across floors
      ctx.fillStyle = 'rgba(253, 224, 130, 0.72)';
      for (let b = 0; b < 16; b++) {
        if ((f * 5 + b * 3) % 7 === 0) {
          ctx.fillRect(x + 4 + b * 9, fy, 7, floorH * 0.54);
        }
      }
      // Fine white vertical mullions
      ctx.fillStyle = '#dce3ec';
      for (let b = 1; b < 16; b++) {
        ctx.fillRect(x + 3 + b * 9, fy, 1.3, floorH * 0.58);
      }
    }

    // Asymmetrical solid textured beige-gray concrete stairwell core shaft (right third!)
    const coreX = x + tw * 0.72;
    const coreW = 16;
    ctx.fillStyle = '#c9c5bc';
    ctx.fillRect(coreX, topY, coreW, th);
    ctx.strokeStyle = 'rgba(71, 85, 105, 0.35)';
    ctx.lineWidth = 0.8;
    ctx.strokeRect(coreX, topY, coreW, th);

    // Attached 2-story white-banded low-rise wing extending to the right on pilotis
    const wx = x + tw - 4;
    const ww = 66;
    const wh = 26;
    ctx.fillStyle = '#334155';
    ctx.fillRect(wx + 4, baseY - 7, ww - 8, 7);
    ctx.fillStyle = '#eef2f6';
    ctx.fillRect(wx, baseY - wh, ww, wh - 6);
    for (let wf = 0; wf < 2; wf++) {
      const fy = baseY - wh + 3 + wf * 8.5;
      ctx.fillStyle = '#3b4a5e';
      ctx.fillRect(wx + 3, fy, ww - 6, 4.8);
      ctx.fillStyle = '#dce3ec';
      for (let b = 1; b < 8; b++) ctx.fillRect(wx + 3 + b * 7.8, fy, 1.2, 4.8);
    }
    ctx.restore();
  }

  /** Cobbenhagen Building (Jos. Bedaux): beige ashlar stone pavilion + 3-tier windows + orange-red sunshades + underpass + roof vent */
  drawCobbenhagenBuilding(ctx, x, baseY) {
    ctx.save();
    ctx.globalAlpha = 0.64;

    // Left colonnade wing with tall full-height vertical window bays
    const lw = 64, lh = 34;
    ctx.fillStyle = '#d8d2c5';
    ctx.fillRect(x - lw + 2, baseY - lh, lw, lh);
    ctx.fillStyle = '#475569';
    for (let i = 0; i < 7; i++) {
      ctx.fillRect(x - lw + 6 + i * 8.5, baseY - lh + 4, 5, lh - 7);
    }

    // Main beige limestone ashlar pavilion block
    const pw = 104, ph = 52;
    const topY = baseY - ph;
    ctx.fillStyle = '#ddd6c7';
    ctx.fillRect(x, topY, pw, ph);
    ctx.strokeStyle = 'rgba(110, 102, 88, 0.35)';
    ctx.lineWidth = 0.9;
    ctx.strokeRect(x, topY, pw, ph);

    // Small dark rectangular roof chimney/vent with light cylindrical cap
    ctx.fillStyle = '#334155';
    ctx.fillRect(x + 14, topY - 7, 5, 7);
    ctx.fillStyle = '#cbd5e1';
    ctx.fillRect(x + 14.8, topY - 9, 3.4, 2.5);

    // Tier 1 (top): 7 small narrow vertical slit windows
    ctx.fillStyle = '#475569';
    for (let i = 0; i < 7; i++) {
      ctx.fillRect(x + 14 + i * 12, topY + 7, 2.2, 7);
    }

    // Tier 2 (middle): 6 large square deep-set windows — 5 with iconic bright terracotta orange-red sunshades!
    for (let i = 0; i < 6; i++) {
      const wx = x + 10 + i * 14.5;
      const wy = topY + 21;
      ctx.fillStyle = '#334155';
      ctx.fillRect(wx, wy, 9.5, 13);
      if (i >= 1) {
        // Signature bright orange-red vertical exterior sunshades
        ctx.fillStyle = '#d94826';
        ctx.fillRect(wx + 1, wy + 1, 7.5, 9.5);
      } else {
        ctx.fillStyle = 'rgba(253, 224, 130, 0.55)';
        ctx.fillRect(wx + 1.2, wy + 1.2, 7.1, 10.6);
      }
    }

    // Tier 3 (ground plinth): 11 small low horizontal windows
    ctx.fillStyle = '#475569';
    for (let i = 0; i < 11; i++) {
      ctx.fillRect(x + 9 + i * 8, baseY - 10, 5.2, 5.2);
    }

    // Wide recessed rectangular passageway/underpass on the right side
    const ux = x + pw;
    const uw = 30, uh = 36;
    ctx.fillStyle = '#d5cec0';
    ctx.fillRect(ux, baseY - uh, uw, uh);
    ctx.fillStyle = '#2d3748';
    ctx.fillRect(ux + 3, baseY - 22, uw - 6, 22);
    ctx.restore();
  }

  /** CUBE Building (KAAN Architecten): crisp flat-roof orthogonal box + rhythmic full-height white concrete fins over 3-tier dark glazing */
  drawCubeBuilding(ctx, x, baseY) {
    ctx.save();
    ctx.globalAlpha = 0.64;
    const totalW = 132;
    const h = 48;
    const topY = baseY - h;

    // Left solid pale-gray stone-panel corner block with dark minimalist entrance canopy
    const cornerW = 28;
    ctx.fillStyle = '#dcdad4';
    ctx.fillRect(x, topY, cornerW, h);
    ctx.strokeStyle = 'rgba(100, 116, 139, 0.25)';
    ctx.lineWidth = 0.7;
    ctx.strokeRect(x, topY, cornerW, h);
    // Thin projecting dark entrance canopy + slender vertical post
    ctx.fillStyle = '#1e293b';
    ctx.fillRect(x - 6, baseY - 14, 16, 2.2);
    ctx.fillRect(x - 4, baseY - 16, 1.6, 16);

    // Main recessed dark-bronze glazed colonnade volume
    const colX = x + cornerW;
    const colW = totalW - cornerW;
    ctx.fillStyle = '#2b323b';
    ctx.fillRect(colX, topY, colW, h);

    // 3 stacked horizontal glazing bands with subtle warm study-center interior glow
    const tierH = (h - 6) / 3;
    for (let t = 0; t < 3; t++) {
      const ty = topY + 3 + t * tierH;
      ctx.fillStyle = t === 1 ? 'rgba(253, 232, 166, 0.45)' : 'rgba(186, 214, 240, 0.35)';
      ctx.fillRect(colX + 2, ty + 1, colW - 4, tierH - 2.5);
    }

    // Select solid dark anodized bronze infill bays (matching ArchDaily elevation)
    ctx.fillStyle = '#272320';
    ctx.fillRect(colX + 19, topY + 2, 7.5, h - 2);
    ctx.fillRect(colX + 75, topY + 2, 7.5, h - 2);

    // Signature KAAN Architecten full-height pale concrete vertical fins (11 crisp ribs) + top cornice
    ctx.fillStyle = '#f3f1ec';
    ctx.fillRect(colX, topY, colW, 3);
    const fins = 11;
    const gap = (colW - 3) / (fins - 1);
    for (let i = 0; i < fins; i++) {
      const fx = colX + i * gap;
      ctx.fillStyle = '#f3f1ec';
      ctx.fillRect(fx, topY, 3.2, h);
      // Thin shadow depth along inner fin edge
      ctx.fillStyle = 'rgba(30, 41, 59, 0.25)';
      ctx.fillRect(fx + 3.2, topY + 3, 1.2, h - 3);
    }
    ctx.restore();
  }

  /** Occasional charming background cameos:
   *  - Cheering people wearing Tilburg carnival (Kruikenstad) orange & green striped scarves!
   *  - Parked Dutch campus bicycles & Oude Warande red squirrels
   */
  drawCampusProps(ctx, minWX, maxWX, now) {
    const spacing = 13;
    const firstIdx = Math.max(0, Math.floor((minWX - 2) / spacing));
    const lastIdx = Math.ceil((maxWX + 2) / spacing);

    ctx.save();
    for (let idx = firstIdx; idx <= lastIdx; idx++) {
      const wx = 3.8 + idx * spacing;
      if (wx < minWX - 1 || wx > maxWX + 1) continue;
      const sx = this.worldToScreenX(wx);
      const sy = this.worldToScreenY(this.terrain.getSurfaceY(wx));

      ctx.save();
      ctx.translate(sx, sy);

      const kind = idx % 3;
      if (kind === 0 || kind === 1) {
        // 1 or 2 cozy cheering spectators with Kruikenstad (orange & green striped) carnival scarves!
        ctx.globalAlpha = 0.88;
        const count = kind === 0 ? 2 : 1;
        for (let p = 0; p < count; p++) {
          this.drawCarnivalPerson(ctx, p * 26 - (count === 2 ? 13 : 0), 0, idx * 3 + p, now);
        }
      } else {
        ctx.globalAlpha = 0.72;
        if (idx % 6 === 2) {
          // Parked Dutch campus bicycle silhouette
          ctx.strokeStyle = '#334155';
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.arc(-8, -6, 5.5, 0, Math.PI * 2);
          ctx.arc(8, -6, 5.5, 0, Math.PI * 2);
          ctx.moveTo(-8, -6); ctx.lineTo(-1, -13); ctx.lineTo(8, -6);
          ctx.moveTo(-1, -13); ctx.lineTo(-3, -17);
          ctx.moveTo(6, -14); ctx.lineTo(9, -17);
          ctx.stroke();
        } else {
          // Cute Oude Warande red squirrel sitting on the snow bank
          ctx.fillStyle = '#c2571a';
          ctx.beginPath();
          ctx.ellipse(0, -5, 4.8, 3.6, -0.2, 0, Math.PI * 2);
          ctx.arc(4, -9, 2.9, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = '#c2571a';
          ctx.lineWidth = 3.2;
          ctx.lineCap = 'round';
          ctx.beginPath();
          ctx.moveTo(-3, -5);
          ctx.quadraticCurveTo(-9, -13, -2, -15);
          ctx.stroke();
        }
      }
      ctx.restore();
    }
    ctx.restore();
  }

  /** Cozy winter spectator waving with an iconic Tilburg carnival (orange & green striped) scarf */
  drawCarnivalPerson(ctx, ox, oy, seed, now) {
    ctx.save();
    ctx.translate(ox, oy);
    const wave = Math.sin(now * 0.006 + seed * 1.7) * 5;
    const coatColors = ['#1e3a5f', '#334155', '#475569', '#2c3e50'];
    const hatColors = ['#15803d', '#f97316', '#1459a8', '#15803d'];
    const coat = coatColors[seed % coatColors.length];
    const hat = hatColors[seed % hatColors.length];

    // Boots / legs
    ctx.strokeStyle = '#1e293b';
    ctx.lineWidth = 3.2;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(-3.4, -12); ctx.lineTo(-4.2, 0);
    ctx.moveTo(3.4, -12); ctx.lineTo(4.2, 0);
    ctx.stroke();

    // Winter coat torso
    ctx.fillStyle = coat;
    ctx.beginPath();
    ctx.roundRect(-7.5, -30, 15, 19, 4);
    ctx.fill();

    // Waving arm
    ctx.strokeStyle = coat;
    ctx.lineWidth = 3.4;
    ctx.beginPath();
    ctx.moveTo(5.5, -26);
    ctx.lineTo(13.5, -35 + wave * 0.7);
    ctx.stroke();

    // Head
    ctx.fillStyle = '#fed7aa';
    ctx.beginPath();
    ctx.arc(0, -36, 5.8, 0, Math.PI * 2);
    ctx.fill();

    // Knit winter beanie + contrasting pom-pom
    ctx.fillStyle = hat;
    ctx.beginPath();
    ctx.arc(0, -38.2, 6, Math.PI, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = hat === '#f97316' ? '#15803d' : '#f97316';
    ctx.beginPath();
    ctx.arc(0, -44.8, 2.3, 0, Math.PI * 2);
    ctx.fill();

    // Iconic Tilburg Carnival (Kruikenstad) Orange & Green Striped Scarf — fuller, crisp & proportional!
    const stripes = ['#f97316', '#15803d', '#f97316', '#15803d', '#f97316'];
    for (let s = 0; s < stripes.length; s++) {
      ctx.fillStyle = stripes[s];
      ctx.fillRect(-7.8 + s * 3.1, -31.5, 3.2, 5.2);
    }
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.2)';
    ctx.lineWidth = 0.6;
    ctx.strokeRect(-7.8, -31.5, 15.6, 5.2);

    // Fuller fluttering striped scarf tail
    const sway = Math.sin(now * 0.004 + seed) * 3.8;
    const tailSegs = [
      { c: '#15803d', y: -26.5, x: -8.5 },
      { c: '#f97316', y: -22.2, x: -10.2 - sway * 0.3 },
      { c: '#15803d', y: -17.9, x: -12.0 - sway * 0.6 },
      { c: '#f97316', y: -13.6, x: -13.8 - sway * 0.85 },
      { c: '#15803d', y: -9.3, x: -15.4 - sway },
    ];
    for (const seg of tailSegs) {
      ctx.fillStyle = seg.c;
      ctx.fillRect(seg.x, seg.y, 5.2, 4.5);
    }
    ctx.restore();
  }

  drawSubtleGrid(ctx, w, h) {
    ctx.save();
    ctx.font = '500 11px ui-monospace, SFMono-Regular, Menlo, monospace';

    for (let yTick = -2; yTick <= 2; yTick++) {
      const sy = this.worldToScreenY(yTick);
      if (sy < 45 || sy > h - 55) continue;
      ctx.strokeStyle = yTick === 0 ? 'rgba(20, 89, 168, 0.26)' : 'rgba(92, 72, 48, 0.08)';
      ctx.lineWidth = yTick === 0 ? 1.2 : 1;
      if (yTick === 0) ctx.setLineDash([6, 6]);
      ctx.beginPath(); ctx.moveTo(0, sy); ctx.lineTo(w, sy); ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = yTick === 0 ? 'rgba(20, 89, 168, 0.75)' : 'rgba(92, 72, 48, 0.45)';
      ctx.textAlign = 'left';
      const label = yTick === 0 ? 'm(x)=0' : (yTick > 0 ? `+${yTick}` : `${yTick}`);
      ctx.fillText(label, 12, sy - 4);
    }

    const y0 = this.worldToScreenY(0);
    const firstX = Math.floor(this.camX);
    const lastX = Math.ceil(this.camX + w / this.pxPerUnitX);
    for (let x = firstX; x <= lastX; x += 2) {
      const sx = this.worldToScreenX(x);
      ctx.strokeStyle = 'rgba(92, 72, 48, 0.065)';
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(sx, 0); ctx.lineTo(sx, h); ctx.stroke();

      if (x % 4 === 0 && sx > 72 && sx < w - 70) {
        ctx.fillStyle = 'rgba(92, 72, 48, 0.44)';
        ctx.textAlign = 'center';
        ctx.fillText(`x=${x}`, sx, y0 + 13);
      }
    }

    // Subtle coordinate stamp (no name text)
    ctx.fillStyle = 'rgba(20, 89, 168, 0.45)';
    ctx.textAlign = 'left';
    ctx.fillText('51.56°N 5.04°E', 12, h - 72);
    ctx.restore();
  }

  /** Draws subtle curve annotations (+2σ, -2σ, μ(x) / f(x)) near the right edge */
  drawGPCallouts(ctx, w, refWX) {
    ctx.save();
    ctx.font = '600 11px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'right';
    const xPos = w - 12;

    const mu = this.terrain.getMean(refWX);
    const sig = this.terrain.getStd(refWX);
    const surf = this.terrain.getSurfaceY(refWX);

    if (this.showBand) {
      const yPlus = Math.max(66, Math.min(this.h - 76, this.worldToScreenY(mu + 2 * sig)));
      const yMinus = Math.max(76, Math.min(this.h - 66, this.worldToScreenY(mu - 2 * sig)));
      ctx.fillStyle = 'rgba(20, 89, 168, 0.85)';
      ctx.fillText('+2σ (95%)', xPos, yPlus - 4);
      ctx.fillText('−2σ', xPos, yMinus + 12);
    }

    const ySurf = Math.max(70, Math.min(this.h - 72, this.worldToScreenY(surf)));
    ctx.fillStyle = 'rgba(14, 68, 132, 0.96)';
    ctx.fillText(this.terrain.rideMode === 'sample' ? 'f(x) ~ GP' : 'μ(x) GP mean', xPos, ySurf - 7);
    ctx.restore();
  }

  drawPineTree(ctx, sx, sy, pxH) {
    ctx.save();
    ctx.translate(sx, sy);
    ctx.fillStyle = '#5b3a29';
    ctx.fillRect(-4, -10, 8, 12);
    const tiers = [
      { y: -8, w: pxH * 0.42, h: pxH * 0.42 },
      { y: -pxH * 0.34, w: pxH * 0.34, h: pxH * 0.38 },
      { y: -pxH * 0.62, w: pxH * 0.24, h: pxH * 0.38 },
    ];
    for (const t of tiers) {
      ctx.beginPath();
      ctx.moveTo(0, t.y - t.h);
      ctx.lineTo(-t.w, t.y);
      ctx.lineTo(t.w, t.y);
      ctx.closePath();
      ctx.fillStyle = '#0f5132';
      ctx.fill();

      ctx.beginPath();
      ctx.moveTo(0, t.y - t.h);
      ctx.lineTo(-t.w * 0.46, t.y - t.h * 0.54);
      ctx.lineTo(t.w * 0.46, t.y - t.h * 0.54);
      ctx.closePath();
      ctx.fillStyle = '#e0f2fe';
      ctx.fill();
    }
    ctx.restore();
  }

  drawSnowman(ctx, sx, sy, pxH) {
    ctx.save();
    ctx.translate(sx, sy);
    const r1 = pxH * 0.27, r2 = pxH * 0.2, r3 = pxH * 0.14;
    ctx.fillStyle = '#f8fafc';
    ctx.strokeStyle = '#94a3b8';
    ctx.lineWidth = 1.3;
    [
      { cy: -r1 + 2, r: r1 },
      { cy: -r1 * 1.85 - r2 * 0.4, r: r2 },
      { cy: -r1 * 2 - r2 * 1.45 - r3 * 0.5, r: r3 },
    ].forEach((b) => {
      ctx.beginPath(); ctx.arc(0, b.cy, b.r, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    });
    const headY = -r1 * 2 - r2 * 1.45 - r3 * 0.5;
    ctx.fillStyle = '#f43f5e'; ctx.fillRect(-r3 * 0.9, headY + r3 * 0.6, r3 * 1.8, 4);
    ctx.fillStyle = '#f97316';
    ctx.beginPath(); ctx.moveTo(-r3 * 0.2, headY); ctx.lineTo(-r3 * 1.5, headY + 2); ctx.lineTo(-r3 * 0.2, headY + 4); ctx.closePath(); ctx.fill();
    ctx.fillStyle = '#1e293b';
    ctx.fillRect(-r3 * 0.95, headY - r3 - 2, r3 * 1.9, 3);
    ctx.fillRect(-r3 * 0.6, headY - r3 - 12, r3 * 1.2, 10);
    ctx.restore();
  }

  /** Crisp Dutch Seagull (white body, grey arched wings with black wingtips, yellow-orange beak) */
  drawSeagull(ctx, sx, sy, wingPhase) {
    ctx.save();
    ctx.translate(sx, sy);
    const flap = Math.sin(wingPhase) * 11;

    // Far wing (slightly behind body)
    ctx.strokeStyle = '#94a3b8';
    ctx.lineWidth = 4;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(2, -2);
    ctx.quadraticCurveTo(14, -14 + flap * 0.8, 25, -4 + flap);
    ctx.stroke();
    // Black tip on far wing
    ctx.strokeStyle = '#1e293b';
    ctx.lineWidth = 3.2;
    ctx.beginPath();
    ctx.moveTo(20, -8 + flap * 0.9);
    ctx.lineTo(26, -3 + flap);
    ctx.stroke();

    // Tail feathers (right side, flying left)
    ctx.fillStyle = '#f8fafc';
    ctx.beginPath();
    ctx.moveTo(11, 0);
    ctx.lineTo(22, -4);
    ctx.lineTo(21, 3);
    ctx.closePath();
    ctx.fill();

    // Sleek white gull body + light grey mantle back
    ctx.fillStyle = '#ffffff';
    ctx.strokeStyle = '#cbd5e1';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.ellipse(0, 1, 15, 7, -0.05, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = '#cbd5e1';
    ctx.beginPath();
    ctx.ellipse(2, -1.5, 11, 3.8, -0.08, Math.PI, Math.PI * 2);
    ctx.fill();

    // White gull head (facing left toward Santa)
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(-13, -3.5, 5.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#cbd5e1';
    ctx.stroke();

    // Yellow-orange gull beak with classic tiny red spot
    ctx.fillStyle = '#f59e0b';
    ctx.beginPath();
    ctx.moveTo(-18, -4.5);
    ctx.lineTo(-27, -2.5);
    ctx.lineTo(-18, -1);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = '#dc2626';
    ctx.beginPath();
    ctx.arc(-22.5, -2.4, 1.1, 0, Math.PI * 2);
    ctx.fill();

    // Dark eye
    ctx.fillStyle = '#0f172a';
    ctx.beginPath();
    ctx.arc(-14.5, -4.5, 1.3, 0, Math.PI * 2);
    ctx.fill();

    // Near wing (arched light-grey gull wing with crisp black tip)
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 4.6;
    ctx.beginPath();
    ctx.moveTo(-2, 0);
    ctx.quadraticCurveTo(8, -16 + flap, 22, -6 + flap * 1.15);
    ctx.stroke();
    ctx.strokeStyle = '#94a3b8';
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    ctx.moveTo(-1, -1);
    ctx.quadraticCurveTo(8, -16 + flap, 22, -6 + flap * 1.15);
    ctx.stroke();
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    ctx.moveTo(16, -10 + flap * 1.05);
    ctx.lineTo(23, -5 + flap * 1.15);
    ctx.stroke();

    ctx.restore();
  }

  /** Authentic Dutch "Oud Hollandsche Gebakkraam" / Oliebollenkraam drawn in crisp 3/4 architectural style
   *  matching our campus buildings & modeled directly from Dutch Wikimedia photos:
   *  - 3/4 angled cream/ivory wheeled sales trailer with shaded end wall, burgundy wrap-around stripe & metal exhaust stack
   *  - Visible rounded dark trailer roof behind an ornate undulating cream signboard crowned with a tiny gold crown & warm bulbs
   *  - Hinged cream front canopy (luifel) with warm bulb garland underneath
   *  - Warm-lit glass counter vitrine piled with powdered-sugar oliebollen & scrolled burgundy menu ovals on the lower apron
   */
  drawOliebollenKraam(ctx, ox, oy, now) {
    ctx.save();
    ctx.translate(ox, oy);
    ctx.globalAlpha = 0.94;

    // 1) Tall stainless-steel exhaust chimney stack on the rear-left side (classic Den Haag gebakkraam detail)
    ctx.fillStyle = '#94a3b8';
    ctx.fillRect(-13, -72, 4.5, 42);
    ctx.fillStyle = '#cbd5e1';
    ctx.fillRect(-12, -72, 1.8, 42);
    ctx.fillStyle = '#334155';
    ctx.fillRect(-15, -75, 8.5, 3.2); // chimney cap
    // Subtle warm steam wisps rising from the fryer chimney
    for (let st = 0; st < 2; st++) {
      const puffY = -79 - ((now * 0.015 + st * 9) % 16);
      const puffA = Math.max(0, 0.35 - (((now * 0.015 + st * 9) % 16) / 16) * 0.35);
      ctx.fillStyle = `rgba(255, 255, 255, ${puffA.toFixed(2)})`;
      ctx.beginPath(); ctx.arc(-10.5 + st * 2, puffY, 3 + st, 0, Math.PI * 2); ctx.fill();
    }

    // 2) Trailer axle wheels tucked beneath the chassis (dark rubber + hubcap)
    ctx.fillStyle = '#1e293b';
    ctx.beginPath();
    ctx.arc(8, -4.5, 6.2, 0, Math.PI * 2);
    ctx.arc(82, -4.5, 5.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#64748b';
    ctx.beginPath();
    ctx.arc(8, -4.5, 2.2, 0, Math.PI * 2);
    ctx.arc(82, -4.5, 2, 0, Math.PI * 2);
    ctx.fill();

    // 3) Dark rounded trailer roof peeking behind the ornate front fascia (3/4 angled depth)
    ctx.fillStyle = '#475569';
    ctx.beginPath();
    ctx.moveTo(-8, -56);
    ctx.quadraticCurveTo(-8, -64, 4, -64);
    ctx.lineTo(94, -61);
    ctx.lineTo(96, -54);
    ctx.lineTo(-8, -54);
    ctx.closePath();
    ctx.fill();

    // 4) Shaded 3/4 left trailer end wall (warm cream with wrap-around burgundy band)
    ctx.beginPath();
    ctx.moveTo(-8, -55);
    ctx.lineTo(14, -52);
    ctx.lineTo(14, -6);
    ctx.lineTo(-8, -9);
    ctx.closePath();
    ctx.fillStyle = '#dfd3b5';
    ctx.fill();
    ctx.strokeStyle = '#8b6f47';
    ctx.lineWidth = 1;
    ctx.stroke();

    // Burgundy wrap-around stripe on the shaded side wall
    ctx.beginPath();
    ctx.moveTo(-8, -32);
    ctx.lineTo(14, -30);
    ctx.lineTo(14, -24);
    ctx.lineTo(-8, -26);
    ctx.closePath();
    ctx.fillStyle = '#7c1d20';
    ctx.fill();

    // 5) Main front sales wall (warm ivory-cream panel angled gently in 3/4)
    const fx0 = 14, fx1 = 104;
    const fTop0 = -52, fTop1 = -50;
    const fBot0 = -6, fBot1 = -7;
    ctx.beginPath();
    ctx.moveTo(fx0, fTop0); ctx.lineTo(fx1, fTop1); ctx.lineTo(fx1, fBot1); ctx.lineTo(fx0, fBot0);
    ctx.closePath();
    ctx.fillStyle = '#f5ebd1';
    ctx.fill();
    ctx.strokeStyle = '#8b6f47';
    ctx.lineWidth = 1.1;
    ctx.stroke();

    // 6) Warm illuminated interior serving bay (wide open counter window)
    ctx.fillStyle = '#3b2416';
    ctx.fillRect(20, -47, 78, 24);
    const intGrad = ctx.createLinearGradient(20, -47, 20, -23);
    intGrad.addColorStop(0, '#fde68a');
    intGrad.addColorStop(0.55, '#f5c26b');
    intGrad.addColorStop(1, '#78350f');
    ctx.fillStyle = intGrad;
    ctx.fillRect(21.5, -45.5, 75, 21);

    // Subtle interior mullions / baker shelf silhouette
    ctx.strokeStyle = 'rgba(92, 52, 24, 0.45)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(46, -46); ctx.lineTo(46, -24);
    ctx.moveTo(72, -46); ctx.lineTo(72, -24);
    ctx.stroke();

    // Piled mountains of golden-brown powdered-sugar oliebollen inside the glass counter vitrine!
    const trays = [25, 51, 75];
    for (const tx of trays) {
      ctx.fillStyle = '#cbd5e1';
      ctx.fillRect(tx, -27.5, 18, 2.5);
      const pts = [
        [tx + 3, -29.5], [tx + 7, -29.5], [tx + 11, -29.5], [tx + 15, -29.5],
        [tx + 5, -33.2], [tx + 9, -33.2], [tx + 13, -33.2],
        [tx + 9, -36.5],
      ];
      for (const [bx, by] of pts) {
        ctx.fillStyle = '#9a4e16';
        ctx.beginPath(); ctx.arc(bx, by, 2.7, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
        ctx.beginPath(); ctx.ellipse(bx, by - 1, 1.8, 0.9, 0, 0, Math.PI * 2); ctx.fill();
      }
    }

    // Clear glass vitrine sneeze-guard glint & stainless counter lip
    ctx.fillStyle = 'rgba(255, 255, 255, 0.22)';
    ctx.fillRect(21.5, -39, 75, 13);
    ctx.fillStyle = '#e2e8f0';
    ctx.fillRect(19, -25.5, 80, 2.8);

    // 7) Lower cream counter apron with classic scrolled burgundy oval menu plaques
    ctx.strokeStyle = '#7c1d20';
    ctx.lineWidth = 1;
    for (const mx of [32, 59, 86]) {
      ctx.fillStyle = '#efe1be';
      ctx.beginPath(); ctx.ellipse(mx, -14.5, 10.5, 5.2, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.fillStyle = 'rgba(124, 29, 32, 0.55)';
      ctx.fillRect(mx - 6, -15.8, 12, 1.1);
      ctx.fillRect(mx - 4.5, -13.5, 9, 1.1);
    }

    // Flank wing borders with subtle gold filigree trim (Amsterdam/Leiden shutter style)
    ctx.strokeStyle = '#c89b3c';
    ctx.lineWidth = 1.1;
    ctx.strokeRect(15.5, -48, 3.5, 40);
    ctx.strokeRect(99, -48, 3.5, 39);

    // 8) Hinged cream front canopy (luifel) tilted forward above the serving window + warm bulbs under rim
    ctx.fillStyle = '#ede0be';
    ctx.strokeStyle = '#8b6f47';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(15, -51); ctx.lineTo(103, -49.5); ctx.lineTo(106, -44); ctx.lineTo(12, -45.5);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Warm incandescent fairground bulbs glowing under the canopy rim
    for (let b = 0; b < 9; b++) {
      const bx = 17 + b * 10.6;
      const pulse = 0.65 + 0.35 * Math.sin(now * 0.007 + b * 0.9);
      ctx.fillStyle = `rgba(254, 240, 138, ${pulse.toFixed(2)})`;
      ctx.beginPath(); ctx.arc(bx, -44.8 + b * 0.12, 1.9, 0, Math.PI * 2); ctx.fill();
    }

    // 9) Iconic ornate "Oud Hollandsche Gebakkraam" undulating signboard with central gold crown!
    ctx.beginPath();
    ctx.moveTo(13, -51);
    ctx.lineTo(13, -68);
    // Undulating baroque double-scallop top crest (matching the Van Baerlestraat Amsterdam kraam!)
    ctx.quadraticCurveTo(32, -72, 46, -65);
    ctx.quadraticCurveTo(53, -64, 55, -70);
    ctx.lineTo(63, -70);
    ctx.quadraticCurveTo(65, -64, 72, -65);
    ctx.quadraticCurveTo(86, -72, 104, -67);
    ctx.lineTo(104, -50);
    ctx.closePath();
    ctx.fillStyle = '#f5ebd1';
    ctx.fill();
    ctx.strokeStyle = '#7c1d20';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Gold decorative inner border along crest
    ctx.strokeStyle = '#c89b3c';
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(15, -66.5);
    ctx.quadraticCurveTo(32, -70, 46, -63.5);
    ctx.moveTo(72, -63.5);
    ctx.quadraticCurveTo(86, -70, 102, -65.5);
    ctx.stroke();

    // Tiny gold Dutch crown atop the center crest
    ctx.fillStyle = '#d99b26';
    ctx.beginPath();
    ctx.moveTo(54.5, -69.5); ctx.lineTo(54, -74.5); ctx.lineTo(57, -72);
    ctx.lineTo(59, -75.5); ctx.lineTo(61, -72); ctx.lineTo(64, -74.5); ctx.lineTo(63.5, -69.5);
    ctx.closePath();
    ctx.fill();

    // Nostalgic serif burgundy lettering: "OLIEBOLLEN"
    ctx.font = '800 10.5px Georgia, "Times New Roman", serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#7c1d20';
    ctx.fillText('OLIEBOLLEN', 59, -58.5);

    // Subtle warm bulbs along top crest corners & center
    for (const [bx, by] of [[14, -68], [30, -69.5], [46, -65.5], [72, -65.5], [88, -69.5], [103, -67]]) {
      const pulse = 0.6 + 0.4 * Math.sin(now * 0.008 + bx * 0.2);
      ctx.fillStyle = `rgba(254, 240, 138, ${pulse.toFixed(2)})`;
      ctx.beginPath(); ctx.arc(bx, by, 1.8, 0, Math.PI * 2); ctx.fill();
    }

    ctx.restore();
  }

  /** Dutch Oliebollenkraam + Tilburger in Kruikenstad scarf tossing an oliebol straight from the stand! */
  drawOliebolThrower(ctx, sx, sy, th, now) {
    ctx.save();
    ctx.translate(sx, sy);

    // Draw the festive Dutch Oliebollenkraam right beside the Tilburger (slightly to the right)
    this.drawOliebollenKraam(ctx, 10, 0, now);

    const coat = '#1e3a5f';
    const windup = !th.thrown && th.x - this.sleigh.x < 10.5;
    const armAngle = th.thrown
      ? -2.35 + (1 - th.throwAnim) * 0.55 // follow-through pointing left
      : windup
        ? -0.65 + Math.sin(now * 0.014) * 0.14 // cocked back ready to throw!
        : -0.95;

    // Legs / boots
    ctx.strokeStyle = '#1e293b';
    ctx.lineWidth = 3.4;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(-4, -12); ctx.lineTo(-5, 0);
    ctx.moveTo(4, -12); ctx.lineTo(5, 0);
    ctx.stroke();

    // Coat torso
    ctx.fillStyle = coat;
    ctx.beginPath();
    ctx.roundRect(-8, -31, 16, 20, 4);
    ctx.fill();

    // Brown paper Oliebollen bag in the other hand
    ctx.fillStyle = '#d6b07c';
    ctx.strokeStyle = '#8b5e34';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.roundRect(5, -23, 11, 13, 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#9a4e16';
    ctx.beginPath(); ctx.arc(8.5, -23.5, 3.2, 0, Math.PI * 2); ctx.arc(13, -23.5, 3, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#ffffff';
    ctx.beginPath(); ctx.arc(8.5, -24.5, 1.7, 0, Math.PI * 2); ctx.arc(13, -24.4, 1.5, 0, Math.PI * 2); ctx.fill();

    // Throwing arm + fresh powdered-sugar oliebol in hand (before throw)
    const handX = -4 + Math.cos(armAngle) * 14;
    const handY = -26 + Math.sin(armAngle) * 14;
    ctx.strokeStyle = coat;
    ctx.lineWidth = 3.6;
    ctx.beginPath();
    ctx.moveTo(-4, -26);
    ctx.lineTo(handX, handY);
    ctx.stroke();

    if (!th.thrown) {
      ctx.fillStyle = '#9a4e16';
      ctx.beginPath(); ctx.arc(handX, handY, 6, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.beginPath(); ctx.ellipse(handX, handY - 2.2, 4.2, 2.1, 0, 0, Math.PI * 2); ctx.fill();
    }

    // Head facing left toward Santa
    ctx.fillStyle = '#fed7aa';
    ctx.beginPath(); ctx.arc(0, -37, 6, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#1e293b';
    ctx.beginPath(); ctx.arc(-2.5, -37.5, 1.1, 0, Math.PI * 2); ctx.fill();

    // Tilburg carnival beanie (orange & green)
    ctx.fillStyle = '#f97316';
    ctx.beginPath(); ctx.arc(0, -39.2, 6.2, Math.PI, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#15803d';
    ctx.fillRect(-6, -40.5, 12, 2.2);
    ctx.beginPath(); ctx.arc(0, -46, 2.4, 0, Math.PI * 2); ctx.fill();

    // Bold Kruikenstad orange-and-green striped scarf
    const stripes = ['#f97316', '#15803d', '#f97316', '#15803d', '#f97316'];
    for (let s = 0; s < stripes.length; s++) {
      ctx.fillStyle = stripes[s];
      ctx.fillRect(-8 + s * 3.2, -32.2, 3.3, 5.2);
    }
    const sway = Math.sin(now * 0.005 + th.seed) * 3;
    const tail = [
      { c: '#15803d', x: 5, y: -27 },
      { c: '#f97316', x: 6.5 + sway * 0.35, y: -22.5 },
      { c: '#15803d', x: 8 + sway * 0.7, y: -18 },
      { c: '#f97316', x: 9.5 + sway, y: -13.5 },
    ];
    for (const seg of tail) {
      ctx.fillStyle = seg.c;
      ctx.fillRect(seg.x, seg.y, 5, 4.5);
    }

    ctx.restore();
  }

  /** Flying powdered-sugar Dutch Oliebol with bumpy fried crust, raisins, white sugar dusting & arc trail */
  drawOliebol(ctx, ob) {
    ctx.save();
    // Dotted powdered-sugar arc trail so trajectory is super clear
    for (let i = 0; i < ob.trail.length; i++) {
      const pt = ob.trail[i];
      const frac = (i + 1) / ob.trail.length;
      ctx.fillStyle = `rgba(255, 255, 255, ${(frac * 0.75).toFixed(2)})`;
      ctx.beginPath();
      ctx.arc(this.worldToScreenX(pt.x), this.worldToScreenY(pt.y), 1.4 + frac * 2.2, 0, Math.PI * 2);
      ctx.fill();
    }

    const sx = this.worldToScreenX(ob.x);
    const sy = this.worldToScreenY(ob.y);
    ctx.translate(sx, sy);
    ctx.rotate(ob.rot);

    // Subtle warm hazard halo so it pops cleanly against the sky
    ctx.beginPath();
    ctx.arc(0, 0, 15, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(249, 115, 22, 0.22)';
    ctx.fill();

    // Bumpy golden-brown fried oliebol body
    ctx.fillStyle = '#9a4e16';
    ctx.strokeStyle = '#71340c';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (let a = 0; a < 10; a++) {
      const ang = (a / 10) * Math.PI * 2;
      const rad = 10.5 + (a % 2 === 0 ? 1.4 : -0.8);
      const px = Math.cos(ang) * rad;
      const py = Math.sin(ang) * rad;
      if (a === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Raisin (krent) specks
    ctx.fillStyle = '#3b1d0a';
    ctx.beginPath();
    ctx.arc(-4, 2, 1.5, 0, Math.PI * 2);
    ctx.arc(3.5, 3, 1.4, 0, Math.PI * 2);
    ctx.arc(1, -1.5, 1.3, 0, Math.PI * 2);
    ctx.fill();

    // Generous white powdered sugar (poedersuiker) dusting cap!
    ctx.fillStyle = 'rgba(255, 255, 255, 0.94)';
    ctx.beginPath();
    ctx.ellipse(0, -4.5, 7.8, 3.8, -0.1, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.arc(-3.5, -2, 2.2, 0, Math.PI * 2);
    ctx.arc(3.2, -1.5, 2, 0, Math.PI * 2);
    ctx.fill();

    ctx.restore();
  }

  drawGift(ctx, sx, sy, gift, now) {
    ctx.save();
    ctx.translate(sx, sy);
    const size = gift.bonus ? 22 : 18;
    if (gift.bonus) {
      const pulse = 1 + 0.12 * Math.sin(now * 0.008);
      ctx.beginPath(); ctx.arc(0, 0, 19 * pulse, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(14, 165, 233, 0.22)'; ctx.fill();
    }
    const boxColors = ['#1459a8', '#d97706', '#15803d'];
    const ribbonColors = ['#fde047', '#fffbeb', '#fbbf24'];
    ctx.fillStyle = gift.bonus ? '#1459a8' : boxColors[gift.colorIdx % 3];
    ctx.beginPath(); ctx.roundRect(-size / 2, -size / 2, size, size, 3); ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,0.85)'; ctx.lineWidth = 1.2; ctx.stroke();
    ctx.fillStyle = gift.bonus ? '#fef08a' : ribbonColors[gift.colorIdx % 3];
    ctx.fillRect(-2, -size / 2, 4, size); ctx.fillRect(-size / 2, -2, size, 4);
    ctx.beginPath();
    ctx.ellipse(-4, -size / 2 - 2, 4, 2.5, -0.4, 0, Math.PI * 2);
    ctx.ellipse(4, -size / 2 - 2, 4, 2.5, 0.4, 0, Math.PI * 2);
    ctx.fill();
    if (gift.bonus) {
      ctx.font = '700 11px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.fillStyle = '#0369a1';
      ctx.fillText('2σ', 0, -size / 2 - 8);
    }
    ctx.restore();
  }

  drawSleigh(ctx) {
    const sx = this.worldToScreenX(this.sleigh.x);
    const sy = this.worldToScreenY(this.sleigh.y);
    const duck = this.sleigh.ducking && this.sleigh.grounded;

    ctx.save();
    ctx.translate(sx, sy);
    ctx.rotate(this.sleigh.angle);
    if (this.sleigh.invulnTimer > 0 && Math.floor(this.sleigh.invulnTimer * 16) % 2 === 0) {
      ctx.globalAlpha = 0.55;
    }

    ctx.strokeStyle = '#fbbf24'; ctx.lineWidth = 3; ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(-22, -2); ctx.lineTo(18, -2); ctx.quadraticCurveTo(28, -2, 29, -11); ctx.stroke();
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(-14, -2); ctx.lineTo(-14, -9); ctx.moveTo(10, -2); ctx.lineTo(10, -9); ctx.stroke();

    ctx.fillStyle = '#e11d48';
    ctx.beginPath();
    ctx.moveTo(-22, -9); ctx.lineTo(18, -9); ctx.quadraticCurveTo(24, -15, 22, -22);
    ctx.lineTo(8, -19); ctx.lineTo(-8, -19); ctx.lineTo(-20, -25); ctx.quadraticCurveTo(-25, -17, -22, -9);
    ctx.closePath(); ctx.fill();
    ctx.strokeStyle = '#fde047'; ctx.lineWidth = 1.6; ctx.stroke();

    const sackR = Math.min(11, 6.5 + this.giftsCollected * 0.18);
    ctx.fillStyle = '#b45309';
    ctx.beginPath(); ctx.arc(-13, -21 - sackR * 0.35, sackR, 0, Math.PI * 2); ctx.fill();

    // Fluttering scarf in subtle Tilburg blue & warm gold
    const santaY = duck ? -21 : -29;
    const scarfWave = Math.sin(this.sleigh.scarfPhase) * 4;
    ctx.strokeStyle = '#1459a8'; ctx.lineWidth = 3.6;
    ctx.beginPath(); ctx.moveTo(-2, santaY + 5); ctx.quadraticCurveTo(-12, santaY + 3 + scarfWave, -21, santaY + 6 - scarfWave * 0.6); ctx.stroke();
    ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = 1.4; ctx.setLineDash([3, 4]);
    ctx.beginPath(); ctx.moveTo(-2, santaY + 5); ctx.quadraticCurveTo(-12, santaY + 3 + scarfWave, -21, santaY + 6 - scarfWave * 0.6); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#dc2626'; ctx.beginPath(); ctx.ellipse(2, santaY + 7, 7, duck ? 5 : 8, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#fed7aa'; ctx.beginPath(); ctx.arc(3, santaY - 1, 5.5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.arc(5, santaY + 2, 4, 0, Math.PI); ctx.fill();
    ctx.fillStyle = '#dc2626';
    ctx.beginPath(); ctx.moveTo(-3, santaY - 4); ctx.lineTo(8, santaY - 4); ctx.lineTo(-5, santaY - 13); ctx.closePath(); ctx.fill();
    ctx.fillStyle = '#ffffff'; ctx.fillRect(-3.5, santaY - 6, 12, 2.6);
    ctx.beginPath(); ctx.arc(-6, santaY - 13, 2.5, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
  }

  loop(now) {
    const rawDt = (now - this.lastTime) / 1000;
    this.lastTime = now;
    const dt = rawDt > 0 && rawDt < 0.05 ? rawDt : Math.min(0.033, Math.max(0.001, rawDt));
    this.update(dt);
    this.render(now);
    requestAnimationFrame((t) => this.loop(t));
  }

  // ==========================================================================
  // UI Binding & Synchronization (diff-checked so we never dirty DOM at 120Hz!)
  // ==========================================================================
  updateHUD() {
    const c = this._hudCache;
    const distStr = `${Math.floor(this.distance)}m`;
    if (c.dist !== distStr) {
      c.dist = distStr;
      document.getElementById('hudDistance').textContent = distStr;
    }
    if (c.gifts !== this.giftsCollected) {
      c.gifts = this.giftsCollected;
      document.getElementById('hudGifts').textContent = String(this.giftsCollected);
    }
    const sc = this.totalScore;
    if (c.score !== sc) {
      c.score = sc;
      document.getElementById('hudScore').textContent = String(sc);
    }
    if (c.best !== this.bestScore) {
      c.best = this.bestScore;
      document.getElementById('hudBest').textContent = String(this.bestScore);
    }
    const lmlStr = this.terrain.lml.toFixed(1);
    if (c.lml !== lmlStr) {
      c.lml = lmlStr;
      document.getElementById('badgeLml').textContent = lmlStr;
    }
    const kMeta = KERNELS[this.terrain.params.kernel] || KERNELS.rbf;
    const formula = `k(r) = ${kMeta.formula} — ${kMeta.description}`;
    if (c.formula !== formula) {
      c.formula = formula;
      document.getElementById('kernelFormula').textContent = formula;
    }
  }

  updateOverlay() {
    const hideCenter = this.editDataMode || (this.state === 'ready' && this.drawerOpen);
    document.getElementById('overlayStart').classList.toggle('hidden', hideCenter || this.state !== 'ready');
    document.getElementById('overlayPause').classList.toggle('hidden', this.editDataMode || this.state !== 'paused');
    document.getElementById('overlayGameOver').classList.toggle('hidden', this.editDataMode || this.state !== 'gameover');
    const tc = document.getElementById('touchControls');
    if (tc) tc.classList.toggle('hidden', this.state !== 'playing' || this.drawerOpen);

    if (this.state === 'gameover') {
      document.getElementById('goDist').textContent = `${Math.floor(this.distance)}m`;
      document.getElementById('goGifts').textContent = String(this.giftsCollected);
      document.getElementById('goScore').textContent = String(this.totalScore);
    }
  }

  updateEditButton() {
    const btn = document.getElementById('btnEditData');
    btn.classList.toggle('active', this.editDataMode);
    btn.innerHTML = this.editDataMode
      ? '✓<span class="btn-label"> Done</span>'
      : '✎<span class="btn-label"> Edit Points</span>';
    this.canvas.style.cursor = this.editDataMode ? 'crosshair' : 'pointer';
  }

  syncControlsFromParams() {
    const p = this.terrain.params;
    document.querySelectorAll('#kernelStrip .k-chip').forEach((chip) => {
      chip.classList.toggle('active', chip.dataset.kernel === p.kernel);
    });

    document.getElementById('sliderL').value = p.lengthscale;
    document.getElementById('valL').textContent = p.lengthscale.toFixed(2);
    document.getElementById('sliderSf').value = p.signalStd;
    document.getElementById('valSf').textContent = p.signalStd.toFixed(2);
    document.getElementById('sliderSn').value = p.noiseStd;
    document.getElementById('valSn').textContent = p.noiseStd.toFixed(2);

    const kMeta = KERNELS[p.kernel] || KERNELS.rbf;
    const extraWrap = document.getElementById('extraParamWrap');
    if (kMeta.extraParam) {
      extraWrap.classList.remove('hidden');
      const ep = kMeta.extraParam;
      document.getElementById('extraLabel').textContent = ep.label;
      const slider = document.getElementById('sliderExtra');
      slider.min = ep.min;
      slider.max = ep.max;
      slider.step = ep.step;
      slider.value = p[ep.key];
      document.getElementById('valExtra').textContent = Number(p[ep.key]).toFixed(2);
    } else {
      extraWrap.classList.add('hidden');
    }

    document.getElementById('sliderSpacing').value = this.terrain.dataSpacing;
    document.getElementById('valSpacing').textContent = this.terrain.dataSpacing.toFixed(1);
    this.updateHUD();
  }

  bindUI() {
    // Build one-click in-game kernel chips
    const strip = document.getElementById('kernelStrip');
    strip.innerHTML = '';
    KERNEL_IDS.forEach((id, idx) => {
      const k = KERNELS[id];
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'k-chip' + (id === this.terrain.params.kernel ? ' active' : '');
      btn.dataset.kernel = id;
      btn.title = `${k.name} (Key ${idx + 1}) — ${k.description}`;
      btn.textContent = k.shortName;
      btn.addEventListener('click', () => {
        btn.blur();
        this.selectKernel(id);
      });
      strip.appendChild(btn);
    });

    const refitNow = () => {
      this.terrain.refitFrom(this.camX - 3, this.camX + 34);
      this.onTerrainMutated();
    };

    document.getElementById('sliderL').addEventListener('input', (e) => {
      this.terrain.params.lengthscale = Number(e.target.value);
      document.getElementById('valL').textContent = this.terrain.params.lengthscale.toFixed(2);
      refitNow();
    });
    document.getElementById('sliderSf').addEventListener('input', (e) => {
      this.terrain.params.signalStd = Number(e.target.value);
      document.getElementById('valSf').textContent = this.terrain.params.signalStd.toFixed(2);
      refitNow();
    });
    document.getElementById('sliderSn').addEventListener('input', (e) => {
      this.terrain.params.noiseStd = Number(e.target.value);
      document.getElementById('valSn').textContent = this.terrain.params.noiseStd.toFixed(2);
      refitNow();
    });
    document.getElementById('sliderExtra').addEventListener('input', (e) => {
      const kMeta = KERNELS[this.terrain.params.kernel];
      if (!kMeta || !kMeta.extraParam) return;
      const val = Number(e.target.value);
      this.terrain.params[kMeta.extraParam.key] = val;
      document.getElementById('valExtra').textContent = val.toFixed(2);
      refitNow();
    });
    document.getElementById('sliderSpacing').addEventListener('input', (e) => {
      this.terrain.dataSpacing = Number(e.target.value);
      document.getElementById('valSpacing').textContent = this.terrain.dataSpacing.toFixed(1);
      this.terrain.redrawData(this.sleigh.x);
      this.onTerrainMutated();
    });

    // Dock & drawer buttons
    document.getElementById('btnToggleDrawer').addEventListener('click', (e) => {
      e.currentTarget.blur();
      this.setDrawerOpen(!this.drawerOpen);
    });
    document.getElementById('btnCloseDrawer').addEventListener('click', (e) => {
      e.currentTarget.blur();
      this.setDrawerOpen(false);
    });
    document.getElementById('btnStartTune').addEventListener('click', (e) => {
      e.currentTarget.blur();
      this.setDrawerOpen(true);
    });

    document.getElementById('btnRedrawData').addEventListener('click', (e) => {
      e.currentTarget.blur();
      this.terrain.redrawData(this.sleigh.x);
      this.onTerrainMutated();
      this.sfx.refit();
      this.showToast('🎲 Redrew new data points', '#38bdf8');
    });

    document.getElementById('btnResample').addEventListener('click', (e) => {
      e.currentTarget.blur();
      if (this.terrain.rideMode !== 'sample') this.setRideMode('sample');
      this.terrain.resamplePosterior(this.sleigh.x);
      this.onTerrainMutated();
      this.sfx.refit();
      this.showToast('✨ Sampled new posterior curve f(x)', '#a78bfa');
    });

    document.getElementById('btnAutoFit').addEventListener('click', (e) => {
      e.currentTarget.blur();
      this.terrain.autoFit(this.camX);
      this.syncControlsFromParams();
      this.onTerrainMutated();
      this.sfx.refit();
      this.showToast(`⚡ Auto-Fit LML: ${this.terrain.lml.toFixed(1)}`, '#34d399');
    });

    document.getElementById('btnStart').addEventListener('click', () => {
      this.setDrawerOpen(false);
      this.startRun();
    });
    document.getElementById('btnResume').addEventListener('click', () => this.togglePause());
    document.getElementById('btnRestartPause').addEventListener('click', () => this.resetRun(false));
    document.getElementById('btnRetry').addEventListener('click', () => this.resetRun(false));
    document.getElementById('btnRetryNewData').addEventListener('click', () => this.resetRun(true));

    document.getElementById('btnPause').addEventListener('click', (e) => {
      e.currentTarget.blur();
      if (this.state === 'ready') this.startRun();
      else this.togglePause();
    });

    document.getElementById('btnMute').addEventListener('click', (e) => {
      e.currentTarget.blur();
      this.sfx.muted = !this.sfx.muted;
      e.currentTarget.textContent = this.sfx.muted ? '🔇' : '🔊';
    });

    const fsBtn = document.getElementById('btnFullscreen');
    if (fsBtn) {
      if (!document.fullscreenEnabled && !document.webkitFullscreenEnabled) {
        fsBtn.classList.add('hidden');
      } else {
        fsBtn.addEventListener('click', (e) => {
          e.currentTarget.blur();
          this.toggleFullscreen();
        });
      }
    }

    // Mobile on-screen touch action buttons (Dive / Jump)
    const touchDuck = document.getElementById('btnTouchDuck');
    const touchJump = document.getElementById('btnTouchJump');
    if (touchDuck) {
      touchDuck.addEventListener('pointerdown', (e) => {
        e.preventDefault();
        e.stopPropagation();
        this.sleigh.ducking = true;
      });
      const releaseDuck = () => { this.sleigh.ducking = false; };
      touchDuck.addEventListener('pointerup', releaseDuck);
      touchDuck.addEventListener('pointercancel', releaseDuck);
      touchDuck.addEventListener('pointerleave', releaseDuck);
    }
    if (touchJump) {
      touchJump.addEventListener('pointerdown', (e) => {
        e.preventDefault();
        e.stopPropagation();
        this.triggerJump();
      });
    }

    document.addEventListener('fullscreenchange', () => {
      const fsBtn = document.getElementById('btnFullscreen');
      const isFs = Boolean(document.fullscreenElement);
      fsBtn.textContent = isFs ? '✕ Exit Full' : '⛶ Fullscreen';
      fsBtn.classList.toggle('active', isFs);
      this.resize();
    });

    document.getElementById('btnEditData').addEventListener('click', (e) => {
      e.currentTarget.blur();
      this.editDataMode = !this.editDataMode;
      if (this.editDataMode && this.state === 'playing') this.state = 'paused';
      this.updateOverlay();
      this.updateEditButton();
    });

    document.getElementById('modeMean').addEventListener('click', (e) => {
      e.currentTarget.blur();
      this.setRideMode('mean');
    });
    document.getElementById('modeSample').addEventListener('click', (e) => {
      e.currentTarget.blur();
      this.setRideMode('sample');
    });

    document.getElementById('chkBand').addEventListener('change', (e) => { this.showBand = e.target.checked; });
    document.getElementById('chkGhosts').addEventListener('change', (e) => { this.showGhosts = e.target.checked; });
    document.getElementById('chkData').addEventListener('change', (e) => { this.showData = e.target.checked; });

    window.addEventListener('resize', () => this.resize());
  }

  setRideMode(mode) {
    this.terrain.rideMode = mode;
    document.getElementById('modeMean').classList.toggle('active', mode === 'mean');
    document.getElementById('modeSample').classList.toggle('active', mode === 'sample');
    this.onTerrainMutated();
    this.showToast(mode === 'sample' ? 'Riding Posterior Sample f(x)' : 'Riding Posterior Mean μ(x)', '#38bdf8');
  }

  bindInputs() {
    window.addEventListener('keydown', (e) => {
      const tag = document.activeElement?.tagName;
      if (tag === 'INPUT' && e.code !== 'Space' && e.code !== 'Escape') {
        return;
      }
      if (e.code === 'Space' || e.code === 'ArrowUp' || e.code === 'KeyW') {
        if (tag === 'INPUT' || tag === 'BUTTON') document.activeElement.blur();
        e.preventDefault();
        this.triggerJump();
      } else if (e.code === 'ArrowDown' || e.code === 'KeyS') {
        e.preventDefault();
        this.sleigh.ducking = true;
      } else if (e.code === 'KeyP') {
        this.togglePause();
      } else if (e.code === 'Escape') {
        if (this.drawerOpen) this.setDrawerOpen(false);
        else this.togglePause();
      } else if (e.code === 'KeyR') {
        this.resetRun(false);
      } else if (e.code === 'KeyD') {
        this.terrain.redrawData(this.sleigh.x);
        this.onTerrainMutated();
        this.sfx.refit();
        this.showToast('🎲 Redrew new data points', '#38bdf8');
      } else if (e.code === 'KeyN') {
        if (this.terrain.rideMode !== 'sample') this.setRideMode('sample');
        this.terrain.resamplePosterior(this.sleigh.x);
        this.onTerrainMutated();
        this.sfx.refit();
        this.showToast('✨ Sampled new posterior curve f(x)', '#a78bfa');
      } else if (e.code === 'KeyA') {
        this.terrain.autoFit(this.camX);
        this.syncControlsFromParams();
        this.onTerrainMutated();
        this.sfx.refit();
        this.showToast(`⚡ Auto-Fit LML: ${this.terrain.lml.toFixed(1)}`, '#34d399');
      } else if (e.code === 'KeyH' || e.code === 'Tab') {
        e.preventDefault();
        this.setDrawerOpen(!this.drawerOpen);
      } else if (e.code === 'KeyE') {
        this.editDataMode = !this.editDataMode;
        if (this.editDataMode && this.state === 'playing') this.state = 'paused';
        this.updateOverlay();
        this.updateEditButton();
      } else if (e.code === 'KeyF') {
        this.toggleFullscreen();
      } else if (e.code === 'KeyM') {
        this.sfx.muted = !this.sfx.muted;
        document.getElementById('btnMute').textContent = this.sfx.muted ? '🔇' : '🔊';
      } else if (e.key >= '1' && e.key <= '6') {
        const idx = Number(e.key) - 1;
        if (KERNEL_IDS[idx]) this.selectKernel(KERNEL_IDS[idx]);
      }
    });

    window.addEventListener('keyup', (e) => {
      if (e.code === 'ArrowDown' || e.code === 'KeyS') {
        this.sleigh.ducking = false;
      }
    });

    this.canvas.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      if (this.editDataMode) {
        const rect = this.canvas.getBoundingClientRect();
        const worldPt = this.screenToWorld(e.clientX - rect.left, e.clientY - rect.top);
        this.terrain.addUserPoint(worldPt.x, worldPt.y, this.camX);
        this.onTerrainMutated();
        this.sfx.refit();
        return;
      }
      this.triggerJump();
    });
  }
}

window.addEventListener('DOMContentLoaded', () => {
  new SleighGame();
});
