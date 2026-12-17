// One Euro filter (Casiez, Roussel and Vogel, CHI 2012): smooths heavily
// while the gaze point is still and less while it moves, so the dot is steady
// without lagging behind real eye movements.

class LowPass {
  private y: number | null = null;
  filter(x: number, alpha: number): number {
    this.y = this.y === null ? x : alpha * x + (1 - alpha) * this.y;
    return this.y;
  }
  last(): number | null { return this.y; }
  reset() { this.y = null; }
}

function alpha(cutoffHz: number, dtSec: number): number {
  const tau = 1 / (2 * Math.PI * cutoffHz);
  return 1 / (1 + tau / dtSec);
}

class OneEuro1D {
  private x = new LowPass();
  private dx = new LowPass();
  private minCutoff: number;
  private beta: number;
  private dCutoff: number;
  constructor(minCutoff: number, beta: number, dCutoff = 1) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
  }

  filter(value: number, dtSec: number): number {
    const prev = this.x.last();
    const rawDx = prev === null ? 0 : (value - prev) / dtSec;
    const edx = this.dx.filter(rawDx, alpha(this.dCutoff, dtSec));
    const cutoff = this.minCutoff + this.beta * Math.abs(edx);
    return this.x.filter(value, alpha(cutoff, dtSec));
  }

  reset() { this.x.reset(); this.dx.reset(); }
}

/** Smooths a 2D gaze point given in normalized screen units (-0.5 to 0.5). */
export class GazeSmoother {
  private fx: OneEuro1D;
  private fy: OneEuro1D;
  private lastMs: number | null = null;

  // minCutoff in Hz: lower is steadier. beta: how fast it loosens with speed.
  constructor(minCutoff = 0.6, beta = 4) {
    this.fx = new OneEuro1D(minCutoff, beta);
    this.fy = new OneEuro1D(minCutoff, beta);
  }

  filter(x: number, y: number, nowMs: number): [number, number] {
    // After a gap (face lost, app paused) start fresh instead of gliding over.
    const dt = this.lastMs === null ? 1 / 30 : (nowMs - this.lastMs) / 1000;
    if (this.lastMs !== null && dt > 0.5) this.reset();
    this.lastMs = nowMs;
    const step = Math.min(Math.max(dt, 1 / 120), 0.5);
    return [this.fx.filter(x, step), this.fy.filter(y, step)];
  }

  reset() {
    this.fx.reset();
    this.fy.reset();
    this.lastMs = null;
  }
}
