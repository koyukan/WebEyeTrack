import type { GazeResult } from 'webeyetrack';

/** A calibration target in normalized screen coordinates, [-0.5, 0.5]. */
export type Target = [number, number];

export interface CalibrationSample {
  eyePatch: ImageData;
  headVector: number[];
  faceOrigin3D: number[];
  target: Target;
}

/** Calibration stored for one screen shape (size plus orientation). */
export interface CalibrationProfile {
  key: string;
  samples: CalibrationSample[];
  createdAt: number;
}

export interface Viewport {
  width: number;
  height: number;
}

/**
 * The area the gaze dot is drawn in. Pinch-zoom is turned off in index.html,
 * so the visual viewport matches the layout viewport, but the visual viewport
 * is the right one when a phone's browser bars come and go.
 */
export function getViewport(): Viewport {
  const vv = window.visualViewport;
  return {
    width: vv?.width ?? window.innerWidth,
    height: vv?.height ?? window.innerHeight,
  };
}

export function getOrientation(): 'portrait' | 'landscape' {
  const { width, height } = getViewport();
  return width >= height ? 'landscape' : 'portrait';
}

/**
 * Key for one calibration profile. Device screen size (which does not change
 * as browser bars show or hide) plus the current orientation.
 */
export function getProfileKey(): string {
  const a = Math.round(Math.min(screen.width, screen.height));
  const b = Math.round(Math.max(screen.width, screen.height));
  return `${a}x${b}-${getOrientation()}`;
}

/** Phones and small tablets get 5 points; bigger screens get 9. */
export function isSmallScreen(): boolean {
  return Math.min(screen.width, screen.height) < 600;
}

export function getTargets(): Target[] {
  const e = 0.4; // 10% in from each edge
  if (isSmallScreen()) {
    return [[0, 0], [-e, -e], [e, -e], [e, e], [-e, e]];
  }
  const t: Target[] = [];
  for (const y of [-e, 0, e]) for (const x of [-e, 0, e]) t.push([x, y]);
  // Start in the middle, then go around
  return [t[4], t[0], t[1], t[2], t[5], t[8], t[7], t[6], t[3]];
}

export function targetToPixels(target: Target, vp: Viewport): { x: number; y: number } {
  return { x: (target[0] + 0.5) * vp.width, y: (target[1] + 0.5) * vp.height };
}

export function hasFace(r: GazeResult): boolean {
  return r.facialLandmarks.length > 0;
}

/**
 * From the gaze results gathered while the user looked at one dot, keep the
 * one whose prediction is closest to the mean prediction. Same filter as the
 * Python demo and the desktop demo app.
 */
export function pickSample(results: GazeResult[], target: Target): CalibrationSample | null {
  const usable = results.filter(r => hasFace(r) && r.gazeState === 'open');
  if (usable.length < 3) return null;
  const mx = usable.reduce((s, r) => s + r.normPog[0], 0) / usable.length;
  const my = usable.reduce((s, r) => s + r.normPog[1], 0) / usable.length;
  let best = usable[0];
  let bestD = Infinity;
  for (const r of usable) {
    const d = Math.hypot(r.normPog[0] - mx, r.normPog[1] - my);
    if (d < bestD) { bestD = d; best = r; }
  }
  return {
    eyePatch: best.eyePatch,
    headVector: best.headVector,
    faceOrigin3D: best.faceOrigin3D,
    target,
  };
}
