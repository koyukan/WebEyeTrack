// Same shapes as the @mediapipe/tasks-vision result types. Declared here so
// the published typings don't depend on MediaPipe.
export interface NormalizedLandmark {
  x: number;
  y: number;
  z: number;
  visibility: number;
}

export interface Matrix {
  rows: number;
  columns: number;
  data: number[];
}

export interface Category {
  score: number;
  index: number;
  categoryName: string;
  displayName: string;
}

export interface Classifications {
  categories: Category[];
  headIndex: number;
  headName: string;
}

// export type Point = [number, number];
export type Point = number[];

export enum TrackingStatus {
  FAILED = 0,
  SUCCESS = 1,
}

export interface GazeResult {

  // Inputs
  facialLandmarks: NormalizedLandmark[]; // [N, 5]
  faceRt: Matrix;
  faceBlendshapes: Classifications[]; // [N, 1]

  // Preprocessing
  eyePatch: ImageData; // [H, W, 3] - RGB image of the eye region
  headVector: Array<number>; // [3,] - Head vector in camera coordinates
  faceOrigin3D: Array<number>; // X, Y, Z

  // Face Reconstruction
  // metricFace: Matrix;
  metric_transform: Matrix; // [4, 4]

  // Gaze state (blinking)
  gazeState: 'open' | 'closed';

  // PoG (normalized screen coordinates)
  normPog: Array<number>; // [2,] - Normalized screen coordinates

  // Meta data
  durations: Record<string, number>; // seconds
  timestamp: number; // milliseconds
}

/**
 * Report containing memory usage statistics and leak detection information.
 * Kept for compatibility: the MemoryMonitor that produced it was removed in 2.0.0.
 */
export interface MemoryReport {
  /** Number of tensors leaked since baseline */
  tensorLeak: number;
  /** Bytes leaked since baseline */
  byteLeak: number;
  /** Whether memory tracking is reliable (false if TensorFlow.js couldn't track all allocations) */
  unreliable: boolean;
  /** Current total tensor count */
  currentTensors: number;
  /** Current total bytes allocated */
  currentBytes: number;
  /** Baseline tensor count (if captured) */
  baselineTensors: number | null;
  /** Baseline bytes (if captured) */
  baselineBytes: number | null;
}