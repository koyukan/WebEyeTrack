import { FaceLandmarker, FilesetResolver, FaceLandmarkerResult } from "@mediapipe/tasks-vision";
import { IDisposable } from './IDisposable';

/**
 * Which MediaPipe delegate to run the face landmarker on.
 * - 'GPU': WebGL. Fastest on most desktops and Android phones.
 * - 'CPU': WASM. Slower, but gives correct results on iOS Safari, where the
 *   GPU delegate is known to misbehave.
 * - 'auto': try GPU and fall back to CPU if it fails to start. The main-thread
 *   proxy turns 'auto' into 'CPU' on iPhone and iPad before it reaches here.
 */
export type FaceLandmarkerDelegate = 'auto' | 'GPU' | 'CPU';

export interface FaceLandmarkerOptions {
  /** Folder that holds MediaPipe's vision_wasm_internal.{js,wasm} files. */
  wasmPath?: string;
  /** URL of face_landmarker.task. */
  modelAssetPath?: string;
  delegate?: FaceLandmarkerDelegate;
}

// Keep this in step with the @mediapipe/tasks-vision version that is bundled
// into the worker. A JS/WASM mismatch can fail in odd ways, more so on phones.
export const MEDIAPIPE_VERSION = '0.10.35';
export const DEFAULT_WASM_PATH = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/wasm`;
export const DEFAULT_MODEL_ASSET_PATH = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

/**
 * Give MediaPipe its canvas ourselves. Left to itself, MediaPipe decides
 * whether OffscreenCanvas works by reading the user agent, and only trusts
 * Safari 17+ by its "Version/" token. Other iOS browsers (Chrome, Firefox,
 * Edge) are WebKit too but don't carry that token, so MediaPipe falls back to
 * document.createElement, which throws inside a Web Worker.
 */
function createCanvas(): OffscreenCanvas | undefined {
  if (typeof OffscreenCanvas !== 'undefined') {
    // MediaPipe needs WebGL for image input even with the CPU delegate.
    // Probe on a throwaway canvas so the real one is left unbound.
    const probe = new OffscreenCanvas(1, 1);
    if (!probe.getContext('webgl2') && !probe.getContext('webgl')) {
      throw new Error('This browser cannot run the face tracker: WebGL is not available in background threads.');
    }
    return new OffscreenCanvas(1, 1);
  }
  if (typeof document === 'undefined') {
    throw new Error(
      'This browser cannot run the face tracker in a background thread (no OffscreenCanvas). ' +
      'On iPhone and iPad, update to iOS 17 or later.'
    );
  }
  return undefined; // main thread: MediaPipe makes its own canvas
}

// References
// https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/web_js#video
export default class FaceLandmarkerClient implements IDisposable {
  private faceLandmarker: FaceLandmarker | null = null;
  private _disposed: boolean = false;
  private options: FaceLandmarkerOptions;

  /** The delegate that actually started ('GPU' or 'CPU'), once initialized. */
  public activeDelegate: 'GPU' | 'CPU' | null = null;

  constructor(options: FaceLandmarkerOptions = {}) {
    this.options = options;
  }

  async initialize() {
    const wasmPath = this.options.wasmPath ?? DEFAULT_WASM_PATH;
    const filesetResolver = await FilesetResolver.forVisionTasks(wasmPath);

    const requested = this.options.delegate ?? 'auto';
    const order: Array<'GPU' | 'CPU'> = requested === 'auto' ? ['GPU', 'CPU'] : [requested];

    let lastError: unknown = null;
    for (const delegate of order) {
      try {
        this.faceLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
          canvas: createCanvas(),
          baseOptions: {
            modelAssetPath: this.options.modelAssetPath ?? DEFAULT_MODEL_ASSET_PATH,
            delegate,
          },
          outputFaceBlendshapes: true,
          outputFacialTransformationMatrixes: true,
          runningMode: "IMAGE",
          numFaces: 1,
        });
        this.activeDelegate = delegate;
        console.log(`[FaceLandmarkerClient] Running on ${delegate}`);
        return;
      } catch (error) {
        console.warn(`[FaceLandmarkerClient] ${delegate} delegate failed to start`, error);
        lastError = error;
      }
    }
    throw lastError instanceof Error ? lastError : new Error('FaceLandmarker failed to start');
  }

  async processFrame(frame: ImageData): Promise<FaceLandmarkerResult | null> {
    if (!this.faceLandmarker) {
      console.error("FaceLandmarker is not loaded yet.");
      return null;
    }

    let result: FaceLandmarkerResult;
    result = await this.faceLandmarker.detect(frame);
    return result;
  }

  /**
   * Disposes the MediaPipe FaceLandmarker and releases resources.
   */
  dispose(): void {
    if (this._disposed) {
      return;
    }

    if (this.faceLandmarker) {
      // MediaPipe tasks have a close() method to release resources
      if ('close' in this.faceLandmarker && typeof this.faceLandmarker.close === 'function') {
        this.faceLandmarker.close();
      }
      this.faceLandmarker = null;
    }

    this._disposed = true;
  }

  /**
   * Returns true if dispose() has been called.
   */
  get isDisposed(): boolean {
    return this._disposed;
  }
}
