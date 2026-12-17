import * as tf from '@tensorflow/tfjs';
import WebEyeTrack from './WebEyeTrack';

let tracker: WebEyeTrack;

const ctx: Worker = self as any;
let status: 'idle' | 'inference' | 'calib' = 'idle';
let lastTimestamp: number | null = null;
let frameErrorReported = false;

self.onmessage = async (e) => {
  const { type, payload } = e.data;

  switch (type) {
    case 'init':
      try {
        const progress = (message: string) => self.postMessage({ type: 'progress', message });

        // Use a single TF.js backend, chosen up front, so a second one never
        // gets created alongside it.
        const wanted: string = payload?.tfBackend ?? 'webgl';
        let backendOk = false;
        try { backendOk = await tf.setBackend(wanted); } catch { backendOk = false; }
        if (!backendOk && wanted !== 'cpu') {
          progress(`TF.js ${wanted} backend unavailable here; using cpu`);
          await tf.setBackend('cpu');
        }
        await tf.ready();
        if (payload?.lowMemory && tf.getBackend() === 'webgl') {
          // Free GPU textures as soon as they are released instead of pooling them.
          tf.env().set('WEBGL_DELETE_TEXTURE_THRESHOLD', 0);
        }
        progress(`TF.js backend: ${tf.getBackend()}${payload?.lowMemory ? ' (low-memory mode)' : ''}`);

        tracker = new WebEyeTrack(5, 60, payload?.maxCalibPoints, undefined, payload?.faceLandmarker);
        tracker.onProgress = progress;
        if (payload?.lowMemory) tracker.warmupIterations = 1;
        await tracker.initialize(payload?.modelPath);
        self.postMessage({
          type: 'ready',
          info: {
            faceLandmarkerDelegate: tracker.faceLandmarkerDelegate,
            tfBackend: tf.getBackend(),
          }
        });
        status = 'idle';
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        self.postMessage({ type: 'error', stage: 'init', error: message });
      }
      break;

    case 'step':
      if (status === 'idle') {

        status = 'inference';
        self.postMessage({ type: 'statusUpdate', status: status});

        try {
          const result = await tracker.step(payload.frame as ImageData, payload.timestamp);
          lastTimestamp = payload.timestamp;
          self.postMessage({ type: 'stepResult', result });
        } catch (error) {
          // Report the first failure; without this the worker stayed busy forever
          // and the page waited silently.
          if (!frameErrorReported) {
            frameErrorReported = true;
            const message = error instanceof Error ? error.message : String(error);
            self.postMessage({ type: 'error', stage: 'frame', error: message });
          }
        }

        status = 'idle';
        self.postMessage({ type: 'statusUpdate', status: status});
      }
      break;

    case 'click':
      // Handle click event for re-calibration
      status = 'calib';
      self.postMessage({ type: 'statusUpdate', status: status});

      tracker.handleClick(payload.x, payload.y);

      status = 'idle';
      self.postMessage({ type: 'statusUpdate', status: status});
      break;

    case 'adapt':
      // Handle manual calibration adaptation
      status = 'calib';
      self.postMessage({ type: 'statusUpdate', status: status});

      try {
        tracker.adapt(
          payload.eyePatches,
          payload.headVectors,
          payload.faceOrigins3D,
          payload.normPogs,
          payload.stepsInner,
          payload.innerLR,
          payload.ptType
        );
        self.postMessage({ type: 'adaptComplete', success: true });
      } catch (error) {
        const errorMessage = error instanceof Error ? error.message : 'Adaptation failed';
        self.postMessage({ type: 'adaptComplete', success: false, error: errorMessage });
      }

      status = 'idle';
      self.postMessage({ type: 'statusUpdate', status: status});
      break;

    case 'clearCalibration':
      // Clear calibration buffer for re-calibration
      if (tracker) {
        tracker.clearCalibrationBuffer();
      }
      break;

    case 'clearClickstream':
      // Clear clickstream buffer while preserving calibration
      if (tracker) {
        tracker.clearClickstreamPoints();
      }
      break;

    case 'resetAllBuffers':
      // Reset both calibration and clickstream buffers
      if (tracker) {
        tracker.resetAllBuffers();
      }
      break;

    case 'dispose':
      // Clean up tracker resources before worker termination
      if (tracker) {
        tracker.dispose();
      }
      break;

    default:
      console.warn(`[WebEyeTrackWorker] Unknown message type: ${type}`);
      break;
  }
};

export {}; // for TS module mode
