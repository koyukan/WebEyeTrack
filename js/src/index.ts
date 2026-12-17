// Main-thread API. The model runs in webeyetrack.worker.js, so this entry
// must not import TensorFlow.js, MediaPipe or ml-matrix.
import WebEyeTrackProxy from './WebEyeTrackProxy'
import { GazeResult, MemoryReport } from './types'
import WebcamClient from './WebcamClient'
import { IDisposable, DisposableResource } from './IDisposable'
import { WorkerConfig } from './WorkerFactory'

export {
    WebEyeTrackProxy,
    WebcamClient,
    GazeResult,
    IDisposable,
    DisposableResource,
    MemoryReport,
    WorkerConfig
}
