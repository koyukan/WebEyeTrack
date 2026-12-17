import { IDisposable } from './IDisposable';

export default class WebcamClient implements IDisposable {
    private videoElement: HTMLVideoElement;
    private stream?: MediaStream;
    /** When set, frames are only captured while this returns true. */
    public frameFilter?: () => boolean;
    private frameCallback?: (frame: ImageData, timestamp: number) => Promise<void>;
    private animationFrameId: number | null = null;
    private loadedDataHandler: (() => void) | null = null;
    private _disposed: boolean = false;
    private cachedCanvas: HTMLCanvasElement | null = null;
    private cachedContext: CanvasRenderingContext2D | null = null;

    constructor(videoElementId: string) {
        const videoElement = document.getElementById(videoElementId) as HTMLVideoElement;
        if (!videoElement) {
            throw new Error(`Video element with id '${videoElementId}' not found`);
        }
        this.videoElement = videoElement;
    }

    async startWebcam(frameCallback?: (frame: ImageData, timestamp: number) => Promise<void>): Promise<void> {
        try {
            const constraints: MediaStreamConstraints = {
                video: {
                    // width: { ideal: 1280 },
                    // height: { ideal: 720 },
                    width: { ideal: 640 },
                    height: { ideal: 480 },
                    facingMode: "user"
                },
                audio: false
            };

            if (!navigator.mediaDevices?.getUserMedia) {
                throw new Error('Camera access is not available. The page must be served over HTTPS.');
            }

            // Request webcam access
            this.stream = await navigator.mediaDevices.getUserMedia(constraints);

            // iOS Safari only plays camera video inline when it is muted and
            // marked playsinline; otherwise frames never arrive.
            this.videoElement.muted = true;
            this.videoElement.playsInline = true;
            this.videoElement.setAttribute('playsinline', '');
            this.videoElement.srcObject = this.stream;

            // Set the callback if provided
            if (frameCallback) {
                this.frameCallback = frameCallback;
            }

            // Start video playback
            this.videoElement.onloadedmetadata = () => {
                this.videoElement.play().catch((err) => {
                    console.error('Video playback failed:', err);
                });
            };

            // Store handler reference for cleanup
            this.loadedDataHandler = () => {
                this._processFrames();
            };
            this.videoElement.addEventListener('loadeddata', this.loadedDataHandler);

        } catch (error) {
            console.error("Error accessing the webcam:", error);
            throw error;
        }
    }

    stopWebcam(): void {
        // Cancel pending animation frame
        if (this.animationFrameId !== null) {
            cancelAnimationFrame(this.animationFrameId);
            this.animationFrameId = null;
        }

        // Remove event listener
        if (this.loadedDataHandler) {
            this.videoElement.removeEventListener('loadeddata', this.loadedDataHandler);
            this.loadedDataHandler = null;
        }

        // Stop media stream
        if (this.stream) {
            this.stream.getTracks().forEach(track => track.stop());
            this.videoElement.srcObject = null;
            this.stream = undefined;
        }
    }

    private _processFrames(): void {
        const process = async () => {
            if (!this.videoElement || this.videoElement.paused || this.videoElement.ended) {
                this.animationFrameId = null;
                return;
            }

            // Skip the copy when nobody needs this frame (e.g. models still
            // loading, or the worker is busy): a 640x480 copy per frame is
            // 1.2 MB of garbage that memory-tight phones can't afford.
            if (this.frameCallback && (!this.frameFilter || this.frameFilter())) {
                // Convert the current video frame to ImageData using cached canvas
                const imageData = this.convertVideoFrameToImageData(this.videoElement);
                await this.frameCallback(imageData, this.videoElement.currentTime);
            }

            // Request the next frame and store the ID
            this.animationFrameId = requestAnimationFrame(process);
        };

        this.animationFrameId = requestAnimationFrame(process);
    }

    /**
     * Converts video frame to ImageData using a cached canvas for performance.
     * Canvas is created once and reused across all frames unless video dimensions change.
     */
    private convertVideoFrameToImageData(frame: HTMLVideoElement): ImageData {
        const width = frame.videoWidth;
        const height = frame.videoHeight;

        // Handle invalid dimensions (video not ready)
        if (width === 0 || height === 0) {
            throw new Error('Video frame has invalid dimensions. Video may not be ready.');
        }

        // Create canvas only once or when dimensions change
        if (!this.cachedCanvas ||
            this.cachedCanvas.width !== width ||
            this.cachedCanvas.height !== height) {

            this.cachedCanvas = document.createElement('canvas');
            this.cachedCanvas.width = width;
            this.cachedCanvas.height = height;

            // willReadFrequently hint optimizes for repeated getImageData() calls
            this.cachedContext = this.cachedCanvas.getContext('2d', {
                willReadFrequently: true
            })!;
        }

        // Reuse existing canvas and context
        this.cachedContext!.drawImage(frame, 0, 0);
        return this.cachedContext!.getImageData(0, 0, width, height);
    }

    /**
     * Disposes all resources including media streams and event listeners.
     */
    dispose(): void {
        if (this._disposed) {
            return;
        }

        this.stopWebcam();
        this.frameCallback = undefined;

        // Clean up cached canvas resources
        this.cachedCanvas = null;
        this.cachedContext = null;

        this._disposed = true;
    }

    /**
     * Returns true if dispose() has been called.
     */
    get isDisposed(): boolean {
        return this._disposed;
    }
}