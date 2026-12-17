// Test hooks, switched on only by URL parameters. They let the app be tested
// end to end in a browser with no camera:
//   ?testcam=1          feed a recorded face clip in place of the camera
//   ?ua=crios|fxios|safari  run the worker with an iPhone browser's user agent
//   ?delegate=CPU|GPU   force MediaPipe's delegate (handled in App)

const params = new URLSearchParams(location.search);

export const testUa = params.get('ua');

export function workerUrlFor(origin: string): string {
  return testUa
    ? `${origin}/test/ua-worker.js?ua=${encodeURIComponent(testUa)}`
    : `${origin}/webeyetrack.worker.js`;
}

/** Replace getUserMedia with a stream drawn from /test/face.mp4. */
export function installTestCamera(): boolean {
  if (params.get('testcam') !== '1') return false;
  if (!navigator.mediaDevices) {
    Object.defineProperty(navigator, 'mediaDevices', { value: {}, configurable: true });
  }
  navigator.mediaDevices.getUserMedia = async () => {
    const video = document.createElement('video');
    video.src = '/test/face.mp4';
    video.muted = true;
    video.loop = true;
    video.playsInline = true;
    await video.play();
    const canvas = document.createElement('canvas');
    canvas.width = 640;
    canvas.height = 480;
    const ctx = canvas.getContext('2d')!;
    const draw = () => {
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      requestAnimationFrame(draw);
    };
    draw();
    return canvas.captureStream(30);
  };
  return true;
}

// ---- On-screen log, on in any test mode --------------------------------

export const testLogEnabled = params.get('testcam') === '1' || !!testUa || params.get('testlog') === '1';
const lines: string[] = [];
const listeners = new Set<(l: string[]) => void>();

export function testLog(text: string) {
  const t = (performance.now() / 1000).toFixed(1);
  lines.push(`${t}s ${text}`);
  if (lines.length > 60) lines.shift();
  listeners.forEach(f => f(lines.slice()));
}

export function onTestLog(f: (l: string[]) => void): () => void {
  listeners.add(f);
  f(lines.slice());
  return () => { listeners.delete(f); };
}

if (testLogEnabled) {
  for (const level of ['warn', 'error'] as const) {
    const orig = console[level].bind(console);
    console[level] = (...args: unknown[]) => {
      orig(...args);
      testLog(`[page ${level}] ${args.map(a => a instanceof Error ? a.message : String(a)).join(' ').slice(0, 300)}`);
    };
  }
  window.addEventListener('error', e => testLog(`[page error] ${e.message}`));
  window.addEventListener('unhandledrejection', e => testLog(`[page rejection] ${String((e.reason as Error)?.message ?? e.reason)}`));
  // Listen to every worker the app creates, for the worker's mirrored log
  const NativeWorker = window.Worker;
  window.Worker = class extends NativeWorker {
    constructor(url: string | URL, opts?: WorkerOptions) {
      super(url, opts);
      testLog(`worker created: ${String(url).replace(location.origin, '')}`);
      this.addEventListener('message', (e: MessageEvent) => {
        const d = e.data;
        if (d?.type === 'testlog') { testLog(`[worker ${d.level}] ${d.text}`); e.stopImmediatePropagation(); }
        else if (d?.type && d.type !== 'stepResult' && d.type !== 'statusUpdate') testLog(`worker -> ${d.type}`);
      });
      this.addEventListener('error', (e: ErrorEvent) => testLog(`[worker load error] ${e.message}`));
    }
  } as typeof Worker;
}
