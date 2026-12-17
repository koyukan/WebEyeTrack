import { useCallback, useEffect, useRef, useState } from 'react';
import {
  WebcamClient,
  WebEyeTrackProxy,
  type GazeResult,
  type WebEyeTrackReadyInfo,
  type FaceLandmarkerDelegate,
  isIOSDevice,
} from 'webeyetrack';
import {
  type CalibrationProfile,
  type CalibrationSample,
  type Target,
  getProfileKey,
  getTargets,
  getViewport,
  hasFace,
  isSmallScreen,
  pickSample,
  targetToPixels,
} from './calibration';
import { installTestCamera, testMode, testUa, workerUrlFor } from './testMode';
import { currentLogText, formatLog, log, onLog, previousLog } from './log';
import { GazeSmoother } from './smoothing';

const testCamera = installTestCamera();

type Stage =
  | 'intro'
  | 'loading'
  | 'facecheck'
  | 'calibrate'
  | 'adapting'
  | 'tracking'
  | 'needsCalib'
  | 'check'
  | 'error';

/** 'uncalibrated' uses the pretrained model as is; 'calibrated' after a fit. */
type Mode = 'calibrated' | 'uncalibrated';

interface Stats {
  fps: number;
  stepMs: number;
  face: boolean;
}

const SETTLE_MS = 250;   // ignore frames right after a tap
const COLLECT_MS = 1000; // then gather this long per dot

function delegateFromUrl(): FaceLandmarkerDelegate {
  const v = new URLSearchParams(location.search).get('delegate')?.toUpperCase();
  return v === 'GPU' || v === 'CPU' ? v : 'auto';
}

function wait(ms: number) {
  return new Promise(r => setTimeout(r, ms));
}

export default function App() {
  const [stage, setStage] = useState<Stage>('intro');
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<WebEyeTrackReadyInfo | null>(null);
  const [stats, setStats] = useState<Stats>({ fps: 0, stepMs: 0, face: false });
  const [faceSteady, setFaceSteady] = useState(false);
  const [pointIndex, setPointIndex] = useState(0);
  const [collecting, setCollecting] = useState(false);
  const [calibMessage, setCalibMessage] = useState<string | null>(null);
  const [checkTarget, setCheckTarget] = useState<Target | null>(null);
  const [lastError, setLastError] = useState<{ px: number; pct: number } | null>(null);
  const [profileKey, setProfileKey] = useState(getProfileKey());
  const [profileKeys, setProfileKeys] = useState<string[]>([]);
  const [showDebug, setShowDebug] = useState(false);
  const [mode, setModeState] = useState<Mode | null>(null);
  const [, setViewportTick] = useState(0);
  const [logLines, setLogLines] = useState<string[]>([]);
  const [showLog, setShowLog] = useState(testMode);
  const [logTab, setLogTab] = useState<'now' | 'last'>('now');
  const [copied, setCopied] = useState(false);
  const [progress, setProgress] = useState<string | null>(null);
  useEffect(() => onLog(setLogLines), []);

  const proxyRef = useRef<WebEyeTrackProxy | null>(null);
  const webcamRef = useRef<WebcamClient | null>(null);
  const stageRef = useRef<Stage>('intro');
  const latestRef = useRef<GazeResult | null>(null);
  const bufferRef = useRef<GazeResult[] | null>(null);
  const samplesRef = useRef<CalibrationSample[]>([]);
  const targetsRef = useRef<Target[]>(getTargets());
  const profilesRef = useRef<Map<string, CalibrationProfile>>(new Map());
  const profileKeyRef = useRef(profileKey);
  const dotRef = useRef<HTMLDivElement | null>(null);
  const frameCountRef = useRef(0);
  const stepMsRef = useRef(0);
  const faceSinceRef = useRef<number | null>(null);
  const modeRef = useRef<Mode | null>(null);
  const wantCalibrationRef = useRef(true);
  const smootherRef = useRef(new GazeSmoother());
  const gridRef = useRef<HTMLDivElement | null>(null);
  const gridCellRef = useRef(-1);

  const enterUncalibratedRef = useRef<() => void>(() => {});

  const setMode = useCallback((m: Mode | null) => {
    if (modeRef.current !== m) log(`Mode: ${m ?? 'none'}`);
    modeRef.current = m;
    setModeState(m);
  }, []);

  const go = useCallback((s: Stage) => {
    if (stageRef.current !== s) log(`Screen: ${s}`);
    stageRef.current = s;
    setStage(s);
  }, []);

  // ---- Gaze results -------------------------------------------------------

  const onGaze = useCallback((r: GazeResult) => {
    latestRef.current = r;
    frameCountRef.current += 1;
    stepMsRef.current = r.durations?.total ?? 0;
    if (bufferRef.current) bufferRef.current.push(r);

    if (stageRef.current === 'loading') {
      if (wantCalibrationRef.current) go('facecheck');
      else enterUncalibratedRef.current();
    }

    const now = performance.now();
    if (hasFace(r) && r.gazeState === 'open') {
      if (faceSinceRef.current === null) faceSinceRef.current = now;
    } else {
      faceSinceRef.current = null;
    }

    // Move the gaze dot directly, without a React render per frame
    const dot = dotRef.current;
    const open = hasFace(r) && r.gazeState === 'open';
    const show = (stageRef.current === 'tracking' || stageRef.current === 'check') && open;
    let cell = -1;
    if (show) {
      const [sx, sy] = smootherRef.current.filter(r.normPog[0], r.normPog[1], now);
      const vp = getViewport();
      const x = Math.min(Math.max((sx + 0.5) * vp.width, 0), vp.width);
      const y = Math.min(Math.max((sy + 0.5) * vp.height, 0), vp.height);
      if (dot) {
        dot.style.transform = `translate(${x}px, ${y}px)`;
        dot.style.opacity = '1';
      }
      const col = Math.min(2, Math.floor((x / vp.width) * 3));
      const row = Math.min(2, Math.floor((y / vp.height) * 3));
      cell = row * 3 + col;
    } else {
      if (!open) smootherRef.current.reset();
      if (dot) dot.style.opacity = '0';
    }
    // Highlight the 3x3 region being looked at (shown in uncalibrated mode)
    if (cell !== gridCellRef.current && gridRef.current) {
      const cells = gridRef.current.children;
      if (gridCellRef.current >= 0) cells[gridCellRef.current]?.classList.remove('on');
      if (cell >= 0) cells[cell]?.classList.add('on');
      gridCellRef.current = cell;
    }
  }, [go]);

  // Twice a second, publish frame rate and face status to the UI
  useEffect(() => {
    const id = setInterval(() => {
      const r = latestRef.current;
      const face = !!r && hasFace(r) && r.gazeState === 'open';
      setStats({ fps: frameCountRef.current * 2, stepMs: stepMsRef.current, face });
      frameCountRef.current = 0;
      const since = faceSinceRef.current;
      setFaceSteady(since !== null && performance.now() - since > 800);
    }, 500);
    return () => clearInterval(id);
  }, []);

  // ---- Start and stop -----------------------------------------------------

  const stop = useCallback(() => {
    proxyRef.current?.dispose();
    webcamRef.current?.dispose();
    proxyRef.current = null;
    webcamRef.current = null;
    latestRef.current = null;
    bufferRef.current = null;
  }, []);

  useEffect(() => stop, [stop]);

  const start = useCallback((wantCalibration: boolean) => {
    wantCalibrationRef.current = wantCalibration;
    log(`Start chosen: ${wantCalibration ? 'calibrate' : 'use without calibrating'}`);
    setError(null);
    setProgress(null);
    go('loading');
    try {
      const webcam = new WebcamClient('webcam');
      const origin = location.origin;
      const proxy = new WebEyeTrackProxy(webcam, {
        workerUrl: workerUrlFor(origin),
        modelPath: `${origin}/web/model.json`,
        faceLandmarker: { wasmPath: `${origin}/mediapipe`, delegate: delegateFromUrl() },
        clickCalibration: false,
        maxCalibPoints: 9,
        // Camera first, so the preview and permission prompt show at once;
        // then the models, one at a time, in low-memory mode on phones.
        cameraFirst: true,
        lowMemory: isIOSDevice() || isSmallScreen(),
      });
      log(`Starting: ${isIOSDevice() ? 'iPhone/iPad' : 'other device'}, low-memory ${isIOSDevice() || isSmallScreen() ? 'on' : 'off'}`);
      proxy.onGazeResults = onGaze;
      proxy.onProgress = (m) => { log(m); setProgress(m); };
      proxy.onReady = (i) => {
        log(`Eye tracker ready: face model ${i.faceLandmarkerDelegate}, TF.js ${i.tfBackend}`);
        setInfo(i);
      };
      proxy.onError = (err, where) => {
        log(`[error ${where}] ${err.message}`);
        const msg = where === 'camera'
          ? `Camera did not start: ${err.message}. Allow camera access for this site and try again.`
          : where === 'frame'
            ? `Eye tracker stopped while reading the camera: ${err.message}`
            : `Eye tracker did not start (${where}): ${err.message}`;
        setError(msg);
        go('error');
      };
      webcamRef.current = webcam;
      proxyRef.current = proxy;
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      go('error');
    }
  }, [go, onGaze]);

  const restart = useCallback(() => {
    stop();
    profilesRef.current.clear();
    setProfileKeys([]);
    setInfo(null);
    setMode(null);
    go('intro');
  }, [go, setMode, stop]);

  // ---- Calibration --------------------------------------------------------

  const beginCalibration = useCallback(() => {
    targetsRef.current = getTargets();
    samplesRef.current = [];
    setPointIndex(0);
    setCalibMessage(null);
    setCollecting(false);
    go('calibrate');
  }, [go]);

  const applyProfile = useCallback(async (profile: CalibrationProfile) => {
    const proxy = proxyRef.current;
    if (!proxy) return;
    const s = profile.samples;
    proxy.resetAllBuffers();
    await proxy.adapt(
      s.map(x => x.eyePatch),
      s.map(x => x.headVector),
      s.map(x => x.faceOrigin3D),
      s.map(x => [x.target[0], x.target[1]]),
      10,
      1e-4,
      'calib',
    );
  }, []);

  const collect = useCallback(async (): Promise<GazeResult[]> => {
    await wait(SETTLE_MS);
    bufferRef.current = [];
    await wait(COLLECT_MS);
    const got = bufferRef.current ?? [];
    bufferRef.current = null;
    return got;
  }, []);

  const onDotTap = useCallback(async () => {
    if (collecting || stageRef.current !== 'calibrate') return;
    const target = targetsRef.current[pointIndex];
    setCollecting(true);
    setCalibMessage(null);
    const results = await collect();
    if (stageRef.current !== 'calibrate') return; // rotated or stopped meanwhile
    setCollecting(false);
    const sample = pickSample(results, target);
    if (!sample) {
      setCalibMessage("I couldn't see your eyes clearly. Look at the dot and tap it again.");
      return;
    }
    samplesRef.current.push(sample);
    const next = pointIndex + 1;
    if (next < targetsRef.current.length) {
      setPointIndex(next);
      return;
    }
    go('adapting');
    const profile: CalibrationProfile = {
      key: profileKeyRef.current,
      samples: samplesRef.current.slice(),
      createdAt: Date.now(),
    };
    try {
      const t = performance.now();
      log(`Calibrating with ${profile.samples.length} points`);
      await applyProfile(profile);
      log(`Calibration done in ${Math.round(performance.now() - t)} ms`);
      profilesRef.current.set(profile.key, profile);
      setProfileKeys([...profilesRef.current.keys()]);
      setLastError(null);
      setMode('calibrated');
      smootherRef.current.reset();
      go('tracking');
    } catch (e) {
      log(`[error calibration] ${e instanceof Error ? e.message : String(e)}`);
      setError(`Calibration failed: ${e instanceof Error ? e.message : String(e)}`);
      go('error');
    }
  }, [applyProfile, collect, collecting, go, pointIndex, setMode]);

  // ---- Uncalibrated mode and switching ----------------------------------

  const enterUncalibrated = useCallback(() => {
    // Back to the pretrained weights, with no calibration points
    proxyRef.current?.resetAllBuffers();
    smootherRef.current.reset();
    setLastError(null);
    setCalibMessage(null);
    setMode('uncalibrated');
    go('tracking');
  }, [go, setMode]);
  enterUncalibratedRef.current = enterUncalibrated;

  const useSavedCalibration = useCallback(async () => {
    const saved = profilesRef.current.get(profileKeyRef.current);
    if (!saved) return;
    go('adapting');
    try {
      await applyProfile(saved);
      setMode('calibrated');
      smootherRef.current.reset();
      setLastError(null);
      go('tracking');
    } catch (e) {
      setError(`Calibration failed: ${e instanceof Error ? e.message : String(e)}`);
      go('error');
    }
  }, [applyProfile, go, setMode]);

  const cancelCalibration = useCallback(() => {
    setCollecting(false);
    bufferRef.current = null;
    setCalibMessage(null);
    go(modeRef.current ? 'tracking' : 'facecheck');
  }, [go]);

  // ---- Accuracy check -----------------------------------------------------

  const beginCheck = useCallback(() => {
    const r = () => (Math.random() - 0.5) * 0.7;
    setCheckTarget([r(), r()]);
    setCollecting(false);
    go('check');
  }, [go]);

  const onCheckTap = useCallback(async () => {
    if (collecting || !checkTarget) return;
    setCollecting(true);
    const results = (await collect()).filter(r => hasFace(r) && r.gazeState === 'open');
    setCollecting(false);
    if (stageRef.current !== 'check') return;
    if (results.length < 3) {
      setCalibMessage("I couldn't see your eyes clearly, so there's no result. Try again.");
      go('tracking');
      return;
    }
    const vp = getViewport();
    const t = targetToPixels(checkTarget, vp);
    const px = results.reduce((s, r) => {
      const p = targetToPixels([r.normPog[0], r.normPog[1]], vp);
      return s + Math.hypot(p.x - t.x, p.y - t.y);
    }, 0) / results.length;
    setLastError({ px: Math.round(px), pct: Math.round((100 * px) / Math.hypot(vp.width, vp.height)) });
    setCalibMessage(null);
    go('tracking');
  }, [checkTarget, collect, collecting, go]);

  // ---- Rotation and resizing ---------------------------------------------

  useEffect(() => {
    let timer: number | undefined;
    const onResize = () => {
      window.clearTimeout(timer);
      timer = window.setTimeout(() => {
        setViewportTick(t => t + 1);
        const key = getProfileKey();
        if (key === profileKeyRef.current) return;
        profileKeyRef.current = key;
        setProfileKey(key);
        const s = stageRef.current;
        if (s === 'calibrate') {
          // Samples from the old orientation don't fit the new one
          targetsRef.current = getTargets();
          samplesRef.current = [];
          setPointIndex(0);
          setCollecting(false);
          bufferRef.current = null;
          setCalibMessage('The screen turned, so calibration started over for this orientation.');
          return;
        }
        if ((s === 'tracking' || s === 'check') && modeRef.current === 'uncalibrated') {
          smootherRef.current.reset();
          return; // the pretrained model needs no per-orientation fit
        }
        if (s === 'tracking' || s === 'check' || s === 'needsCalib') {
          const saved = profilesRef.current.get(key);
          if (saved) {
            go('adapting');
            applyProfile(saved)
              .then(() => go('tracking'))
              .catch(e => { setError(String(e)); go('error'); });
          } else {
            go('needsCalib');
          }
        }
      }, 300);
    };
    window.addEventListener('resize', onResize);
    window.visualViewport?.addEventListener('resize', onResize);
    return () => {
      window.removeEventListener('resize', onResize);
      window.visualViewport?.removeEventListener('resize', onResize);
      window.clearTimeout(timer);
    };
  }, [applyProfile, go]);

  // ---- Render -------------------------------------------------------------

  const vp = getViewport();
  const target = stage === 'calibrate' ? targetsRef.current[pointIndex] : stage === 'check' ? checkTarget : null;
  const targetPx = target ? targetToPixels(target, vp) : null;
  const total = targetsRef.current.length;
  const previewMode =
    stage === 'calibrate' || stage === 'check' ? 'hidden' :
    stage === 'facecheck' || stage === 'loading' ? 'large' : 'small';

  return (
    <div className="app" data-stage={stage}>
      <video id="webcam" className={`preview preview-${previewMode}`} autoPlay playsInline muted />

      <div
        ref={gridRef}
        className="gaze-grid"
        hidden={!(mode === 'uncalibrated' && (stage === 'tracking' || stage === 'check'))}
        aria-hidden="true"
      >
        {Array.from({ length: 9 }, (_, i) => <div key={i} />)}
      </div>
      <div ref={dotRef} className="gaze-dot" />

      {targetPx && (
        <button
          className={`target ${collecting ? 'target-collecting' : ''}`}
          style={{ left: targetPx.x, top: targetPx.y }}
          onPointerDown={stage === 'calibrate' ? onDotTap : onCheckTap}
          aria-label="Calibration dot"
        >
          <span />
        </button>
      )}

      {stage === 'intro' && (
        <div className="panel center">
          <h1>WebEyeTrack</h1>
          <p>Eye tracking in the browser, on phones and laptops.</p>
          <ol>
            <li>Allow the camera.</li>
            <li>Hold your phone at a comfortable distance, face lit from the front.</li>
            <li>Look at each dot and tap it ({isSmallScreen() ? 5 : 9} dots), or skip this for rough tracking.</li>
          </ol>
          <button className="primary" onClick={() => start(true)}>Calibrate</button>
          <button className="secondary" onClick={() => start(false)}>Use without calibrating</button>
          <p className="small">Video stays on your device. Nothing is uploaded.</p>
          {previousLog && (
            <button className="link" onClick={() => { setLogTab('last'); setShowLog(true); }}>
              Show the log from the last visit
            </button>
          )}
        </div>
      )}

      {stage === 'loading' && (
        <div className="panel bottom">
          <p>{info ? 'Waiting for the first camera frame…' : 'Starting the camera, then loading the eye tracker…'}</p>
          {progress && <p className="small">{progress}</p>}
        </div>
      )}

      {stage === 'facecheck' && (
        <div className="panel bottom">
          <p>{stats.face
            ? (faceSteady ? 'Your face is in view.' : 'Hold still…')
            : 'Move so your face is in the camera view and your eyes are open.'}</p>
          <button className="primary" disabled={!faceSteady} onClick={beginCalibration}>
            Start calibration
          </button>
          <button className="secondary" onClick={enterUncalibrated}>Use without calibrating</button>
        </div>
      )}

      {stage === 'calibrate' && (
        <div className="hint">
          <p>{collecting ? 'Keep looking at the dot…' : `Look at the dot, then tap it. ${pointIndex + 1} of ${total}`}</p>
          {calibMessage && <p className="warn">{calibMessage}</p>}
          {!stats.face && <p className="warn">I can't see your face.</p>}
          {mode && <button className="link" onClick={cancelCalibration}>Cancel</button>}
        </div>
      )}

      {stage === 'adapting' && (
        <div className="panel center"><p>Fitting the model to your eyes…</p></div>
      )}

      {stage === 'check' && (
        <div className="hint">
          <p>{collecting ? 'Keep looking at the dot…' : 'Look at the dot, then tap it.'}</p>
        </div>
      )}

      {stage === 'needsCalib' && (
        <div className="panel center">
          <p>This orientation ({profileKey.split('-')[1]}) isn't calibrated yet.</p>
          <button className="primary" onClick={beginCalibration}>Calibrate</button>
          <button className="secondary" onClick={enterUncalibrated}>Use without calibrating</button>
        </div>
      )}

      {stage === 'tracking' && (
        <div className="toolbar">
          {mode === 'uncalibrated' && (
            <p className="badge">Uncalibrated, rough accuracy</p>
          )}
          {mode === 'uncalibrated' && profilesRef.current.has(profileKey) && (
            <div className="toolbar-row">
              <button onClick={useSavedCalibration}>Use my {profileKey.split('-')[1]} calibration</button>
            </div>
          )}
          <div className="toolbar-row">
            <button onClick={beginCalibration}>{mode === 'uncalibrated' ? 'Calibrate now' : 'Recalibrate'}</button>
            <button onClick={beginCheck}>Check accuracy</button>
            <button onClick={() => setShowDebug(d => !d)}>{showDebug ? 'Hide info' : 'Info'}</button>
          </div>
          {lastError && (
            <p className="small">Last check: about {lastError.px} px off ({lastError.pct}% of the screen diagonal).</p>
          )}
          {calibMessage && <p className="small warn">{calibMessage}</p>}
          {!stats.face && <p className="small warn">I can't see your face.</p>}
        </div>
      )}

      {stage === 'error' && (
        <div className="panel center">
          <p className="warn">{error}</p>
          <button className="primary" onClick={restart}>Start over</button>
        </div>
      )}

      {showDebug && stage !== 'intro' && !showLog && (
        <div className="debug">
          <div>Face model: {info?.faceLandmarkerDelegate ?? '…'} · TF.js: {info?.tfBackend ?? '…'}</div>
          <div>{stats.fps} fps · {Math.round(stats.stepMs)} ms per frame</div>
          <div>Screen: {profileKey} · view {Math.round(vp.width)}×{Math.round(vp.height)}</div>
          <div>Mode: {mode ?? '…'} · Calibrated: {profileKeys.length ? profileKeys.join(', ') : 'none'}</div>
          {stage === 'tracking' && <button className="link" onClick={restart}>Stop camera</button>}
        </div>
      )}

      <button className="log-toggle" onClick={() => setShowLog(v => !v)} aria-label="Show log">
        {showLog ? 'Close log' : 'Log'}
      </button>

      {showLog && (
        <div className="log-panel" role="dialog" aria-label="Log">
          <div className="log-tabs">
            <button className={logTab === 'now' ? 'on' : ''} onClick={() => setLogTab('now')}>This visit</button>
            {previousLog && (
              <button className={logTab === 'last' ? 'on' : ''} onClick={() => setLogTab('last')}>Last visit</button>
            )}
            <button
              onClick={() => {
                const text = logTab === 'last' && previousLog
                  ? formatLog(previousLog.startedAt, previousLog.lines)
                  : currentLogText();
                navigator.clipboard?.writeText(text).then(
                  () => { setCopied(true); setTimeout(() => setCopied(false), 1500); },
                  () => log('Copy failed; select the text instead'),
                );
              }}
            >{copied ? 'Copied' : 'Copy'}</button>
          </div>
          <div className="log-info">
            Face model: {info?.faceLandmarkerDelegate ?? '…'} · TF.js: {info?.tfBackend ?? '…'} · {stats.fps} fps · {Math.round(stats.stepMs)} ms/frame
            {(testCamera || testUa) && <> · test: {testCamera ? 'recorded camera' : ''} {testUa ? `UA ${testUa}` : ''}</>}
          </div>
          <pre className="log-text" data-testid="log">
            {(logTab === 'last' && previousLog ? previousLog.lines : logLines).join('\n')}
          </pre>
        </div>
      )}
    </div>
  );
}
