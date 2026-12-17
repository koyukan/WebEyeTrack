// Start-up and error log, shown in the app's Log panel and saved in
// localStorage on every line, so that after a crash the page can be opened
// again and the previous session's log read or copied.

const KEY = 'webeyetrack-log';
const MAX_LINES = 300;

interface SavedLog {
  startedAt: string;
  lines: string[];
}

function readSaved(): SavedLog | null {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as SavedLog;
    return Array.isArray(parsed.lines) && parsed.lines.length ? parsed : null;
  } catch {
    return null;
  }
}

/** The log of the previous page load, read before this one overwrites it. */
export const previousLog: SavedLog | null = readSaved();

const startedAt = new Date().toISOString();
const lines: string[] = [];
const listeners = new Set<(l: string[]) => void>();

function save() {
  try {
    localStorage.setItem(KEY, JSON.stringify({ startedAt, lines } satisfies SavedLog));
  } catch {
    // Storage full or blocked: the on-screen log still works.
  }
}

export function log(text: string) {
  const t = (performance.now() / 1000).toFixed(1);
  lines.push(`${t}s ${text}`);
  if (lines.length > MAX_LINES) lines.shift();
  save(); // at once, since the tab may be killed right after
  listeners.forEach(f => f(lines.slice()));
}

export function onLog(f: (l: string[]) => void): () => void {
  listeners.add(f);
  f(lines.slice());
  return () => { listeners.delete(f); };
}

export function formatLog(started: string, l: string[]): string {
  return [`WebEyeTrack log, page opened ${started}`, ...l].join('\n');
}

export function currentLogText(): string {
  return formatLog(startedAt, lines);
}

// ---- Always-on capture --------------------------------------------------

log(`Page opened. ${navigator.userAgent}`);
log(`Screen ${screen.width}x${screen.height}, view ${innerWidth}x${innerHeight}, pixel ratio ${devicePixelRatio}`);
{
  const mem = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  if (mem) log(`Device memory about ${mem} GB`);
}

for (const level of ['warn', 'error'] as const) {
  const orig = console[level].bind(console);
  console[level] = (...args: unknown[]) => {
    orig(...args);
    log(`[${level}] ${args.map(a => a instanceof Error ? a.message : String(a)).join(' ').slice(0, 300)}`);
  };
}
window.addEventListener('error', e => log(`[page error] ${e.message}`));
window.addEventListener('unhandledrejection', e => log(`[page rejection] ${String((e.reason as Error)?.message ?? e.reason)}`));
document.addEventListener('visibilitychange', () => log(`Page ${document.visibilityState}`));
window.addEventListener('pagehide', () => log('Page closed or reloaded'));
