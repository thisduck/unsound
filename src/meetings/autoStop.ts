/// Sleep-safe, cancellable countdown controller for automatically stopping a
/// meeting recording after the call app releases the microphone.
///
/// Design (modeled on dwell/sleep-safe controllers):
/// - Tick-driven (`tick(nowMs)` once per second) instead of raw wall-clock
///   deadlines, so waking from laptop sleep never immediately ends a live call.
/// - Any sleep gap (> 5s between ticks) resets the countdown cleanly.
/// - Cancels automatically when remote audio resumes or the user clicks Keep.

export const DEFAULT_AUTO_STOP_SECS = 15;
export const SLEEP_GAP_MS = 5_000;

export interface AutoStopState {
  active: boolean;
  app: string | null;
  remainingSecs: number;
}

export interface AutoStopController {
  arm(app: string, nowMs: number, durationSecs?: number): AutoStopState;
  cancel(): AutoStopState;
  onRemoteSpeech(): AutoStopState;
  tick(nowMs: number): { state: AutoStopState; shouldStop: boolean };
  state(): AutoStopState;
}

export function createAutoStopController(): AutoStopController {
  let app: string | null = null;
  let durationSecs = DEFAULT_AUTO_STOP_SECS;
  let remainingMs = 0;
  let lastTickMs: number | null = null;

  const snapshot = (): AutoStopState => ({
    active: app !== null,
    app,
    remainingSecs: app === null ? 0 : Math.max(0, Math.ceil(remainingMs / 1000)),
  });

  return {
    arm(appName: string, nowMs: number, secs = DEFAULT_AUTO_STOP_SECS) {
      app = appName;
      durationSecs = Math.max(1, secs);
      remainingMs = durationSecs * 1000;
      lastTickMs = nowMs;
      return snapshot();
    },
    cancel() {
      app = null;
      remainingMs = 0;
      lastTickMs = null;
      return snapshot();
    },
    onRemoteSpeech() {
      if (app !== null) {
        app = null;
        remainingMs = 0;
        lastTickMs = null;
      }
      return snapshot();
    },
    tick(nowMs: number) {
      if (app === null) {
        return { state: snapshot(), shouldStop: false };
      }
      const delta = lastTickMs === null ? 0 : Math.max(0, nowMs - lastTickMs);
      lastTickMs = nowMs;
      // Machine slept or event loop stalled: reset countdown instead of
      // immediately terminating the recording upon wake.
      if (delta > SLEEP_GAP_MS) {
        remainingMs = durationSecs * 1000;
        return { state: snapshot(), shouldStop: false };
      }
      remainingMs = Math.max(0, remainingMs - delta);
      if (remainingMs <= 0) {
        const done = snapshot();
        app = null;
        lastTickMs = null;
        return { state: done, shouldStop: true };
      }
      return { state: snapshot(), shouldStop: false };
    },
    state: snapshot,
  };
}
