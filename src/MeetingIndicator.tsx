import { emit } from "@tauri-apps/api/event";
import { PointerEvent, useEffect, useRef, useState } from "react";
import { getCurrentWindow, LogicalSize } from "@tauri-apps/api/window";
import { api, clock, MeetingRecordingStatus, on } from "./api";
import { createAutoStopController, DEFAULT_AUTO_STOP_SECS } from "./meetings/autoStop";
import { speakerLabel } from "./meetings/format";
import { Icon, Logo } from "./ui";

/// Window sizes (logical px). They include the transparent margin the drop
/// shadow draws into; meeting_indicator.rs creates the window at PILL size.
const WIDTH = 352;
const PILL_HEIGHT = 64;
const CARD_HEIGHT = 108;
const CAPTIONS_HEIGHT = 148;
/// Pointer travel before a press on the label turns into a window drag.
const DRAG_SLOP = 4;
const FLAGGED_MS = 1600;
const CAPTIONS_KEY = "unsound.floating-captions";

interface CaptionLine {
  speaker: string;
  text: string;
  partial?: boolean;
}

/// Lives in its own window, so hiding the main app never hides the reminder.
export default function MeetingIndicator() {
  const [recording, setRecording] = useState<MeetingRecordingStatus | null>(null);
  const [stopping, setStopping] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [syncError, setSyncError] = useState<string | null>(null);
  const [released, setReleased] = useState<string | null>(null);
  const [countdown, setCountdown] = useState<number>(0);
  const [autoStopEnabled, setAutoStopEnabled] = useState(true);
  const [tagStatus, setTagStatus] = useState("");
  const flagged = tagStatus === "Tagged";
  const [showCaptions, setShowCaptions] = useState<boolean>(() => {
    try {
      return localStorage.getItem(CAPTIONS_KEY) === "1";
    } catch {
      return false;
    }
  });
  const [caption, setCaption] = useState<CaptionLine | null>(null);
  const [speakerNames, setSpeakerNames] = useState<Record<string, string>>({});
  const recordingId = useRef<string | null>(null);
  const stoppingRef = useRef(false);
  const autoStopRef = useRef(true);
  const autoStopCtl = useRef(createAutoStopController());
  const flagTimer = useRef<number | undefined>(undefined);
  const press = useRef<{ x: number; y: number; dragged: boolean } | null>(null);

  autoStopRef.current = autoStopEnabled;

  const stop = async () => {
    const id = recordingId.current;
    if (!id || stoppingRef.current) return;
    stoppingRef.current = true;
    setStopping(true);
    setError(null);
    autoStopCtl.current.cancel();
    setCountdown(0);
    try {
      // Stop capture directly, even if the main webview is hidden or reloading.
      await api.meetingStop(id);
    } catch (e) {
      if (recordingId.current === id) setError(String(e));
    } finally {
      if (recordingId.current === id) {
        stoppingRef.current = false;
        setStopping(false);
      }
    }
  };
  const stopRef = useRef(stop);
  stopRef.current = stop;

  useEffect(() => {
    const root = document.documentElement;
    root.classList.add("meeting-indicator-root", "floating-root");
    let mounted = true;
    let polling = false;
    const loadAutoStopPref = () => {
      api
        .getSettings()
        .then((s) => {
          if (mounted) setAutoStopEnabled(s.meetings.autoStopOnCallEnd ?? true);
        })
        .catch(() => {});
    };
    loadAutoStopPref();

    const refresh = async () => {
      if (polling) return;
      polling = true;
      try {
        const current = await api.meetingRecordingStatus();
        if (!mounted) return;
        setSyncError(null);
        if (recordingId.current !== (current?.meetingId ?? null)) {
          autoStopCtl.current.cancel();
          setCountdown(0);
          setReleased(null);
          setError(null);
          setCaption(null);
          setSpeakerNames({});
          stoppingRef.current = false;
          setStopping(false);
        }
        recordingId.current = current?.meetingId ?? null;
        setRecording(current);
      } catch (e) {
        // Keep the last known recording visible if a status read fails.
        if (mounted) setSyncError(String(e));
      } finally {
        polling = false;
      }
    };
    const subs = [
      on.meetingRecordingChanged(refresh),
      on.settingsChanged(loadAutoStopPref),
      on.meetingAppReleased(({ app }) => {
        if (!recordingId.current) return;
        setReleased(app);
        if (autoStopRef.current) {
          const st = autoStopCtl.current.arm(app, Date.now(), DEFAULT_AUTO_STOP_SECS);
          setCountdown(st.remainingSecs);
        } else {
          autoStopCtl.current.cancel();
          setCountdown(0);
        }
      }),
      on.meetingDetected(() => {
        autoStopCtl.current.cancel();
        setCountdown(0);
        setReleased(null);
      }),
      on.meetingSpeakerNamed(({ meetingId, speaker, name }) => {
        if (meetingId === recordingId.current) {
          setSpeakerNames((cur) => ({ ...cur, [speaker]: name }));
        }
      }),
      on.meetingPartial(({ meetingId, speaker, text }) => {
        if (meetingId !== recordingId.current) return;
        const trimmed = text.trim();
        if (!trimmed) return;
        if (speaker === "them") {
          const st = autoStopCtl.current.onRemoteSpeech();
          if (!st.active) {
            setCountdown(0);
            setReleased(null);
          }
        }
        setCaption({ speaker, text: trimmed, partial: true });
      }),
      on.meetingSegments(({ meetingId, segments }) => {
        if (meetingId !== recordingId.current || segments.length === 0) return;
        if (segments.some((s) => s.source === "system")) {
          const st = autoStopCtl.current.onRemoteSpeech();
          if (!st.active) {
            setCountdown(0);
            setReleased(null);
          }
        }
        const last = segments[segments.length - 1];
        if (last?.text.trim()) {
          setCaption({ speaker: last.speaker, text: last.text.trim(), partial: false });
        }
      }),
    ];
    void refresh();
    // Also recovers state after a webview reload or a missed start/stop event,
    // and drives the sleep-safe auto-stop countdown tick.
    const timer = window.setInterval(() => {
      void refresh();
      const { state, shouldStop } = autoStopCtl.current.tick(Date.now());
      if (mounted) setCountdown(state.remainingSecs);
      if (shouldStop && recordingId.current && !stoppingRef.current) {
        void stopRef.current();
      }
    }, 1000);
    return () => {
      mounted = false;
      window.clearInterval(timer);
      window.clearTimeout(flagTimer.current);
      subs.forEach((sub) => sub.then((unlisten) => unlisten()));
      root.classList.remove("meeting-indicator-root", "floating-root");
    };
  }, []);

  // Grow the transparent window only while the ended card or captions panel is
  // showing, so the empty area below the pill never swallows clicks.
  const showCard = !!recording && (!!released || !!error);
  const windowHeight = showCard ? CARD_HEIGHT : recording && showCaptions ? CAPTIONS_HEIGHT : PILL_HEIGHT;
  useEffect(() => {
    const win = getCurrentWindow();
    let cancelled = false;
    (async () => {
      try {
        const pos = await win.outerPosition();
        if (cancelled) return;
        await win.setSize(new LogicalSize(WIDTH, windowHeight));
        await win.setPosition(pos);
      } catch {
        // The card still renders; it just may be clipped at the bottom.
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [windowHeight]);

  const tag = async () => {
    const id = recordingId.current;
    if (!id) return;
    const mark = await api.addMark(id).catch(() => null);
    if (mark) emit("meeting-tagged", { meetingId: id, mark }).catch(console.error);
    if (recordingId.current !== id) return;
    setTagStatus(mark ? "Tagged" : "Tag failed");
    window.clearTimeout(flagTimer.current);
    flagTimer.current = window.setTimeout(() => setTagStatus(""), FLAGGED_MS);
  };

  const toggleCaptions = () => {
    setShowCaptions((cur) => {
      const next = !cur;
      try {
        localStorage.setItem(CAPTIONS_KEY, next ? "1" : "0");
      } catch {
        // Ignore private storage errors.
      }
      return next;
    });
  };

  const keep = () => {
    autoStopCtl.current.cancel();
    setCountdown(0);
    setReleased(null);
    setError(null);
  };

  // A press on the label opens the live view; moving past the slop drags the
  // window instead (native drag swallows the release, so no click follows).
  const onPointerDown = (e: PointerEvent) => {
    if (e.button !== 0) return;
    press.current = { x: e.clientX, y: e.clientY, dragged: false };
  };
  const onPointerMove = (e: PointerEvent) => {
    const p = press.current;
    if (!p || p.dragged || !(e.buttons & 1)) return;
    if (Math.hypot(e.clientX - p.x, e.clientY - p.y) < DRAG_SLOP) return;
    p.dragged = true;
    getCurrentWindow().startDragging().catch(() => {});
  };
  const onOpen = () => {
    const dragged = press.current?.dragged;
    press.current = null;
    if (dragged) return;
    api.showMainWindow("live").catch(() => {});
  };

  if (!recording) return null;
  const elapsed = <time className="fl-time">{clock(recording.elapsedMs)}</time>;
  const stopLabel = stopping ? "Stopping…" : "Stop";

  if (showCard) {
    return (
      <div className="fl-stack fl-stack-indicator">
        <div className="fl-surface fl-ended" role="group" aria-label="Recording">
          <div className="fl-ended-head" data-tauri-drag-region>
            <Logo size={18} />
            <span className={"fl-ended-title" + (error ? " danger" : "")}>
              {error ? "Couldn’t stop recording" : `${released} left the call`}
            </span>
            {elapsed}
          </div>
          <div className="fl-ended-body">
            <span className="fl-ended-ask" role={error ? "alert" : syncError ? "status" : undefined}>
              {error
                ? "Try again."
                : syncError
                  ? "Reconnecting…"
                  : countdown > 0
                    ? `Stopping in ${countdown}s…`
                    : "Stop recording?"}
            </span>
            <button className="btn btn-quiet fl-btn" onClick={keep}>
              Keep
            </button>
            <button className="btn btn-primary fl-btn" onClick={stop} disabled={stopping}>
              {stopLabel}
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="fl-stack fl-stack-indicator">
      <div className="fl-surface fl-pill fl-indicator">
        <span className="fl-indicator-grip" data-tauri-drag-region title="Drag to move">
          <Logo size={18} />
          <span className="rec-dot" />
        </span>
        <button
          className="fl-indicator-open"
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onClick={onOpen}
          aria-label="Open the live recording"
        >
          <span className={"fl-indicator-label" + (flagged ? " flagged" : "")}>{tagStatus || "Recording"}</span>
          {syncError ? <span className="fl-indicator-sync">Reconnecting…</span> : elapsed}
        </button>
        <span className="visually-hidden" role="status">
          {tagStatus}
        </span>
        <button
          className={"fl-icon-btn" + (showCaptions ? " active" : "")}
          onClick={toggleCaptions}
          aria-label={showCaptions ? "Hide live captions" : "Show live captions"}
          aria-pressed={showCaptions}
          title={showCaptions ? "Hide live captions" : "Show live captions"}
        >
          <Icon name="message" size={14} />
        </button>
        <button className="fl-icon-btn" onClick={tag} aria-label="Tag this moment" title="Save this timestamp at the top of the meeting summary.">
          <Icon name={flagged ? "check" : "tag"} size={14} />
        </button>
        <button className="btn fl-btn fl-stop" onClick={stop} disabled={stopping}>
          <span className="fl-stop-glyph" aria-hidden="true" />
          {stopLabel}
        </button>
      </div>
      {showCaptions && (
        <div
          className="fl-surface fl-captions"
          role="region"
          aria-label="Live captions"
          aria-live="polite"
          onClick={onOpen}
        >
          {caption ? (
            <>
              <span className="fl-captions-who">{speakerLabel(caption.speaker, speakerNames)}</span>
              <p className={"fl-captions-text" + (caption.partial ? " partial" : "")}>{caption.text}</p>
            </>
          ) : (
            <p className="fl-captions-empty">Listening for speech…</p>
          )}
        </div>
      )}
    </div>
  );
}
