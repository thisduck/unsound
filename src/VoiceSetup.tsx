import { useEffect, useRef, useState } from "react";
import { api, ModelInfo } from "./api";
import { PrefRow, useDownloads } from "./sections";

const required = ["vad-silero", "diarize-embedding-eres2netv2"];

export function VoiceSetup({ models, onBusy }: { models: ModelInfo[]; onBusy?: (busy: boolean) => void }) {
  const [enabled, setEnabled] = useState<boolean | null>();
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const sample = useRef<string | null>(null);
  const { progress, start } = useDownloads(setError);
  const missing = required.filter(id => !models.some(m => m.id === id && m.downloaded));
  const downloading = missing.some(id => progress[id]);

  useEffect(() => {
    onBusy?.(busy || seconds > 0);
  }, [busy, seconds, onBusy]);

  useEffect(() => {
    api.voiceStatus().then(setEnabled).catch(e => setError(String(e)));
    return () => {
      const id = sample.current;
      sample.current = null;
      if (id) void api.finishVoiceSample(id, false).catch(() => {});
    };
  }, []);

  async function run(action: () => Promise<void>) {
    setError(null);
    setBusy(true);
    try {
      await action();
      setEnabled(await api.voiceStatus());
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function record() {
    const id = crypto.randomUUID();
    sample.current = id;
    try {
      await api.startVoiceSample(id);
      if (sample.current !== id) {
        await api.finishVoiceSample(id, false);
        return;
      }
      setSeconds(20);
    } catch (e) {
      sample.current = null;
      throw e;
    }
  }

  function finish(keep: boolean) {
    const id = sample.current;
    if (!id) return;
    sample.current = null;
    setSeconds(0);
    void run(() => api.finishVoiceSample(id, keep));
  }

  useEffect(() => {
    if (!seconds) return;
    const timer = setTimeout(() => {
      if (seconds === 1) finish(true);
      else setSeconds(seconds - 1);
    }, 1000);
    return () => clearTimeout(timer);
  }, [seconds]);

  const hasProfile = typeof enabled === "boolean";
  return <>
    <PrefRow className="stack" label="Only transcribe my voice" desc={
      seconds ? "Read aloud at your usual pace. If you finish early, keep talking." :
      "Filters other speakers after you stop dictating. Live captions pause while on. Short phrases may be missed and overlapping voices can still get through."
    }>
      {seconds ? <>
        <span role="status">Recording · {seconds}s</span>
        <button className="btn btn-secondary btn-sm" onClick={() => finish(false)}>Cancel</button>
      </> : confirmDelete ? <>
        <span>Delete this voice profile?</span>
        <button className="btn btn-quiet btn-sm" onClick={() => setConfirmDelete(false)}>Cancel</button>
        <button className="btn btn-secondary btn-sm danger" disabled={busy} onClick={() => {
          setConfirmDelete(false);
          void run(api.deleteDictationVoice);
        }}>Delete</button>
      </> : <>
        {hasProfile && <button className="btn btn-secondary btn-sm" aria-pressed={enabled}
          disabled={busy || (!enabled && !!missing.length)}
          onClick={() => run(() => api.setVoiceEnabled(!enabled))}>
          {enabled ? "On · Turn off" : "Off · Turn on"}
        </button>}
        {missing.length ? <button className="btn btn-secondary btn-sm" disabled={downloading}
          onClick={() => missing.forEach(start)}>{downloading ? "Downloading…" : "Download voice models"}</button>
          : <button className="btn btn-secondary btn-sm" disabled={busy || enabled === undefined}
            onClick={() => run(record)}>{busy ? "Please wait…" : hasProfile ? "Record again" : "Record 20 seconds"}</button>}
        {(hasProfile || (error && enabled === undefined)) && <button className="btn btn-quiet btn-sm danger" disabled={busy}
          onClick={() => setConfirmDelete(true)}>Delete profile</button>}
      </>}
    </PrefRow>
    {!!seconds && <PrefRow label="Today I’m planning a quiet morning at home. After breakfast, I’ll walk to the market for fresh bread and fruit. Then I’ll call a friend to make plans for the weekend. If the weather stays clear, we might take a long walk by the river." />}
    {!seconds && <PrefRow desc={hasProfile ? "Your voice profile is saved on this Mac. Meetings are unaffected." :
      "Record alone in a quiet room to turn this on. Only the voice profile is saved on this Mac. The recording is discarded."} />}
    {error && <div role="alert" className="alert danger">{error}</div>}
  </>;
}
