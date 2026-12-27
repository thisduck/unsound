import { useNotesSave } from "./useNotesSave";
import { useEffect, useMemo, useRef, useState } from "react";
import { ActionItem, api, clock, Meeting, MeetingWork, ModelInfo, Segment, Task } from "../api";
import { LANGUAGES } from "../languages";
import { ActionRow } from "./ActionRow";
import { ResearchPanel } from "./ResearchPanel";
import { Markdown } from "../Markdown";
import {
  elapsed,
  meetingExportFilename,
  meetingJson,
  meetingMarkdown,
  meetingPlainText,
  meetingSrt,
  speakerLabel,
  taggedSegment,
  SUMMARY_TEMPLATES,
} from "./format";
import { meetingPeople, remoteCountHint, speakerSuggestions } from "./people";
import { mergeTask, TaskCard } from "./TaskCard";
import { usePlayer } from "./usePlayer";
import { Icon, MoreMenu, Spinner, useConfirm } from "../ui";

interface Props {
  meeting: Meeting;
  onMeeting: (m: Meeting) => void;
  onBack: () => void;
  onDelete: () => void;
  tasks: Task[];
  onTasks: (f: (t: Task[]) => Task[]) => void;
  /// The summary being written right now (streamed), if any.
  liveSummary: string | null;
  summarizing: boolean;
  onSummarize: (template?: string) => void;
  defaultTemplate?: string;
  llmId?: string;
  embId?: string;
  diarizeReady: boolean;
  /// Local speech models available for re-transcription.
  sttModels?: ModelInfo[];
  defaultSttId?: string;
  onWorkChanged?: () => void;
  /// Jump here once opened (from a search hit).
  focusMs?: number | null;
  /// Transcription still in progress for this meeting, if any.
  work?: MeetingWork;
  onRetryWork?: () => void;
}

/// A single word/phrase edit, for offering "fix everywhere": the changed run
/// of words before and after.
function wordEdit(before: string, after: string): { from: string; to: string } | null {
  const a = before.split(/\s+/);
  const b = after.split(/\s+/);
  let i = 0;
  while (i < a.length && i < b.length && a[i] === b[i]) i++;
  let j = 0;
  while (j < a.length - i && j < b.length - i && a[a.length - 1 - j] === b[b.length - 1 - j]) j++;
  const from = a.slice(i, a.length - j).join(" ").replace(/[.,!?;:]+$/, "");
  const to = b.slice(i, b.length - j).join(" ").replace(/[.,!?;:]+$/, "");
  if (!from || !to || from === to) return null;
  if (from.split(" ").length > 3 || to.split(" ").length > 4) return null;
  return { from, to };
}

export function DetailView(p: Props) {
  const m = p.meeting;
  const player = usePlayer(m.hasAudio ? m.id : null);
  const [notes, setNotes] = useState(m.notes);
  const notesSave = useNotesSave(m.id, setNotes, (text) => p.onMeeting({ ...m, notes: text, summaryStale: true }));
  const [editingSummary, setEditingSummary] = useState(false);
  const [copied, setCopied] = useState(false);
  const [reCount, setReCount] = useState("");
  const [reDetecting, setReDetecting] = useState(false);
  const [newItem, setNewItem] = useState("");
  const [adding, setAdding] = useState(false);
  const [itemError, setItemError] = useState("");
  const [fix, setFix] = useState<{ from: string; to: string; count: number } | null>(null);
  const [speakerError, setSpeakerError] = useState<string | null>(null);
  const [correcting, setCorrecting] = useState<number | null>(null);
  const [correctionName, setCorrectionName] = useState("");
  const [wholeSpeaker, setWholeSpeaker] = useState(false);
  const [speakerSaving, setSpeakerSaving] = useState(false);
  const [rememberVoice, setRememberVoice] = useState(true);
  const [focusedSpeaker, setFocusedSpeaker] = useState<string | null>(null);
  const [merging, setMerging] = useState(false);
  const [mergeFrom, setMergeFrom] = useState("");
  const [mergeInto, setMergeInto] = useState("");
  const [retranscribing, setRetranscribing] = useState(false);
  const [reModelId, setReModelId] = useState(() => p.defaultSttId ?? p.sttModels?.[0]?.id ?? "");
  const [reLang, setReLang] = useState(() => m.lang ?? "");
  const [reStarting, setReStarting] = useState(false);
  const [polishing, setPolishing] = useState(false);
  const [polishNotice, setPolishNotice] = useState<string | null>(null);
  const [template, setTemplate] = useState(() => p.defaultTemplate ?? "");
  const [tab, setTab] = useState<"summary" | "transcript" | "notes">(p.focusMs != null ? "transcript" : "summary");
  const lineRefs = useRef<Map<number, HTMLDivElement>>(new Map());
  const { confirm, dialog } = useConfirm();

  useEffect(() => {
    if (notesSave.saving || notesSave.error) return;
    try { setNotes(localStorage.getItem(`unsound.notes-draft.${m.id}`) ?? m.notes); }
    catch { setNotes(m.notes); }
  }, [m.id, m.notes]);

  const segments = useMemo(() => [...m.segments].sort((a, b) => a.startMs - b.startMs), [m.segments]);
  const playingIdx = useMemo(() => {
    if (player.atMs == null) return -1;
    let idx = -1;
    for (let i = 0; i < segments.length; i++) {
      if (segments[i].startMs <= player.atMs + 200) idx = i;
      else break;
    }
    return idx;
  }, [player.atMs, segments]);

  const scrollTo = (ms: number, target?: Segment) => {
    const seg = target ?? segments.find((s) => s.endMs >= ms) ?? segments[segments.length - 1];
    if (seg) lineRefs.current.get(seg.id ?? -1)?.scrollIntoView({ behavior: "smooth", block: "center" });
  };
  const jump = (ms: number, target?: Segment) => {
    setTab("transcript");
    setTimeout(() => scrollTo(ms, target), 30);
    if (m.hasAudio) player.play(ms);
  };

  // Keep the playing line in view.
  useEffect(() => {
    if (playingIdx >= 0 && player.playing) {
      const seg = segments[playingIdx];
      lineRefs.current.get(seg.id ?? -1)?.scrollIntoView({ block: "nearest" });
    }
  }, [playingIdx, player.playing, segments]);

  useEffect(() => {
    if (p.focusMs != null) setTimeout(() => scrollTo(p.focusMs!), 50);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.focusMs, m.id]);

  const saveSegment = async (seg: Segment, text: string) => {
    if (!seg.id || text === seg.text) return;
    try {
      await api.updateSegmentText(seg.id, text);
      p.onMeeting({ ...m, summaryStale: true, segments: m.segments.map((s) => (s.id === seg.id ? { ...s, text } : s)) });
      const edit = wordEdit(seg.text, text);
      if (edit) {
        const re = new RegExp(`\\b${edit.from.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`, "i");
        const count = m.segments.filter((s) => s.id !== seg.id && re.test(s.text)).length;
        setFix({ ...edit, count });
      }
    } catch (e) {
      console.error("failed to save segment", e);
    }
  };

  const applyFix = async (remember: boolean) => {
    if (!fix) return;
    try {
      await api.replaceInMeeting(m.id, fix.from, fix.to, remember);
      const fresh = await api.getMeeting(m.id);
      if (fresh) p.onMeeting(fresh);
    } finally {
      setFix(null);
    }
  };

  const saveItem = async (item: ActionItem) => {
    const saved = await api.saveActionItem(item);
    const items = m.actionItems ?? [];
    p.onMeeting({
      ...m,
      actionItems: item.id ? items.map((i) => (i.id === item.id ? saved : i)) : [...items, saved],
    });
  };
  const renameSpeaker = async (speaker: string, name: string) => {
    try {
      setSpeakerError(null);
      const remembered = await api.setSpeakerName(m.id, speaker, name, rememberVoice);
      const updated = await api.getMeeting(m.id);
      if (updated) p.onMeeting(updated);
      if (rememberVoice && name.trim() && !remembered) setSpeakerError("Name saved. unsound needs more clear speech before it can recognize this voice.");
    } catch (e) {
      setSpeakerError(String(e));
      // Naming may have succeeded even when voice enrollment could not finish.
      const updated = await api.getMeeting(m.id).catch(() => null);
      if (updated) p.onMeeting(updated);
    }
  };

  const correctSpeaker = async (segment: Segment, target: string | null, name: string | null) => {
    if (segment.id == null) return;
    setSpeakerSaving(true); setSpeakerError(null);
    try {
      p.onMeeting(await api.correctMeetingSpeaker(m.id, segment.id, target, name, wholeSpeaker));
      setCorrecting(null); setCorrectionName(""); setWholeSpeaker(false);
    } catch (e) { setSpeakerError(String(e)); }
    finally { setSpeakerSaving(false); }
  };

  const reDetect = async () => {
    setReDetecting(true);
    try {
      p.onMeeting(await api.diarizeMeeting(m.id, p.embId, reCount ? parseInt(reCount, 10) : undefined));
    } catch (e) {
      setSpeakerError(String(e));
    } finally {
      setReDetecting(false);
    }
  };

  const mergeSpeakers = async () => {
    if (!mergeFrom || !mergeInto || mergeFrom === mergeInto) return;
    setSpeakerSaving(true);
    setSpeakerError(null);
    try {
      p.onMeeting(await api.mergeMeetingSpeakers(m.id, mergeFrom, mergeInto));
      setMerging(false);
      setMergeFrom("");
      setMergeInto("");
    } catch (e) {
      setSpeakerError(String(e));
    } finally {
      setSpeakerSaving(false);
    }
  };

  const runRetranscribe = async () => {
    const targetModel = reModelId || p.defaultSttId || p.sttModels?.[0]?.id;
    if (!targetModel || reStarting) return;
    setReStarting(true);
    setSpeakerError(null);
    try {
      const updated = await api.retranscribeMeeting(m.id, targetModel, reLang || undefined, p.embId);
      p.onMeeting(updated);
      setRetranscribing(false);
      p.onWorkChanged?.();
    } catch (e) {
      setSpeakerError(String(e));
    } finally {
      setReStarting(false);
    }
  };

  const runPolish = async () => {
    if (!p.llmId || polishing) return;
    setPolishing(true);
    setSpeakerError(null);
    setPolishNotice(null);
    try {
      const res = await api.polishMeetingTranscript(m.id, p.llmId);
      p.onMeeting(res.meeting);
      setPolishNotice(
        res.editedCount > 0
          ? `Polished ${res.editedCount} transcript ${res.editedCount === 1 ? "line" : "lines"} (names, terms & punctuation).`
          : "Transcript already looks clean — no edits needed.",
      );
    } catch (e) {
      setSpeakerError(String(e));
    } finally {
      setPolishing(false);
    }
  };

  const speakers = Array.from(new Set(m.segments.map((s) => s.speaker))).sort();
  // One-click naming from the call's roster and the calendar.
  const suggestions = speakerSuggestions(m);
  const unnamed = speakers.filter((sp) => sp !== "me" && !m.speakerNames?.[sp]);
  const suggestFor = focusedSpeaker && focusedSpeaker !== "me" ? focusedSpeaker : unnamed.length === 1 ? unnamed[0] : null;
  const countHint = remoteCountHint(m);
  const people = meetingPeople(m);
  const items = m.actionItems ?? [];
  const tags = useMemo(() => (m.marks ?? []).map((mark) => ({
    ...mark, segment: taggedSegment(segments, mark.atMs),
  })), [m.marks, segments]);
  const summaryText = p.liveSummary ?? m.summary;
  const visibleTasks = p.tasks.filter((t) => t.status !== "dismissed" || t.error);
  const running = p.work?.state === "finishing" || p.work?.state === "complete";
  const canWrite = !!p.llmId && m.segments.length > 0 && (!p.work || p.work.state === "complete");
  const canRedetect = p.diarizeReady && !!m.hasAudio && m.segments.length > 0;
  const canRetranscribe = !!m.hasAudio && !p.work && (p.sttModels?.length ?? 0) > 0;
  const canPolish = !!p.llmId && m.segments.length > 0 && !p.work;

  const copyMarkdown = () => {
    navigator.clipboard.writeText(meetingMarkdown(m));
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };
  const exportFile = async (ext: "md" | "txt" | "srt" | "json") => {
    try {
      const { save } = await import("@tauri-apps/plugin-dialog");
      const labels: Record<typeof ext, string> = {
        md: "Markdown",
        txt: "Plain text",
        srt: "SubRip subtitles",
        json: "JSON",
      };
      const path = await save({
        defaultPath: meetingExportFilename(m, ext),
        filters: [{ name: labels[ext], extensions: [ext] }],
      });
      if (!path) return;
      const content =
        ext === "md"
          ? meetingMarkdown(m)
          : ext === "txt"
            ? meetingPlainText(m)
            : ext === "srt"
              ? meetingSrt(m)
              : meetingJson(m);
      await api.saveTextFile(path, content);
    } catch (e) {
      setSpeakerError(String(e));
    }
  };
  const askDelete = () =>
    confirm({
      title: `Delete “${m.title || "Untitled meeting"}”?`,
      description: "The transcript, summary, notes and audio are removed from this Mac. This can't be undone.",
      confirm: "Delete meeting",
      danger: true,
      onConfirm: p.onDelete,
    });

  const addItem = () => {
    if (!newItem.trim() || adding) return;
    setAdding(true);
    setItemError("");
    void saveItem({
      id: 0,
      meetingId: m.id,
      text: newItem.trim(),
      owner: "",
      due: "",
      atMs: null,
      done: false,
      manual: true,
      createdAt: "",
      meetingTitle: "",
    })
      .then(() => setNewItem(""))
      .catch((e) => setItemError(String(e)))
      .finally(() => setAdding(false));
  };

  const summaryTab = (
    <>
      {p.work && (
        <div className={"alert " + (running ? "" : "danger")} role="status">
          {running ? <Spinner /> : <Icon name="alert" />}
          <span className="alert-body">
            {p.work.state === "complete" ? p.work.stage : (p.work.state === "finishing"
              ? `${p.work.stage || "Finishing the transcript"}${p.work.pending ? ` · ${p.work.pending} part${p.work.pending === 1 ? "" : "s"} left` : ""}. The summary is written when it's done.`
              : p.work.stage || (p.work.state === "paused" ? "Transcription paused." : "Transcription stopped. Your audio is saved."))}
          </span>
          {!running && p.onRetryWork && (
            <div className="alert-actions"><button className="btn btn-secondary btn-sm" onClick={p.onRetryWork}>Try again</button></div>
          )}
        </div>
      )}
      {m.summaryStale && m.summary && !p.summarizing && (
        <div className="alert warn" role="status">
          <Icon name="info" />
          <span className="alert-body">The transcript, speakers or your notes changed since this summary was written.</span>
          {canWrite && (
            <div className="alert-actions">
              <select
                aria-label="Summary template"
                className="select select-sm"
                value={template}
                onChange={(e) => setTemplate(e.target.value)}
              >
                {SUMMARY_TEMPLATES.map((t) => (
                  <option key={t.id || "default"} value={t.id}>{t.label}</option>
                ))}
              </select>
              <button className="btn btn-secondary btn-sm" onClick={() => p.onSummarize(template || undefined)}>Update summary</button>
            </div>
          )}
        </div>
      )}
      {tags.length > 0 && (
        <section className="tagged-moments" aria-label="Tagged moments">
          <h3>Tagged moments</h3>
          {tags.map(({ id, atMs, segment, label }) => (
            <button
              key={id}
              disabled={!segment && !m.hasAudio}
              title={m.hasAudio ? "Play from this tag" : segment ? "Show in transcript" : undefined}
              onClick={() => jump(atMs, segment)}
            >
              <span className="tag-time"><Icon name="tag" size={14} />{clock(atMs)}</span>
              <span>{label || segment?.text || "Tagged moment"}</span>
            </button>
          ))}
        </section>
      )}
      <section className="summary" aria-label="Summary">
        {p.summarizing && !p.liveSummary ? (
          <p className="summary-busy" role="status"><Spinner /> Writing the summary and checking it against the transcript…</p>
        ) : !summaryText ? (
          <div className="empty-state compact">
            {m.segments.length === 0 ? (
              <p>This meeting has no transcript.</p>
            ) : p.llmId ? (
              <>
                <p>No summary yet.</p>
                {canWrite && (
                  <div className="row-actions">
                    <select
                      aria-label="Summary template"
                      className="select select-sm"
                      value={template}
                      onChange={(e) => setTemplate(e.target.value)}
                    >
                      {SUMMARY_TEMPLATES.map((t) => (
                        <option key={t.id || "default"} value={t.id}>{t.label}</option>
                      ))}
                    </select>
                    <button className="btn btn-primary" onClick={() => p.onSummarize(template || undefined)}>Write summary</button>
                  </div>
                )}
              </>
            ) : (
              <p>Writing a summary needs a summary model. Download one in Settings → Models.</p>
            )}
          </div>
        ) : editingSummary ? (
          <>
            <textarea
              className="textarea summary-editor"
              key={"sum-" + m.id}
              aria-label="Edit summary"
              defaultValue={m.summary}
              autoFocus
              onBlur={(e) => {
                const text = e.target.value;
                if (text !== m.summary) {
                  api.setMeetingSummary(m.id, text).catch(console.error);
                  p.onMeeting({ ...m, summary: text, summaryStale: false });
                }
              }}
            />
            <div className="row-actions"><button className="btn btn-secondary btn-sm" onClick={() => setEditingSummary(false)}>Done editing</button></div>
          </>
        ) : (
          <div className="summary-prose">
            {p.summarizing && <p className="summary-busy" role="status"><Spinner /> Preparing the final summary…</p>}
            <Markdown text={summaryText.replace(/^\s*#{1,6}\s*summary\s*\n/i, "")} onTime={jump} />
            {p.summarizing && <span className="caret" />}
          </div>
        )}
      </section>

      <section aria-label="Action items">
        <div className="section-label">
          Action items <span className="count">{items.filter((i) => !i.done && !i.ignored).length || ""}</span>
        </div>
        <div className="card item-list">
          {items.length === 0 && <p className="item-list-empty">No action items. Add one, or they appear when the summary is written.</p>}
          {items.map((it) => (
            <ActionRow key={it.id} item={it} onSave={saveItem} onSource={it.atMs != null ? () => jump(it.atMs!) : undefined} sourceLabel={it.atMs != null ? clock(it.atMs) : undefined} />
          ))}
          <form className="item-add" onSubmit={(e) => { e.preventDefault(); addItem(); }}>
            <Icon name="check" />
            <input
              disabled={adding}
              aria-label="Add an action item"
              value={newItem}
              placeholder="Add an action item"
              onChange={(e) => setNewItem(e.target.value)}
            />
          </form>
        </div>
        {itemError && <div className="alert danger" role="alert"><span className="alert-body">{itemError}</span></div>}
      </section>

      {visibleTasks.length > 0 && (
        <section aria-label="Requests">
          <div className="section-label">Requests <span className="count">{visibleTasks.length}</span></div>
          <div className="stack">
            {visibleTasks.map((t) => (
              <TaskCard key={t.id} task={t} onTime={jump} onChange={(nt) => p.onTasks((l) => mergeTask(l, nt))} />
            ))}
          </div>
        </section>
      )}

      <section aria-label="Ask about this meeting">
        <div className="section-label">Ask about this meeting</div>
        <div className="card card-pad">
          <ResearchPanel key={m.id} modelId={p.llmId} meetingId={m.id} onSource={(_, at) => { if (at != null) jump(at); else setTab("summary"); }} />
        </div>
      </section>
    </>
  );

  const transcriptTab = (
    <>
      {retranscribing && canRetranscribe && (
        <div className="card card-pad speakers-card" role="region" aria-label="Re-transcribe meeting">
          <div className="speakers-head">
            <Icon name="refresh" />
            <strong>Re-transcribe from saved audio</strong>
            <span className="faint">Replaces the current transcript using another local model or language, then re-detects speakers.</span>
          </div>
          <div className="speaker-correction">
            <select
              aria-label="Speech model"
              className="select select-sm"
              value={reModelId || p.defaultSttId || p.sttModels?.[0]?.id || ""}
              onChange={(e) => setReModelId(e.target.value)}
            >
              {(p.sttModels ?? []).map((sm) => (
                <option key={sm.id} value={sm.id}>{sm.name}</option>
              ))}
            </select>
            <select
              aria-label="Spoken language"
              className="select select-sm"
              value={reLang}
              onChange={(e) => setReLang(e.target.value)}
            >
              {LANGUAGES.map((l) => (
                <option key={l.code || "auto"} value={l.code}>{l.name}</option>
              ))}
            </select>
            <button className="btn btn-primary btn-sm" disabled={reStarting} onClick={() => void runRetranscribe()}>
              {reStarting ? <><Spinner /> Starting…</> : "Re-transcribe"}
            </button>
            <button className="btn btn-quiet btn-sm" disabled={reStarting} onClick={() => setRetranscribing(false)}>Cancel</button>
          </div>
          {speakerError && <div className="alert danger" role="alert"><span className="alert-body">{speakerError}</span></div>}
        </div>
      )}
      {m.segments.length > 0 && (
        <div className="card card-pad speakers-card">
          <div className="speakers-head">
            <Icon name="users" />
            <strong>Speakers</strong>
            <span className="faint">Name a speaker to relabel them. Click a name in the transcript to fix one line.</span>
          </div>
          <div className="speaker-chips">
            {speakers.map((sp) => (
              <input
                key={sp + (m.speakerNames?.[sp] ?? "")}
                className={"speaker-chip" + (sp === "me" ? " me" : "")}
                aria-label={`Name for ${speakerLabel(sp)}`}
                defaultValue={m.speakerNames?.[sp] ?? ""}
                placeholder={speakerLabel(sp)}
                list={sp !== "me" && suggestions.length ? `people-${m.id}` : undefined}
                onFocus={() => setFocusedSpeaker(sp)}
                onBlur={(e) => {
                  setFocusedSpeaker((cur) => (cur === sp ? null : cur));
                  if (e.target.value.trim() !== (m.speakerNames?.[sp] ?? "")) renameSpeaker(sp, e.target.value);
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter") (e.target as HTMLInputElement).blur();
                }}
              />
            ))}
          </div>
          {suggestions.length > 0 && (
            <>
              <datalist id={`people-${m.id}`}>
                {suggestions.map((n) => <option key={n} value={n} />)}
              </datalist>
              <div className="speaker-suggest" role="group" aria-label="Suggested names">
                <span className="faint">{suggestFor ? `${speakerLabel(suggestFor, m.speakerNames)} is` : "In this meeting:"}</span>
                {suggestions.map((n) => (
                  <button
                    key={n}
                    className="chip"
                    disabled={!suggestFor}
                    title={suggestFor ? `Name ${speakerLabel(suggestFor, m.speakerNames)} ${n}` : "Click a speaker first"}
                    // Keep the speaker field focused so the click names that speaker.
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() => {
                      if (!suggestFor) return;
                      // Drop any half-typed text so the field's blur doesn't save it too.
                      const field = document.activeElement;
                      if (field instanceof HTMLInputElement && field.classList.contains("speaker-chip")) {
                        field.value = field.defaultValue;
                        field.blur();
                      }
                      setFocusedSpeaker(null);
                      void renameSpeaker(suggestFor, n);
                    }}
                  >
                    {n}
                  </button>
                ))}
              </div>
            </>
          )}
          <div className="speakers-foot">
            <label className="check">
              <input type="checkbox" checked={rememberVoice} onChange={(e) => setRememberVoice(e.target.checked)} />
              Recognize named voices in future meetings
            </label>
            <span className="spacer" />
            {speakers.length >= 2 && (
              <button
                className="btn btn-quiet btn-sm"
                onClick={() => {
                  setMerging((v) => !v);
                  if (!merging) {
                    setMergeFrom(speakers[speakers.length - 1] ?? "");
                    setMergeInto(speakers[0] ?? "");
                  }
                }}
              >
                {merging ? "Cancel merge" : "Merge speakers…"}
              </button>
            )}
            {canPolish && (
              <button className="btn btn-quiet btn-sm" disabled={polishing} onClick={() => void runPolish()}>
                {polishing ? <><Spinner /> Polishing…</> : "Polish transcript"}
              </button>
            )}
            {canRedetect && (
              <>
                <select className="select select-sm" aria-label="Number of people" value={reCount} onChange={(e) => setReCount(e.target.value)}>
                  <option value="">Any number of people</option>
                  {[1, 2, 3, 4, 5, 6, 7, 8].map((n) => (
                    <option key={n} value={String(n)}>
                      {n} {n === 1 ? "person" : "people"}
                      {countHint?.count === n ? (countHint.from === "call" ? " (on the call)" : " (invited)") : ""}
                    </option>
                  ))}
                </select>
                <button className="btn btn-quiet btn-sm" disabled={reDetecting} onClick={reDetect}>
                  {reDetecting ? <><Spinner /> Detecting…</> : "Re-detect speakers"}
                </button>
              </>
            )}
          </div>
          {merging && speakers.length >= 2 && (
            <div className="speaker-correction" role="group" aria-label="Merge speakers">
              <span className="faint">Merge</span>
              <select aria-label="Speaker to merge" className="select select-sm" value={mergeFrom} onChange={(e) => setMergeFrom(e.target.value)}>
                {speakers.map((sp) => (
                  <option key={sp} value={sp}>{speakerLabel(sp, m.speakerNames)}</option>
                ))}
              </select>
              <span className="faint">into</span>
              <select aria-label="Target speaker" className="select select-sm" value={mergeInto} onChange={(e) => setMergeInto(e.target.value)}>
                {speakers.filter((sp) => sp !== mergeFrom).map((sp) => (
                  <option key={sp} value={sp}>{speakerLabel(sp, m.speakerNames)}</option>
                ))}
              </select>
              <button className="btn btn-secondary btn-sm" disabled={speakerSaving || !mergeFrom || !mergeInto || mergeFrom === mergeInto} onClick={() => void mergeSpeakers()}>
                {speakerSaving ? "Merging…" : "Merge"}
              </button>
            </div>
          )}
          {speakerError && <div className="alert danger" role="alert"><span className="alert-body">{speakerError}</span></div>}
          {polishNotice && (
            <div className="alert" role="status">
              <Icon name="check" />
              <span className="alert-body">{polishNotice}</span>
              <div className="alert-actions"><button className="btn btn-quiet btn-sm" onClick={() => setPolishNotice(null)}>Dismiss</button></div>
            </div>
          )}
        </div>
      )}
      {fix && (
        <div className="alert fix-bar" role="status">
          <Icon name="pencil" />
          <span className="alert-body">Changed “{fix.from}” to “{fix.to}”.</span>
          <div className="alert-actions">
            {fix.count > 0 && <button className="btn btn-quiet btn-sm" onClick={() => applyFix(false)}>Fix {fix.count} more</button>}
            <button className="btn btn-secondary btn-sm" onClick={() => applyFix(true)}>{fix.count > 0 ? "Fix and remember" : "Remember"}</button>
            <button className="btn btn-quiet btn-sm" onClick={() => setFix(null)}>Dismiss</button>
          </div>
        </div>
      )}
      {segments.length === 0 ? (
        <p className="empty-state compact">This meeting has no transcript.</p>
      ) : (
        <div className="transcript detail-transcript">
          {segments.map((s, i) => {
            const lineTags = tags.filter((tag) => tag.segment === s);
            const cont = i > 0 && segments[i - 1].speaker === s.speaker && correcting !== s.id;
            return (
              <div
                className={"line" + (s.speaker === "me" ? " me" : "") + (cont ? " cont" : "") + (i === playingIdx ? " playing" : "") + (lineTags.length ? " tagged" : "")}
                key={s.id ?? i}
                ref={(el) => {
                  if (el && s.id != null) lineRefs.current.set(s.id, el);
                }}
              >
                <div className="line-who">
                  <button className="line-speaker" title="Correct speaker" onClick={() => { setCorrecting(correcting === s.id ? null : s.id ?? null); setWholeSpeaker(false); }}>
                    {speakerLabel(s.speaker, m.speakerNames)}
                  </button>
                  <button className="line-time" onClick={() => jump(s.startMs)} title={m.hasAudio ? "Play from here" : undefined} disabled={!m.hasAudio}>
                    {clock(s.startMs)}
                  </button>
                  {lineTags.map((tag) => (
                    <button className="tag-time" key={tag.id} disabled={!m.hasAudio}
                      title={m.hasAudio ? "Play from this tag" : "Tagged moment"}
                      onClick={() => jump(tag.atMs, s)}>
                      <Icon name="tag" size={13} />{clock(tag.atMs)}
                    </button>
                  ))}
                </div>
                <div className="line-body">
                  <span
                    className="line-text"
                    contentEditable
                    suppressContentEditableWarning
                    title="Click to edit"
                    onBlur={(e) => saveSegment(s, e.currentTarget.textContent || "")}
                  >
                    {s.text}
                  </span>
                  {correcting === s.id && (
                    <div className="speaker-correction">
                      <select aria-label="Assign speaker" className="select select-sm" value="" disabled={speakerSaving} onChange={(e) => { if (e.target.value) void correctSpeaker(s, e.target.value, null); }}>
                        <option value="">Choose a speaker…</option>
                        {speakers.filter((sp) => sp !== s.speaker).map((sp) => <option key={sp} value={sp}>{speakerLabel(sp, m.speakerNames)}</option>)}
                      </select>
                      <input aria-label="New speaker name" className="input" placeholder="Or type a new name" value={correctionName} onChange={(e) => setCorrectionName(e.target.value)} />
                      <button className="btn btn-secondary btn-sm" disabled={speakerSaving || !correctionName.trim()} onClick={() => void correctSpeaker(s, null, correctionName)}>Save</button>
                      <button className="btn btn-quiet btn-sm" onClick={() => setCorrecting(null)}>Cancel</button>
                      <label className="check"><input type="checkbox" checked={wholeSpeaker} onChange={(e) => setWholeSpeaker(e.target.checked)} /> Apply to all their lines</label>
                    </div>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </>
  );

  const notesTab = (
    <section aria-label="Your notes">
      {notesSave.error && (
        <div className="alert danger" role="alert">
          <span className="alert-body">{notesSave.error}</span>
          <div className="alert-actions"><button className="btn btn-quiet btn-sm" onClick={notesSave.flush}>Try again</button></div>
        </div>
      )}
      <textarea
        className="textarea notes-editor"
        aria-label="Your notes"
        value={notes}
        onChange={(e) => { setNotes(e.target.value); notesSave.save(e.target.value); }}
        onBlur={notesSave.flush}
        placeholder="Anything you jot here is saved with this meeting and shapes the summary."
      />
      <p className="faint notes-status" role="status">{notesSave.saving ? "Saving…" : "Saved on this Mac"}</p>
    </section>
  );

  return (
    <div className="meet-detail">
      <div className="detail-head">
        <div className="detail-title">
          <input
            className="title-input"
            aria-label="Meeting title"
            value={m.title}
            placeholder="Untitled meeting"
            onChange={(e) => p.onMeeting({ ...m, title: e.target.value })}
            onBlur={() => api.renameMeeting(m.id, m.title).catch((e) => console.error(e))}
          />
          <div className="detail-meta">
            {new Date(m.startedAt).toLocaleDateString([], { weekday: "short", month: "short", day: "numeric" })} · {new Date(m.startedAt).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })} · {elapsed(m.startedAt, m.endedAt)}
            {people.length > 0 && <> · {people.join(", ")}</>}
          </div>
        </div>
        <button className="btn btn-secondary btn-sm" onClick={copyMarkdown}>
          <Icon name={copied ? "check" : "copy"} />
          {copied ? "Copied" : "Copy as Markdown"}
        </button>
        <MoreMenu
          label="Meeting actions"
          items={[
            ...(canWrite ? [{ label: summaryText ? "Rewrite summary" : "Write summary", icon: "refresh" as const, onSelect: () => p.onSummarize(template || undefined), disabled: p.summarizing }] : []),
            ...(summaryText && !p.summarizing ? [{ label: "Edit summary", icon: "pencil" as const, onSelect: () => { setTab("summary"); setEditingSummary(true); } }] : []),
            ...(canPolish ? [{ label: polishing ? "Polishing transcript…" : "Polish transcript", icon: "sparkle" as const, onSelect: () => { setTab("transcript"); void runPolish(); }, disabled: polishing }] : []),
            ...(canRetranscribe ? [{ label: "Re-transcribe…", icon: "refresh" as const, onSelect: () => { setTab("transcript"); setRetranscribing(true); } }] : []),
            ...(canRedetect ? [{ label: "Re-detect speakers…", icon: "users" as const, onSelect: () => setTab("transcript") }] : []),
            { label: "Export Markdown (.md)…", icon: "download", separatorBefore: true, onSelect: () => void exportFile("md") },
            { label: "Export Plain Text (.txt)…", icon: "download", onSelect: () => void exportFile("txt") },
            ...(m.segments.length > 0 ? [{ label: "Export Subtitles (.srt)…", icon: "download" as const, onSelect: () => void exportFile("srt") }] : []),
            { label: "Export JSON (.json)…", icon: "download", onSelect: () => void exportFile("json") },
            { label: "Delete meeting…", icon: "trash", danger: true, separatorBefore: true, onSelect: askDelete },
          ]}
        />
      </div>

      <div className="tabs detail-tabs" role="tablist">
        <button role="tab" aria-selected={tab === "summary"} onClick={() => setTab("summary")}>Summary</button>
        <button role="tab" aria-selected={tab === "transcript"} onClick={() => setTab("transcript")}>
          Transcript<span className="count">{m.segments.length || ""}</span>
        </button>
        <button role="tab" aria-selected={tab === "notes"} onClick={() => setTab("notes")}>Your notes</button>
      </div>

      <div key={tab} className="detail-body">
        {tab === "summary" ? summaryTab : tab === "transcript" ? transcriptTab : notesTab}
      </div>

      {m.hasAudio && (player.atMs != null || player.loading) && (
        <div className="player" role="region" aria-label="Audio player">
          <button className="btn btn-primary btn-icon btn-sm" onClick={player.toggle} disabled={player.loading} aria-label={player.playing ? "Pause" : "Play"}>
            {player.loading ? <Spinner /> : <Icon name={player.playing ? "pause" : "play"} />}
          </button>
          <time>{player.atMs != null ? clock(player.atMs) : ""}</time>
          {player.error && <span className="player-error">{player.error}</span>}
          <span className="spacer" />
          <button className="btn btn-quiet btn-icon btn-sm" onClick={player.stop} aria-label="Close player">
            <Icon name="x" />
          </button>
        </div>
      )}
      {dialog}
    </div>
  );
}
