import type { Meeting, Segment } from "../api";

/// Segments are sorted by start time. A tag during a pause refers to
/// what was just said, even when speech resumes much later.
export function taggedSegment(segments: Segment[], atMs: number) {
  let index = 0;
  while (index + 1 < segments.length && segments[index + 1].startMs <= atMs) index++;
  return segments[index];
}

/// Format a millisecond offset as m:ss (or h:mm:ss) without pulling Tauri runtime imports.
function formatClock(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  return h
    ? `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`
    : `${m}:${String(r).padStart(2, "0")}`;
}

/// How a segment's speaker is shown. A per-meeting name wins; otherwise "You"
/// for the mic, "Speaker N" for a detected participant (`them:0` → Speaker 1),
/// else "Them".
export function speakerLabel(speaker: string, names?: Record<string, string>): string {
  const custom = names?.[speaker];
  if (custom) return custom;
  if (speaker === "me") return "You";
  const m = speaker.match(/^them:(\d+)$/);
  if (m) return `Speaker ${Number(m[1]) + 1}`;
  if (speaker.startsWith("manual:")) return `Participant ${speaker.slice(7)}`;
  return "Them";
}

/// A meeting's length as people say it: "42 min", "1 h 5 min", "40 s".
export function elapsed(startedAt: string, endedAt?: string | null): string {
  const start = new Date(startedAt).getTime();
  const end = endedAt ? new Date(endedAt).getTime() : Date.now();
  const secs = Math.max(0, Math.round((end - start) / 1000));
  if (secs < 60) return `${secs} s`;
  const mins = Math.round(secs / 60);
  if (mins < 60) return `${mins} min`;
  return `${Math.floor(mins / 60)} h${mins % 60 ? ` ${mins % 60} min` : ""}`;
}

/// The whole meeting as shareable Markdown.
export function meetingMarkdown(m: Meeting): string {
  const out: string[] = [`# ${m.title || "Untitled meeting"}`, ""];
  out.push(`_${new Date(m.startedAt).toLocaleString()} · ${elapsed(m.startedAt, m.endedAt)}_`, "");
  if (m.attendees?.length) out.push(`**Attendees:** ${m.attendees.join(", ")}`, "");
  if (m.summary.trim()) out.push(m.summary.trim(), "");
  const items = m.actionItems ?? [];
  if (items.length) {
    out.push("## Action items", "");
    for (const it of items) {
      const meta = [it.owner, it.due].filter(Boolean).join(", ");
      out.push(it.ignored ? `- ~~${it.text}~~ (ignored)${meta ? ` (${meta})` : ""}` : `- [${it.done ? "x" : " "}] ${it.text}${meta ? ` (${meta})` : ""}`);
    }
    out.push("");
  }
  if (m.notes.trim()) out.push("## Your notes", "", m.notes.trim(), "");
  if (m.segments.length) {
    out.push("## Transcript", "");
    for (const s of [...m.segments].sort((a, b) => a.startMs - b.startMs)) {
      out.push(`**${speakerLabel(s.speaker, m.speakerNames)}** (${formatClock(s.startMs)}): ${s.text}`);
    }
  }
  return out.join("\n");
}

export const SUMMARY_TEMPLATES: { id: string; label: string }[] = [
  { id: "", label: "Standard" },
  { id: "one_on_one", label: "1:1 Check-in" },
  { id: "standup", label: "Standup / Sync" },
  { id: "design_review", label: "Technical / Design Review" },
  { id: "sales", label: "Customer / Sales Call" },
  { id: "interview", label: "Interview" },
];

/// Safe filename stem for exporting a meeting.
export function meetingExportFilename(m: Meeting, ext: string): string {
  const date = (m.startedAt || "").slice(0, 10) || "meeting";
  const slug = (m.title || "untitled-meeting")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 48) || "meeting";
  return `${date}-${slug}.${ext}`;
}

/// Plain-text export: clean summary, action items, notes, and timestamped transcript.
export function meetingPlainText(m: Meeting): string {
  const out: string[] = [m.title || "Untitled meeting", `${new Date(m.startedAt).toLocaleString()} · ${elapsed(m.startedAt, m.endedAt)}`, ""];
  if (m.attendees?.length) out.push(`Attendees: ${m.attendees.join(", ")}`, "");
  if (m.summary.trim()) out.push("SUMMARY", m.summary.trim(), "");
  const items = m.actionItems ?? [];
  if (items.length) {
    out.push("ACTION ITEMS");
    for (const it of items) {
      const meta = [it.owner, it.due].filter(Boolean).join(", ");
      const box = it.ignored ? "[ignored]" : it.done ? "[x]" : "[ ]";
      out.push(`${box} ${it.text}${meta ? ` (${meta})` : ""}`);
    }
    out.push("");
  }
  if (m.notes.trim()) out.push("YOUR NOTES", m.notes.trim(), "");
  if (m.segments.length) {
    out.push("TRANSCRIPT");
    for (const s of [...m.segments].sort((a, b) => a.startMs - b.startMs)) {
      out.push(`[${formatClock(s.startMs)}] ${speakerLabel(s.speaker, m.speakerNames)}: ${s.text}`);
    }
  }
  return out.join("\n");
}

function srtTime(ms: number): string {
  const clamped = Math.max(0, Math.round(ms));
  const h = Math.floor(clamped / 3_600_000);
  const min = Math.floor((clamped % 3_600_000) / 60_000);
  const sec = Math.floor((clamped % 60_000) / 1000);
  const frac = clamped % 1000;
  return `${String(h).padStart(2, "0")}:${String(min).padStart(2, "0")}:${String(sec).padStart(2, "0")},${String(frac).padStart(3, "0")}`;
}

/// SubRip (.srt) subtitle export of the meeting transcript.
export function meetingSrt(m: Meeting): string {
  const sorted = [...m.segments].sort((a, b) => a.startMs - b.startMs);
  return sorted
    .map((s, i) => {
      const end = Math.max(s.endMs, s.startMs + 500);
      return `${i + 1}\n${srtTime(s.startMs)} --> ${srtTime(end)}\n${speakerLabel(s.speaker, m.speakerNames)}: ${s.text.trim()}`;
    })
    .join("\n\n");
}

/// Structured JSON export with resolved speaker labels.
export function meetingJson(m: Meeting): string {
  const sorted = [...m.segments].sort((a, b) => a.startMs - b.startMs);
  return JSON.stringify(
    {
      id: m.id,
      title: m.title || "Untitled meeting",
      startedAt: m.startedAt,
      endedAt: m.endedAt ?? null,
      attendees: m.attendees ?? [],
      summary: m.summary,
      notes: m.notes,
      actionItems: m.actionItems ?? [],
      segments: sorted.map((s) => ({
        startMs: s.startMs,
        endMs: s.endMs,
        speaker: speakerLabel(s.speaker, m.speakerNames),
        speakerKey: s.speaker,
        source: s.source,
        text: s.text,
      })),
    },
    null,
    2,
  );
}

/// Split a « »-marked FTS snippet into plain and highlighted runs.
export function snippetParts(snippet: string): { text: string; hit: boolean }[] {
  const out: { text: string; hit: boolean }[] = [];
  const re = /«([^»]*)»/g;
  let last = 0;
  for (const m of snippet.matchAll(re)) {
    const at = m.index ?? 0;
    if (at > last) out.push({ text: snippet.slice(last, at), hit: false });
    out.push({ text: m[1], hit: true });
    last = at + m[0].length;
  }
  if (last < snippet.length) out.push({ text: snippet.slice(last), hit: false });
  return out;
}
