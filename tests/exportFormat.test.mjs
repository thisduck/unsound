import { test } from "node:test";
import assert from "node:assert/strict";
import {
  meetingExportFilename,
  meetingJson,
  meetingPlainText,
  meetingSrt,
} from "../src/meetings/format.ts";

const sample = {
  id: "m-1",
  title: "Q4 Architecture Review!",
  startedAt: "2026-12-03T15:00:00.000Z",
  endedAt: "2026-12-03T15:30:00.000Z",
  summary: "## Overview\nWe moved to Parakeet v3.",
  notes: "- check latency",
  sttModel: "parakeet-tdt-0.6b-v3",
  llmModel: "qwen3-4b",
  lang: "en",
  segmentCount: 2,
  attendees: ["Priya", "Marcus"],
  speakerNames: { "them:0": "Priya" },
  actionItems: [
    { id: 1, text: "Run evals", owner: "Priya", due: "Friday", done: false, manual: false, createdAt: "", meetingTitle: "" },
  ],
  segments: [
    { id: 2, speaker: "them:0", source: "system", startMs: 65_250, endMs: 69_000, text: "Latency dropped by half." },
    { id: 1, speaker: "me", source: "mic", startMs: 1_000, endMs: 4_500, text: "Let's review the benchmarks." },
  ],
};

test("export filename slugifies title and prefixes ISO date", () => {
  assert.equal(meetingExportFilename(sample, "srt"), "2026-12-03-q4-architecture-review.srt");
  assert.equal(meetingExportFilename({ ...sample, title: "" }, "md"), "2026-12-03-untitled-meeting.md");
});

test("SRT export sorts chronologically with valid HH:MM:SS,mmm timestamps", () => {
  const srt = meetingSrt(sample);
  assert.match(srt, /^1\n00:00:01,000 --> 00:00:04,500\nYou: Let's review the benchmarks\./);
  assert.match(srt, /\n\n2\n00:01:05,250 --> 00:01:09,000\nPriya: Latency dropped by half\.$/);
});

test("plain text and JSON exports preserve resolved speaker names and items", () => {
  const txt = meetingPlainText(sample);
  assert.match(txt, /\[0:01\] You: Let's review the benchmarks\./);
  assert.match(txt, /\[1:05\] Priya: Latency dropped by half\./);
  assert.match(txt, /\[ \] Run evals \(Priya, Friday\)/);

  const parsed = JSON.parse(meetingJson(sample));
  assert.equal(parsed.segments[0].speaker, "You");
  assert.equal(parsed.segments[1].speaker, "Priya");
  assert.equal(parsed.actionItems.length, 1);
});
