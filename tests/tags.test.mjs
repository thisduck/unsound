import { test } from "node:test";
import assert from "node:assert/strict";
import { taggedSegment } from "../src/meetings/format.ts";

test("tags follow the most recent speaker through pauses and switch at the next start", () => {
  const lines = [{ startMs: 100, endMs: 300 }, { startMs: 500, endMs: 600 }];
  assert.equal(taggedSegment(lines, 400), lines[0]);
  assert.equal(taggedSegment(lines, 500), lines[1]);
  assert.equal(taggedSegment(lines, 700), lines[1]);
  assert.equal(taggedSegment(lines, 0), lines[0]);
  assert.equal(taggedSegment([], 100), undefined);
});
