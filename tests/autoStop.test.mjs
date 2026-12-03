import { test } from "node:test";
import assert from "node:assert/strict";
import { createAutoStopController } from "../src/meetings/autoStop.ts";

test("auto-stop counts down cleanly and triggers stop at zero", () => {
  const ctl = createAutoStopController();
  let t = 1_000;
  assert.deepEqual(ctl.arm("Zoom", t, 3), { active: true, app: "Zoom", remainingSecs: 3 });

  t += 1_000;
  assert.deepEqual(ctl.tick(t), { state: { active: true, app: "Zoom", remainingSecs: 2 }, shouldStop: false });
  t += 1_000;
  assert.deepEqual(ctl.tick(t), { state: { active: true, app: "Zoom", remainingSecs: 1 }, shouldStop: false });
  t += 1_000;
  const final = ctl.tick(t);
  assert.equal(final.shouldStop, true);
  assert.equal(ctl.state().active, false);
});

test("sleep gap resets countdown instead of stopping on wake", () => {
  const ctl = createAutoStopController();
  let t = 10_000;
  ctl.arm("Meet", t, 5);
  t += 2_000;
  assert.equal(ctl.tick(t).state.remainingSecs, 3);
  // 2-minute laptop sleep
  t += 120_000;
  const wake = ctl.tick(t);
  assert.equal(wake.shouldStop, false);
  assert.equal(wake.state.remainingSecs, 5);
});

test("remote speech or manual Keep cancels the countdown", () => {
  const ctl = createAutoStopController();
  ctl.arm("Teams", 0, 10);
  assert.equal(ctl.onRemoteSpeech().active, false);
  assert.equal(ctl.tick(15_000).shouldStop, false);

  ctl.arm("Teams", 20_000, 10);
  assert.equal(ctl.cancel().active, false);
  assert.equal(ctl.tick(35_000).shouldStop, false);
});
