import assert from "node:assert/strict";
import { test } from "node:test";

import { duration, ticks } from "./format.ts";
import { align, begins } from "./reading.ts";

const show = (read: string, truth: string) =>
  align(read, truth).map((p) => `${p.truth || "-"}${p.read || "-"}`);

test("wrong, missing and made-up characters", () => {
  assert.deepEqual(show("cot", "cat"), ["cc", "ao", "tt"]);
  assert.deepEqual(show("ct", "cat"), ["cc", "a-", "tt"]);
  assert.deepEqual(show("xcat", "cat"), ["-x", "cc", "aa", "tt"]);
  assert.deepEqual(show("", "ab"), ["a-", "b-"]);
  assert.deepEqual(show("", ""), []);
});

test("a pair of texts differs in as many places as its edit distance", () => {
  assert.equal(align("kitten", "sitting").filter((p) => p.read !== p.truth).length, 3);
});

test("a repeated step is the same letter, and a blank makes it a new one", () => {
  const steps = ["", "l", "l", "", "l", "o"].map((character) => ({ character }));
  assert.deepEqual(begins(steps), [false, true, false, false, true, true]);
});

test("durations and ticks", () => {
  assert.equal(duration(12.4), "12 s");
  assert.equal(duration(330), "6 min");
  assert.equal(duration(7500), "2 h 5 min");
  assert.deepEqual(ticks(0, 1), [0, 0.5, 1]);
  assert.deepEqual(ticks(0, 100), [0, 50, 100]);
});
