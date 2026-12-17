import assert from "node:assert/strict";
import { test } from "node:test";

import { LineBuffer, Usage, applyEvent, coverage, summarize } from "../src/moeviz/web/core.js";

// Three tokens, two layers, four experts, two picked per layer.
//            layer 0   layer 1
const TOPK = [
  [[0, 3], [2, 3]],
  [[1, 2], [3, 0]],
  [[0, 1], [3, 2]],
];
const trace = { meta: { n_layers: 2, n_experts: 4 }, tokens: [{}, {}, {}], topk: TOPK };

function usageAt(position) {
  const usage = new Usage(2, 4);
  usage.seek(trace, position);
  return Array.from(usage.counts);
}

test("before the first token no expert has been used", () => {
  assert.deepEqual(usageAt(0), [0, 0, 0, 0, 0, 0, 0, 0]);
});

test("usage counts how often each expert was picked up to the position", () => {
  //                             layer 0      layer 1
  assert.deepEqual(usageAt(2), [1, 1, 1, 1, 1, 0, 1, 2]);
  assert.deepEqual(usageAt(3), [2, 2, 1, 1, 1, 0, 2, 3]);
});

test("seeking backwards removes the tokens that are no longer included", () => {
  const usage = new Usage(2, 4);
  usage.seek(trace, 3);
  usage.seek(trace, 1);

  assert.deepEqual(Array.from(usage.counts), [1, 0, 0, 1, 0, 0, 1, 1]);
  assert.equal(usage.position, 1);
});

test("seeking past the end stops at the last token", () => {
  const usage = new Usage(2, 4);
  usage.seek(trace, 99);

  assert.equal(usage.position, 3);
  assert.deepEqual(Array.from(usage.counts), [2, 2, 1, 1, 1, 0, 2, 3]);
});

test("summary counts used and never-used experts overall and per layer", () => {
  const s = summarize([2, 2, 1, 1, 1, 0, 2, 3], 2, 4, 3);

  assert.equal(s.touched, 7);
  assert.equal(s.never, 1);
  assert.deepEqual(s.perLayerTouched, [4, 3]);
  assert.equal(s.maxCount, 3);
});

test("summary ranks experts by use, most used first, with their share of tokens", () => {
  const s = summarize([2, 2, 1, 1, 1, 0, 2, 3], 2, 4, 3);

  assert.deepEqual(s.ranked.slice(0, 4), [
    { layer: 1, expert: 3, count: 3, share: 1 },
    { layer: 0, expert: 0, count: 2, share: 2 / 3 },
    { layer: 0, expert: 1, count: 2, share: 2 / 3 },
    { layer: 1, expert: 2, count: 2, share: 2 / 3 },
  ]);
  assert.equal(s.ranked.length, 7, "experts that were never used are not ranked");
});

test("coverage is how many of the most-used experts account for a share of all picks", () => {
  // 12 picks in all; sorted counts 3 2 2 2 1 1 1 0 -> running total 3 5 7 9 10 11 12
  assert.deepEqual(coverage([2, 2, 1, 1, 1, 0, 2, 3], [0.5, 0.8, 0.95]), [3, 5, 7]);
});

test("coverage of a run with no picks yet is zero experts", () => {
  assert.deepEqual(coverage([0, 0, 0, 0], [0.5, 0.8]), [0, 0]);
});

test("line buffer returns whole lines and keeps an unfinished one for the next chunk", () => {
  const buffer = new LineBuffer();

  assert.deepEqual(buffer.push('{"a":1}\n{"b"'), ['{"a":1}']);
  assert.deepEqual(buffer.push(':2}\n\n{"c":3}\n'), ['{"b":2}', '{"c":3}']);
});

test("live events build the same trace a saved run has", () => {
  let live = null;
  const meta = { model: "tiny", n_layers: 2, n_experts: 4, top_k: 2, prompt: "Hi" };
  const events = [
    { type: "start", meta },
    { type: "token", index: 0, kind: "prompt", text: "Hi", id: 11, topk: TOPK[0], weights: [[0.9, 0.1], [0.7, 0.3]] },
    { type: "token", index: 1, kind: "gen", text: " there", id: 12, topk: TOPK[1], weights: [[0.6, 0.4], [0.5, 0.5]] },
    { type: "done", id: "20260101-000000-000000", meta: { ...meta, finish_reason: "length" } },
  ];
  for (const event of events) live = applyEvent(live, event);

  assert.deepEqual(live, {
    id: "20260101-000000-000000",
    meta: { ...meta, finish_reason: "length" },
    tokens: [
      { text: "Hi", id: 11, kind: "prompt" },
      { text: " there", id: 12, kind: "gen" },
    ],
    topk: [TOPK[0], TOPK[1]],
    weights: [[[0.9, 0.1], [0.7, 0.3]], [[0.6, 0.4], [0.5, 0.5]]],
  });
});

test("an error event leaves the tokens received so far and records the message", () => {
  let live = applyEvent(null, { type: "start", meta: { n_layers: 2, n_experts: 4 } });
  live = applyEvent(live, { type: "token", index: 0, kind: "prompt", text: "Hi", id: 11, topk: TOPK[0], weights: [] });
  live = applyEvent(live, { type: "error", message: "ran out of memory" });

  assert.equal(live.tokens.length, 1);
  assert.equal(live.error, "ran out of memory");
});
