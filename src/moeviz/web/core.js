// Viewer logic with no DOM in it, so it can be tested with `node --test`.
//
// A trace is { id, meta, tokens: [{text, id, kind}], topk: [token][layer][k], weights: same shape }.
// Expert (layer, e) lives at index layer * n_experts + e in a flat counts array.

/** How often each expert has been picked by the tokens before `position`. Cheap to move around. */
export class Usage {
  constructor(nLayers, nExperts) {
    this.nExperts = nExperts;
    this.counts = new Uint32Array(nLayers * nExperts);
    this.position = 0;
  }

  /** Make `counts` cover tokens [0, position), adding or removing only the tokens in between. */
  seek(trace, position) {
    const target = Math.max(0, Math.min(Math.floor(position), trace.topk.length));
    while (this.position < target) this.#apply(trace.topk[this.position++], 1);
    while (this.position > target) this.#apply(trace.topk[--this.position], -1);
  }

  #apply(tokenPicks, delta) {
    for (let layer = 0; layer < tokenPicks.length; layer++) {
      for (const expert of tokenPicks[layer]) this.counts[layer * this.nExperts + expert] += delta;
    }
  }
}

/** Headline numbers for a counts array: who was used, who never was, and the ranking. */
export function summarize(counts, nLayers, nExperts, tokens) {
  const perLayerTouched = new Array(nLayers).fill(0);
  const ranked = [];
  let maxCount = 0;
  for (let layer = 0; layer < nLayers; layer++) {
    for (let expert = 0; expert < nExperts; expert++) {
      const count = counts[layer * nExperts + expert];
      if (count === 0) continue;
      perLayerTouched[layer]++;
      if (count > maxCount) maxCount = count;
      ranked.push({ layer, expert, count, share: tokens ? count / tokens : 0 });
    }
  }
  ranked.sort((a, b) => b.count - a.count || a.layer - b.layer || a.expert - b.expert);
  return { touched: ranked.length, never: nLayers * nExperts - ranked.length, perLayerTouched, maxCount, ranked };
}

/** For each share in `shares`: how many of the most-used experts it takes to cover that share of all picks. */
export function coverage(counts, shares) {
  const sorted = Array.from(counts).sort((a, b) => b - a);
  const total = sorted.reduce((sum, c) => sum + c, 0);
  return shares.map((share) => {
    if (total === 0) return 0;
    let running = 0;
    let experts = 0;
    while (running < share * total) running += sorted[experts++];
    return experts;
  });
}

/** Splits a stream of text chunks into whole lines; an unfinished line waits for the next chunk. */
export class LineBuffer {
  #rest = "";

  push(chunk) {
    const lines = (this.#rest + chunk).split("\n");
    this.#rest = lines.pop();
    return lines.filter((line) => line.length > 0);
  }
}

/** Fold one event of a live run into the trace being built. Ends up shaped like a saved run. */
export function applyEvent(trace, event) {
  if (event.type === "start") return { id: null, meta: event.meta, tokens: [], topk: [], weights: [] };
  if (event.type === "token") {
    trace.tokens.push({ text: event.text, id: event.id, kind: event.kind });
    trace.topk.push(event.topk);
    trace.weights.push(event.weights);
  } else if (event.type === "done") {
    trace.id = event.id;
    trace.meta = event.meta;
  } else if (event.type === "error") {
    trace.error = event.message;
  }
  return trace;
}
