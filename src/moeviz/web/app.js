// The viewer: a player over one trace (a saved run, or a live run that is still growing).
// Position `pos` is in tokens. Tokens before floor(pos) are counted as usage; the token at
// floor(pos) is "in flight" and its fraction is how far down the layers it has got.

import { LineBuffer, Usage, applyEvent, coverage, summarize } from "./core.js";

const $ = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("ko-KR");
const TAIL = 2; // beats a token rests after the last layer before the next one starts
const RANK_SHORT = 12;
// Blue ramp from the chart palette. Light surfaces run pale to deep; dark surfaces the other way,
// so "used a little" always sits closest to the background.
const RAMP = {
  light: ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"],
  dark: ["#184f95", "#1c5cab", "#256abf", "#2a78d6", "#3987e5", "#5598e7", "#6da7ec", "#86b6ef", "#9ec5f4", "#b7d3f6", "#cde2fb"],
};
const darkQuery = matchMedia("(prefers-color-scheme: dark)");
const calmQuery = matchMedia("(prefers-reduced-motion: reduce)");

const state = {
  engine: null,
  runs: [],
  trace: null, // the run on screen
  liveTrace: null, // the run being generated, if any (may or may not be the one on screen)
  usage: null, // counts for tokens before the playhead
  head: null, // counts for every token received; sets the colour and size scale
  scaleMax: 1,
  pos: 0,
  playing: false,
  speed: 4,
  follow: false, // stay on the newest token of a live run
  showFlight: true,
  hover: null, // { layer, expert }
  rankAll: false,
  cursor: -1, // token marked in the strip
  dirty: true,
  panelsAt: 0,
  panelsFor: -1,
};

const tokenCount = () => (state.trace ? state.trace.topk.length : 0);
const onLiveRun = () => state.liveTrace !== null && state.trace === state.liveTrace;
const changed = () => {
  state.dirty = true;
  state.panelsFor = -1;
  syncControls();
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// ---- colours ---------------------------------------------------------------------------------

let themeCache = null;
function theme() {
  if (themeCache) return themeCache;
  const css = getComputedStyle(document.documentElement);
  const read = (name) => css.getPropertyValue(name).trim();
  const steps = darkQuery.matches ? RAMP.dark : RAMP.light;
  $("legendRamp").style.background = `linear-gradient(to right, ${steps.join(", ")})`;
  themeCache = {
    ink: read("--ink"), ink2: read("--ink-2"), muted: read("--muted"), hair: read("--hair"),
    axis: read("--axis"), flight: read("--flight"), data: read("--data"),
    ramp: steps.map((hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16))),
  };
  return themeCache;
}
darkQuery.addEventListener("change", () => {
  themeCache = null;
  state.dirty = true;
});

function rampColor(ramp, t) {
  const x = Math.max(0, Math.min(1, t)) * (ramp.length - 1);
  const i = Math.min(ramp.length - 2, Math.floor(x));
  const mix = (k) => Math.round(ramp[i][k] + (ramp[i + 1][k] - ramp[i][k]) * (x - i));
  return `rgb(${mix(0)}, ${mix(1)}, ${mix(2)})`;
}

// ---- the grid --------------------------------------------------------------------------------

function geometry(nLayers, nExperts) {
  const width = $("grid").clientWidth;
  const left = 30, right = 92, top = 20;
  const cell = Math.max(8, Math.min(24, Math.floor((width - left - right) / nExperts)));
  const rowH = Math.max(20, Math.min(30, cell + 9));
  return {
    width, left, top, cell, rowH,
    rMin: 1.8, rMax: Math.min(7.5, cell / 2 - 1),
    plotRight: left + nExperts * cell,
    height: top + nLayers * rowH + 8,
  };
}

function draw() {
  const trace = state.trace;
  const { n_layers: L, n_experts: E } = trace.meta;
  const g = geometry(L, E), canvas = $("grid"), dpr = window.devicePixelRatio || 1;
  const pxW = Math.round(g.width * dpr), pxH = Math.round(g.height * dpr);
  if (canvas.width !== pxW || canvas.height !== pxH) {
    canvas.width = pxW;
    canvas.height = pxH;
    canvas.style.height = `${g.height}px`;
  }
  const c = canvas.getContext("2d"), t = theme();
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.clearRect(0, 0, g.width, g.height);
  c.textBaseline = "middle";
  c.font = '11px "Avenir Next", "Apple SD Gothic Neo", system-ui, sans-serif';

  const n = trace.topk.length, whole = Math.min(n, Math.floor(state.pos));
  state.usage.seek(trace, whole);
  const counts = state.usage.counts, max = state.scaleMax;
  const flight = state.showFlight && whole < n ? trace.topk[whole] : null;
  // How many layers the in-flight token has finished (fractional while one is computing).
  const front = flight ? (calmQuery.matches ? L + TAIL : (state.pos - whole) * (L + TAIL)) : -1;
  const frontRow = Math.min(L, Math.floor(front));

  c.fillStyle = t.muted;
  c.textAlign = "center";
  for (let e = 0; e < E; e += 8) c.fillText(e, g.left + (e + 0.5) * g.cell, 8);

  // Rails: the value flowing between layers. Lit as far as the in-flight token has reached.
  for (let l = 0; l <= L; l++) {
    const y = g.top + l * g.rowH + 0.5, reached = flight && front >= l;
    c.beginPath();
    c.moveTo(g.left, y);
    c.lineTo(g.plotRight, y);
    c.strokeStyle = reached ? t.flight : t.hair;
    c.globalAlpha = reached && l !== frontRow ? 0.45 : 1;
    c.lineWidth = reached && l === frontRow ? 2 : 1;
    c.stroke();
  }
  c.globalAlpha = 1;

  for (let l = 0; l < L; l++) {
    const yTop = g.top + l * g.rowH, yc = yTop + g.rowH / 2;
    const stage = front >= l + 1 ? 2 : front >= l ? 1 : 0; // 0 not reached, 1 computing, 2 passed
    const picked = stage > 0 ? flight[l] : null;
    let touched = 0;

    for (let e = 0; e < E; e++) {
      const xc = g.left + (e + 0.5) * g.cell, count = counts[l * E + e];
      if (count > 0) touched++;
      if (picked && picked.includes(e)) {
        c.strokeStyle = c.fillStyle = t.flight;
        c.lineWidth = 1.5;
        c.globalAlpha = stage === 1 ? 1 : 0.75;
        c.beginPath();
        c.moveTo(xc, yTop);
        c.lineTo(xc, yc);
        if (stage === 2 || front - l > 0.5) c.lineTo(xc, yTop + g.rowH);
        c.stroke();
        c.globalAlpha = 1;
        if (stage === 1) {
          c.shadowColor = t.flight;
          c.shadowBlur = 10;
        }
        c.beginPath();
        c.arc(xc, yc, Math.max(3, g.rMax * (stage === 1 ? 0.95 : 0.75)), 0, Math.PI * 2);
        c.fill();
        c.shadowBlur = 0;
      } else if (count > 0) {
        // Square-root scale, like the radius: a few experts fire on nearly every token, and a
        // linear ramp would leave everyone else indistinguishably pale. The legend marks the midpoint.
        c.fillStyle = rampColor(t.ramp, max <= 1 ? 1 : Math.sqrt((count - 1) / (max - 1)));
        c.beginPath();
        c.arc(xc, yc, g.rMin + (g.rMax - g.rMin) * Math.sqrt(count / max), 0, Math.PI * 2);
        c.fill();
      } else {
        c.strokeStyle = t.axis;
        c.lineWidth = 1;
        c.beginPath();
        c.arc(xc, yc, 1.5, 0, Math.PI * 2);
        c.stroke();
      }
    }

    c.textAlign = "left";
    c.fillStyle = stage === 1 ? t.ink : t.ink2;
    c.fillText(`L${l}`, 0, yc);
    // Right gutter: how many of this layer's experts have been used at all.
    const barX = g.plotRight + 12, barW = 34;
    c.fillStyle = t.hair;
    c.fillRect(barX, yc - 2, barW, 4);
    c.fillStyle = t.data;
    c.fillRect(barX, yc - 2, (barW * touched) / E, 4);
    c.fillStyle = t.ink2;
    c.fillText(`${touched}/${E}`, barX + barW + 8, yc);
  }

  if (state.hover) {
    const { layer, expert } = state.hover;
    c.strokeStyle = t.ink;
    c.lineWidth = 1.5;
    c.beginPath();
    c.arc(g.left + (expert + 0.5) * g.cell, g.top + (layer + 0.5) * g.rowH, g.rMax + 2.5, 0, Math.PI * 2);
    c.stroke();
  }
}

function showTip() {
  const tip = $("tip"), hover = state.hover;
  if (!hover || !state.trace) {
    tip.hidden = true;
    return;
  }
  const { n_layers: L, n_experts: E } = state.trace.meta;
  const g = geometry(L, E), seen = Math.min(tokenCount(), Math.floor(state.pos));
  const count = state.usage.counts[hover.layer * E + hover.expert];
  const share = seen ? ` (토큰 ${seen}개 중 ${((100 * count) / seen).toFixed(1)}%)` : "";
  tip.replaceChildren(
    el("strong", "", count ? `${number.format(count)}회` : "한 번도 안 쓰임"),
    document.createTextNode(`L${hover.layer}, expert ${hover.expert}${count ? share : ""}`),
  );
  tip.hidden = false;
  const x = g.left + (hover.expert + 0.5) * g.cell, y = g.top + (hover.layer + 0.5) * g.rowH;
  const wrap = $("gridWrap"), fitsRight = x + 14 + tip.offsetWidth < wrap.scrollLeft + wrap.clientWidth;
  tip.style.left = `${fitsRight ? x + 14 : x - 14 - tip.offsetWidth}px`;
  tip.style.top = `${y + 14 + tip.offsetHeight < $("grid").clientHeight ? y + 14 : y - 14 - tip.offsetHeight}px`;
}

function setHover(hover) {
  const same = hover && state.hover && hover.layer === state.hover.layer && hover.expert === state.hover.expert;
  if (same || (!hover && !state.hover)) return;
  state.hover = hover;
  state.dirty = true;
}

// ---- token strip -----------------------------------------------------------------------------

function tokenSpan(token, index) {
  const span = el("span", `tok future${token.kind === "prompt" ? " prompt" : ""}`);
  span.dataset.index = index;
  if (token.text === "") span.append(el("span", "gap")); // bytes of a character the next token completes
  token.text.split("\n").forEach((part, i, parts) => {
    span.append(part);
    if (i < parts.length - 1) span.append(el("span", "mark", "↵"));
  });
  if (token.text.includes("\n")) span.append("\n");
  return span;
}

/** Mark token `index` as the one in flight; earlier ones are past, later ones still to come. */
function setCursor(index) {
  if (index === state.cursor) return;
  const box = $("tokens"), spans = box.children;
  const from = Math.max(0, Math.min(state.cursor, index));
  const to = Math.min(spans.length - 1, Math.max(state.cursor, index));
  for (let i = from; i <= to; i++) {
    spans[i].classList.toggle("future", i > index);
    spans[i].classList.toggle("now", i === index);
  }
  state.cursor = index;
  const span = spans[Math.min(index, spans.length - 1)];
  if (!span) return;
  if (span.offsetTop < box.scrollTop) box.scrollTop = span.offsetTop - 4;
  else if (span.offsetTop + span.offsetHeight > box.scrollTop + box.clientHeight) {
    box.scrollTop = span.offsetTop + span.offsetHeight - box.clientHeight + 4;
  }
}

// ---- numbers beside the grid -----------------------------------------------------------------

function weightSize(experts) {
  const bytes = experts * state.trace.meta.expert_bytes;
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(2)} GB` : `${Math.round(bytes / 1e6)} MB`;
}

function figure(label, value, unit, sub) {
  const row = el("div");
  const figureValue = el("dd", "value", value);
  if (unit) figureValue.append(" ", el("small", "", unit));
  row.append(el("dt", "", label), figureValue, el("dd", "sub", sub));
  return row;
}

function updatePanels(now, force) {
  const trace = state.trace, n = trace.topk.length, seen = Math.min(n, Math.floor(state.pos));
  if (!force && seen === state.panelsFor) return;
  if (!force && (state.playing || state.follow) && now - state.panelsAt < 120) return;
  state.panelsFor = seen;
  state.panelsAt = now;

  const { n_layers: L, n_experts: E } = trace.meta, counts = state.usage.counts;
  const summary = summarize(counts, L, E, seen);
  const [most] = coverage(counts, [0.8]);
  const promptTokens = trace.tokens.filter((token) => token.kind === "prompt").length;
  $("figures").replaceChildren(
    figure("한 번이라도 쓰인 expert", number.format(summary.touched), `/ ${number.format(L * E)}`,
      `가중치 ${weightSize(summary.touched)}`),
    figure("한 번도 안 쓰인 expert", number.format(summary.never), "", `가중치 ${weightSize(summary.never)}`),
    figure("전체 선택의 80%를 맡은 expert", number.format(most), "개", `가중치 ${weightSize(most)}`),
    figure("여기까지 지나간 토큰", number.format(seen), `/ ${number.format(n)}`,
      `프롬프트 ${promptTokens}, 생성 ${n - promptTokens}`),
  );

  const rows = state.rankAll ? summary.ranked : summary.ranked.slice(0, RANK_SHORT);
  $("rank").replaceChildren(...rows.map((entry, i) => {
    const row = el("tr");
    row.tabIndex = 0;
    row.dataset.layer = entry.layer;
    row.dataset.expert = entry.expert;
    const fill = el("i"), bar = el("span", "bar"), shareBox = el("span", "share"), share = el("td");
    fill.style.width = `${100 * entry.share}%`;
    bar.append(fill);
    shareBox.append(bar, el("span", "pct", `${(100 * entry.share).toFixed(0)}%`));
    share.append(shareBox);
    row.append(el("td", "", i + 1), el("td", "", `L${entry.layer}`), el("td", "", entry.expert),
      el("td", "num", number.format(entry.count)), share);
    return row;
  }));
  const more = $("rankAll");
  more.hidden = summary.touched <= RANK_SHORT;
  more.textContent = state.rankAll ? `상위 ${RANK_SHORT}개만 보기` : `쓰인 expert ${number.format(summary.touched)}개 모두 보기`;
  const max = state.scaleMax;
  $("legendMid").textContent = max > 2 ? `${number.format(Math.round(1 + (max - 1) / 4))}회` : "";
  $("legendHigh").textContent = `${number.format(max)}회`;
  if (onLiveRun()) renderRunHead(); // token counts in the heading grow with the run
}

function renderRunHead() {
  const { meta, tokens } = state.trace;
  const promptTokens = tokens.filter((token) => token.kind === "prompt").length;
  const parts = [meta.model, `프롬프트 ${promptTokens} + 생성 ${tokens.length - promptTokens} 토큰`];
  if (onLiveRun()) parts.push("생성 중");
  else if (meta.finish_reason) {
    parts.push(meta.finish_reason === "stop" ? "모델이 스스로 끝냄" : "최대 생성 토큰에서 멈춤");
    if (meta.gen_tps) parts.push(`초당 ${meta.gen_tps} 토큰으로 생성`);
  }
  if (state.trace.error) parts.push(`실패: ${state.trace.error}`);
  $("runPrompt").textContent = meta.prompt;
  $("runMeta").textContent = parts.join(", ");
}

// ---- playback --------------------------------------------------------------------------------

/** Put token `index` in flight, fully through the layers; past the last token means "finished". */
function seekToken(index) {
  const n = tokenCount();
  state.follow = false;
  state.playing = false;
  state.pos = index >= n ? n : Math.max(0, index) + 0.999;
  changed();
}

function togglePlay() {
  const n = tokenCount();
  if (!n) return;
  const wasMoving = state.playing || state.follow;
  state.follow = false;
  state.playing = !wasMoving;
  if (state.playing && state.pos >= n) state.pos = 0;
  changed();
}

function syncControls() {
  const engine = state.engine;
  $("play").textContent = state.playing || state.follow ? "일시정지" : "재생";
  $("go").disabled = !engine || engine.state !== "ready" || engine.busy || state.liveTrace !== null;
  $("go").textContent = state.liveTrace ? "생성 중" : "생성";
}

function syncPosition() {
  const n = tokenCount(), whole = Math.min(n, Math.floor(state.pos));
  const scrub = $("scrub");
  scrub.max = n;
  scrub.value = whole;
  $("readout").textContent = `토큰 ${number.format(Math.min(n, whole + 1))} / ${number.format(n)}`;
  setCursor(whole);
  showTip();
}

let lastFrame = performance.now();
function tick(now) {
  const dt = Math.min(0.1, (now - lastFrame) / 1000);
  lastFrame = now;
  if (state.trace) {
    const n = tokenCount(), before = state.pos;
    if (state.follow) state.pos = Math.max(0, n - 0.001);
    else if (state.playing) {
      state.pos = Math.min(n, state.pos + dt * state.speed);
      if (state.pos >= n && !onLiveRun()) {
        state.playing = false;
        syncControls();
      }
    }
    if (state.pos !== before) state.dirty = true;
    if (state.dirty) {
      state.dirty = false;
      draw();
      syncPosition();
    }
    updatePanels(now, false);
  }
  requestAnimationFrame(tick);
}

// ---- opening runs ----------------------------------------------------------------------------

function refreshScale() {
  const trace = state.trace;
  state.head.seek(trace, trace.topk.length);
  let max = 1;
  for (const count of state.head.counts) if (count > max) max = count;
  state.scaleMax = max;
}

function openTrace(trace) {
  const { n_layers: L, n_experts: E } = trace.meta, live = trace === state.liveTrace;
  Object.assign(state, {
    trace, usage: new Usage(L, E), head: new Usage(L, E), hover: null, cursor: -1, rankAll: false,
    playing: false, follow: live, pos: live ? 0 : trace.topk.length, // a saved run opens on its final usage
  });
  refreshScale();
  $("empty").hidden = true;
  $("view").hidden = false;
  $("tokens").replaceChildren(...trace.tokens.map(tokenSpan));
  $("tokens").scrollTop = 0;
  $("grid").setAttribute("aria-label", `expert 사용량 격자, ${L}층 × ${E} expert. 정확한 값은 아래 표에 있습니다.`);
  renderRunHead();
  renderRuns();
  changed();
}

async function openRun(id) {
  const response = await fetch(`/api/traces/${id}`);
  if (response.ok) openTrace(await response.json());
  else await refreshRuns(); // it is gone; show what is actually there
}

function when(created) {
  const date = new Date(created), time = date.toLocaleTimeString("ko-KR", { hour: "2-digit", minute: "2-digit" });
  const today = date.toDateString() === new Date().toDateString();
  return today ? time : `${date.toLocaleDateString("ko-KR", { month: "long", day: "numeric" })} ${time}`;
}

function renderRuns() {
  $("runs").replaceChildren(...state.runs.map((run) => {
    const button = el("button", "run");
    button.type = "button";
    button.dataset.id = run.id;
    if (state.trace && state.trace.id === run.id) button.setAttribute("aria-current", "true");
    button.append(
      el("span", "run-title", run.prompt),
      el("span", "run-sub", `${run.n_tokens} 토큰, expert ${run.touched}/${run.total_experts}, ${when(run.created)}`),
    );
    const item = el("li");
    item.append(button);
    return item;
  }));
  $("runsEmpty").hidden = state.runs.length > 0;
}

async function refreshRuns() {
  try {
    state.runs = await (await fetch("/api/traces")).json();
  } catch {
    state.runs = [];
  }
  renderRuns();
}

// ---- the model -------------------------------------------------------------------------------

const ENGINE_TEXT = {
  loading: ["모델 불러오는 중", "모델을 불러오는 중입니다. 처음에는 내려받느라 몇 분 걸릴 수 있습니다."],
  ready: ["준비됨", ""],
  error: ["모델을 불러오지 못함", "모델을 불러오지 못했습니다."],
  disabled: ["모델 없이 실행 중", "모델 없이 시작했습니다. 저장된 실행만 볼 수 있습니다."],
};
let requestNote = ""; // the outcome of the last 생성 press, shown until the next one

function renderEngine() {
  const engine = state.engine, [label, note] = ENGINE_TEXT[engine.state] ?? [engine.state, ""];
  const busy = engine.state === "ready" && (engine.busy || state.liveTrace);
  $("engineDot").className = `dot ${busy ? "busy" : engine.state}`;
  $("engineText").textContent = busy ? "생성 중" : label;
  const model = engine.model;
  $("modelLine").textContent = model
    ? `${model.model}, ${model.n_layers}층 × ${model.n_experts} expert, 토큰마다 층별 ${model.top_k}개 선택`
    : "";
  $("composeNote").textContent = requestNote || (engine.state === "error" ? `${note} ${engine.detail}` : note);
  syncControls();
}

async function refreshEngine() {
  try {
    state.engine = await (await fetch("/api/status")).json();
  } catch {
    state.engine = { state: "error", detail: "서버에 연결할 수 없습니다.", busy: false, model: null };
  }
  renderEngine();
  setTimeout(refreshEngine, state.engine.state === "loading" ? 700 : 4000);
}

function onEvent(event) {
  if (event.type === "start") {
    state.liveTrace = applyEvent(null, event);
    openTrace(state.liveTrace);
    return;
  }
  const trace = applyEvent(state.liveTrace, event);
  if (event.type === "error") requestNote = `생성이 실패했습니다. ${event.message}`;
  if (state.trace !== trace) return; // another run is on screen; this one keeps growing unseen
  if (event.type === "token") {
    $("tokens").append(tokenSpan(trace.tokens.at(-1), trace.tokens.length - 1));
    refreshScale();
  }
  state.dirty = true;
}

const REFUSALS = {
  409: "이미 생성 중입니다. 끝난 뒤 다시 누르세요.",
  422: "프롬프트와 최대 생성 토큰(1~4000)을 확인하세요.",
  503: "모델이 아직 준비되지 않았습니다.",
};

async function generate() {
  const prompt = $("prompt").value;
  if (!prompt.trim()) {
    requestNote = "프롬프트를 먼저 쓰세요.";
    return renderEngine();
  }
  requestNote = "";
  let response;
  try {
    response = await fetch("/api/generate", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ prompt, max_tokens: Number($("maxTokens").value) }),
    });
  } catch {
    requestNote = "서버에 연결할 수 없습니다.";
    return renderEngine();
  }
  if (!response.ok) {
    requestNote = REFUSALS[response.status] ?? `요청이 실패했습니다 (${response.status}).`;
    return renderEngine();
  }

  const reader = response.body.getReader(), decoder = new TextDecoder(), lines = new LineBuffer();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      for (const line of lines.push(decoder.decode(value, { stream: true }))) onEvent(JSON.parse(line));
      renderEngine();
    }
  } catch {
    requestNote = "생성 도중 연결이 끊겼습니다.";
  }

  const finished = state.liveTrace;
  state.liveTrace = null;
  if (finished && state.trace === finished) {
    if (state.follow) { // land on the finished run's final usage
      state.follow = false;
      state.pos = finished.topk.length;
    }
    renderRunHead();
    changed();
  }
  await refreshRuns();
  renderEngine();
}

// ---- wiring ----------------------------------------------------------------------------------

$("compose").addEventListener("submit", (event) => {
  event.preventDefault();
  generate();
});
$("runs").addEventListener("click", (event) => {
  const button = event.target.closest(".run");
  if (button) openRun(button.dataset.id);
});
$("tokens").addEventListener("click", (event) => {
  const span = event.target.closest(".tok");
  if (span) seekToken(Number(span.dataset.index));
});
$("play").addEventListener("click", togglePlay);
$("prev").addEventListener("click", () => seekToken(Math.floor(state.pos) - 1));
$("next").addEventListener("click", () => seekToken(Math.floor(state.pos) + 1));
$("scrub").addEventListener("input", (event) => seekToken(Number(event.target.value)));
document.querySelectorAll('input[name="speed"]').forEach((radio) => {
  radio.addEventListener("change", () => {
    state.speed = Number(radio.value);
    if (state.follow) { // choosing a speed means "play it at that speed", not "stay on the newest token"
      state.follow = false;
      state.playing = true;
      changed();
    }
  });
});
$("showFlight").addEventListener("change", (event) => {
  state.showFlight = event.target.checked;
  state.dirty = true;
});
$("rankAll").addEventListener("click", () => {
  state.rankAll = !state.rankAll;
  state.panelsFor = -1;
});

const grid = $("grid");
function cellAt(x, y) {
  const { n_layers: L, n_experts: E } = state.trace.meta, g = geometry(L, E);
  const expert = Math.floor((x - g.left) / g.cell), layer = Math.floor((y - g.top) / g.rowH);
  return expert >= 0 && expert < E && layer >= 0 && layer < L ? { layer, expert } : null;
}
grid.addEventListener("pointermove", (event) => setHover(cellAt(event.offsetX, event.offsetY)));
grid.addEventListener("pointerleave", () => setHover(null));
grid.addEventListener("blur", () => setHover(null));
grid.addEventListener("keydown", (event) => { // arrow keys walk the grid, showing the same readout as hover
  const move = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[event.key];
  if (!move && event.key !== "Escape") return;
  event.preventDefault();
  if (!move) return setHover(null);
  const { n_layers: L, n_experts: E } = state.trace.meta, at = state.hover ?? { layer: 0, expert: 0 };
  const clamp = (value, size) => Math.max(0, Math.min(size - 1, value));
  setHover(state.hover ? { layer: clamp(at.layer + move[0], L), expert: clamp(at.expert + move[1], E) } : at);
});

const rank = $("rank");
const rowHover = (event) => {
  const row = event.target.closest("tr");
  setHover(row ? { layer: Number(row.dataset.layer), expert: Number(row.dataset.expert) } : null);
};
rank.addEventListener("pointerover", rowHover);
rank.addEventListener("focusin", rowHover);
rank.addEventListener("pointerleave", () => setHover(null));
rank.addEventListener("focusout", () => setHover(null));

document.addEventListener("keydown", (event) => {
  if (!state.trace || event.target.closest("input, textarea, button, canvas, tr, label")) return;
  if (event.key === " ") togglePlay();
  else if (event.key === "ArrowLeft") seekToken(Math.floor(state.pos) - 1);
  else if (event.key === "ArrowRight") seekToken(Math.floor(state.pos) + 1);
  else return;
  event.preventDefault();
});

new ResizeObserver(() => {
  state.dirty = true;
}).observe($("gridWrap"));

await Promise.all([refreshEngine(), refreshRuns()]);
if (state.runs.length) await openRun(state.runs[0].id);
requestAnimationFrame(tick);
