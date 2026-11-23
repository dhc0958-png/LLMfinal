"use strict";

const $ = (s) => document.querySelector(s);
const LEVELS = [
  { name: "정중", msg: "안전하게 전달할 수 있는 민원입니다." },
  { name: "정당한 항의", msg: "강한 항의지만 정당한 표현입니다. 그대로 전달합니다." },
  { name: "무례", msg: "무례한 어조를 순화해 전달합니다." },
  { name: "욕설·모욕", msg: "욕설·모욕을 걷어내고 전달합니다. 원문은 증거로 보존됩니다." },
  { name: "위협", msg: "위협이 포함된 민원입니다. 관리자에게 즉시 공유하세요." },
];
const LABEL_COLORS = {
  RUDE: "#868e96", PROFANITY: "#e67700", INSULT: "#d9480f", DISCRIMINATION: "#7048e8",
  THREAT: "#e03131", INTIMIDATION: "#9c36b5", PRIVACY: "#1c7ed6", SEXUAL: "#c2255c",
};
let labelNames = {};
let examples = [];
let currentMeta = null;
let lastResult = null;
const cache = new Map();

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function fetchJSON(url, opts) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({ error: `서버 응답을 읽지 못했습니다 (${res.status})` }));
  if (!res.ok || data.error) throw new Error(data.error || `요청 실패 (${res.status})`);
  return data;
}

function store(key, value) {
  try { localStorage.setItem(key, value); } catch (_) { /* 저장소를 못 쓰는 환경이면 무시 */ }
}
function load(key) {
  try { return localStorage.getItem(key); } catch (_) { return null; }
}

// 초기화
async function init() {
  try {
    const [status, exs, labels] = await Promise.all([
      fetchJSON("/api/status"), fetchJSON("/api/examples"), fetchJSON("/api/labels"),
    ]);
    labelNames = Object.fromEntries(labels.map((l) => [l.id, l.name]));
    const sel = $("#engine");
    sel.innerHTML = status.engines.map((e) => `<option value="${esc(e.id)}">${esc(e.title)}</option>`).join("");
    sel.value = status.default;
    if (status.classifier) { $("#clfPill").textContent = "학습 분류기 연결됨"; $("#clfPill").classList.add("on"); }
    if (status.claude_hint) { $("#hint").textContent = "참고: " + status.claude_hint; $("#hint").hidden = false; }
    examples = exs;
    renderExamples();
    // 주소에 ?ex=ex5 를 붙이면 그 예시를 바로 연다 (발표 때 원하는 장면으로 바로 가기)
    const want = new URLSearchParams(location.search).get("ex");
    const first = examples.find((e) => e.id === want) || examples[0];
    if (first) selectExample(first.id);
  } catch (e) {
    $("#result").innerHTML = `<div class="error">데모 서버에 연결하지 못했습니다: ${esc(e.message)}</div>`;
  }
  if (load("cushion-big") === "1") toggleBig(true);
}

function renderExamples() {
  $("#examples").innerHTML = examples.map((ex) => `
    <li><button type="button" data-id="${esc(ex.id)}">
      <span class="dot" id="dot-${esc(ex.id)}"></span>
      <span class="t">${esc(ex.title)}</span>
      <span class="c">${esc(ex.channel)}</span>
      <span class="p">${esc(ex.text)}</span>
    </button></li>`).join("");
  $("#examples").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-id]");
    if (btn) selectExample(btn.dataset.id);
  });
}

function selectExample(id) {
  const ex = examples.find((e) => e.id === id);
  if (!ex) return;
  document.querySelectorAll("#examples button").forEach((b) => b.setAttribute("aria-current", String(b.dataset.id === id)));
  analyze(ex.text, { id: ex.id, channel: ex.channel, title: ex.title });
}

// 분석
// 학습 모델이 쓰는 JSON 에서 "cleaned" 값만 꺼내 생성되는 대로 보여 준다
function partialCleaned(raw) {
  const m = raw.match(/"cleaned"\s*:\s*"((?:[^"\\]|\\.)*)/);
  if (!m) return "";
  try { return JSON.parse(`"${m[1].replace(/\\$/, "")}"`); } catch (_) { return m[1]; }
}

async function streamAnalyze(text, engine, live, meta) {
  const t0 = performance.now();
  let raw = "";
  $("#result").innerHTML = `
    <div class="live">
      <div class="live-head"><span class="pulse"></span><b>민원 쿠션 3B가 이 노트북에서 정화문을 쓰는 중</b>
        <span class="live-time" id="liveTime">0.0초</span><span class="badge offline">인터넷 연결 없이 처리</span></div>
      <p class="cleaned" id="liveText"><span class="muted">모델이 민원을 읽고 있습니다…</span></p>
      <p class="live-tokens muted" id="liveTok"></p>
    </div>`;
  const timer = setInterval(() => {
    const el = document.getElementById("liveTime");
    if (el) el.textContent = `${((performance.now() - t0) / 1000).toFixed(1)}초`;
  }, 100);
  try {
    const res = await fetch("/api/analyze_stream", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, backend: engine, live }),
    });
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "", result = null;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl); buf = buf.slice(nl + 1);
        if (!line.trim()) continue;
        const msg = JSON.parse(line);
        if (msg.error) throw new Error(msg.error);
        if (msg.result) { result = msg.result; continue; }
        if (msg.t && currentMeta === meta) {
          raw += msg.t;
          const c = partialCleaned(raw);
          const lt = document.getElementById("liveText");
          if (lt && c) lt.textContent = c;
          const tk = document.getElementById("liveTok");
          if (tk) tk.textContent = `생성한 글자 ${raw.length}자`;
        }
      }
    }
    if (!result) throw new Error("모델 응답이 끊겼습니다.");
    return result;
  } finally {
    clearInterval(timer);
  }
}

async function analyze(text, meta, live = false) {
  const engine = $("#engine").value;
  const key = `${engine}|${text}`;
  currentMeta = meta;
  $("#run").disabled = true;
  $("#result").innerHTML = `<div class="loading">민원을 분석하고 있습니다…</div>`;
  try {
    const r = (!live && cache.get(key)) || (engine === "cushion"
      ? await streamAnalyze(text, engine, live, meta)
      : await fetchJSON("/api/analyze", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, backend: engine }),
      }));
    cache.set(key, r);
    if (currentMeta !== meta) return;  // 그사이 다른 민원을 골랐으면 버림
    lastResult = r;
    render(r, meta);
    if (meta.id) { const d = document.getElementById(`dot-${meta.id}`); if (d) d.dataset.lvl = r.intensity; }
  } catch (e) {
    $("#result").innerHTML = `<div class="error">${esc(e.message)}</div>`;
  } finally {
    $("#run").disabled = false;
  }
}

// 그리기
function chip(id) {
  return `<span class="chip" style="--c:${LABEL_COLORS[id] || "#868e96"}">${esc(labelNames[id] || id)}</span>`;
}

function highlight(text, spans) {
  let out = "", cur = 0;
  for (const s of [...spans].sort((a, b) => a.start - b.start)) {
    if (s.start < cur) continue;  // 겹치는 구간은 앞의 것만
    out += esc(text.slice(cur, s.start));
    const c = LABEL_COLORS[s.label] || "#868e96";
    out += `<mark style="--c:${c}" data-label="${esc(labelNames[s.label] || s.label)}">${esc(text.slice(s.start, s.end))}</mark>`;
    cur = s.end;
  }
  return out + esc(text.slice(cur));
}

function markCleaned(r) {
  let out = esc(r.cleaned);
  for (const s of r.unverified || []) {
    const e = esc(s);
    out = out.replace(e, `<span class="unverified" title="원문과 표현이 많이 달라진 문장">${e}</span>`);
  }
  return out;
}

function render(r, meta) {
  const lv = Math.max(0, Math.min(4, r.intensity));
  const L = LEVELS[lv];
  const req = r.requirements || {};
  const requests = req.requests || [];
  const facts = req.facts || [];
  const fc = r.filter_compare || {};
  const guides = r.labels.filter((l) => l.guide);
  const secs = r.gen_seconds != null ? r.gen_seconds : r.elapsed_ms / 1000;
  const timeText = secs >= 1 ? `${secs.toFixed(1)}초` : `${r.elapsed_ms}ms`;
  const tox = r.toxicity || [];
  const pct = (v) => `${Math.round(v * 100)}`;

  $("#result").innerHTML = `
    <div class="banner" style="--lvc:var(--lv${lv})">
      <span class="level">강도 ${lv} · ${esc(L.name)}</span>
      <span class="msg">${esc(L.msg)}</span>
      <div class="meter" aria-hidden="true">${LEVELS.map((_, i) => `<span class="${i <= lv ? "on" : ""}"></span>`).join("")}</div>
      <div class="meter-labels" aria-hidden="true">${LEVELS.map((x) => `<span>${esc(x.name)}</span>`).join("")}</div>
      ${r.labels.length ? `<div class="chips">${r.labels.map((l) => chip(l.id)).join("")}</div>` : ""}
    </div>

    <div class="grid">
      <article class="card main-card">
        <header>
          <h3>담당자에게 전달되는 민원</h3>
          <span class="meta">${esc(meta.channel || "직접 입력")} · ${esc(r.backend_title)} · ${timeText}</span>
        </header>
        ${r.local ? `<div class="badges"><span class="badge offline">인터넷 연결 없이 이 노트북에서 처리</span>
          ${r.cached ? `<span class="badge cached">미리 생성한 결과</span>
          <button type="button" class="ghost small" id="relive">실시간으로 다시 생성</button>` : `<span class="badge live-b">실시간 생성 ${timeText}</span>`}</div>` : ""}
        <p class="cleaned">${markCleaned(r) || '<span class="muted">(전달할 내용이 남지 않았습니다)</span>'}</p>
        ${(r.unverified || []).length ? `<p class="unv-note"><span class="unverified">점선 밑줄 문장</span>은 원문과 표현이 많이 달라졌습니다. 모델이 내용을 덧붙였을 수도 있으니 원문과 대조해 확인하세요.</p>` : ""}
        ${(r.guard_removed || []).length || r.softened ? `<div class="guard"><strong>안전장치 (학습 분류기로 다시 검사)</strong>
          ${(r.guard_removed || []).map((g) => `<div><s>${esc(g.text)}</s> ${g.labels.map(chip).join("")} → 전달 민원에서 뺌</div>`).join("")}
          ${r.softened ? `<div>반말이 남은 ${r.softened}문장을 존댓말로 고침</div>` : ""}</div>` : ""}
        ${r.legit.length ? `<div class="legit"><strong>정당한 항의는 지우지 않고 보존했습니다</strong>${r.legit.map((t) => `“${esc(t)}”`).join("<br>")}</div>` : ""}
      </article>

      ${tox.length ? `<article class="card tox-card">
        <header><h3>유해성 다시 재기</h3><span class="meta">학습한 분류기 점수 (0~100)</span></header>
        <table class="tox">
          <thead><tr><th></th><th>원문</th><th>전달 민원</th></tr></thead>
          <tbody>${tox.map((t) => `<tr><th>${esc(t.name)}</th>
            <td><span class="bar bad" style="--w:${pct(t.before)}%"></span><b>${pct(t.before)}</b></td>
            <td><span class="bar good" style="--w:${pct(t.after)}%"></span><b>${pct(t.after)}</b></td></tr>`).join("")}</tbody>
        </table>
      </article>` : ""}

      <article class="card reqs-card">
        <header><h3>요구사항</h3><span class="meta">${requests.length}건</span></header>
        ${requests.length ? `<ol class="reqs">${requests.map((q) => `
          <li><span class="type">${esc(q.type)}</span><span class="target">${esc(q.target)}</span>
          ${q.detail && q.detail !== q.target ? `<span class="detail">${esc(q.detail)}</span>` : ""}</li>`).join("")}</ol>`
          : '<p class="muted">찾은 요구사항이 없습니다.</p>'}
        <dl class="kv">
          <dt>기한</dt><dd>${esc(req.deadline) || "-"}</dd>
          <dt>장소</dt><dd>${esc(req.location) || "-"}</dd>
        </dl>
        ${facts.length ? `<details><summary>사실관계 ${facts.length}건</summary><ul>${facts.map((f) => `<li>${esc(f)}</li>`).join("")}</ul></details>` : ""}
      </article>

      <article class="card guide-card">
        <header><h3>대응 안내</h3></header>
        ${guides.length ? `<ul class="guide-list">${guides.map((l) => `
          <li style="--c:${LABEL_COLORS[l.id] || "#868e96"}"><b>${esc(l.name)}</b> — ${esc(l.guide)}</li>`).join("")}</ul>`
          : '<p class="muted">특별한 보호 조치가 필요하지 않은 민원입니다.</p>'}
      </article>

      <article class="card orig-card">
        <header>
          <h3>원문 (증거 보존)</h3>
          <span class="meta"></span>
          <button type="button" class="ghost" id="reveal">원문 보기</button>
          <button type="button" class="ghost" id="save">증거 저장</button>
        </header>
        <p class="orig blurred" id="orig">${highlight(r.original, r.spans)}</p>
        <p class="warn">원문에는 공격적인 표현이 있을 수 있어 가려 두었습니다. 걸러낸 표현은 색으로 표시됩니다.</p>
      </article>

      <article class="card compare-card">
        <header><h3>단순 욕설 필터였다면?</h3></header>
        <p class="compare-text">${esc(fc.cleaned || "")}</p>
        <div class="stats">
          <div class="stat ${fc.missed_threats ? "bad" : ""}"><b>${fc.missed_threats ?? 0}</b><span>그대로 남는 위협·모욕 표현</span></div>
          <div class="stat ${fc.lost_requests ? "bad" : ""}"><b>${fc.lost_requests ?? 0}</b><span>함께 지워지는 요구사항</span></div>
        </div>
      </article>
    </div>
    ${r.notes.length ? `<p class="notes">${r.notes.map(esc).join(" · ")}</p>` : ""}
  `;

  $("#reveal").addEventListener("click", (ev) => {
    const hidden = $("#orig").classList.toggle("blurred");
    ev.currentTarget.textContent = hidden ? "원문 보기" : "원문 가리기";
  });
  $("#save").addEventListener("click", saveEvidence);
  const relive = document.getElementById("relive");
  if (relive) relive.addEventListener("click", () => analyze(r.original, meta, true));
}

function saveEvidence() {
  if (!lastResult) return;
  const now = new Date();
  const stamp = now.toISOString().replace(/[-:]/g, "").slice(0, 13);
  const record = {
    saved_at: now.toISOString(),
    channel: currentMeta?.channel || "직접 입력",
    engine: lastResult.backend_title,
    original: lastResult.original,
    intensity: lastResult.intensity,
    labels: lastResult.labels.map((l) => l.name),
    flagged: lastResult.spans.map((s) => ({ label: labelNames[s.label] || s.label, text: lastResult.original.slice(s.start, s.end) })),
    cleaned: lastResult.cleaned,
    requirements: lastResult.requirements,
  };
  const blob = new Blob([JSON.stringify(record, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `민원증거_${stamp}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

// 입력창·음성·크게 보기
function runInput() {
  const text = $("#input").value.trim();
  if (!text) { $("#input").focus(); return; }
  document.querySelectorAll("#examples button").forEach((b) => b.setAttribute("aria-current", "false"));
  analyze(text, { channel: "직접 입력" });
}
$("#run").addEventListener("click", runInput);
$("#input").addEventListener("input", () => { $("#count").textContent = `${$("#input").value.length}자`; });
$("#input").addEventListener("keydown", (ev) => { if (ev.key === "Enter" && (ev.ctrlKey || ev.metaKey)) runInput(); });
$("#engine").addEventListener("change", () => {
  if (currentMeta?.id) selectExample(currentMeta.id); else if ($("#input").value.trim()) runInput();
});

function toggleBig(force) {
  const on = document.body.classList.toggle("big", force);
  $("#bigMode").setAttribute("aria-pressed", String(on));
  $("#bigMode").textContent = on ? "기본 크기" : "크게 보기";
  store("cushion-big", on ? "1" : "0");
}
$("#bigMode").addEventListener("click", () => toggleBig());

const Speech = window.SpeechRecognition || window.webkitSpeechRecognition;
if (Speech) {
  const rec = new Speech();
  rec.lang = "ko-KR";
  rec.interimResults = false;
  rec.continuous = true;
  let listening = false;
  const mic = $("#mic");
  mic.hidden = false;
  rec.onresult = (ev) => {
    const said = Array.from(ev.results).slice(ev.resultIndex).map((r) => r[0].transcript).join(" ");
    $("#input").value = ($("#input").value + " " + said).trim();
    $("#count").textContent = `${$("#input").value.length}자`;
  };
  rec.onend = () => { listening = false; mic.classList.remove("listening"); mic.textContent = "말로 입력"; };
  mic.addEventListener("click", () => {
    if (listening) { rec.stop(); return; }
    try { rec.start(); listening = true; mic.classList.add("listening"); mic.textContent = "듣는 중… (누르면 멈춤)"; }
    catch (_) { /* 이미 시작됨 */ }
  });
}

init();
