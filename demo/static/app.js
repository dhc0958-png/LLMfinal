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
// 신고서에 적는 "해당할 수 있는 법" (판단은 기관 법무·수사기관 몫, 데모는 후보만 보여 줌)
const REPORT_MIN_LEVEL = 4;
const LAWS = {
  THREAT: ["형법 제283조 (협박)", "형법 제136조 (공무집행방해: 직무 중인 공무원에게 협박한 경우)"],
  INTIMIDATION: ["형법 제136조 (공무집행방해: 협박이 함께 있는 경우)"],
  PRIVACY: ["스토킹범죄의 처벌 등에 관한 법률 제18조 (반복된 경우)",
    "정보통신망법 제44조의7·제74조 (공포심·불안감을 주는 글을 반복해 보낸 경우)"],
  SEXUAL: ["성폭력범죄의 처벌 등에 관한 특례법 제13조 (통신매체이용음란)"],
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
      <span class="banner-actions">
        <button type="button" class="ghost" id="correct">판정 정정</button>
        ${lv >= REPORT_MIN_LEVEL ? `<button type="button" class="report-btn" id="report">신고하기</button>` : ""}
      </span>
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
  const rep = document.getElementById("report");
  if (rep) rep.addEventListener("click", openReport);
  $("#correct").addEventListener("click", openCorrection);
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

// 신고하기: 원문 증거·위험 문장·해당할 수 있는 법을 묶은 신고서 초안 (실제 기관 전송은 하지 않음)
function reportText(r, when) {
  const flagged = r.spans.map((s) => `- [${labelNames[s.label] || s.label}] "${r.original.slice(s.start, s.end)}"`);
  const laws = [...new Set(r.labels.flatMap((l) => LAWS[l.id] || []))];
  return [
    "악성 민원 신고서 (초안)",
    "",
    `작성 시각: ${when.toLocaleString("ko-KR")}`,
    `접수 경로: ${currentMeta?.channel || "직접 입력"}${currentMeta?.title ? ` · ${currentMeta.title}` : ""}`,
    `강도: ${r.intensity} (${LEVELS[Math.min(4, r.intensity)].name}) · 위험 유형: ${r.labels.map((l) => l.name).join(", ") || "-"}`,
    "",
    "문제가 된 문장",
    ...(flagged.length ? flagged : ["- (표시된 문장 없음)"]),
    "",
    "해당할 수 있는 법 (최종 판단은 기관 법무 담당·수사기관)",
    ...(laws.length ? laws.map((x) => `- ${x}`) : ["- 사안별 검토 필요"]),
    "",
    "민원 원문 (수정하지 않은 증거)",
    r.original,
    "",
    "요구사항 (민원 처리는 별도로 계속)",
    ...((r.requirements?.requests || []).map((q) => `- ${q.type}: ${q.target}${q.detail && q.detail !== q.target ? ` (${q.detail})` : ""}`)),
  ].join("\n");
}

function openReport() {
  if (!lastResult) return;
  const when = new Date();
  const body = reportText(lastResult, when);
  let dlg = document.getElementById("reportDlg");
  if (!dlg) {
    dlg = document.createElement("dialog");
    dlg.id = "reportDlg";
    dlg.className = "report-dlg";
    document.body.appendChild(dlg);
  }
  dlg.innerHTML = `
    <header><h3>신고서 초안</h3><button type="button" class="ghost" data-close>닫기</button></header>
    <p class="report-note">생명·신체에 대한 위험이 급박하면 바로 <b>112</b>에 신고하세요.
      그 밖에는 이 신고서를 관리자(기관 법무·감사 담당)에게 넘겨 기관 차원의 고발 여부를 정합니다.</p>
    <pre class="report-body">${esc(body)}</pre>
    <footer>
      <span class="muted" id="reportState">아직 보내지 않았습니다 (데모는 실제 기관에 전송하지 않음)</span>
      <button type="button" class="ghost" id="reportSave">신고서 저장</button>
      <button type="button" class="report-btn" id="reportSend">관리자에게 신고 요청</button>
    </footer>`;
  dlg.querySelector("[data-close]").addEventListener("click", () => dlg.close());
  dlg.querySelector("#reportSave").addEventListener("click", () => {
    const stamp = when.toISOString().replace(/[-:]/g, "").slice(0, 13);
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([body], { type: "text/plain;charset=utf-8" }));
    a.download = `악성민원_신고서_${stamp}.txt`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  dlg.querySelector("#reportSend").addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    const r = lastResult;
    btn.disabled = true;
    try {
      const res = await fetchJSON("/api/report", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          channel: currentMeta?.channel || "직접 입력",
          title: currentMeta?.title || "",
          intensity: r.intensity,
          labels: r.labels.map((l) => l.name),
          flagged: r.spans.map((s) => ({ label: labelNames[s.label] || s.label, text: r.original.slice(s.start, s.end) })),
          laws: [...new Set(r.labels.flatMap((l) => LAWS[l.id] || []))],
          original: r.original,
          body,
        }),
      });
      btn.textContent = "신고 요청됨";
      dlg.querySelector("#reportState").textContent =
        `${new Date().toLocaleTimeString("ko-KR")} 신고 ${res.no}번으로 저장했습니다 (실제 기관 전송은 하지 않음)`;
      const b = document.getElementById("report");
      if (b) { b.textContent = "신고 요청됨"; b.disabled = true; }
      setReportCount(res.total);
    } catch (e) {
      dlg.querySelector("#reportState").textContent = `저장 실패: ${e.message}`;
      btn.disabled = false;
    }
  });
  dlg.showModal();
}

// 신고 목록: 지금까지 '관리자에게 신고 요청'한 신고서를 한눈에
function setReportCount(n) {
  $("#reportList").textContent = n ? `신고 목록 ${n}` : "신고 목록";
}

async function openReportList() {
  let rows = [];
  let err = "";
  try { rows = await fetchJSON("/api/reports"); } catch (e) { err = e.message; }
  setReportCount(rows.length);
  let dlg = document.getElementById("reportListDlg");
  if (!dlg) {
    dlg = document.createElement("dialog");
    dlg.id = "reportListDlg";
    dlg.className = "report-dlg list-dlg";
    document.body.appendChild(dlg);
  }
  const when = (s) => new Date(s).toLocaleString("ko-KR", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" });
  dlg.innerHTML = `
    <header><h3>신고 목록</h3><span class="muted">${rows.length}건 · 최근 순</span>
      <button type="button" class="ghost" data-close>닫기</button></header>
    <div class="list-body">
      ${err ? `<p class="error">목록을 불러오지 못했습니다: ${esc(err)}</p>` : ""}
      ${!err && !rows.length ? '<p class="muted">아직 신고한 민원이 없습니다. 강도 4 민원의 \'신고하기\'에서 신고 요청을 하면 여기에 모입니다.</p>' : ""}
      ${rows.map((x) => `
        <details class="rep-item">
          <summary>
            <span class="rep-no">${x.no}</span>
            <span class="rep-main">
              <b>${esc(x.title || x.channel || "직접 입력")}</b>
              <span class="muted">${esc(x.channel || "")} · ${when(x.saved_at)}</span>
              <span class="rep-flag">${(x.flagged || []).slice(0, 2).map((f) => `“${esc(f.text)}”`).join(" ")}</span>
            </span>
            <span class="rep-side">
              <span class="rep-lv">강도 ${x.intensity}</span>
              <span class="rep-labels">${esc((x.labels || []).join(" · "))}</span>
              <span class="rep-status">${esc(x.status || "신고 요청")}</span>
            </span>
          </summary>
          <pre class="report-body">${esc(x.body || "")}</pre>
        </details>`).join("")}
    </div>`;
  dlg.querySelector("[data-close]").addEventListener("click", () => dlg.close());
  dlg.showModal();
}
$("#reportList").addEventListener("click", openReportList);
fetchJSON("/api/reports").then((rows) => setReportCount(rows.length)).catch(() => {});

// 판정 정정: 문장마다 모델 판정을 담당자가 고쳐 저장 → 분류기를 다시 학습할 정답 후보로 모임
function splitSentences(text) {
  const out = [];
  const re = /[^.!?。…\n]+[.!?。…]*[\s]*/g;
  let m;
  while ((m = re.exec(text))) {
    if (m[0].trim()) out.push({ text: m[0].trim(), start: m.index, end: m.index + m[0].length });
  }
  return out;
}

function openCorrection() {
  if (!lastResult) return;
  const r = lastResult;
  const sents = splitSentences(r.original).map((s) => ({
    ...s,
    predicted: [...new Set(r.spans.filter((sp) => sp.start < s.end && sp.end > s.start).map((sp) => sp.label))],
  }));
  const ids = Object.keys(labelNames);
  const opts = (sel) => [`<option value="">정상 (문제 없음)</option>`,
    ...ids.map((id) => `<option value="${esc(id)}" ${sel === id ? "selected" : ""}>${esc(labelNames[id])}</option>`)].join("");
  const lv = Math.max(0, Math.min(4, r.intensity));
  let dlg = document.getElementById("correctDlg");
  if (!dlg) {
    dlg = document.createElement("dialog");
    dlg.id = "correctDlg";
    dlg.className = "report-dlg correct-dlg";
    document.body.appendChild(dlg);
  }
  dlg.innerHTML = `
    <header><h3>판정 정정</h3><button type="button" class="ghost" data-close>닫기</button></header>
    <p class="correct-note">모델 판정이 틀린 문장만 고치세요. 고친 내용은 이 노트북에 모였다가 분류기를 다시 학습할 때 정답 후보로 씁니다.</p>
    <div class="correct-body">
      <label class="correct-lv">전체 강도
        <select id="cLevel">${LEVELS.map((x, i) => `<option value="${i}" ${i === lv ? "selected" : ""}>${i} · ${esc(x.name)}</option>`).join("")}</select>
        <span class="muted">모델 판정: ${lv} · ${esc(LEVELS[lv].name)}</span>
      </label>
      <table class="correct-table">
        <thead><tr><th>문장</th><th>모델 판정</th><th>바른 판정</th></tr></thead>
        <tbody>${sents.map((s, i) => `<tr>
          <td>${esc(s.text)}</td>
          <td>${s.predicted.length ? s.predicted.map(chip).join("") : '<span class="muted">정상</span>'}</td>
          <td><select data-i="${i}">${opts(s.predicted[0] || "")}</select></td></tr>`).join("")}</tbody>
      </table>
      <label class="correct-memo">메모 (선택)<textarea id="cNote" rows="2" placeholder="예: 요구를 말한 문장인데 사생활로 걸림"></textarea></label>
    </div>
    <footer>
      <span class="muted" id="cState">아직 저장하지 않았습니다</span>
      <button type="button" class="primary" id="cSave">정정 저장</button>
    </footer>`;
  dlg.querySelector("[data-close]").addEventListener("click", () => dlg.close());
  dlg.querySelector("#cSave").addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    const body = {
      channel: currentMeta?.channel || "직접 입력",
      engine: r.backend_title,
      original: r.original,
      predicted_intensity: lv,
      corrected_intensity: Number(dlg.querySelector("#cLevel").value),
      sentences: sents.map((s, i) => {
        const v = dlg.querySelector(`select[data-i="${i}"]`).value;
        // 한 문장에 유형이 여러 개면, 바꾸지 않은 경우 원래 판정을 그대로 둔다
        const corrected = v === (s.predicted[0] || "") ? s.predicted : (v ? [v] : []);
        return { text: s.text, predicted: s.predicted, corrected };
      }),
      note: dlg.querySelector("#cNote").value.trim(),
    };
    btn.disabled = true;
    try {
      const res = await fetchJSON("/api/feedback", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
      });
      dlg.querySelector("#cState").textContent = res.changed
        ? `저장했습니다 · 지금까지 모인 정정 ${res.saved}건`
        : `바뀐 판정 없이 '맞음'으로 저장했습니다 · 모인 기록 ${res.saved}건`;
      btn.textContent = "저장됨";
    } catch (e) {
      dlg.querySelector("#cState").textContent = `저장 실패: ${e.message}`;
      btn.disabled = false;
    }
  });
  dlg.showModal();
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

// 다크 모드: 버튼으로 바꾸면 저장해 두고, 고른 적이 없으면 컴퓨터 설정(밝게/어둡게)을 따른다
function isDark() {
  const t = document.documentElement.dataset.theme;
  return t ? t === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
}
function showTheme() {
  const dark = isDark();
  $("#themeMode").setAttribute("aria-pressed", String(dark));
  $("#themeMode").textContent = dark ? "밝은 모드" : "다크 모드";
}
$("#themeMode").addEventListener("click", () => {
  const next = isDark() ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  store("cushion-theme", next);
  showTheme();
});
showTheme();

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
