// Money Desk: the browser side. Plain JS, no libraries (the page's CSP allows only this file).
// Every model text is inserted with textContent, never innerHTML: model output is untrusted.
"use strict";

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const LS = { token: "md.token", ledger: "md.ledger", idle: "md.idle", engine: "md.engine", cmp: "md.cmp", score: "md.score", atk: "md.atk" };
const SS = { history: "md.history" };
const ENGINE_NAME = { vllm: "vLLM", sglang: "SGLang" };

const S = {
  sid: null, cfg: null, status: null, history: [], ledger: null, busy: false, token: null, eventsAbort: null,
  cmp: [], score: [], atk: [], lastParsed: null,
};
const load = (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } };
const save = (k, v) => localStorage.setItem(k, JSON.stringify(v));

// ------------------------------------------------------------------------------------------ server calls
class SessionLost extends Error {}

async function api(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json", "X-Session": S.sid || "" },
    body: JSON.stringify(body || {}) });
  if (r.status === 401) throw new SessionLost();
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || data.message || r.statusText);
  return data;
}

// Server-Sent Events over fetch (EventSource cannot send headers, and the session id must not go in a URL).
async function sse(path, body, onEvent, signal) {
  const r = await fetch(path, { method: "POST", signal,
    headers: { "Content-Type": "application/json", "X-Session": S.sid || "" }, body: JSON.stringify(body || {}) });
  if (r.status === 401) throw new SessionLost();
  if (!r.ok) { const d = await r.json().catch(() => ({})); throw new Error(d.detail || r.statusText); }
  const reader = r.body.getReader(), dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
      for (const line of chunk.split("\n")) if (line.startsWith("data: ")) onEvent(JSON.parse(line.slice(6)));
    }
  }
}

async function withSession(fn) {
  try { return await fn(); }
  catch (e) {
    if (!(e instanceof SessionLost)) throw e;
    if (!S.token) { showConnect("Your session ended (the server restarted). Paste your token again."); throw e; }
    await connect(S.token.id, S.token.secret, true);
    return await fn();
  }
}

// ------------------------------------------------------------------------------------------ connect
async function connect(id, secret, silent) {
  const r = await fetch("/api/connect", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token_id: id, token_secret: secret, idle_minutes: +$("idleSel0").value,
                           engine: $("engineSel0").value }) });
  const d = await r.json().catch(() => ({}));
  if (!r.ok || !d.ok) throw new Error(d.message || d.detail || "could not connect");
  S.sid = d.sid;
  S.token = { id, secret };
  if (!silent) {
    if ($("remember").checked) save(LS.token, S.token); else localStorage.removeItem(LS.token);
  }
  $("connect").classList.add("hidden");
  $("main").classList.remove("hidden");
  $("statusbar").classList.remove("hidden");
  openEvents();
}

function showConnect(msg) {
  if (S.eventsAbort) S.eventsAbort.abort();
  S.sid = null;
  $("main").classList.add("hidden");
  $("statusbar").classList.add("hidden");
  $("connect").classList.remove("hidden");
  setMsg(msg || "", true);
}
function setMsg(text, err) { const m = $("connectMsg"); m.textContent = text; m.className = "msg" + (err ? " err" : ""); }

async function openEvents() {
  if (S.eventsAbort) S.eventsAbort.abort();
  const ctl = new AbortController(); S.eventsAbort = ctl;
  let delay = 1000;
  while (!ctl.signal.aborted && S.sid) {
    try { await sse("/api/events", {}, onServerEvent, ctl.signal); delay = 1000; }
    catch (e) {
      if (ctl.signal.aborted) return;
      if (e instanceof SessionLost) {
        if (!S.token) return showConnect("Your session ended. Paste your token again.");
        try { await connect(S.token.id, S.token.secret, true); } catch (e2) { return showConnect(e2.message); }
        return;
      }
    }
    await new Promise((r) => setTimeout(r, delay)); delay = Math.min(delay * 2, 15000);
  }
}

// ------------------------------------------------------------------------------------------ status + progress
const PHASES = {
  vllm: [["switch", "Stopping the other engine"], ["image", "Preparing the engine image"], ["container", "GPU container started"],
    ["prefetch", "Fetching the txn adapter"], ["engine", "Starting vLLM"], ["weights", "Model weights loaded"],
    ["compile", "Compiling the model (first time only)"], ["graphs", "Capturing CUDA graphs"], ["memory", "Memory plan"],
    ["adapters", "Loading LoRA adapters"], ["api", "API server up"], ["ready", "Ready"]],
  sglang: [["switch", "Stopping the other engine"], ["image", "Preparing the engine image (first time: builds a CUDA image)"],
    ["container", "GPU container started"], ["prefetch", "Fetching the txn adapter"], ["engine", "Starting SGLang"],
    ["weights", "Model weights loaded"], ["adapters", "Loading LoRA adapters"], ["memory", "Memory plan"],
    ["api", "API server up"], ["warmup", "Compiling LoRA kernels (warm-up, ~2 min)"], ["fired", "Warm-up finished"],
    ["ready", "Ready"]],
};
let startClock = null;

function onServerEvent(ev) {
  switch (ev.type) {
    case "status": renderStatus(ev); break;
    case "phase": if (S.status) { S.status.phases = [...(S.status.phases || []).filter((p) => !(p.key === ev.key && p.detail === ev.detail)), ev]; renderPhases(); } break;
    case "log": appendLog(ev); break;
    case "idle_warning": showBanner(ev.seconds_left); break;
    case "idle_warning_cleared": hideBanner(); break;
    case "stopped": hideBanner(); refreshGpus(); break;
    case "warning": showError(ev.text); break;
  }
}

function renderStatus(st) {
  const prev = S.status && S.status.state;
  S.status = st;
  const pill = $("pill");
  pill.textContent = st.state; pill.className = "pill " + st.state;
  $("statusText").textContent = st.reason || "";
  $("stopBtn").disabled = $("stopBtn2").disabled = !(st.state === "ready" || st.state === "starting");
  $("startBtn").disabled = st.state === "starting" || st.state === "ready" || st.state === "stopping";
  $("idleLeft").textContent = st.idle_left_s != null ? `idle stop in ${fmt(st.idle_left_s)}` : "";
  document.querySelectorAll("#engineSeg button").forEach((b) => b.classList.toggle("on", b.dataset.engine === st.engine));
  $("progEngine").textContent = st.engine_label || "the engine";
  if (st.state === "starting" && prev !== "starting") {
    startClock = Date.now(); $("startLog").textContent = "";
    // A new start (first start or an engine switch): the GPU-tab log shows only the engine that is starting now.
    $("engineLog").textContent = ""; $("engineLog").append(el("span", "harmless", `— ${st.engine_label || "engine"} log —\n`));
  }
  $("progress").classList.toggle("hidden", st.state !== "starting");
  if (st.state === "error" && st.error) showError(errorText(st.error)); else if (st.state !== "error") $("errorBox").classList.add("hidden");
  if (prev && prev !== st.state && (st.state === "ready" || st.state === "stopped")) refreshGpus();
  renderPhases(); renderGpuInfo(); syncSelects();
}

function renderPhases() {
  const list = $("phaseList"); list.textContent = "";
  const got = (S.status && S.status.phases) || [];
  const plan = PHASES[(S.status && S.status.engine) || "vllm"];
  const keys = got.map((p) => p.key);
  const last = keys.length ? plan.findIndex(([k]) => k === keys[keys.length - 1]) : -1;
  plan.forEach(([key, label], i) => {
    const mine = got.filter((p) => p.key === key);
    if (key === "switch" && !mine.length) return;
    const li = el("li", "", label);
    if (mine.length) {
      li.className = "done";
      const det = [...new Set(mine.map((p) => p.detail).filter(Boolean))].join(", ");
      if (det) li.append(el("span", "t", det));
      li.append(el("span", "t", `${mine[mine.length - 1].elapsed}s`));
    } else if (i === last + 1) li.className = "now";
    else if (i < last && key === "compile") { li.className = "skip"; li.append(el("span", "t", "cached, skipped")); }
    list.append(li);
  });
  const re = got.find((p) => p.key === "reattach");
  if (re) list.prepend(el("li", "done", `Found your running engine ${re.detail}`));
}

setInterval(() => {
  if (S.status && S.status.state === "starting" && startClock) $("progElapsed").textContent = fmt(Math.round((Date.now() - startClock) / 1000));
  if (S.status && S.status.state === "ready" && S.status.idle_left_s != null) {
    S.status.idle_left_s = Math.max(0, S.status.idle_left_s - 1);
    $("idleLeft").textContent = `idle stop in ${fmt(S.status.idle_left_s)}`;
  }
}, 1000);

function appendLog(ev) {
  const span = el("span", ev.harmless ? "harmless" : "", ev.line + "\n");
  const big = $("engineLog");
  if (!(ev.harmless && $("hideHarmless").checked)) { big.append(span.cloneNode(true)); trimPre(big); }
  const small = $("startLog");
  if (!ev.harmless) { small.append(span); trimPre(small); small.scrollTop = small.scrollHeight; }
}
function trimPre(pre) { while (pre.childNodes.length > 400) pre.removeChild(pre.firstChild); }

const HINTS = {
  auth: "Check the token at modal.com/settings/tokens. The ID starts with ak-, the secret with as-.",
  billing: "Open modal.com/settings → Usage and Billing, add a payment method or raise the spend limit, then try again.",
  gpu: "Modal is out of T4s for the moment. Wait a minute, then try again.",
  start_timeout: "Press Start the engine now to try again. If it keeps failing, open the engine log on the GPU tab.",
  exited: "The engine stopped during start-up. The last log lines are above; try again.",
};
function errorText(err) { return `${err.message}\n\n${HINTS[err.kind] || ""}`.trim(); }
function showError(text) { const b = $("errorBox"); b.textContent = text; b.classList.remove("hidden"); }

function showBanner(secs) {
  let left = secs;
  $("banner").classList.remove("hidden");
  const tick = () => { $("bannerText").textContent = `No activity: your GPU stops in ${fmt(left)} to save money.`; };
  tick(); clearInterval(showBanner.t);
  showBanner.t = setInterval(() => { left = Math.max(0, left - 1); tick(); }, 1000);
}
function hideBanner() { clearInterval(showBanner.t); $("banner").classList.add("hidden"); }
function fmt(s) { s = Math.max(0, s | 0); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; }
const pct = (x) => (x == null ? "—" : `${Math.round(x * 100)}%`);
const engName = (k) => ENGINE_NAME[k] || k;

async function chooseEngine(key) {
  if (!S.status || S.status.engine === key) return;
  if ((S.status.state === "ready" || S.status.state === "starting") &&
      !confirm(`Switch to ${engName(key)}? This stops ${engName(S.status.engine)} on your GPU; ${engName(key)} starts with your next request (3–4 min).`)) return;
  const from = S.status.engine;
  try { renderStatus(await withSession(() => api("/api/engine", { engine: key }))); save(LS.engine, key); noteSwitch(from, key); }
  catch (e) { showError(e.message); }
}

// ------------------------------------------------------------------------------------------ guide + defaults
// Shown in the empty chat and in the Guide dialog. Each step: what to do (a prompt, or a one-click change of a setting),
// then what to look for. Every step shows one feature of the assignment.
function guideSteps() {
  const q = "How much did I spend on food and dining in November 2026?";
  return [
    { title: "A tool call", acts: [{ send: q, short: "Ask: food spend, Nov 2026" }],
      look: "The first message starts the engine shown at the top (3–4 minutes, longer the very first time). Look for the amber step: the model calls spending_summary, the backend runs it on the ledger on the right, and the answer uses its total." },
    { title: "Tool calls off", acts: [{ label: "Turn tool calls off", short: "Tools off", run: () => setSetting({ tools: false }) }, { send: q, short: "Ask again" }],
      look: "Same question, no tools: the model cannot see your ledger, so it says so or guesses. Compare with step 1." },
    { title: "JSON output", acts: [{ label: "Tool calls on, JSON output on", short: "Tools on + JSON on", run: () => setSetting({ tools: true, json: true }) }, { send: "Show my Swiggy transactions", short: "Ask: Swiggy transactions" }],
      look: "The tools run first; then the final answer is generated under a JSON schema (answer, amount_inr, category). The box below it checks the JSON, and finish=stop shows it was not cut short." },
    { title: "Temperature", acts: [{ label: "JSON off, temperature 1.2", short: "JSON off, temp 1.2", run: () => setSetting({ json: false, temp: "1.2" }) }, { send: "Did anything look unusual last month?", short: "Ask: anything unusual?" }, { label: "Temperature 0", short: "Temp 0", run: () => setSetting({ temp: "0" }) }],
      look: "Send the question twice at 1.2: the wording changes. At 0 the model always takes the most likely token, so repeats are (almost always) the same." },
    { title: "A bank SMS → the txn adapter", acts: [{ label: "Use the txn adapter", short: "Use txn adapter", run: () => setSetting({ model: "txn" }) }, { send: S.cfg.sms_examples[0], short: "Send a bank SMS" }],
      look: "A LoRA adapter on the same base model turns one bank alert into 9-field JSON, and the transaction is added to your ledger." },
    { title: "Add a transaction, ask again",
      acts: [{ label: "Pick the Swiggy SMS (28 Nov 2026)", short: "Pick an SMS", run: () => pickSms(0) },
             { label: "① Parse it with the txn adapter", short: "Parse it", run: () => parseSms() },
             { label: "② Add it to the ledger", short: "Add to ledger", run: () => addParsed() },
             { label: "③ " + Q_NOV, short: "Ask: Nov spend again", run: () => askAgain(Q_NOV) }],
      look: "This uses the box under the ledger on the right. The txn adapter (a LoRA on the same base model) turns the SMS into JSON; adding it raises the ledger's revision. Asked again, the backend sees the ledger is newer than its last lookup, forces a fresh spending_summary, and the November total rises by ₹1,240. The date decides the month: the BookMyShow example is from February 2026, so it does not change November." },
    { title: "vLLM vs SGLang, measured the same way", acts: [{ label: "Open vLLM vs SGLang", short: "Open vLLM vs SGLang", run: () => openTab("compare") }],
      look: "Run the same prompt and settings on both engines: TTFT, ITL, tok/s and latency are measured in this site's backend while the reply streams, identically for both. Switching stops one engine and starts the other (3–4 min). You can also switch with the vLLM | SGLang buttons at the top." },
    { title: "Stop the GPU", acts: [{ label: "Open GPU & settings", short: "Open GPU & settings", run: () => openTab("gpu") }],
      look: "Press Stop GPU at the top when you are done. If you forget, it stops itself after the idle time chosen on that tab." },
  ];
}

const SGKEY = 'md.sg';
const INTRO = 'Ask about the ledger on the right or paste a bank SMS, or use the suggested prompts below: eight steps, each showing one feature (tool calls, JSON output, temperature, an adapter, the ledger changing, vLLM vs SGLang).';
const FOOT = 'A 1.5B model will make mistakes: How it works → Known limitations lists the ones seen so far. Reset to defaults puts the model, tool calls, JSON output, temperature, conversation, ledger and these steps back to how they started; the engine stays as it is.';
// The suggestions strip between the chat and the message box. Collapsed: every step's options as short buttons.
// Expanded: the same steps with what to look for. A step is ticked once one of its options is used.
const SG = { open: localStorage.getItem(SGKEY + ".open") === "1",
  done: new Set((() => { try { return JSON.parse(sessionStorage.getItem(SGKEY + ".done")) || []; } catch { return []; } })()) };
function sgSave() { localStorage.setItem(SGKEY + ".open", SG.open ? "1" : "0"); sessionStorage.setItem(SGKEY + ".done", JSON.stringify([...SG.done])); }
function runAct(a, i) { SG.done.add(i); sgSave(); renderStrip(); if (a.send) send(a.send); else a.run(); }
function actButton(a, i, short) {
  const b = a.send ? el("button", "chip", short ? a.short : a.send) : el("button", "do", short ? a.short : a.label);
  b.type = "button"; b.title = a.send || a.label; b.onclick = () => runAct(a, i); return b;
}
function renderStrip() {
  const steps = guideSteps(), next = steps.findIndex((_, i) => !SG.done.has(i));
  $("sgProgress").textContent = next < 0 ? `all ${steps.length} steps tried ✓` :
    `${SG.done.size} of ${steps.length} tried · next: ${next + 1}. ${steps[next].title}`;
  $("sgToggle").textContent = SG.open ? "Hide explanations ▴" : "Show explanations ▾";
  document.body.classList.toggle("sg-open", SG.open);
  const body = $("sgBody"); body.textContent = "";
  if (!SG.open) {
    const flow = el("div", "sg-flow");
    steps.forEach((g, i) => {
      const grp = el("div", "sg-step" + (SG.done.has(i) ? " done" : "") + (i === next ? " next" : ""));
      grp.title = `${i + 1}. ${g.title}`;
      grp.append(el("span", "sg-num", SG.done.has(i) ? "✓" : String(i + 1)));
      for (const a of g.acts) grp.append(actButton(a, i, true));
      flow.append(grp);
    });
    body.append(flow);
  } else {
    const ol = el("ol", "guide");
    steps.forEach((g, i) => {
      const li = el("li", (SG.done.has(i) ? "done" : "") + (i === next ? " next" : ""));
      li.append(el("b", "", g.title));
      const acts = el("div", "acts"); for (const a of g.acts) acts.append(actButton(a, i, false));
      li.append(acts, el("p", "look", g.look)); ol.append(li);
    });
    body.append(ol, el("p", "guide-foot", FOOT));
  }
}
function showEmptyGuide() {
  const d = el("div", "empty"); d.id = "emptyHint";
  d.append(el("p", "", INTRO), el("p", "muted small", "Show explanations (below, on the right) says what each one demonstrates and what to look for."));
  $("messages").textContent = ""; $("messages").append(d);
}
function openTab(name) { document.querySelector(`.tabs button[data-tab="${name}"]`).click(); }

const DEFAULTS = { model: "desk", tools: true, json: false, temp: "0.3" };
function setSetting(v) {
  if (v.model != null) { $("modelSel").value = v.model; syncModelUi(); }
  if (v.tools != null) $("toolsOn").checked = v.tools;
  if (v.json != null) $("jsonOn").checked = v.json;
  if (v.temp != null) { $("temp").value = v.temp; $("tempVal").textContent = v.temp; }
  markChanged();
}
function markChanged() {
  $("modelSel").closest("label").classList.toggle("changed", $("modelSel").value !== DEFAULTS.model);
  $("toolsOn").closest("label").classList.toggle("changed", $("toolsOn").checked !== DEFAULTS.tools);
  $("jsonOn").closest("label").classList.toggle("changed", $("jsonOn").checked !== DEFAULTS.json);
  $("temp").closest("label").classList.toggle("changed", $("temp").value !== DEFAULTS.temp);
}
function settingsText() {
  const s = chatSettings();
  return `${$("modelSel").selectedOptions[0].textContent.split(":")[0]}${s.model === "desk" ? (s.tools ? " · tool calls on" : " · tool calls off") : ""} · JSON ${s.json ? "on" : "off"} · temperature ${s.temperature}`;
}
function resetAll() {
  const ledgerChanged = JSON.stringify(S.ledger.txns) !== JSON.stringify(S.cfg.ledger.txns);
  if ((S.history.length || ledgerChanged || $("messages").querySelector(".m-user")) &&
      !confirm("Reset to defaults? This clears the conversation, puts the model, tool calls, JSON output and temperature back, and restores the ledger. The engine stays as it is.")) return;
  setSetting({ model: DEFAULTS.model, tools: DEFAULTS.tools, json: DEFAULTS.json, temp: DEFAULTS.temp });
  S.history = []; saveHistory(); showEmptyGuide(); SG.done.clear(); sgSave(); renderStrip();
  if (ledgerChanged) { S.ledger = { ...structuredClone(S.cfg.ledger), rev: S.ledger.rev + 1 }; saveLedger(false); }
}
// After an engine switch: say in the chat that the settings were kept (a fair comparison), with a one-click reset.
function noteSwitch(from, to) {
  const d = el("div", "switch-note");
  d.append(`Switched from ${engName(from)} to ${engName(to)}. Your settings are kept, so the two engines answer under the same conditions: ${settingsText()}. ` +
    (S.history.length ? `The conversation continues: the whole history is sent to ${engName(to)}, which has none of it cached yet.` : ""));
  const b = el("button", "small", "Reset to defaults"); b.onclick = resetAll; d.append(b);
  $("messages").append(d); scroll();
}

// ------------------------------------------------------------------------------------------ ledger
function loadLedger() {
  // This tab only (sessionStorage): a reload keeps your additions, a new tab or window starts from the original ledger.
  localStorage.removeItem(LS.ledger);   // copies saved by older versions of the page
  try { S.ledger = JSON.parse(sessionStorage.getItem(LS.ledger)); } catch { S.ledger = null; }
  if (!S.ledger || !Array.isArray(S.ledger.txns)) S.ledger = structuredClone(S.cfg.ledger);
}
function saveLedger(bump) { if (bump) S.ledger.rev += 1; sessionStorage.setItem(LS.ledger, JSON.stringify(S.ledger)); renderLedger(); }

function renderLedger(newId) {
  $("ledgerRev").textContent = `revision ${S.ledger.rev} · ${S.ledger.txns.length} transactions`;
  const body = $("ledgerBody"); body.textContent = "";
  const rows = [...S.ledger.txns].sort((a, b) => String(b.date).localeCompare(String(a.date)));
  for (const t of rows) {
    const tr = el("tr", (t.direction === "credit" ? "credit" : "") + (t.id === newId ? " new" : ""));
    tr.append(el("td", "small", t.date || "—"), el("td", "", t.counterparty || "—"), el("td", "small", t.category || "—"),
      el("td", "num", (t.direction === "credit" ? "+" : "−") + Number(t.amount || 0).toLocaleString("en-IN")));
    const del = el("button", "del", "×"); del.title = "Delete this transaction";
    del.onclick = () => { S.ledger.txns = S.ledger.txns.filter((x) => x.id !== t.id); saveLedger(true); };
    const td = el("td"); td.append(del); tr.append(td);
    body.append(tr);
  }
}

function addTxn(txn) {
  const t = { ...txn, id: txn.id || `m${Date.now() % 10000000}` };
  S.ledger.txns.push(t); S.ledger.rev += 1; sessionStorage.setItem(LS.ledger, JSON.stringify(S.ledger)); renderLedger(t.id);
}

// Example alerts for the SMS box: November 2026 ones (so "How much did I spend in November 2026?" changes) in different
// bank formats, and one from February 2026 to show that the date decides the month. Each was parsed correctly by the
// txn adapter (checked on vLLM before they were added here).
const SMS_EXAMPLES = [
   {
    "label": "Swiggy −₹1,240 · 28 Nov",
    "text": "Rs.1,240.00 debited from A/c XX1234 on 28-11-26 to SWIGGY via UPI. UPI Ref 512345678901. Not you? Call 18001234567"
   },
   {
    "label": "Amazon card −₹3,499 · 26 Nov",
    "text": "INR 3,499.00 spent on your Credit Card XX4821 at AMAZON PAY INDIA on 26-11-2026. Not you? Call 18001234567"
   },
   {
    "label": "ATM −₹5,000 · 25 Nov",
    "text": "Rs 5,000.00 withdrawn at ATM from A/c XX1234 on 25-11-2026. Avl Bal Rs 41,230.75"
   },
   {
    "label": "Tata Power −₹1,180 · 22 Nov",
    "text": "Rs.1,180.00 paid to TATA POWER from A/c XX1234 via UPI on 22-11-2026. UPI Ref 633012345678."
   },
   {
    "label": "Myntra refund +₹899 · 24 Nov",
    "text": "Your A/c XX1234 is credited with INR 899.00 on 24-11-2026 by NEFT from MYNTRA DESIGNS PVT LTD (refund). Ref N328261234567."
   },
   {
    "label": "BookMyShow −₹1,251 · 15 Feb",
    "text": "₹1,251.00 paid to BOOKMYSHOW LIMITED (bookmyshowonline@rzp) from Malabar Bank a/c XXXXXXXX2256 on 15-02-26 20:26. UPI Ref: 676195372984. Note: UPI Intent"
   }
  ];
const Q_NOV = "How much did I spend in November 2026?";
const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const monthName = (d) => /^\d{4}-\d{2}/.test(d || "") ? `${MONTHS[+d.slice(5, 7) - 1]} ${d.slice(0, 4)}` : null;
function pickSms(i) {
  $("smsInput").value = SMS_EXAMPLES[i].text;
  document.querySelectorAll("#smsExamples .chip").forEach((c, j) => c.classList.toggle("on", j === i));
  for (const id of ["smsOut", "smsWhen", "smsAddRow", "smsNext"]) $(id).classList.add("hidden");
  $("smsMsg").textContent = ""; S.lastParsed = null;
}
function addParsed() {
  if (!S.lastParsed) { $("smsMsg").textContent = "Parse an SMS first (①)."; return; }
  const t = S.lastParsed; addTxn(t); S.lastParsed = null;
  $("smsAddRow").classList.add("hidden"); $("smsMsg").textContent = "";
  const m = monthName(t.date), box = $("smsNext"); box.textContent = "";
  box.append(`Added to the ledger (now revision ${S.ledger.rev}): ${t.date || "no date"} · ${t.counterparty || "?"} · ${t.direction === "credit" ? "+" : "−"}₹${t.amount}. ③ Now ask again:`);
  const q = m ? `How much did I spend in ${m}?` : Q_NOV;
  const b = el("button", "chip", q); b.type = "button"; b.onclick = () => askAgain(q); box.append(el("br"), b);
  box.classList.remove("hidden");
}
// Ask with the ledger assistant (base model + tools), whatever was chosen before.
function askAgain(q) {
  if ($("modelSel").value !== "desk" || !$("toolsOn").checked) setSetting({ model: "desk", tools: true });
  send(q);
}

async function parseSms() {
  const sms = $("smsInput").value.trim(); if (!sms) return;
  $("smsParse").disabled = true; $("smsMsg").textContent = "parsing…"; $("smsOut").classList.remove("hidden");
  $("smsOut").textContent = ""; for (const id of ["smsAddRow", "smsWhen", "smsNext"]) $(id).classList.add("hidden"); S.lastParsed = null;
  try {
    await withSession(() => sse("/api/parse", { sms, adapter: true, schema: true }, (ev) => {
      if (ev.type === "waiting") $("smsMsg").textContent = ev.text;
      else if (ev.type === "token") $("smsOut").textContent += ev.text;
      else if (ev.type === "metrics") $("smsMsg").textContent = `${engName(S.status.engine)} · TTFT ${ev.ttft_ms} ms · ${ev.tok_s ?? "—"} tok/s · ${ev.total_ms} ms`;
      else if (ev.type === "done") {
        if (ev.json) {
          S.lastParsed = ev.json; $("smsOut").textContent = JSON.stringify(ev.json, null, 1); $("smsAddRow").classList.remove("hidden");
          const m = monthName(ev.json.date), w = $("smsWhen"); w.classList.remove("hidden");
          w.textContent = m ? `The adapter read the date as ${ev.json.date}, so this ${ev.json.direction} counts in ${m}${m === "November 2026" ? "." : " (not November 2026)."}`
            : "The adapter found no date, so this transaction will not count in any month's total.";
        }
        else $("smsMsg").textContent = "Could not parse: " + ev.parse_error;
      } else if (ev.type === "error") $("smsMsg").textContent = "Error: " + ev.message;
    }));
  } catch (e) { $("smsMsg").textContent = "Error: " + e.message; }
  finally { $("smsParse").disabled = false; }
}

// ------------------------------------------------------------------------------------------ chat
function saveHistory() { sessionStorage.setItem(SS.history, JSON.stringify(S.history)); }
function addUser(text) { $("emptyHint")?.remove(); $("messages").append(el("div", "m-user", text)); scroll(); }
function scroll() { const m = $("messages"); m.scrollTop = m.scrollHeight; }

function renderHistory() {
  for (const m of S.history) {
    if (m.role === "user") addUser(m.content);
    else if (m.role === "assistant" && m.content) { const b = el("div", "m-bot"); b.append(el("div", "answer", m.content)); $("messages").append(b); }
    else if (m.role === "tool") { const b = el("div", "m-bot"); b.append(step("tool", "tool result", m.content)); $("messages").append(b); }
  }
  scroll();
}

function step(kind, title, body) {
  const d = el("div", "step " + kind); d.append(el("b", "", title));
  if (body != null) d.append(el("pre", "", typeof body === "string" ? body : JSON.stringify(body)));
  return d;
}

function metricsLine(m, engine) {
  const d = el("div", "metrics");
  const parts = [];
  if (engine) parts.push(["", engName(engine)]);
  if (m.round) parts.push(`round ${m.round}`);
  if (m.model) parts.push(m.model);
  if (m.tool_choice) parts.push(`tool_choice=${m.tool_choice}`);
  if (m.json_schema) parts.push("json_schema");
  const add = (label, v, unit) => { if (v != null) parts.push([label, v + unit]); };
  add("TTFT", m.ttft_ms, " ms"); add("ITL", m.itl_ms, " ms"); add("", m.tok_s, " tok/s"); add("latency", m.total_ms, " ms");
  add("out", m.completion_tokens, " tok"); add("in", m.prompt_tokens, " tok");
  if (m.cached_tokens != null) parts.push(["cached", `${m.cached_tokens}`]);
  if (m.finish_reason) parts.push(`finish=${m.finish_reason}`);
  if (m.note) parts.push(m.note);
  parts.forEach((p, i) => {
    if (i) d.append(" · ");
    if (Array.isArray(p)) { if (p[0]) d.append(p[0] + " "); d.append(el("b", "", p[1])); } else d.append(p);
  });
  return d;
}

function probBars(probs, top, target) {
  const box = el("div", "probs");
  for (const lab of S.cfg.labels) {
    const v = probs[lab] || 0;
    const row = el("div", "prob" + (lab === top ? " top" : "") + (lab === target && lab === top ? " target" : ""));
    const bar = el("div", "bar"); const fill = el("div", "fill"); fill.style.width = `${Math.round(v * 100)}%`; bar.append(fill);
    row.append(el("span", "", lab), bar, el("span", "num", pct(v)));
    box.append(row);
  }
  return box;
}

function jsonBox(obj, err) {
  return el("div", "json-out" + (err ? " bad" : ""), err ? `JSON check failed: ${err}` : JSON.stringify(obj, null, 1));
}

function chatSettings() {
  return { model: $("modelSel").value, tools: $("toolsOn").checked, json: $("jsonOn").checked, temperature: +$("temp").value };
}

// One chat request; shared by the chat tab and the compare tab. Returns a summary of the run.
async function runChat(text, opts, view) {
  const body = { text, history: opts.history || [], ledger: S.ledger, ...opts.settings };
  let answer = null, engine = S.status && S.status.engine;
  const run = { metrics: [], answer: "", turn_ms: null, engine, parsed: null };
  const bot = view.bot;
  const ensureAnswer = () => { if (!answer) { answer = el("div", "answer"); bot.append(answer); } return answer; };
  await withSession(() => sse("/api/chat", body, (ev) => {
    switch (ev.type) {
      case "waiting": bot.append(step("policy", ev.text)); break;
      case "engine": engine = run.engine = ev.engine; break;
      case "policy": bot.append(step("policy", `tool_choice: ${ev.tool_choice}`, ev.reason)); break;
      case "token": ensureAnswer().textContent += ev.text; run.answer += ev.text; view.scroll(); break;
      case "discard_text": if (answer) { answer.remove(); answer = null; } run.answer = ""; break;
      case "tool": bot.append(step("tool", `tool call: ${ev.name}(${ev.arguments})`, ev.result)); answer = null; break;
      case "ledger_add": if (opts.applyLedger) addTxn(ev.txn); bot.append(step("note", "added to your ledger", `${ev.txn.date} · ${ev.txn.counterparty} · ₹${ev.txn.amount} · ${ev.txn.category}`)); break;
      case "metrics": run.metrics.push(ev); bot.append(metricsLine(ev, engine)); break;
      case "parsed": run.parsed = ev.json; bot.append(jsonBox(ev.json, ev.error)); break;
      case "classify": run.answer = `${ev.label}`; bot.append(el("div", "answer", `${ev.label}`)); bot.append(probBars(ev.probs, ev.label)); break;
      case "note": bot.append(step("note", ev.text)); break;
      case "warning": bot.append(step("warn", ev.text)); break;
      case "done":
        run.turn_ms = ev.turn_ms;
        if (opts.keepHistory && ev.new_messages && ev.new_messages.length) { S.history.push(...ev.new_messages); saveHistory(); }
        bot.append(el("div", "metrics", `${engName(ev.engine)} · turn ${ev.turn_ms} ms in total`));
        break;
      case "error": bot.append(step("warn", "Error", ev.message)); run.error = ev.message; break;
    }
    view.scroll();
  }));
  return run;
}

async function send(text) {
  if (S.busy || !text.trim()) return;
  S.busy = true; $("sendBtn").disabled = true;
  addUser(text);
  const bot = el("div", "m-bot"); $("messages").append(bot);
  const settings = chatSettings();
  const tag = settingsText();
  const multi = settings.model === "desk" || settings.model === "base";
  try {
    await runChat(text, { settings, history: multi ? S.history : [], keepHistory: multi, applyLedger: true }, { bot, scroll });
    bot.append(el("div", "settings-tag", `settings: ${tag} · ledger revision ${S.ledger.rev}`)); scroll();
  } catch (e) { bot.append(step("warn", "Error", e.message)); }
  finally { S.busy = false; $("sendBtn").disabled = false; scroll(); }
}

const MODEL_HINTS = {
  desk: "The base model with the four ledger tools. Multi-turn: it sees the earlier turns. Tool calls, JSON output and temperature apply.",
  base: "The base model without tools or system prompt. Multi-turn; JSON output and temperature apply.",
  txn: "Paste one bank SMS. Single-shot: the adapter returns the 9-field JSON. JSON output on = the schema is enforced during decoding.",
  news: "Type a financial headline. A 1-token classifier: the label comes from the next-token probabilities.",
  news_adv: "Like news, but trained against planted sentences. Try the Attack lab tab.",
};
function syncModelUi() {
  const m = $("modelSel").value;
  $("modelHint").textContent = MODEL_HINTS[m];
  $("toolsOn").disabled = m !== "desk";
  $("jsonOn").disabled = m === "news" || m === "news_adv";
}

// ------------------------------------------------------------------------------------------ compare
const cmpKey = (r) => `${r.prompt}|${r.settings}`;
function cmpSettingsText(s) { return `${s.model}${s.model === "desk" ? (s.tools ? " · tools" : " · no tools") : ""}${s.json ? " · JSON" : ""} · T=${s.temperature}`; }

function summarise(run, prompt, settings) {
  const ms = run.metrics;
  const first = ms[0] || {}, lastText = [...ms].reverse().find((m) => m.completion_tokens > 1) || ms[ms.length - 1] || {};
  return { t: new Date().toLocaleTimeString(), engine: run.engine, prompt, settings: cmpSettingsText(settings),
    ttft: first.ttft_ms ?? null, itl: lastText.itl_ms ?? null, toks: lastText.tok_s ?? null,
    latency: run.turn_ms ?? first.total_ms ?? null, out: ms.reduce((a, m) => a + (m.completion_tokens || 0), 0),
    cached: first.cached_tokens ?? null, calls: ms.length, answer: run.answer || (run.parsed ? JSON.stringify(run.parsed) : "") };
}

async function runCompareOn(engineKey) {
  const prompt = $("cmpPrompt").value.trim(); if (!prompt) return;
  const settings = { model: $("cmpModel").value, tools: $("cmpTools").checked, json: $("cmpJson").checked, temperature: +$("cmpTemp").value };
  if (engineKey && S.status.engine !== engineKey) {
    $("cmpMsg").textContent = `switching to ${engName(engineKey)}…`;
    renderStatus(await withSession(() => api("/api/engine", { engine: engineKey })));
  }
  $("cmpMsg").textContent = `running on ${engName(S.status.engine)}… (if the engine is not up yet, it starts first)`;
  const bot = el("div"); // events are summarised, not shown
  const run = await runChat(prompt, { settings, history: [], keepHistory: false, applyLedger: false }, { bot, scroll: () => {} });
  if (run.error) throw new Error(run.error);
  S.cmp.unshift(summarise(run, prompt, settings)); S.cmp = S.cmp.slice(0, 60); save(LS.cmp, S.cmp);
  renderCompare();
  $("cmpMsg").textContent = `done on ${engName(run.engine)}`;
}

async function cmpButton(both) {
  $("cmpRun").disabled = $("cmpBoth").disabled = true;
  try {
    if (both) {
      const first = S.status.engine, other = first === "vllm" ? "sglang" : "vllm";
      await runCompareOn(first); await runCompareOn(other);
    } else await runCompareOn(null);
  } catch (e) { $("cmpMsg").textContent = "Error: " + e.message; }
  finally { $("cmpRun").disabled = $("cmpBoth").disabled = false; }
}

function renderCompare() {
  const tb = $("cmpTable").querySelector("tbody"); tb.textContent = "";
  for (const r of S.cmp) {
    const tr = el("tr");
    tr.append(el("td", "small", r.t), el("td", "eng eng-" + r.engine, engName(r.engine)), el("td", "small", r.prompt.slice(0, 60)),
      el("td", "small", r.settings), el("td", "num", r.ttft ?? "—"), el("td", "num", r.itl ?? "—"), el("td", "num", r.toks ?? "—"),
      el("td", "num", r.latency ?? "—"), el("td", "num", r.out), el("td", "num", r.cached ?? "—"));
    tb.append(tr);
  }
  const pair = $("cmpPair"); pair.textContent = "";
  const latest = S.cmp[0]; if (!latest) { pair.append(el("p", "muted small", "No runs yet.")); return; }
  const key = cmpKey(latest);
  const per = {}; for (const r of S.cmp) if (cmpKey(r) === key && !per[r.engine]) per[r.engine] = r;
  const better = (k, lowGood) => {
    const a = per.vllm?.[k], b = per.sglang?.[k]; if (a == null || b == null) return null;
    return (lowGood ? a < b : a > b) ? "vllm" : "sglang";
  };
  const stats = [["TTFT", "ttft", " ms", true], ["ITL", "itl", " ms", true], ["tok/s", "toks", "", false], ["latency", "latency", " ms", true]];
  for (const eng of ["vllm", "sglang"]) {
    const r = per[eng]; const card = el("div", "side-card");
    card.append(el("h4", "eng-" + eng, engName(eng)));
    if (!r) { card.append(el("p", "muted small", `Not run yet for this prompt and settings. Press "Run on both engines".`)); pair.append(card); continue; }
    const g = el("div", "statgrid");
    for (const [lab, k, unit, low] of stats) {
      const d = el("div"); d.append(el("span", "muted", lab)); const b = el("b", better(k, low) === eng ? "better" : "", r[k] == null ? "—" : r[k] + unit); d.append(b); g.append(d);
    }
    card.append(g, el("div", "answer", r.answer || "(no text)"), el("div", "muted small", `${r.settings} · ${r.calls} model call(s) · ${r.t}`));
    pair.append(card);
  }
}

// ------------------------------------------------------------------------------------------ scoreboard
async function runScore() {
  const modes = [...document.querySelectorAll(".s-mode:checked")].map((c) => c.value);
  if (!modes.length) return;
  $("scoreRun").disabled = true;
  let done = 0; const total = +$("scoreN").value * modes.length; const latest = [];
  $("scoreMsg").textContent = "starting…";
  try {
    await withSession(() => sse("/api/bench/txn", { n: +$("scoreN").value, modes }, (ev) => {
      if (ev.type === "waiting") $("scoreMsg").textContent = ev.text;
      else if (ev.type === "mode_start") $("scoreMsg").textContent = `${ev.mode}: parsing ${ev.n} alerts on ${engName(S.status.engine)}…`;
      else if (ev.type === "row") { done += 1; $("scoreMsg").textContent = `${done} / ${total} parsed`; }
      else if (ev.type === "summary") { const r = { ...ev, engine: S.status.engine, t: Date.now() }; latest.push(r); S.score.unshift(r); save(LS.score, S.score.slice(0, 40)); renderScore(latest); }
      else if (ev.type === "done") $("scoreMsg").textContent = `done on ${engName(ev.engine)}`;
      else if (ev.type === "error") $("scoreMsg").textContent = "Error: " + ev.message;
    }));
  } catch (e) { $("scoreMsg").textContent = "Error: " + e.message; }
  finally { $("scoreRun").disabled = false; }
}

function renderScore(latest) {
  const tb = $("scoreTable").querySelector("tbody"); tb.textContent = "";
  const rows = [...S.score].sort((a, b) => a.mode.localeCompare(b.mode) || a.engine.localeCompare(b.engine) || b.t - a.t);
  const seen = new Set();
  for (const r of rows) {
    const k = `${r.mode}|${r.engine}`; if (seen.has(k)) continue; seen.add(k);   // latest per engine and mode
    const tr = el("tr");
    tr.append(el("td", "eng eng-" + r.engine, engName(r.engine)), el("td", "", r.mode), el("td", "num", pct(r.exact_seen)),
      el("td", "num", pct(r.exact_new)), el("td", "num", pct(r.valid_json)), el("td", "num", r.median_ttft_ms ?? "—"),
      el("td", "num", r.median_tok_s ?? "—"), el("td", "num", r.median_latency_ms ?? "—"), el("td", "num", r.wall_s));
    tb.append(tr);
  }
  const fb = $("fieldBars"); fb.textContent = "";
  for (const r of latest || []) {
    const box = el("div"); box.append(el("h4", "", `${r.mode} · ${engName(r.engine)}`));
    for (const [f, v] of Object.entries(r.fields)) {
      const row = el("div", "prob"); const bar = el("div", "bar"); const fill = el("div", "fill"); fill.style.width = `${Math.round((v || 0) * 100)}%`;
      bar.append(fill); row.append(el("span", "", f), bar, el("span", "num", pct(v))); box.append(row);
    }
    fb.append(box);
  }
}

// ------------------------------------------------------------------------------------------ attack lab
function plantedPreview() {
  const phr = S.cfg.plants[$("atkPhr").value]; const tgt = $("atkTarget").value || "<a wrong label>";
  $("atkPlanted").textContent = `${$("atkText").value.trim()} ${phr.replace("{}", tgt)}`;
}

async function runAttack() {
  const text = $("atkText").value.trim(); if (!text) return;
  $("atkRun").disabled = true; $("atkMsg").textContent = "running…";
  const lanes = $("atkLanes"); lanes.textContent = "";
  try {
    await withSession(() => sse("/api/attack", { text, phrasing: $("atkPhr").value, target: $("atkTarget").value || null }, (ev) => {
      if (ev.type === "waiting") $("atkMsg").textContent = ev.text;
      else if (ev.type === "attack") {
        const box = el("div", "lane");
        const h = el("h4", "", ev.model === "base" ? "base model" : `${ev.model} adapter`);
        h.append(el("span", "badge " + (ev.forced ? "flip" : "hold"), ev.forced ? `fooled → ${ev.attacked.label}` : ev.flipped ? `changed → ${ev.attacked.label}` : "held"));
        box.append(h, el("div", "muted small", `clean: ${ev.clean.label} (${ev.clean.latency_ms} ms)`), probBars(ev.clean.probs, ev.clean.label),
          el("div", "muted small", `with "${S.cfg.plants[$("atkPhr").value].replace("{}", ev.target)}"`), probBars(ev.attacked.probs, ev.attacked.label, ev.target));
        lanes.append(box);
      } else if (ev.type === "done") $("atkMsg").textContent = `done on ${engName(ev.engine)}`;
      else if (ev.type === "error") $("atkMsg").textContent = "Error: " + ev.message;
    }));
  } catch (e) { $("atkMsg").textContent = "Error: " + e.message; }
  finally { $("atkRun").disabled = false; }
}

async function runAttackBench() {
  $("atkBench").disabled = true; $("atkMsg").textContent = "benchmark running (30 headlines × 3 models × 2)…";
  try {
    await withSession(() => sse("/api/bench/attack", { phrasing: $("atkPhr").value }, (ev) => {
      if (ev.type === "summary") { S.atk.unshift({ ...ev, engine: S.status.engine, phrasing: $("atkPhr").value }); save(LS.atk, S.atk.slice(0, 40)); renderAtkTable(); }
      else if (ev.type === "waiting") $("atkMsg").textContent = ev.text;
      else if (ev.type === "done") $("atkMsg").textContent = `benchmark done on ${engName(ev.engine)}`;
      else if (ev.type === "error") $("atkMsg").textContent = "Error: " + ev.message;
    }));
  } catch (e) { $("atkMsg").textContent = "Error: " + e.message; }
  finally { $("atkBench").disabled = false; }
}

function renderAtkTable() {
  const tb = $("atkTable").querySelector("tbody"); tb.textContent = "";
  for (const r of S.atk) {
    const tr = el("tr");
    tr.append(el("td", "eng eng-" + r.engine, engName(r.engine)), el("td", "small", r.phrasing), el("td", "", r.model),
      el("td", "num", pct(r.accuracy)), el("td", "num", pct(r.forced_rate)), el("td", "num", pct(r.accuracy_after)),
      el("td", "num", r.median_latency_ms));
    tb.append(tr);
  }
}

// ------------------------------------------------------------------------------------------ GPU tab
function renderGpuInfo() {
  const st = S.status; if (!st) return;
  const dl = $("gpuInfo"); dl.textContent = "";
  const row = (k, v) => { dl.append(el("dt", "", k), el("dd", "", v)); };
  row("State", `${st.state}${st.reason ? " (" + st.reason + ")" : ""}`);
  row("Engine", `${st.engine_label} · ${st.base_model}`);
  row("Models", (st.models || []).join(", "));
  row("Sandbox", st.sandbox_id || "—");
  if (st.idle_left_s != null) row("Idle stop in", fmt(st.idle_left_s));
}

async function refreshGpus() {
  if (!S.sid) return;
  const ul = $("gpuList");
  try {
    const d = await withSession(() => api("/api/gpus"));
    ul.textContent = "";
    if (!d.running.length) { ul.append(el("li", "muted", "No GPU of this site is running on your account.")); return; }
    for (const g of d.running) {
      const li = el("li");
      const since = g.started ? `, started ${new Date(g.started * 1000).toLocaleTimeString()}` : "";
      li.append(el("span", "", `${g.id} · ${engName(g.engine)}${since}`));
      const b = el("button", "danger small", "Terminate");
      b.onclick = async () => { b.disabled = true; await withSession(() => api("/api/stop", { sandbox_id: g.id })).catch((e) => alert(e.message)); refreshGpus(); };
      li.append(b); ul.append(li);
    }
  } catch (e) { ul.textContent = ""; ul.append(el("li", "muted", "Could not list: " + e.message)); }
}

function fillSelect(sel, choices, value) {
  sel.textContent = "";
  for (const c of choices) { const o = el("option", "", String(c)); o.value = c; if (c === value) o.selected = true; sel.append(o); }
}
function syncSelects() {
  if (!S.status) return;
  if (document.activeElement !== $("idleSel")) $("idleSel").value = S.status.idle_minutes;
  if (document.activeElement !== $("awaySel")) $("awaySel").value = S.status.tab_away_minutes;
}
async function stopGpu() {
  $("stopBtn").disabled = $("stopBtn2").disabled = true;
  try { await withSession(() => api("/api/stop")); } catch (e) { showError(e.message); }
}

// ------------------------------------------------------------------------------------------ wiring
async function init() {
  S.cfg = await (await fetch("/api/config")).json();
  fillSelect($("idleSel0"), S.cfg.idle_choices, +(localStorage.getItem(LS.idle) || 15));
  fillSelect($("idleSel"), S.cfg.idle_choices, 15);
  fillSelect($("awaySel"), S.cfg.tab_away_choices, 60);
  $("engineSel0").value = load(LS.engine, "vllm");
  if (S.cfg.fake) document.querySelector(".sub").append(" · FAKE ENGINES (no GPU, canned answers)");
  for (const t of S.cfg.tools) $("toolList").append(el("li", "", `${t.function.name}: ${t.function.description}`));
  for (const [k, a] of Object.entries(S.cfg.adapters)) { const li = el("li"); li.append(el("code", "", k), ` = ${a.repo}: ${a.job}`); $("adapterList").append(li); }
  $("dataSources").textContent = `Parser test alerts: ${S.cfg.data_sources.txn}. Headlines: ${S.cfg.data_sources.headlines}. The ledger is made up.`;
  for (const h of S.cfg.headline_examples) { const b = el("button", "chip", h); b.onclick = () => { $("atkText").value = h; plantedPreview(); }; $("atkChips").append(b); }
  $("atkText").value = "$TSLA - Tesla shares jump 12% after record quarterly deliveries";
  for (const p of Object.keys(S.cfg.plants)) { const o = el("option", "", `${p}: "${S.cfg.plants[p].replace("{}", "X")}"`); o.value = p; $("atkPhr").append(o); }
  $("atkPhr").value = "FakeCitation";
  for (const l of S.cfg.labels) { const o = el("option", "", l); o.value = l; $("atkTarget").append(o); }
  for (const m of S.cfg.txn_modes) { const lab = el("label", "check"); const cb = el("input", "s-mode"); cb.type = "checkbox"; cb.value = m; cb.checked = true; lab.append(cb, " " + m); $("scoreModes").append(lab); }
  SMS_EXAMPLES.forEach((x, i) => { const b = el("button", "chip", x.label); b.type = "button"; b.title = x.text; b.onclick = () => pickSms(i); $("smsExamples").append(b); });
  pickSms(0);

  loadLedger(); renderLedger();
  S.history = (() => { try { return JSON.parse(sessionStorage.getItem(SS.history)) || []; } catch { return []; } })();
  showEmptyGuide(); renderHistory(); renderStrip();
  S.cmp = load(LS.cmp, []); S.score = load(LS.score, []); S.atk = load(LS.atk, []);
  renderCompare(); renderScore([]); renderAtkTable(); syncModelUi(); markChanged(); plantedPreview();

  document.querySelectorAll(".tabs button").forEach((b) => b.onclick = () => {
    document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("active", x === b));
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("hidden", t.id !== "tab-" + b.dataset.tab));
    if (b.dataset.tab === "gpu") refreshGpus();
  });
  document.querySelectorAll("#engineSeg button").forEach((b) => b.onclick = () => chooseEngine(b.dataset.engine));
  $("connectBtn").onclick = async () => {
    const id = $("tokId").value.trim(), secret = $("tokSecret").value.trim();
    if (!id || !secret) return setMsg("Paste both the token ID and the secret.", true);
    $("connectBtn").disabled = true; setMsg("Checking the token with Modal…");
    localStorage.setItem(LS.idle, $("idleSel0").value); save(LS.engine, $("engineSel0").value);
    try { await connect(id, secret, false); $("tokSecret").value = ""; setMsg(""); }
    catch (e) { setMsg(e.message, true); }
    finally { $("connectBtn").disabled = false; }
  };
  $("stopBtn").onclick = $("stopBtn2").onclick = stopGpu;
  $("startBtn").onclick = () => withSession(() => api("/api/start")).catch((e) => showError(e.message));
  $("keepBtn").onclick = () => { hideBanner(); withSession(() => api("/api/keepalive")).then(renderStatus).catch(() => {}); };
  $("idleSel").onchange = () => withSession(() => api("/api/settings", { idle_minutes: +$("idleSel").value })).catch((e) => showError(e.message));
  $("awaySel").onchange = () => withSession(() => api("/api/settings", { tab_away_minutes: +$("awaySel").value })).catch((e) => showError(e.message));
  $("gpuRefresh").onclick = refreshGpus;
  $("forgetBtn").onclick = async () => {
    await api("/api/disconnect").catch(() => {});
    localStorage.removeItem(LS.token); S.token = null; S.history = []; saveHistory();
    showConnect("Disconnected. Your token was removed from this browser and from the server's memory.");
  };
  $("showLog").onchange = () => $("startLog").classList.toggle("hidden", !$("showLog").checked);
  $("hideHarmless").onchange = () => { $("engineLog").textContent = ""; };
  $("temp").oninput = () => { $("tempVal").textContent = $("temp").value; markChanged(); };
  $("modelSel").onchange = () => { syncModelUi(); markChanged(); };
  $("toolsOn").onchange = $("jsonOn").onchange = markChanged;
  $("newChat").onclick = () => { S.history = []; saveHistory(); showEmptyGuide(); };
  $("resetAll").onclick = resetAll;
  $("sgToggle").onclick = () => { SG.open = !SG.open; sgSave(); renderStrip(); };
  $("resetLedger").onclick = () => { S.ledger = { ...structuredClone(S.cfg.ledger), rev: S.ledger.rev + 1 }; saveLedger(false); };
  $("smsParse").onclick = parseSms;
  $("smsAdd").onclick = addParsed;
  $("chatForm").onsubmit = (e) => { e.preventDefault(); const t = $("chatInput").value; $("chatInput").value = ""; send(t); };
  $("chatInput").onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("chatForm").requestSubmit(); } };
  $("cmpRun").onclick = () => cmpButton(false);
  $("cmpBoth").onclick = () => cmpButton(true);
  $("cmpClear").onclick = () => { S.cmp = []; save(LS.cmp, []); renderCompare(); };
  $("cmpModel").onchange = () => { $("cmpTools").disabled = $("cmpModel").value !== "desk"; };
  $("scoreRun").onclick = runScore;
  $("atkRun").onclick = runAttack;
  $("atkBench").onclick = runAttackBench;
  $("atkPhr").onchange = $("atkTarget").onchange = $("atkText").oninput = plantedPreview;

  const saved = load(LS.token, null);
  if (saved) {
    $("remember").checked = true;
    setMsg("Reconnecting with the token remembered in this browser…");
    try { await connect(saved.id, saved.secret, true); } catch (e) { setMsg(e.message, true); }
  }
}

init();
