const $ = (sel) => document.querySelector(sel);
const COLORS = ["#7a1f1f", "#1f4e7a", "#2e6b3f", "#7a5a1f", "#5a1f7a", "#1f7a74", "#7a1f5a", "#44506b"];

const state = {
  sid: null, ws: null, roles: [], speakers: {}, utterances: [],
  audioCtx: null, stream: null, node: null, demoTimer: null, demo: false,
  audioSid: null, audioUrl: null, muted: localStorage.getItem("sidang.muted") === "1",
};

async function api(path, opts = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
  return res.json();
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "style") node.style.cssText = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children) if (c !== null && c !== undefined) node.append(c.nodeType ? c : String(c));
  return node;
}

function fmtTime(sec) {
  const s = Math.max(0, Math.floor(sec));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  const mm = String(m).padStart(2, "0"), ss = String(r).padStart(2, "0");
  return h ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}

// ---- Pemutar audio ----
function seekTo(sec) {
  const a = $("#audio");
  if (!a.src) return;
  a.currentTime = Math.max(0, sec);
  a.play().catch(() => {});
}

function applyMute() {
  $("#audio").muted = state.muted;
  $("#btn-mute").textContent = state.muted ? "🔇 Senyap" : "🔊 Suara";
  localStorage.setItem("sidang.muted", state.muted ? "1" : "0");
}

function setAudioSource(sid, url) {
  const a = $("#audio");
  if (state.audioUrl) URL.revokeObjectURL(state.audioUrl);
  state.audioUrl = url.startsWith("blob:") ? url : null;
  state.audioSid = sid;
  a.src = url;
  a.playbackRate = parseFloat($("#speed").value);
  $("#player").hidden = false;
}

function clearAudio() {
  const a = $("#audio");
  a.pause();
  a.removeAttribute("src");
  a.load();
  if (state.audioUrl) URL.revokeObjectURL(state.audioUrl);
  Object.assign(state, { audioUrl: null, audioSid: null });
  $("#player").hidden = true;
}

function pcmToWavBlob(pcm, rate = 16000) {
  const buf = new ArrayBuffer(44 + pcm.length * 2), v = new DataView(buf);
  const tag = (o, t) => [...t].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  tag(0, "RIFF"); v.setUint32(4, 36 + pcm.length * 2, true); tag(8, "WAVEfmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  tag(36, "data"); v.setUint32(40, pcm.length * 2, true);
  new Int16Array(buf, 44).set(pcm);
  return new Blob([buf], { type: "audio/wav" });
}

function highlightPlaying() {
  const t = $("#audio").currentTime;
  let cur = null;
  for (const u of state.utterances) if (u.start <= t + 0.05) cur = u; else break;
  const prev = document.querySelector("#transcript li.playing");
  const next = cur ? document.getElementById(`u-${cur.id}`) : null;
  if (prev === next) return;
  prev?.classList.remove("playing");
  next?.classList.add("playing");
}

function setStatus(text, live = false) {
  const s = $("#status");
  s.textContent = text;
  s.classList.toggle("live", live);
}

function speakerInfo(label) {
  const sp = state.speakers[label] || {};
  const role = sp.role || sp.suggested_role || null;
  const n = parseInt((label || "S0").slice(1), 10) || 0;
  return {
    name: sp.display_name || role || `Pembicara ${n}`,
    confirmed: !!sp.role,
    color: COLORS[(n - 1 + COLORS.length) % COLORS.length],
  };
}

function renderUtterance(u) {
  const info = speakerInfo(u.speaker);
  const chip = el("span", { class: "chip", style: `background:${info.color}` }, info.name);
  if (!info.confirmed && state.speakers[u.speaker]?.suggested_role) chip.append(el("span", { class: "sug" }, " ?"));
  const text = el("div", { class: "text" + (u.edited ? " edited" : ""), contenteditable: "true", spellcheck: "false" });
  text.textContent = u.text;
  if (u.confidence !== undefined && u.confidence < 0.6) text.classList.add("lowconf");
  text.addEventListener("blur", async () => {
    const value = text.textContent.trim();
    if (value === u.text) return;
    u.text = value;
    await api(`/api/utterances/${u.id}`, { method: "PATCH", body: JSON.stringify({ text: value }) });
    text.classList.add("edited");
  });
  text.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); text.blur(); } });
  const time = el("span", { class: "time", title: "Putar dari sini", onclick: () => seekTo(u.start) }, fmtTime(u.start));
  return el("li", { id: `u-${u.id}` }, time, chip, text);
}

function renderTranscript() {
  const list = $("#transcript");
  list.replaceChildren(...state.utterances.map(renderUtterance));
}

function addUtterance(u) {
  state.utterances.push(u);
  const list = $("#transcript");
  list.append(renderUtterance(u));
  list.lastChild.scrollIntoView({ block: "nearest" });
}

function showPartial(ev) {
  const p = $("#partial");
  p.replaceChildren(
    el("span", { class: "time" }, fmtTime(ev.start) + "  "),
    el("span", {}, ev.committed + " "),
    el("span", { class: "tentative" }, ev.tentative),
  );
}

async function loadSpeakers() {
  if (!state.sid) return;
  const list = await api(`/api/sessions/${state.sid}/speakers`);
  state.speakers = Object.fromEntries(list.map((s) => [s.label, s]));
  renderSpeakers();
  renderTranscript();
}

function renderSpeakers() {
  const box = $("#speakers");
  const labels = Object.keys(state.speakers);
  if (!labels.length) { box.textContent = "Belum ada pembicara."; return; }
  box.replaceChildren(...labels.map((label) => {
    const sp = state.speakers[label];
    const info = speakerInfo(label);
    const select = el("select", { onchange: async (e) => {
      await api(`/api/sessions/${state.sid}/speakers/${label}`, { method: "PUT", body: JSON.stringify({ role: e.target.value }) });
      await loadSpeakers();
    } }, el("option", { value: "" }, "pilih peran"), ...state.roles.map((r) => el("option", { value: r }, r)));
    select.value = sp.role || "";
    const row = el("div", { class: "speaker-row" },
      el("span", { class: "chip", style: `background:${info.color}` }, label), select);
    if (!sp.role && sp.suggested_role) {
      const pct = Math.round((sp.confidence || 0) * 100);
      row.append(el("div", { class: "hint" }, `Saran: ${sp.suggested_role} (${pct}%)`,
        el("button", { onclick: async () => {
          await api(`/api/sessions/${state.sid}/speakers/${label}`, { method: "PUT", body: JSON.stringify({ role: sp.suggested_role }) });
          await loadSpeakers();
        } }, "Terapkan")));
    }
    return row;
  }));
}

function sourceLinks(ids) {
  return (ids || []).map((id) => el("a", { href: `#u-${id}`, onclick: (e) => {
    e.preventDefault();
    const row = document.getElementById(`u-${id}`);
    if (!row) return;
    row.scrollIntoView({ behavior: "smooth", block: "center" });
    row.classList.add("flash");
    setTimeout(() => row.classList.remove("flash"), 1500);
  } }, `[${id}]`));
}

function pointList(points) {
  return el("ul", {}, ...points.map((p) => el("li", {}, p.text, ...sourceLinks(p.sources))));
}

function renderSummary(s) {
  const box = $("#summary");
  const parts = [];
  if (s.agenda?.length) parts.push(el("h3", {}, "Agenda"), el("div", {}, s.agenda.join(", ")));
  if (s.overview?.length) parts.push(el("h3", {}, "Ringkasan"), pointList(s.overview));
  for (const [role, pts] of Object.entries(s.key_points || {})) {
    if (pts.length) parts.push(el("h3", {}, `Pokok keterangan: ${role}`), pointList(pts));
  }
  if (s.decisions?.length) parts.push(el("h3", {}, "Keputusan di persidangan"), pointList(s.decisions));
  if (s.next_hearing) parts.push(el("h3", {}, "Sidang berikutnya"), pointList([s.next_hearing]));
  const refs = s.legal_refs || {};
  const names = { pasal: "Pasal", undang_undang: "Undang-Undang", uang: "Uang", nomor_perkara: "Nomor perkara", tanggal: "Tanggal" };
  if (Object.keys(refs).length) {
    parts.push(el("h3", {}, "Rujukan hukum & angka"));
    parts.push(el("ul", {}, ...Object.entries(refs).flatMap(([k, items]) =>
      items.map((i) => el("li", {}, `${names[k] || k}: ${i.text}`, ...sourceLinks(i.sources))))));
  }
  for (const w of s.warnings || []) parts.push(el("div", { class: "warn" }, "⚠ " + w));
  parts.push(el("div", { class: "note muted" }, "Draf otomatis, wajib diperiksa Panitera Pengganti."));
  box.classList.remove("muted");
  box.replaceChildren(...parts);
}

async function makeSummary() {
  if (!state.sid) return;
  $("#btn-sum").disabled = true;
  $("#summary").textContent = "Menyusun ringkasan…";
  try {
    renderSummary(await api(`/api/sessions/${state.sid}/summary?engine=${$("#sum-engine").value}`, { method: "POST" }));
  } catch (e) {
    $("#summary").textContent = "Gagal membuat ringkasan: " + e.message;
  } finally {
    $("#btn-sum").disabled = false;
  }
}

async function newSession() {
  const body = { case_number: $("#case").value, court: $("#court").value, agenda: $("#agenda").value,
                 title: $("#case").value || "Sidang tanpa nomor" };
  const s = await api("/api/sessions", { method: "POST", body: JSON.stringify(body) });
  state.sid = s.id; state.utterances = []; state.speakers = {};
  clearAudio();
  renderTranscript(); renderSpeakers();
  $("#summary").textContent = "Ringkasan akan muncul di sini.";
  $("#session-title").textContent = `Sesi #${s.id} · ${s.case_number || "tanpa nomor"} · mulai ${s.started_at}`;
  $("#btn-sum").disabled = false;
  renderExports();
  return s.id;
}

async function openSession(id) {
  const s = await api(`/api/sessions/${id}`);
  state.sid = id;
  state.speakers = Object.fromEntries(s.speakers.map((x) => [x.label, x]));
  state.utterances = await api(`/api/sessions/${id}/utterances`);
  $("#session-title").textContent = `Sesi #${id} · ${s.case_number || "tanpa nomor"} · ${s.status}`;
  renderTranscript(); renderSpeakers(); renderExports();
  if (state.audioSid !== id) {
    clearAudio();
    if (s.has_audio) setAudioSource(id, `/api/sessions/${id}/audio`);
  }
  $("#btn-sum").disabled = false;
  if (s.summary) renderSummary(s.summary.content);
  else $("#summary").textContent = "Belum ada ringkasan.";
}

async function loadSessions() {
  const list = await api("/api/sessions");
  $("#sessions").replaceChildren(...list.slice(0, 15).map((s) =>
    el("li", { onclick: () => openSession(s.id) }, `#${s.id} ${s.case_number || s.title || "tanpa nomor"} · ${s.started_at?.slice(0, 16).replace("T", " ")}`)));
}

function renderExports() {
  const card = $("#export-card");
  card.hidden = !state.sid;
  if (!state.sid) return;
  const formats = [["docx", "Draf BAS (.docx)"], ["txt", "Teks (.txt)"], ["srt", "Subtitle (.srt)"], ["json", "Data (.json)"]];
  $("#exports").replaceChildren(...formats.map(([f, label]) =>
    el("a", { class: "file-btn", href: `/api/sessions/${state.sid}/export?format=${f}` }, label)));
}

function connect(sid) {
  return new Promise((resolve, reject) => {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/sessions/${sid}/live`);
    ws.binaryType = "arraybuffer";
    ws.onmessage = (msg) => {
      const ev = JSON.parse(msg.data);
      if (ev.type === "ready") resolve(ws);
      else if (ev.type === "partial") showPartial(ev);
      else if (ev.type === "final") { $("#partial").replaceChildren(); addUtterance(ev.utterance); }
      else if (ev.type === "speaker") loadSpeakers();
      else if (ev.type === "error") { setStatus(ev.message); reject(new Error(ev.message)); }
    };
    let opened = false;
    ws.onopen = () => { opened = true; };
    ws.onerror = () => reject(new Error("koneksi live gagal"));
    ws.onclose = () => {
      stopCapture();
      if (!opened) { setStatus("Koneksi live gagal"); reject(new Error("koneksi live gagal")); return; }
      setStatus("Selesai"); loadSpeakers(); loadSessions();
      if (state.audioSid !== sid) setAudioSource(sid, `/api/sessions/${sid}/audio`);
    };
    state.ws = ws;
  });
}

const WORKLET = `
class PcmWriter extends AudioWorkletProcessor {
  constructor() { super(); this.ratio = sampleRate / 16000; this.pos = 0; this.out = []; }
  process(inputs) {
    const ch = inputs[0][0];
    if (!ch) return true;
    while (this.pos < ch.length) {
      const i = Math.floor(this.pos), f = this.pos - i;
      const a = ch[i], b = i + 1 < ch.length ? ch[i + 1] : a;
      this.out.push(a + (b - a) * f);
      this.pos += this.ratio;
    }
    this.pos -= ch.length;
    if (this.out.length >= 4096) {
      const pcm = new Int16Array(this.out.length);
      for (let k = 0; k < this.out.length; k++) {
        const s = Math.max(-1, Math.min(1, this.out[k]));
        pcm[k] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
      this.port.postMessage(pcm.buffer, [pcm.buffer]);
      this.out = [];
    }
    return true;
  }
}
registerProcessor("pcm-writer", PcmWriter);`;

async function startMic() {
  try {
    const sid = await newSession();
    state.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: true, autoGainControl: true },
    });
    const ws = await connect(sid);
    state.audioCtx = new AudioContext();
    const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
    await state.audioCtx.audioWorklet.addModule(url);
    const src = state.audioCtx.createMediaStreamSource(state.stream);
    state.node = new AudioWorkletNode(state.audioCtx, "pcm-writer");
    state.node.port.onmessage = (e) => { if (ws.readyState === 1) ws.send(e.data); };
    src.connect(state.node);
    setLive(true);
  } catch (e) {
    setStatus("Gagal: " + e.message);
    stopCapture();
  }
}

async function startDemo() {
  let ws, pcm;
  try {
    const sid = await newSession();
    const res = await fetch("/api/demo/audio");
    pcm = new Int16Array(await res.arrayBuffer());
    ws = await connect(sid);
  } catch (e) {
    setStatus("Gagal: " + e.message);
    return;
  }
  setAudioSource(sid, URL.createObjectURL(pcmToWavBlob(pcm)));
  $("#speed").value = "1"; $("#audio").playbackRate = 1; $("#speed").disabled = true;
  $("#audio").play().catch(() => {});
  setLive(true, "Demo berjalan");
  const step = 4000;
  let i = 0;
  state.demoTimer = setInterval(() => {
    if (i >= pcm.length || ws.readyState !== 1) { clearInterval(state.demoTimer); stop(); return; }
    ws.send(pcm.slice(i, i + step).buffer);
    i += step;
  }, 125);
}

async function uploadFile(file) {
  const sid = await newSession();
  setStatus("Memproses rekaman…", true);
  setAudioSource(sid, URL.createObjectURL(file));
  $("#audio").play().catch(() => {});
  try {
    const r = await fetch(`/api/sessions/${sid}/upload`, { method: "POST", body: file });
    if (!r.ok) throw new Error(await r.text());
    await openSession(sid);
    setStatus("Rekaman selesai diproses");
  } catch (e) {
    setStatus("Gagal: " + e.message);
  }
  loadSessions();
}

function setLive(on, label = "Merekam") {
  setStatus(on ? label : "Siap", on);
  $("#btn-mic").disabled = on; $("#btn-demo").disabled = on; $("#btn-stop").disabled = !on;
}

function stopCapture() {
  $("#speed").disabled = false;
  if (state.demoTimer) clearInterval(state.demoTimer);
  if (state.node) state.node.disconnect();
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  if (state.audioCtx) state.audioCtx.close();
  Object.assign(state, { node: null, stream: null, audioCtx: null, demoTimer: null });
  $("#btn-mic").disabled = false; $("#btn-demo").disabled = false; $("#btn-stop").disabled = true;
}

function stop() {
  if (state.ws && state.ws.readyState === 1) state.ws.send(JSON.stringify({ type: "stop" }));
  stopCapture();
}

(async function init() {
  const info = await api("/api/info");
  state.roles = info.roles;
  state.demo = info.demo;
  $("#btn-demo").hidden = !info.demo;
  setStatus(info.demo ? "Mode demo" : `Model: ${info.asr_model}`);
  $("#btn-mic").onclick = startMic;
  $("#btn-demo").onclick = startDemo;
  $("#btn-stop").onclick = stop;
  $("#btn-sum").onclick = makeSummary;
  $("#speed").onchange = (e) => { $("#audio").playbackRate = parseFloat(e.target.value); };
  $("#btn-mute").onclick = () => { state.muted = !state.muted; applyMute(); };
  $("#audio").addEventListener("timeupdate", highlightPlaying);
  $("#audio").addEventListener("seeked", highlightPlaying);
  $("#audio").addEventListener("loadedmetadata", () => { $("#audio").playbackRate = parseFloat($("#speed").value); });
  applyMute();
  $("#file").onchange = (e) => e.target.files[0] && uploadFile(e.target.files[0]);
  loadSessions();
})();
