// Auris — Environmental Sound Awareness for deaf / hard-of-hearing users.
// On-device inference with TensorFlow.js + YAMNet (bundled locally).
// Audio never leaves the browser.
import * as tf from '@tensorflow/tfjs';

const BASE = import.meta.env.BASE_URL; // '/' in dev, '/auris/' on GitHub Pages
const url = (p) => BASE + p.replace(/^\//, '');

// ---------- Config ----------
const TARGET_RATE = 16000;          // YAMNet expects 16kHz mono
const WINDOW = 15600;                // ~0.975s window YAMNet input length
const HOP = 7800;                    // 0.4875s hop (50% overlap)
const DEBOUNCE_FRAMES = 3;          // consecutive frames above threshold to fire
const COOLDOWN_MS = 5000;           // suppress same sound re-fire for 5s
const HISTORY_MAX = 50;
const MODEL_URL = url('model/model.json');   // bundled locally (TF Hub URL is 403 since Kaggle migration)

// Preset sound categories. Each maps to YAMNet AudioSet class display names
// (substring match). Each has a default priority + threshold (user-adjustable).
const PRESETS = [
  { key: 'smoke_alarm', label: 'Smoke alarm', icon: '🚨', priority: 'CRITICAL', threshold: 0.20,
    classes: ['smoke detector', 'smoke alarm', 'fire alarm'] },
  { key: 'siren', label: 'Siren', icon: '🚨', priority: 'CRITICAL', threshold: 0.20,
    classes: ['siren', 'civil defense siren', 'air horn', 'emergency siren', 'fire engine'] },
  { key: 'glass', label: 'Glass breaking', icon: '🚨', priority: 'CRITICAL', threshold: 0.25,
    classes: ['glass shatter', 'glassbreak', 'glass breaking'] },
  { key: 'doorbell', label: 'Doorbell', icon: '🔔', priority: 'HIGH', threshold: 0.25,
    classes: ['doorbell', 'door bell', 'chime', 'ding-dong'] },
  { key: 'phone', label: 'Phone ringing', icon: '📞', priority: 'HIGH', threshold: 0.25,
    classes: ['telephone bell ringing', 'telephone', 'ringtone', 'ring tone'] },
  { key: 'baby', label: 'Baby crying', icon: '👶', priority: 'HIGH', threshold: 0.25,
    classes: ['baby cry', 'infant cry', 'baby crying', 'wail, moan'] },
  { key: 'knock', label: 'Knocking', icon: '🚪', priority: 'NORMAL', threshold: 0.30,
    classes: ['knock', 'knocking', 'door knock'] },
  { key: 'dog', label: 'Dog barking', icon: '🐕', priority: 'NORMAL', threshold: 0.30,
    classes: ['dog bark', 'dog barking', 'dog', 'yip'] },
  { key: 'alarm_clock', label: 'Alarm clock', icon: '⏰', priority: 'HIGH', threshold: 0.25,
    classes: ['alarm clock', 'alarm bell', 'buzzer'] },
];

// ---------- State ----------
let yamnetModel = null;
let classNames = null;
let audioCtx = null;
let micStream = null;
let sourceNode = null;
let workletNode = null;
let processorNode = null;          // legacy fallback
let ringBuffer = new Float32Array(0);
let running = false;
let inferenceLoopId = null;
const frameHits = {};
const lastFire = {};
let customSounds = [];
let settings = {};                // per-key {enabled, threshold}
let useWorklet = false;
let notifPermission = 'default';

// ---------- DOM ----------
const $ = (id) => document.getElementById(id);
const statusEl = $('status');
const startBtn = $('start-btn');
const livePanel = $('live-panel');
const historyPanel = $('history-panel');
const nowSound = $('now-sound');
const nowConf = $('now-conf');
const confBar = $('confidence-bar');
const historyEl = $('history');
const criticalOverlay = $('critical-overlay');
const criticalTitle = $('critical-title');
const criticalIcon = $('critical-icon');
const criticalConfEl = $('critical-conf');
const criticalAck = $('critical-ack');
const demoBtn = $('demo-btn');
const stopBtn = $('stop-btn');
const permError = $('perm-error');
const trainBtn = $('train-btn');
const trainName = $('train-name');
const trainStatus = $('train-status');
const customList = $('custom-list');
const settingsBtn = $('settings-btn');
const settingsPanel = $('settings-panel');
const settingsClose = $('settings-close');
const settingsBody = $('settings-body');
const topList = $('top-list');
const specCanvas = $('spec-canvas');
const specCtx = specCanvas.getContext('2d');

// ---------- Settings ----------
function defaultSettings() {
  const s = {};
  for (const p of PRESETS) s[p.key] = { enabled: true, threshold: p.threshold };
  return s;
}
function loadSettings() {
  try {
    const raw = localStorage.getItem('auris_settings');
    settings = raw ? JSON.parse(raw) : defaultSettings();
    // merge any new preset keys
    const d = defaultSettings();
    for (const k of Object.keys(d)) if (!(k in settings)) settings[k] = d[k];
  } catch { settings = defaultSettings(); }
}
function saveSettings() {
  try { localStorage.setItem('auris_settings', JSON.stringify(settings)); } catch {}
}
function getThreshold(key) {
  return (settings[key] && typeof settings[key].threshold === 'number') ? settings[key].threshold : (PRESETS.find(p => p.key === key) || {}).threshold;
}
function isEnabled(key) {
  return settings[key] ? settings[key].enabled !== false : true;
}

function renderSettings() {
  settingsBody.innerHTML = PRESETS.map(p => {
    const en = isEnabled(p.key);
    const th = getThreshold(p.key);
    return `<div class="setting-row" data-key="${p.key}">
      <label class="setting-toggle">
        <input type="checkbox" data-field="enabled" ${en ? 'checked' : ''}/>
        <span class="setting-icon">${p.icon}</span>
        <span class="setting-label">${p.label}</span>
        <span class="setting-pri ${p.priority.toLowerCase()}">${p.priority}</span>
      </label>
      <div class="setting-thresh">
        <input type="range" min="0.05" max="0.80" step="0.01" value="${th}" data-field="threshold" ${en ? '' : 'disabled'}/>
        <span class="thresh-val">${(th*100).toFixed(0)}%</span>
      </div>
    </div>`;
  }).join('');
  settingsBody.querySelectorAll('.setting-row').forEach(row => {
    const key = row.dataset.key;
    row.querySelector('[data-field="enabled"]').addEventListener('change', (e) => {
      settings[key] = settings[key] || {};
      settings[key].enabled = e.target.checked;
      row.querySelector('[data-field="threshold"]').disabled = !e.target.checked;
      saveSettings();
    });
    const range = row.querySelector('[data-field="threshold"]');
    const valEl = row.querySelector('.thresh-val');
    range.addEventListener('input', (e) => {
      settings[key] = settings[key] || {};
      settings[key].threshold = parseFloat(e.target.value);
      valEl.textContent = (settings[key].threshold*100).toFixed(0) + '%';
      saveSettings();
    });
  });
}
settingsBtn.addEventListener('click', () => { renderSettings(); settingsPanel.hidden = false; });
settingsClose.addEventListener('click', () => { settingsPanel.hidden = true; });

// ---------- Init ----------
async function init() {
  try {
    statusEl.textContent = 'Loading AI model…';
    statusEl.className = 'status status-loading';
    const csvRes = await fetch(url('yamnet_class_map.csv'));
    const csvText = await csvRes.text();
    classNames = parseClassMap(csvText);
    yamnetModel = await tf.loadGraphModel(MODEL_URL);
    loadSettings();
    loadCustomSounds();
    renderCustomList();
    // Warm up + verify inference works (catches model API issues early)
    try {
      const testWin = new Float32Array(WINDOW);
      const { probs, emb } = await inferWindow(testWin);
      console.log('YAMNet warmup OK, probs length:', probs.length, 'emb length:', emb.length);
    } catch (e) {
      console.error('YAMNet inference failed', e);
      statusEl.textContent = 'Model loaded but inference failed. See console.';
      statusEl.className = 'status status-off';
      return;
    }
    startBtn.disabled = false;
    statusEl.textContent = 'Ready — click to start';
    statusEl.className = 'status status-ready';
    // PWA service worker
    if ('serviceWorker' in navigator) {
      try { await navigator.serviceWorker.register(url('sw.js'), { scope: BASE }); } catch (e) { console.warn('SW', e); }
    }
    // notifications permission prompt deferred until user action
  } catch (err) {
    console.error(err);
    statusEl.textContent = 'Failed to load model. Check network.';
    statusEl.className = 'status status-off';
  }
}

function parseClassMap(text) {
  const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
  const names = [];
  for (let i = 1; i < lines.length; i++) {
    const line = lines[i];
    const firstComma = line.indexOf(',');
    const secondComma = line.indexOf(',', firstComma + 1);
    let name = line.slice(secondComma + 1);
    if (name.startsWith('"') && name.endsWith('"')) name = name.slice(1, -1);
    names.push(name);
  }
  return names;
}

// ---------- Inference helper ----------
// Tries predict (sync) first; falls back to executeAsync (some graph models need it).
async function inferWindow(win) {
  let outputs;
  try {
    outputs = tf.tidy(() => {
      const waveform = tf.tensor1d(win);
      const result = yamnetModel.predict(waveform);
      const arr = Array.isArray(result) ? result : [result];
      return arr.map((t) => ({ shape: t.shape, data: t.dataSync() }));
    });
  } catch (e) {
    const waveform = tf.tensor1d(win);
    const result = await yamnetModel.executeAsync(waveform);
    const arr = Array.isArray(result) ? result : [result];
    outputs = arr.map((t) => ({ shape: t.shape, data: t.dataSync() }));
    waveform.dispose();
  }
  return parseOutputs(outputs);
}

function parseOutputs(outputs) {
  // outputs: [{shape, data}] for [scores(N,521), embeddings(N,1024), spectrogram(M,64)]
  const scoresData = outputs[0];
  const embData = outputs[1];
  const specData = outputs[2];
  const N = scoresData.shape[0] || 1;
  const D = scoresData.shape[1] || 521;
  // mean over N frames
  const meanScores = new Float32Array(D);
  for (let i = 0; i < N; i++) for (let j = 0; j < D; j++) meanScores[j] += scoresData.data[i * D + j] / N;
  // softmax
  let mx = -Infinity;
  for (let j = 0; j < D; j++) if (meanScores[j] > mx) mx = meanScores[j];
  let sum = 0;
  const probs = new Float32Array(D);
  for (let j = 0; j < D; j++) { probs[j] = Math.exp(meanScores[j] - mx); sum += probs[j]; }
  for (let j = 0; j < D; j++) probs[j] /= sum;
  // embeddings mean over N
  const E = embData.shape[1] || 1024;
  const EN = embData.shape[0] || 1;
  const emb = new Float32Array(E);
  for (let i = 0; i < EN; i++) for (let j = 0; j < E; j++) emb[j] += embData.data[i * E + j] / EN;
  const spec = specData ? specData.data : null;
  const specShape = specData ? specData.shape : null;
  return { probs, emb, spec, specShape };
}

// ---------- Resampling (for legacy fallback path) ----------
function resample(input, fromRate, toRate) {
  if (fromRate === toRate) return input;
  const ratio = toRate / fromRate;
  const outLen = Math.round(input.length * ratio);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const srcIdx = i / ratio;
    const idx0 = Math.floor(srcIdx);
    const idx1 = Math.min(idx0 + 1, input.length - 1);
    const frac = srcIdx - idx0;
    out[i] = input[idx0] * (1 - frac) + input[idx1] * frac;
  }
  return out;
}

// ---------- Mic + inference ----------
async function start() {
  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
  } catch (err) {
    console.error(err);
    permError.hidden = false;
    return;
  }
  // Request notification permission (best-effort)
  if ('Notification' in window && Notification.permission === 'default') {
    Notification.requestPermission().then(p => { notifPermission = p; });
  }
  // Create AudioContext at native rate (don't force 16k — resample ourselves for reliability)
  audioCtx = new AudioContext();
  sourceNode = audioCtx.createMediaStreamSource(micStream);
  const nativeRate = audioCtx.sampleRate;

  // Try AudioWorklet first; fall back to ScriptProcessorNode
  useWorklet = false;
  try {
    await audioCtx.audioWorklet.addModule(url('auris-processor.js'));
    workletNode = new AudioWorkletNode(audioCtx, 'auris-processor', {
      numberOfInputs: 1, numberOfOutputs: 0, channelCount: 1,
    });
    workletNode.port.onmessage = (e) => {
      // already resampled to 16k inside the worklet
      feedInference(e.data);
    };
    sourceNode.connect(workletNode);
    useWorklet = true;
  } catch (err) {
    console.warn('AudioWorklet unavailable, using ScriptProcessorNode', err);
    processorNode = audioCtx.createScriptProcessor(4096, 1, 1);
    ringBuffer = new Float32Array(0);
    processorNode.onaudioprocess = (e) => {
      const input = e.inputBuffer.getChannelData(0);
      const resampled = resample(input, nativeRate, TARGET_RATE);
      const nb = new Float32Array(ringBuffer.length + resampled.length);
      nb.set(ringBuffer, 0);
      nb.set(resampled, ringBuffer.length);
      ringBuffer = nb;
    };
    sourceNode.connect(processorNode);
    processorNode.connect(audioCtx.destination);
    inferenceLoopId = setInterval(legacyInferenceStep, 200);
  }

  running = true;
  livePanel.hidden = false;
  historyPanel.hidden = false;
  startBtn.disabled = true;
  statusEl.textContent = 'Listening';
  statusEl.className = 'status status-on';
  initSpectrogram();
}

function legacyInferenceStep() {
  if (!running || !yamnetModel) return;
  if (ringBuffer.length < WINDOW) return;
  const win = ringBuffer.slice(ringBuffer.length - WINDOW);
  ringBuffer = ringBuffer.slice(ringBuffer.length - WINDOW);
  feedInference(win);
}

// Shared inference entry: win is a Float32Array of length WINDOW at 16kHz
async function feedInference(win) {
  if (!running || !yamnetModel) return;
  const { probs, emb, spec, specShape } = await inferWindow(win);
  drawSpectrogram(spec, specShape);
  updateTop5(probs);
  decide(probs, emb);
}

function stop() {
  running = false;
  if (inferenceLoopId) clearInterval(inferenceLoopId);
  inferenceLoopId = null;
  if (workletNode) { try { workletNode.disconnect(); } catch {} }
  if (processorNode) { try { processorNode.disconnect(); } catch {} }
  if (sourceNode) { try { sourceNode.disconnect(); } catch {} }
  if (micStream) micStream.getTracks().forEach((t) => t.stop());
  if (audioCtx) { try { audioCtx.close(); } catch {} }
  audioCtx = null; micStream = null; sourceNode = null; workletNode = null; processorNode = null;
  ringBuffer = new Float32Array(0);
  startBtn.disabled = false;
  statusEl.textContent = 'Stopped';
  statusEl.className = 'status status-off';
  nowSound.textContent = '—';
  nowConf.textContent = '';
  confBar.style.width = '0%';
  topList.innerHTML = '<span class="muted">—</span>';
  specCtx.clearRect(0, 0, specCanvas.width, specCanvas.height);
}

// ---------- Spectrogram ----------
function initSpectrogram() {
  specCanvas.width = specCanvas.offsetWidth || 600;
  specCanvas.height = 120;
}
function drawSpectrogram(spec, shape) {
  if (!spec || !shape) return;
  const frames = shape[0];
  const bins = shape[1];
  if (frames === 0 || bins === 0) return;
  const W = specCanvas.width, H = specCanvas.height;
  // find min/max for normalization
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < spec.length; i++) { if (spec[i] < mn) mn = spec[i]; if (spec[i] > mx) mx = spec[i]; }
  const range = (mx - mn) || 1;
  // draw as heatmap: x = frame, y = mel bin (low freq at bottom)
  const cellW = W / frames;
  const cellH = H / bins;
  for (let f = 0; f < frames; f++) {
    for (let b = 0; b < bins; b++) {
      const v = (spec[f * bins + b] - mn) / range;
      // viridis-ish: blue -> green -> yellow
      const r = Math.floor(255 * Math.min(1, Math.max(0, v * 1.5)));
      const g = Math.floor(255 * Math.min(1, Math.max(0, v * 1.2 - 0.1)));
      const b2 = Math.floor(255 * Math.min(1, Math.max(0, 0.4 - v * 0.8 + 0.3)));
      specCtx.fillStyle = `rgb(${r},${g},${b2})`;
      specCtx.fillRect(f * cellW, H - (b + 1) * cellH, Math.ceil(cellW), Math.ceil(cellH));
    }
  }
}

// ---------- Top-5 readout ----------
function updateTop5(probs) {
  // get top 5 indices
  const idx = Array.from({ length: probs.length }, (_, i) => i);
  idx.sort((a, b) => probs[b] - probs[a]);
  const top = idx.slice(0, 5);
  topList.innerHTML = top.map(i => {
    const name = classNames[i] || '?';
    const p = probs[i];
    return `<div class="top-row"><span class="top-name">${name}</span><span class="top-p">${(p*100).toFixed(1)}%</span></div>`;
  }).join('');
}

// ---------- Decision state machine ----------
function decide(probs, embedding) {
  let bestPreset = null;
  let bestScore = 0;
  for (const p of PRESETS) {
    if (!isEnabled(p.key)) continue;
    const th = getThreshold(p.key);
    let score = 0;
    for (let i = 0; i < classNames.length; i++) {
      const lc = classNames[i].toLowerCase();
      if (p.classes.some((c) => lc.includes(c))) {
        if (probs[i] > score) score = probs[i];
      }
    }
    if (score > bestScore) { bestScore = score; bestPreset = p; }
  }

  let bestCustom = null;
  let bestSim = 0;
  if (customSounds.length > 0) {
    for (const cs of customSounds) {
      const sim = cosineSim(embedding, cs.vector);
      if (sim > bestSim) { bestSim = sim; bestCustom = cs; }
    }
  }
  const CUSTOM_THRESH = 0.70;

  let fireKey = null, fireLabel = null, fireIcon = null, firePriority = null, fireConf = 0, isCustom = false;
  if (bestCustom && bestSim >= CUSTOM_THRESH && bestSim > bestScore) {
    fireKey = 'custom:' + bestCustom.name;
    fireLabel = bestCustom.name;
    fireIcon = '⭐';
    firePriority = 'HIGH';
    fireConf = bestSim;
    isCustom = true;
  } else if (bestPreset && bestScore >= getThreshold(bestPreset.key)) {
    fireKey = bestPreset.key;
    fireLabel = bestPreset.label;
    fireIcon = bestPreset.icon;
    firePriority = bestPreset.priority;
    fireConf = bestScore;
  }

  updateNow(fireLabel, fireConf, fireIcon, isCustom);

  if (!fireKey) {
    for (const k in frameHits) frameHits[k] = 0;
    return;
  }

  const now = Date.now();
  if (lastFire[fireKey] && now - lastFire[fireKey] < COOLDOWN_MS) return;

  frameHits[fireKey] = (frameHits[fireKey] || 0) + 1;
  if (frameHits[fireKey] < DEBOUNCE_FRAMES) return;

  frameHits[fireKey] = 0;
  lastFire[fireKey] = now;
  triggerAlert(fireKey, fireLabel, fireIcon, firePriority, fireConf, isCustom);
}

function updateNow(label, conf, icon, isCustom) {
  if (label) {
    nowSound.textContent = (icon ? icon + ' ' : '') + label;
    nowConf.textContent = isCustom ? `match ${(conf * 100).toFixed(0)}%` : `${(conf * 100).toFixed(0)}%`;
    confBar.style.width = Math.min(100, conf * 100) + '%';
  } else {
    nowSound.textContent = '—';
    nowConf.textContent = '';
    confBar.style.width = '0%';
  }
}

function triggerAlert(key, label, icon, priority, conf, isCustom) {
  addHistory({ t: Date.now(), label, icon, priority, conf, isCustom });
  if (priority === 'CRITICAL') {
    showCritical(label, icon, conf);
    vibrate([200, 100, 200, 100, 200, 100, 400]);
    notify(label, 'Critical sound detected — take action now', 'critical');
  } else if (priority === 'HIGH') {
    toast(label, icon, conf, 'high');
    vibrate([300]);
    notify(label, `${(conf*100).toFixed(0)}% confidence`, 'high');
  } else {
    toast(label, icon, conf, 'normal');
  }
}

// ---------- Alerts UI ----------
function showCritical(label, icon, conf) {
  criticalIcon.textContent = icon || '🚨';
  criticalTitle.textContent = label.toUpperCase();
  criticalConfEl.textContent = (conf * 100).toFixed(0) + '% confidence';
  criticalOverlay.hidden = false;
}
criticalAck.addEventListener('click', () => { criticalOverlay.hidden = true; });

let toastTimer = null;
function toast(label, icon, conf, level) {
  let el = document.querySelector('.toast');
  if (!el) {
    el = document.createElement('div');
    el.className = 'toast';
    document.body.appendChild(el);
  }
  el.className = 'toast toast-' + level;
  el.innerHTML = `<span class="toast-icon">${icon || '🔊'}</span>
    <span class="toast-label">${label}</span>
    <span class="toast-conf">${(conf * 100).toFixed(0)}%</span>`;
  el.classList.add('toast-show');
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('toast-show'), 3500);
}

function vibrate(pattern) {
  if (navigator.vibrate) try { navigator.vibrate(pattern); } catch {}
}

function notify(title, body, tag) {
  if (!('Notification' in window) || Notification.permission !== 'granted') return;
  try {
    const n = new Notification('Auris: ' + title, { body, tag: 'auris-' + tag, icon: url('icon.svg') });
    n.onclick = () => { window.focus(); n.close(); };
  } catch {}
}

// ---------- History ----------
function addHistory(entry) {
  const div = document.createElement('div');
  div.className = 'hist-item hist-' + entry.priority.toLowerCase();
  const time = new Date(entry.t).toLocaleTimeString();
  div.innerHTML = `
    <span class="hist-icon">${entry.icon}</span>
    <span class="hist-label">${entry.label}${entry.isCustom ? ' <small>(custom)</small>' : ''}</span>
    <span class="hist-conf">${(entry.conf * 100).toFixed(0)}%</span>
    <span class="hist-time">${time}</span>`;
  historyEl.prepend(div);
  while (historyEl.children.length > HISTORY_MAX) historyEl.lastChild.remove();
}

// ---------- Custom sound training ----------
let recording = false;
let recordFrames = [];
trainBtn.addEventListener('click', async () => {
  if (recording) return;
  const name = trainName.value.trim();
  if (!name) { trainStatus.textContent = 'Enter a name first.'; return; }
  if (!running) { trainStatus.textContent = 'Start listening first.'; return; }
  trainBtn.disabled = true;
  trainStatus.textContent = 'Recording 5 seconds… play your sound now!';
  recording = true;
  recordFrames = [];
  const startT = Date.now();
  await new Promise((resolve) => {
    const iv = setInterval(async () => {
      if (ringBuffer.length < WINDOW) { if (Date.now() - startT > 5000) { clearInterval(iv); resolve(); } return; }
      const win = ringBuffer.slice(ringBuffer.length - WINDOW);
      const { emb } = await inferWindow(win);
      recordFrames.push(Array.from(emb));
      if (Date.now() - startT > 5000) { clearInterval(iv); resolve(); }
    }, 300);
  });
  recording = false;
  if (recordFrames.length === 0) {
    trainStatus.textContent = 'No audio captured. Try again.';
    trainBtn.disabled = false;
    return;
  }
  const dim = recordFrames[0].length;
  const avg = new Float32Array(dim);
  for (const f of recordFrames) for (let i = 0; i < dim; i++) avg[i] += f[i] / recordFrames.length;
  customSounds.push({ name, vector: avg });
  saveCustomSounds();
  renderCustomList();
  trainStatus.textContent = `Learned "${name}" from ${recordFrames.length} samples.`;
  trainName.value = '';
  trainBtn.disabled = false;
});

function renderCustomList() {
  if (customSounds.length === 0) {
    customList.innerHTML = '<span class="muted">No custom sounds yet.</span>';
    return;
  }
  customList.innerHTML = customSounds.map((cs, i) =>
    `<div class="custom-item"><span>⭐ ${cs.name}</span>
     <button data-i="${i}" class="custom-del">remove</button></div>`).join('');
  customList.querySelectorAll('.custom-del').forEach((b) => {
    b.addEventListener('click', () => {
      customSounds.splice(parseInt(b.dataset.i), 1);
      saveCustomSounds(); renderCustomList();
    });
  });
}

function saveCustomSounds() {
  try {
    const ser = customSounds.map((cs) => ({ name: cs.name, vector: Array.from(cs.vector) }));
    localStorage.setItem('auris_custom', JSON.stringify(ser));
  } catch (e) { console.warn('save failed', e); }
}
function loadCustomSounds() {
  try {
    const raw = localStorage.getItem('auris_custom');
    if (!raw) return;
    const arr = JSON.parse(raw);
    customSounds = arr.map((o) => ({ name: o.name, vector: new Float32Array(o.vector) }));
  } catch (e) { console.warn('load failed', e); }
}

function cosineSim(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  if (na === 0 || nb === 0) return 0;
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

// ---------- Demo mode ----------
async function runDemo() {
  if (!yamnetModel) return;
  demoBtn.disabled = true;
  livePanel.hidden = false;
  historyPanel.hidden = false;
  const sounds = ['doorbell', 'phone', 'baby', 'smoke_alarm', 'siren'];
  for (const s of sounds) {
    await playDemoSound(s);
    await sleep(1800);
  }
  demoBtn.disabled = false;
}
demoBtn.addEventListener('click', runDemo);
$('demo-link').addEventListener('click', (e) => { e.preventDefault(); runDemo(); });

async function playDemoSound(name) {
  let surl = url(`sounds/${name}.wav`);
  let res = await fetch(surl);
  if (!res.ok) {
    surl = url(`sounds/${name}.ogg`);
    res = await fetch(surl);
  }
  let audioBuf;
  try {
    if (!res.ok) throw new Error('not found');
    const arr = await res.arrayBuffer();
    const decCtx = new AudioContext({ sampleRate: TARGET_RATE });
    audioBuf = await decCtx.decodeAudioData(arr);
    await decCtx.close();
  } catch (e) {
    toast(name + ' (missing sound file)', '⚠️', 0, 'normal');
    return;
  }
  // play through speakers for the video
  try {
    const playCtx = new AudioContext();
    const pb = playCtx.createBufferSource();
    pb.buffer = audioBuf;
    pb.connect(playCtx.destination);
    pb.start();
    pb.onended = () => playCtx.close();
  } catch (e) { /* playback optional */ }
  feedSamplesToInference(audioBuf.getChannelData(0));
}

function feedSamplesToInference(samples) {
  (async () => {
    for (let i = 0; i + WINDOW <= samples.length; i += HOP) {
      const win = samples.slice(i, i + WINDOW);
      const { probs, emb, spec, specShape } = await inferWindow(win);
      drawSpectrogram(spec, specShape);
      updateTop5(probs);
      decide(probs, emb);
    }
  })();
}

function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }

// ---------- Tutorial / onboarding ----------
const tutorialEl = $('tutorial');
const tutorialSteps = $('tutorial-steps');
const tutorialBar = $('tutorial-bar');
const tutorialDots = $('tutorial-dots');
const tutorialBack = $('tutorial-back');
const tutorialNext = $('tutorial-next');
const tutorialSkip = $('tutorial-skip');
const helpBtn = $('help-btn');
let tutorialStep = 0;
const TUTORIAL_TOTAL = 5;

function buildDots() {
  tutorialDots.innerHTML = '';
  for (let i = 0; i < TUTORIAL_TOTAL; i++) {
    const d = document.createElement('div');
    d.className = 'tutorial-dot' + (i === tutorialStep ? ' active' : '');
    d.addEventListener('click', () => goToStep(i));
    tutorialDots.appendChild(d);
  }
}

function goToStep(n) {
  tutorialStep = n;
  const steps = tutorialSteps.querySelectorAll('.tutorial-step');
  steps.forEach((s, i) => { s.hidden = i !== n; });
  tutorialBar.style.width = ((n + 1) / TUTORIAL_TOTAL) * 100 + '%';
  tutorialBack.disabled = n === 0;
  tutorialNext.textContent = n === TUTORIAL_TOTAL - 1 ? 'Get started' : 'Next';
  buildDots();
}

function openTutorial() {
  tutorialEl.hidden = false;
  goToStep(0);
}
function closeTutorial() {
  tutorialEl.hidden = true;
  try { localStorage.setItem('auris_tutorial_seen', '1'); } catch {}
}

tutorialNext.addEventListener('click', () => {
  if (tutorialStep < TUTORIAL_TOTAL - 1) goToStep(tutorialStep + 1);
  else closeTutorial();
});
tutorialBack.addEventListener('click', () => { if (tutorialStep > 0) goToStep(tutorialStep - 1); });
tutorialSkip.addEventListener('click', closeTutorial);
helpBtn.addEventListener('click', openTutorial);

// ---------- Wire up ----------
startBtn.addEventListener('click', start);
stopBtn.addEventListener('click', stop);
init();

// Show tutorial on first visit
let tutorialSeen = false;
try { tutorialSeen = localStorage.getItem('auris_tutorial_seen') === '1'; } catch {}
if (!tutorialSeen) openTutorial();
