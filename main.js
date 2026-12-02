// Auris — Environmental Sound Awareness for deaf / hard-of-hearing users.
// On-device inference with TensorFlow.js + YAMNet (bundled locally).
// Audio never leaves the browser.
//
// v2 additions:
//   • Real-time Waveform (time domain) + FFT Spectrum (frequency domain) visualizer
//   • 60-second rolling AI confidence history chart
//   • k-NN multi-template custom sound learning (greedy max-spread template selection)
//   • Fixed trainingRingBuffer so recording works in AudioWorklet mode
import * as tf from '@tensorflow/tfjs';

const BASE = import.meta.env.BASE_URL; // '/' in dev, '/auris/' on GitHub Pages
const url = (p) => BASE + p.replace(/^\//, '');

// ---------- Config ----------
const TARGET_RATE      = 16000;   // YAMNet expects 16kHz mono
const WINDOW           = 15600;   // ~0.975s window (YAMNet input length)
const HOP              = 7800;    // 0.4875s hop (50% overlap)
const DEBOUNCE_FRAMES  = 3;       // consecutive frames above threshold before firing alert
const COOLDOWN_MS      = 5000;    // suppress same sound re-alert for 5 seconds
const HISTORY_MAX      = 250;     // persisted entries in the sound history log
const MODEL_URL        = url('model/model.json');
// Confidence history chart
const CONF_HISTORY_LEN = 120;     // 60 seconds at ~0.5s per inference frame
// k-NN custom sound learning
const K_TEMPLATES      = 5;       // max diverse embedding templates stored per custom sound
const KNN_K            = 3;       // k in k-NN: average top-K similarity scores
// Training ring buffer (shared across AudioWorklet + legacy paths)
const TRAINING_BUF_MAX = WINDOW * 4; // keep last ~4 seconds of samples for training

// Preset sound categories. Each maps to YAMNet AudioSet class display names (substring match).
const PRESETS = [
  { key: 'smoke_alarm', label: 'Smoke alarm',   icon: '🚨', priority: 'CRITICAL', threshold: 0.20,
    classes: ['smoke detector', 'smoke alarm', 'fire alarm'] },
  { key: 'siren',       label: 'Siren',          icon: '🚨', priority: 'CRITICAL', threshold: 0.20,
    classes: ['siren', 'civil defense siren', 'air horn', 'emergency siren', 'fire engine'] },
  { key: 'glass',       label: 'Glass breaking', icon: '🚨', priority: 'CRITICAL', threshold: 0.25,
    classes: ['glass shatter', 'glassbreak', 'glass breaking'] },
  { key: 'doorbell',    label: 'Doorbell',        icon: '🔔', priority: 'HIGH',     threshold: 0.25,
    classes: ['doorbell', 'door bell', 'chime', 'ding-dong'] },
  { key: 'phone',       label: 'Phone ringing',  icon: '📞', priority: 'HIGH',     threshold: 0.25,
    classes: ['telephone bell ringing', 'telephone', 'ringtone', 'ring tone'] },
  { key: 'baby',        label: 'Baby crying',     icon: '👶', priority: 'HIGH',     threshold: 0.25,
    classes: ['baby cry', 'infant cry', 'baby crying', 'wail, moan'] },
  { key: 'knock',       label: 'Knocking',        icon: '🚪', priority: 'NORMAL',   threshold: 0.30,
    classes: ['knock', 'knocking', 'door knock'] },
  { key: 'dog',         label: 'Dog barking',     icon: '🐕', priority: 'NORMAL',   threshold: 0.30,
    classes: ['dog bark', 'dog barking', 'dog', 'yip'] },
  { key: 'alarm_clock', label: 'Alarm clock',     icon: '⏰', priority: 'HIGH',     threshold: 0.25,
    classes: ['alarm clock', 'alarm bell', 'buzzer'] },
];

// ---------- State ----------
let yamnetModel = null;
let classNames  = null;
let audioCtx    = null;
let micStream   = null;
let sourceNode  = null;
let analyserNode = null;      // Web Audio AnalyserNode — waveform + FFT visualization tap
let workletNode  = null;
let processorNode = null;     // legacy fallback
let ringBuffer   = new Float32Array(0);       // used by legacy inference path
let trainingRingBuffer = new Float32Array(0); // used by training (both paths)
let running      = false;
let inferenceLoopId = null;
let waveformRafId   = null;   // requestAnimationFrame ID for viz loop
const frameHits  = {};
const lastFire   = {};
let customSounds = [];        // [{ name: string, templates: Float32Array[] }]
let settings     = {};        // per-key { enabled, threshold }
let useWorklet   = false;
let notifPermission = 'default';
let confHistory  = [];        // [{ conf: 0-1, priority: 'CRITICAL'|'HIGH'|'NORMAL' }]

// New state variables for demo isolation and persistent history
let demoRunning = false;
let demoRunId = 0;
let inferenceBusy = false;
let persistentHistory = {};
let feedbackStats = {};

// ---------- DOM ----------
const $ = (id) => document.getElementById(id);
const statusEl        = $('status');
const startBtn        = $('start-btn');
const livePanel       = $('live-panel');
const historyPanel    = $('history-panel');
const nowSound        = $('now-sound');
const nowConf         = $('now-conf');
const confBar         = $('confidence-bar');
const historyEl       = $('history');
const criticalOverlay = $('critical-overlay');
const criticalTitle   = $('critical-title');
const criticalIcon    = $('critical-icon');
const criticalConfEl  = $('critical-conf');
const criticalAck     = $('critical-ack');
const demoBtn         = $('demo-btn');
const stopBtn         = $('stop-btn');
const permError       = $('perm-error');
const trainBtn        = $('train-btn');
const trainName       = $('train-name');
const trainStatus     = $('train-status');
const customList      = $('custom-list');
const settingsBtn     = $('settings-btn');
const settingsPanel   = $('settings-panel');
const settingsClose   = $('settings-close');
const settingsBody    = $('settings-body');
const topList         = $('top-list');
const specCanvas      = $('spec-canvas');
const specCtx         = specCanvas.getContext('2d');
// New: dual visualizer + confidence chart canvases
const waveformCanvas  = $('waveform-canvas');
const waveCtx         = waveformCanvas.getContext('2d');
const fftCanvas       = $('fft-canvas');
const fftCtx          = fftCanvas.getContext('2d');
const confCanvas      = $('conf-canvas');
const confCtx         = confCanvas.getContext('2d');
const uncertaintyEl   = $('uncertainty-state');
const recordingLevel  = $('recording-level');
const historyFilter   = $('history-filter');
const historyExport   = $('history-export');
const historyClear    = $('history-clear');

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
    const d = defaultSettings();
    for (const k of Object.keys(d)) if (!(k in settings)) settings[k] = d[k];
  } catch { settings = defaultSettings(); }
}
function saveSettings() {
  try { localStorage.setItem('auris_settings', JSON.stringify(settings)); } catch {}
}
function getThreshold(key) {
  return (settings[key] && typeof settings[key].threshold === 'number')
    ? settings[key].threshold
    : (PRESETS.find(p => p.key === key) || {}).threshold;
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
    const valEl  = row.querySelector('.thresh-val');
    range.addEventListener('input', (e) => {
      settings[key] = settings[key] || {};
      settings[key].threshold = parseFloat(e.target.value);
      valEl.textContent = (settings[key].threshold * 100).toFixed(0) + '%';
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
    loadPersistentHistory();
    loadFeedbackStats();
    // Warm up + verify inference
    try {
      const testWin = new Float32Array(WINDOW);
      const { probs, emb } = await inferWindow(testWin);
      console.log('YAMNet warmup OK — probs:', probs.length, '· emb:', emb.length);
    } catch (e) {
      console.error('YAMNet inference failed', e);
      statusEl.textContent = 'Model loaded but inference failed. See console.';
      statusEl.className = 'status status-off';
      return;
    }
    startBtn.disabled = false;
    statusEl.textContent = 'Ready — click to start';
    statusEl.className = 'status status-ready';
    if ('serviceWorker' in navigator) {
      try { await navigator.serviceWorker.register(url('sw.js'), { scope: BASE }); } catch (e) { console.warn('SW', e); }
    }
  } catch (err) {
    console.error(err);
    statusEl.textContent = 'Failed to load model. Check network.';
    statusEl.className = 'status status-off';
  }
}

function parseClassMap(text) {
  const lines = text.split(/\r?\n/).filter(l => l.trim().length > 0);
  const names = [];
  for (let i = 1; i < lines.length; i++) {
    const line = lines[i];
    const firstComma  = line.indexOf(',');
    const secondComma = line.indexOf(',', firstComma + 1);
    let name = line.slice(secondComma + 1);
    if (name.startsWith('"') && name.endsWith('"')) name = name.slice(1, -1);
    names.push(name);
  }
  return names;
}

// ---------- Inference helper ----------
// Tries predict() (sync) first; falls back to executeAsync() for some graph models.
async function inferWindow(win) {
  let outputs;
  try {
    outputs = tf.tidy(() => {
      const waveform = tf.tensor1d(win);
      const result = yamnetModel.predict(waveform);
      const arr = Array.isArray(result) ? result : [result];
      return arr.map(t => ({ shape: t.shape, data: t.dataSync() }));
    });
  } catch (e) {
    const waveform = tf.tensor1d(win);
    const result = await yamnetModel.executeAsync(waveform);
    const arr = Array.isArray(result) ? result : [result];
    outputs = arr.map(t => ({ shape: t.shape, data: t.dataSync() }));
    waveform.dispose();
  }
  return parseOutputs(outputs);
}

function parseOutputs(outputs) {
  // outputs: [scores(N,521), embeddings(N,1024), spectrogram(M,64)]
  const scoresData = outputs[0];
  const embData    = outputs[1];
  const specData   = outputs[2];
  const N = scoresData.shape[0] || 1;
  const D = scoresData.shape[1] || 521;

  // Mean scores over N frames, then softmax
  const meanScores = new Float32Array(D);
  for (let i = 0; i < N; i++) for (let j = 0; j < D; j++) meanScores[j] += scoresData.data[i*D+j] / N;
  let mx = -Infinity;
  for (let j = 0; j < D; j++) if (meanScores[j] > mx) mx = meanScores[j];
  let sum = 0;
  const probs = new Float32Array(D);
  for (let j = 0; j < D; j++) { probs[j] = Math.exp(meanScores[j] - mx); sum += probs[j]; }
  for (let j = 0; j < D; j++) probs[j] /= sum;

  // Mean embedding over N frames
  const E  = embData.shape[1] || 1024;
  const EN = embData.shape[0] || 1;
  const emb = new Float32Array(E);
  for (let i = 0; i < EN; i++) for (let j = 0; j < E; j++) emb[j] += embData.data[i*E+j] / EN;

  const spec      = specData ? specData.data  : null;
  const specShape = specData ? specData.shape : null;
  return { probs, emb, spec, specShape };
}

function loadPersistentHistory() {
  try {
    const raw = localStorage.getItem('auris_history');
    if (!raw) return;
    persistentHistory = JSON.parse(raw);
    // Restore to UI
    historyEl.innerHTML = '';
    for (const entry of persistentHistory) addHistory(entry);
  } catch (e) { console.warn('Failed to load history', e); }
}

function loadFeedbackStats() {
  try {
    const raw = localStorage.getItem('auris_feedback');
    feedbackStats = raw ? JSON.parse(raw) : {};
  } catch (e) { console.warn('Failed to load feedback stats', e); }
}

// ---------- Resampling (for legacy ScriptProcessorNode path) ----------
function resample(input, fromRate, toRate) {
  if (fromRate === toRate) return input;
  const ratio  = toRate / fromRate;
  const outLen = Math.round(input.length * ratio);
  const out    = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const srcIdx = i / ratio;
    const idx0   = Math.floor(srcIdx);
    const idx1   = Math.min(idx0 + 1, input.length - 1);
    const frac   = srcIdx - idx0;
    out[i] = input[idx0] * (1 - frac) + input[idx1] * frac;
  }
  return out;
}

// ---------- Shared training ring buffer ----------
// Appends incoming 16kHz samples to the training ring buffer.
// Called by both the AudioWorklet path and the legacy ScriptProcessorNode path,
// fixing the original bug where training only worked in legacy mode.
function appendToTrainingBuffer(samples) {
  const combined = new Float32Array(trainingRingBuffer.length + samples.length);
  combined.set(trainingRingBuffer);
  combined.set(samples, trainingRingBuffer.length);
  trainingRingBuffer = combined.length > TRAINING_BUF_MAX
    ? combined.slice(combined.length - TRAINING_BUF_MAX)
    : combined;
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
  if ('Notification' in window && Notification.permission === 'default') {
    Notification.requestPermission().then(p => { notifPermission = p; });
  }

  audioCtx   = new AudioContext();
  if (audioCtx.state === 'suspended') await audioCtx.resume();

  sourceNode = audioCtx.createMediaStreamSource(micStream);
  const nativeRate = audioCtx.sampleRate;

  // --- AnalyserNode: parallel tap for waveform + FFT visualization ---
  // Does NOT affect the inference signal path.
  analyserNode = audioCtx.createAnalyser();
  analyserNode.fftSize = 2048;               // → 1024 frequency bins
  analyserNode.smoothingTimeConstant = 0.85;  // temporal smoothing (reduces flicker)
  sourceNode.connect(analyserNode);

  // --- Inference path: AudioWorklet (preferred) → ScriptProcessorNode (fallback) ---
  useWorklet = false;
  try {
    await audioCtx.audioWorklet.addModule(url('auris-processor.js'));
    workletNode = new AudioWorkletNode(audioCtx, 'auris-processor', {
      numberOfInputs: 1, numberOfOutputs: 0, channelCount: 1,
    });
    workletNode.port.onmessage = (e) => {
      // e.data is a Float32Array of 15600 samples at 16kHz from the worklet
      appendToTrainingBuffer(e.data);  // keep training buffer fed
      feedInference(e.data);
    };
    sourceNode.connect(workletNode);
    useWorklet = true;
  } catch (err) {
    console.warn('AudioWorklet unavailable, falling back to ScriptProcessorNode', err);
    processorNode = audioCtx.createScriptProcessor(4096, 1, 1);
    ringBuffer = new Float32Array(0);
    processorNode.onaudioprocess = (e) => {
      const input     = e.inputBuffer.getChannelData(0);
      const resampled = resample(input, nativeRate, TARGET_RATE);
      appendToTrainingBuffer(resampled);  // keep training buffer fed
      const nb = new Float32Array(ringBuffer.length + resampled.length);
      nb.set(ringBuffer);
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
  initCanvases();     // size all canvases now that the panel is visible
  startVizLoop();     // start waveform + FFT animation loop
}

function legacyInferenceStep() {
  if (!running || !yamnetModel) return;
  if (ringBuffer.length < WINDOW) return;
  const win = ringBuffer.slice(ringBuffer.length - WINDOW);
  ringBuffer = ringBuffer.slice(ringBuffer.length - WINDOW);
  feedInference(win);
}

// Shared inference entry point: win is Float32Array[WINDOW] at 16kHz
async function feedInference(win) {
  if (!running || demoRunning || !yamnetModel || inferenceBusy) return;
  inferenceBusy = true;
  try {
    const { probs, emb, spec, specShape } = await inferWindow(win);
    drawSpectrogram(spec, specShape);
    updateTop5(probs);
    decide(probs, emb);
    drawConfidenceChart();
  } finally {
    inferenceBusy = false;
  }
}

function stop() {
  running = false;
  if (inferenceLoopId) { clearInterval(inferenceLoopId); inferenceLoopId = null; }
  if (waveformRafId)   { cancelAnimationFrame(waveformRafId); waveformRafId = null; }
  if (workletNode)  { try { workletNode.disconnect();  } catch {} }
  if (processorNode){ try { processorNode.disconnect(); } catch {} }
  if (analyserNode) { try { analyserNode.disconnect();  } catch {} analyserNode = null; }
  if (sourceNode)   { try { sourceNode.disconnect();    } catch {} }
  if (micStream) micStream.getTracks().forEach(t => t.stop());
  if (audioCtx)  { try { audioCtx.close(); } catch {} }
  audioCtx = null; micStream = null; sourceNode = null;
  workletNode = null; processorNode = null;
  ringBuffer         = new Float32Array(0);
  trainingRingBuffer = new Float32Array(0);
  confHistory        = [];
  startBtn.disabled  = false;
  statusEl.textContent = 'Stopped';
  statusEl.className   = 'status status-off';
  nowSound.textContent = '—';
  nowConf.textContent  = '';
  confBar.style.width  = '0%';
  topList.innerHTML    = '<span class="muted">—</span>';
  // Clear all canvases
  specCtx.clearRect(0, 0, specCanvas.width, specCanvas.height);
  waveCtx.clearRect(0, 0, waveformCanvas.width, waveformCanvas.height);
  fftCtx.clearRect(0, 0, fftCanvas.width, fftCanvas.height);
  confCtx.clearRect(0, 0, confCanvas.width, confCanvas.height);
}

// ---------- Canvas initialization ----------
// Sets canvas pixel dimensions to match their rendered CSS size.
// Must be called after the live-panel is made visible (offsetWidth = 0 when hidden).
function initCanvases() {
  specCanvas.width     = specCanvas.offsetWidth     || 600; specCanvas.height     = 120;
  waveformCanvas.width = waveformCanvas.offsetWidth || 300; waveformCanvas.height = 80;
  fftCanvas.width      = fftCanvas.offsetWidth      || 300; fftCanvas.height      = 80;
  confCanvas.width     = confCanvas.offsetWidth     || 600; confCanvas.height     = 100;
}

// ═══════════════════════════════════════════════════════════
//  FEATURE 1: Waveform (time domain) + FFT Spectrum (frequency domain)
// ═══════════════════════════════════════════════════════════

function startVizLoop() {
  function loop() {
    if (!running || !analyserNode) return;
    drawWaveformAndFFT();
    waveformRafId = requestAnimationFrame(loop);
  }
  waveformRafId = requestAnimationFrame(loop);
}

function drawWaveformAndFFT() {
  if (!analyserNode) return;
  const W1 = waveformCanvas.width, H1 = waveformCanvas.height;
  const W2 = fftCanvas.width,      H2 = fftCanvas.height;

  // ——— Waveform: amplitude(t) — raw PCM samples from AnalyserNode ———
  const timeData = new Float32Array(analyserNode.fftSize);
  analyserNode.getFloatTimeDomainData(timeData); // values in [-1, 1]

  waveCtx.fillStyle = '#000911';
  waveCtx.fillRect(0, 0, W1, H1);

  // Subtle zero-crossing reference line
  waveCtx.strokeStyle = 'rgba(46,160,67,0.12)';
  waveCtx.lineWidth   = 1;
  waveCtx.beginPath();
  waveCtx.moveTo(0, H1 / 2); waveCtx.lineTo(W1, H1 / 2);
  waveCtx.stroke();

  // Waveform trace with green glow
  waveCtx.strokeStyle = '#2ea043';
  waveCtx.lineWidth   = 1.5;
  waveCtx.shadowColor = 'rgba(46,160,67,0.55)';
  waveCtx.shadowBlur  = 7;
  waveCtx.beginPath();
  const sliceW = W1 / timeData.length;
  for (let i = 0; i < timeData.length; i++) {
    const y = (timeData[i] * 0.5 + 0.5) * H1; // map [-1,1] → [H1,0]
    if (i === 0) waveCtx.moveTo(0, y);
    else         waveCtx.lineTo(i * sliceW, y);
  }
  waveCtx.stroke();
  waveCtx.shadowBlur = 0;

  // ——— FFT Spectrum: |X(f)| with logarithmic frequency binning ———
  // Web Audio's AnalyserNode computes a DFT with Blackman windowing.
  // We group the linear bins logarithmically so low frequencies
  // (more perceptually meaningful) get proportional bar space.
  const freqData = new Uint8Array(analyserNode.frequencyBinCount); // length = fftSize/2
  analyserNode.getByteFrequencyData(freqData); // values 0-255 (dB scaled)

  fftCtx.fillStyle = '#000911';
  fftCtx.fillRect(0, 0, W2, H2);

  const NUM_BARS = 64;
  const bufLen   = freqData.length;
  const barW     = W2 / NUM_BARS;

  for (let i = 0; i < NUM_BARS; i++) {
    // Logarithmic mapping: bin(i) = bufLen^(i/N) → groups low-freq bins densely
    const startBin = Math.max(1, Math.floor(Math.pow(bufLen, i / NUM_BARS)));
    const endBin   = Math.max(startBin, Math.min(Math.floor(Math.pow(bufLen, (i + 1) / NUM_BARS)), bufLen - 1));
    let sum = 0, count = 0;
    for (let b = startBin; b <= endBin; b++) { sum += freqData[b]; count++; }
    const avg  = count > 0 ? sum / count : 0;
    const barH = (avg / 255) * H2;
    const t    = avg / 255; // normalized 0→1

    // HSL gradient: 220° (blue) → 300° (magenta) as amplitude increases
    const hue   = 220 + t * 80;
    const sat   = 70  + t * 20;
    const light = 25  + t * 40;
    fftCtx.fillStyle = `hsl(${hue}, ${sat}%, ${light}%)`;
    fftCtx.fillRect(i * barW + 0.5, H2 - barH, Math.max(barW - 1, 1), barH);
  }
}

// ---------- YAMNet internal spectrogram (unchanged from v1) ----------
function drawSpectrogram(spec, shape) {
  if (!spec || !shape) return;
  const frames = shape[0], bins = shape[1];
  if (frames === 0 || bins === 0) return;
  const W = specCanvas.width, H = specCanvas.height;
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < spec.length; i++) { if (spec[i] < mn) mn = spec[i]; if (spec[i] > mx) mx = spec[i]; }
  const range = (mx - mn) || 1;
  const cellW = W / frames, cellH = H / bins;
  for (let f = 0; f < frames; f++) {
    for (let b = 0; b < bins; b++) {
      const v  = (spec[f * bins + b] - mn) / range;
      const r  = Math.floor(255 * Math.min(1, Math.max(0, v * 1.5)));
      const g  = Math.floor(255 * Math.min(1, Math.max(0, v * 1.2 - 0.1)));
      const b2 = Math.floor(255 * Math.min(1, Math.max(0, 0.4 - v * 0.8 + 0.3)));
      specCtx.fillStyle = `rgb(${r},${g},${b2})`;
      specCtx.fillRect(f * cellW, H - (b + 1) * cellH, Math.ceil(cellW), Math.ceil(cellH));
    }
  }
}

// ═══════════════════════════════════════════════════════════
//  FEATURE 2: AI Confidence History Chart (60-second rolling)
// ═══════════════════════════════════════════════════════════

function drawConfidenceChart() {
  const W = confCanvas.width, H = confCanvas.height;
  if (!W || !H) return;

  confCtx.clearRect(0, 0, W, H);
  confCtx.fillStyle = '#000911';
  confCtx.fillRect(0, 0, W, H);

  if (confHistory.length < 2) {
    confCtx.fillStyle    = 'rgba(139,148,158,0.4)';
    confCtx.font         = '11px system-ui, sans-serif';
    confCtx.textAlign    = 'center';
    confCtx.fillText('Confidence will appear here…', W / 2, H / 2 + 4);
    confCtx.textAlign    = 'left';
    return;
  }

  const xScale = W / (CONF_HISTORY_LEN - 1);

  // Horizontal grid lines at 25%, 50%, 75%
  confCtx.font = '9px system-ui, sans-serif';
  [0.25, 0.50, 0.75].forEach(level => {
    const y = H - level * H;
    confCtx.strokeStyle = 'rgba(42,49,64,0.9)';
    confCtx.lineWidth   = 1;
    confCtx.setLineDash([]);
    confCtx.beginPath(); confCtx.moveTo(0, y); confCtx.lineTo(W, y); confCtx.stroke();
    confCtx.fillStyle = '#3a4a5a';
    confCtx.fillText(`${level * 100 | 0}%`, 2, y - 2);
  });

  // Dashed orange threshold reference line at 25% (lowest preset threshold value)
  const threshY = H - 0.25 * H;
  confCtx.setLineDash([4, 4]);
  confCtx.strokeStyle = 'rgba(255,149,0,0.6)';
  confCtx.lineWidth   = 1.5;
  confCtx.beginPath(); confCtx.moveTo(0, threshY); confCtx.lineTo(W, threshY); confCtx.stroke();
  confCtx.setLineDash([]);

  // Gradient fill under the curve
  const grad = confCtx.createLinearGradient(0, 0, 0, H);
  grad.addColorStop(0, 'rgba(79,140,255,0.22)');
  grad.addColorStop(1, 'rgba(79,140,255,0.01)');
  confCtx.beginPath();
  for (let i = 0; i < confHistory.length; i++) {
    const x = i * xScale, y = H - confHistory[i].conf * H;
    if (i === 0) confCtx.moveTo(x, y); else confCtx.lineTo(x, y);
  }
  confCtx.lineTo((confHistory.length - 1) * xScale, H);
  confCtx.lineTo(0, H);
  confCtx.closePath();
  confCtx.fillStyle = grad;
  confCtx.fill();

  // Confidence line, colored per-segment by detected sound priority
  for (let i = 1; i < confHistory.length; i++) {
    const x0 = (i - 1) * xScale, y0 = H - confHistory[i - 1].conf * H;
    const x1 =  i      * xScale, y1 = H - confHistory[i].conf     * H;
    const p  = confHistory[i].priority;
    const color = p === 'CRITICAL' ? '#ff3b30' : p === 'HIGH' ? '#ff9500' : '#4f8cff';
    confCtx.strokeStyle = color;
    confCtx.lineWidth   = 2;
    confCtx.shadowColor = color;
    confCtx.shadowBlur  = 3;
    confCtx.beginPath();
    confCtx.moveTo(x0, y0); confCtx.lineTo(x1, y1);
    confCtx.stroke();
  }
  confCtx.shadowBlur = 0;

  // Glowing dot at the latest data point
  if (confHistory.length > 0) {
    const last  = confHistory[confHistory.length - 1];
    const x     = (confHistory.length - 1) * xScale;
    const y     = H - last.conf * H;
    const color = last.priority === 'CRITICAL' ? '#ff3b30' :
                  last.priority === 'HIGH'     ? '#ff9500' : '#4f8cff';
    confCtx.fillStyle   = color;
    confCtx.shadowColor = color;
    confCtx.shadowBlur  = 12;
    confCtx.beginPath(); confCtx.arc(x, y, 3.5, 0, Math.PI * 2); confCtx.fill();
    confCtx.shadowBlur  = 0;
  }
}

// ---------- Top-5 readout ----------
function updateTop5(probs) {
  const idx = Array.from({ length: probs.length }, (_, i) => i);
  idx.sort((a, b) => probs[b] - probs[a]);
  topList.innerHTML = idx.slice(0, 5).map(i => {
    const name = classNames[i] || '?';
    const p    = probs[i];
    return `<div class="top-row"><span class="top-name">${name}</span><span class="top-p">${(p*100).toFixed(1)}%</span></div>`;
  }).join('');
}

// ═══════════════════════════════════════════════════════════
//  FEATURE 3: k-NN Multi-Template Custom Sound Learning
// ═══════════════════════════════════════════════════════════

// Cosine similarity between two vectors (scale-invariant: unaffected by volume).
//   sim(a, b) = dot(a, b) / (‖a‖ · ‖b‖)   range: [-1, 1]
function cosineSim(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  if (na === 0 || nb === 0) return 0;
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

// k-NN similarity: average of the top-k cosine similarities across all templates.
// More robust than single-template matching because it handles intra-class variation.
function knnSimilarity(embedding, templates, k = KNN_K) {
  if (!templates || templates.length === 0) return 0;
  const sims = templates.map(t => cosineSim(embedding, t));
  sims.sort((a, b) => b - a);
  const topK = sims.slice(0, Math.min(k, sims.length));
  return topK.reduce((a, b) => a + b, 0) / topK.length;
}

// Greedy max-spread template selection.
// Goal: pick K embedding frames that maximally cover the variation space of the sound.
//
// Algorithm:
//   1. Compute centroid of all recorded frames.
//   2. Seed the selection with the frame closest to the centroid (most representative).
//   3. Greedily add frames that are most dissimilar to the already-selected set.
//      (minimise the max cosine similarity to any selected frame)
//
// This is a standard farthest-point sampling / max-min diversity strategy.
// It captures both the "typical" sound and its natural variations in one pass.
function selectDiverseTemplates(frames, K = K_TEMPLATES) {
  if (frames.length <= K) return frames.map(f => new Float32Array(f));
  const dim = frames[0].length;

  // Centroid
  const centroid = new Float32Array(dim);
  for (const f of frames) for (let i = 0; i < dim; i++) centroid[i] += f[i] / frames.length;

  const remaining = frames.map(f => f);
  const selected  = [];

  // Seed: closest to centroid
  let bestIdx = 0, bestSim = -Infinity;
  for (let i = 0; i < remaining.length; i++) {
    const s = cosineSim(remaining[i], centroid);
    if (s > bestSim) { bestSim = s; bestIdx = i; }
  }
  selected.push(new Float32Array(remaining[bestIdx]));
  remaining.splice(bestIdx, 1);

  // Farthest-point sampling
  while (selected.length < K && remaining.length > 0) {
    let minMaxSim = Infinity, minIdx = 0;
    for (let i = 0; i < remaining.length; i++) {
      const maxSim = Math.max(...selected.map(s => cosineSim(remaining[i], s)));
      if (maxSim < minMaxSim) { minMaxSim = maxSim; minIdx = i; }
    }
    selected.push(new Float32Array(remaining[minIdx]));
    remaining.splice(minIdx, 1);
  }

  return selected;
}

// ---------- Decision state machine ----------
function decide(probs, embedding) {
  // --- Score each preset: take max probability across matching AudioSet classes ---
  let bestPreset = null, bestScore = 0;
  for (const p of PRESETS) {
    if (!isEnabled(p.key)) continue;
    let score = 0;
    for (let i = 0; i < classNames.length; i++) {
      const lc = classNames[i].toLowerCase();
      if (p.classes.some(c => lc.includes(c))) {
        if (probs[i] > score) score = probs[i];
      }
    }
    if (score > bestScore) { bestScore = score; bestPreset = p; }
  }

  // --- Score custom sounds: k-NN cosine similarity to stored templates ---
  let bestCustom = null, bestSim = 0;
  if (customSounds.length > 0) {
    for (const cs of customSounds) {
      const sim = knnSimilarity(embedding, cs.templates);
      if (sim > bestSim) { bestSim = sim; bestCustom = cs; }
    }
  }
  const CUSTOM_THRESH = bestCustom ? (bestCustom.threshold || 0.70) : 0.70;

  // --- Push raw confidence to history (before threshold/debounce) ---
  // This shows the model's confidence build-up over time, making the
  // debounce and cooldown visually observable in the chart.
  const rawConf     = Math.max(bestScore || 0, (bestCustom && bestSim > 0.4) ? bestSim : 0);
  const rawPriority = (bestPreset && bestScore >= 0.15) ? bestPreset.priority :
                      (bestCustom  && bestSim  > 0.4)  ? 'HIGH' : 'NORMAL';
  confHistory.push({ conf: rawConf, priority: rawPriority });
  if (confHistory.length > CONF_HISTORY_LEN) confHistory.shift();

  // --- Determine what to fire: custom > preset when custom is more confident ---
  let fireKey = null, fireLabel = null, fireIcon = null, firePriority = null, fireConf = 0, isCustom = false;
  if (bestCustom && bestSim >= CUSTOM_THRESH && bestSim > bestScore) {
    fireKey = 'custom:' + bestCustom.name;
    fireLabel = bestCustom.name; fireIcon = '⭐'; firePriority = 'HIGH'; fireConf = bestSim; isCustom = true;
  } else if (bestPreset && bestScore >= getThreshold(bestPreset.key)) {
    fireKey = bestPreset.key;
    fireLabel = bestPreset.label; fireIcon = bestPreset.icon; firePriority = bestPreset.priority; fireConf = bestScore;
  }

  updateNow(fireKey, fireLabel, fireConf, fireIcon, isCustom);

  if (!fireKey) {
    const strongest = Math.max(bestScore || 0, bestSim || 0);
    if (strongest >= 0.15) {
      uncertaintyEl.textContent = 'Uncertain — need more evidence';
      uncertaintyEl.className = 'uncertainty-state uncertain';
    } else {
      uncertaintyEl.textContent = 'Waiting for a clear sound';
      uncertaintyEl.className = 'uncertainty-state muted';
    }
    for (const k in frameHits) frameHits[k] = 0;
    return;
  }
  uncertaintyEl.textContent = 'Confidence: ' + (fireConf >= 0.7 ? 'High' : fireConf >= 0.45 ? 'Likely' : 'Low');
  uncertaintyEl.className = 'uncertainty-state likely';

  // --- Cooldown: suppress same sound for COOLDOWN_MS after last fire ---
  const now = Date.now();
  if (lastFire[fireKey] && now - lastFire[fireKey] < COOLDOWN_MS) return;

  // --- Debounce: require DEBOUNCE_FRAMES consecutive hits before firing ---
  frameHits[fireKey] = (frameHits[fireKey] || 0) + 1;
  if (frameHits[fireKey] < DEBOUNCE_FRAMES) return;

  frameHits[fireKey] = 0;
  lastFire[fireKey]  = now;
  triggerAlert(fireKey, fireLabel, fireIcon, firePriority, fireConf, isCustom);
}

function updateNow(key, label, conf, icon, isCustom) {
  if (label) {
    nowSound.textContent = (icon ? icon + ' ' : '') + label;
    nowConf.textContent  = isCustom ? `match ${(conf * 100).toFixed(0)}%` : `${(conf * 100).toFixed(0)}%`;
    confBar.style.width  = Math.min(100, conf * 100) + '%';
  } else {
    nowSound.textContent = '—';
    nowConf.textContent  = '';
    confBar.style.width  = '0%';
  }
}

function triggerAlert(key, label, icon, priority, conf, isCustom) {
  addHistory({ t: Date.now(), key, label, icon, priority, conf, isCustom });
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
  criticalIcon.textContent  = icon || '🚨';
  criticalTitle.textContent = label.toUpperCase();
  criticalConfEl.textContent = (conf * 100).toFixed(0) + '% confidence';
  criticalOverlay.hidden = false;
}
criticalAck.addEventListener('click', () => { criticalOverlay.hidden = true; });

let toastTimer = null;
function toast(label, icon, conf, level) {
  let el = document.querySelector('.toast');
  if (!el) { el = document.createElement('div'); el.className = 'toast'; document.body.appendChild(el); }
  el.className = 'toast toast-' + level;
  el.replaceChildren();
  const iconEl = document.createElement('span'); iconEl.className = 'toast-icon'; iconEl.textContent = icon || '🔊';
  const labelEl = document.createElement('span'); labelEl.className = 'toast-label'; labelEl.textContent = label;
  const confEl = document.createElement('span'); confEl.className = 'toast-conf'; confEl.textContent = `${(conf * 100).toFixed(0)}%`;
  el.append(iconEl, labelEl, confEl);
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
  if (!persistentHistory.some(e => e.t === entry.t)) {
    persistentHistory.unshift(entry);
    persistentHistory = persistentHistory.slice(0, HISTORY_MAX);
  }
  try { localStorage.setItem(HISTORY_STORAGE, JSON.stringify(persistentHistory)); } catch {}
  renderHistory();
}

function renderHistory() {
  const filter = historyFilter ? historyFilter.value : 'ALL';
  const entries = persistentHistory.filter(e => filter === 'ALL' || e.priority === filter);
  historyEl.replaceChildren();
  for (const entry of entries) {
    const div = document.createElement('div');
    div.className = 'hist-item hist-' + entry.priority.toLowerCase();
    const time = new Date(entry.t).toLocaleString();
    const icon = document.createElement('span'); icon.className = 'hist-icon'; icon.textContent = entry.icon;
    const label = document.createElement('span'); label.className = 'hist-label'; label.textContent = entry.label + (entry.isCustom ? ' (custom)' : '');
    const conf = document.createElement('span'); conf.className = 'hist-conf'; conf.textContent = `${(entry.conf * 100).toFixed(0)}%`;
    const actions = document.createElement('span'); actions.className = 'hist-feedback';
    const correct = document.createElement('button'); correct.textContent = 'Correct'; correct.dataset.feedback = 'correct';
    const falseAlarm = document.createElement('button'); falseAlarm.textContent = 'False alarm'; falseAlarm.dataset.feedback = 'false';
    actions.append(correct, falseAlarm);
    const stamp = document.createElement('span'); stamp.className = 'hist-time'; stamp.textContent = time;
    actions.querySelectorAll('button').forEach(button => button.addEventListener('click', () => {
      const key = entry.key || entry.label;
      feedbackStats[key] = feedbackStats[key] || { correct: 0, false: 0 };
      feedbackStats[key][button.dataset.feedback === 'false' ? 'false' : 'correct']++;
      localStorage.setItem(FEEDBACK_STORAGE, JSON.stringify(feedbackStats));
      button.parentElement.textContent = 'Feedback saved';
    }));
    div.append(icon, label, conf, actions, stamp);
    historyEl.append(div);
  }
}

if (historyFilter) historyFilter.addEventListener('change', renderHistory);
if (historyClear) historyClear.addEventListener('click', () => {
  persistentHistory = []; localStorage.removeItem(HISTORY_STORAGE); renderHistory();
});
if (historyExport) historyExport.addEventListener('click', () => {
  const header = 'timestamp,label,priority,confidence,custom\n';
  const rows = persistentHistory.map(e => [new Date(e.t).toISOString(), e.label, e.priority, (e.conf || 0).toFixed(3), !!e.isCustom]
    .map(v => '"' + String(v).replaceAll('"', '""') + '"').join(','));
  const blob = new Blob([header + rows.join('\n')], { type: 'text/csv' });
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'auris-history.csv'; a.click(); URL.revokeObjectURL(a.href);
});

// ---------- Custom sounds ----------
function defaultCustomSound(name) {
  return { name, templates: [], threshold: 0.70 };
}

function loadCustomSounds() {
  try {
    const raw = localStorage.getItem('auris_custom');
    const parsed = raw ? JSON.parse(raw) : [];
    customSounds = parsed.map(cs => {
      if (cs.vector && !cs.templates) cs.templates = [cs.vector];
      return {
        name: String(cs.name || 'Custom sound').slice(0, 24),
        templates: (cs.templates || []).map(t => t instanceof Array ? t : Array.from(t)),
        threshold: typeof cs.threshold === 'number' ? cs.threshold : 0.70,
      };
    }).filter(cs => cs.templates.length > 0);
  } catch (e) {
    console.warn('Failed to load custom sounds', e);
    customSounds = [];
  }
  renderCustomList();
}

function saveCustomSounds() {
  try { localStorage.setItem('auris_custom', JSON.stringify(customSounds)); } catch {}
  renderCustomList();
}

function renderCustomList() {
  customList.replaceChildren();
  if (customSounds.length === 0) {
    const empty = document.createElement('span');
    empty.className = 'muted'; empty.textContent = 'No custom sounds yet.';
    customList.append(empty); return;
  }
  customSounds.forEach((cs, i) => {
    const row = document.createElement('div'); row.className = 'custom-item';
    const info = document.createElement('div'); info.className = 'custom-info';
    const name = document.createElement('span'); name.textContent = `⭐ ${cs.name}`;
    const detail = document.createElement('small'); detail.className = 'muted'; detail.textContent = `${cs.templates.length} templates`;
    const threshold = document.createElement('label'); threshold.className = 'custom-threshold';
    threshold.append(document.createTextNode('Match threshold'));
    const range = document.createElement('input'); range.type = 'range'; range.min = '0.55'; range.max = '0.90'; range.step = '0.01';
    range.value = cs.threshold || 0.70;
    const value = document.createElement('span'); value.textContent = `${Math.round(range.value * 100)}%`;
    range.addEventListener('input', () => { cs.threshold = Number(range.value); value.textContent = `${Math.round(range.value * 100)}%`; saveCustomSounds(); });
    threshold.append(range, value); info.append(name, detail, threshold);
    const remove = document.createElement('button'); remove.className = 'custom-del'; remove.textContent = 'remove';
    remove.addEventListener('click', () => { customSounds.splice(i, 1); saveCustomSounds(); renderCustomList(); });
    row.append(info, remove); customList.append(row);
  });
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
  trainName.disabled = true;
  recording = true;
  recordFrames = [];
  const startT = Date.now();

  await new Promise(resolve => {
    const iv = setInterval(async () => {
      const elapsed = Date.now() - startT;
      const remaining = Math.max(1, 5 - Math.floor(elapsed / 1000));
      trainStatus.textContent = `Recording — ${remaining}s remaining. Play the sound now.`;

      let level = 0;
      if (analyserNode) {
        const samples = new Float32Array(analyserNode.fftSize);
        analyserNode.getFloatTimeDomainData(samples);
        level = Math.sqrt(samples.reduce((sum, v) => sum + v * v, 0) / samples.length);
        recordingLevel.style.width = `${Math.min(100, level * 250)}%`;
      }

      if (trainingRingBuffer.length >= WINDOW) {
        const win = trainingRingBuffer.slice(trainingRingBuffer.length - WINDOW);
        const { emb } = await inferWindow(win);
        recordFrames.push(Array.from(emb));
      }

      if (elapsed >= 5000) { clearInterval(iv); resolve(); }
    }, 300);
  });

  recording = false;
  trainName.disabled = false;
  trainBtn.disabled = false;
  recordingLevel.style.width = '0%';

  if (recordFrames.length < 4) {
    trainStatus.textContent = 'Too little usable audio was captured. Move closer and try again.';
    return;
  }

  const templates = selectDiverseTemplates(recordFrames, K_TEMPLATES).map(v => Array.from(v));
  customSounds.push({ name, templates, threshold: 0.70 });
  saveCustomSounds();
  trainName.value = '';
  trainStatus.textContent = `Learned “${name}” — ${templates.length} templates captured. Test it once before relying on it.`;
});

// ---------- Demo mode ----------
async function runDemo() {
  if (!yamnetModel || demoRunning) return;
  if (running) stop();
  demoRunning = true;
  const thisRun = ++demoRunId;
  demoBtn.disabled = true;
  stopBtn.disabled = false;
  livePanel.hidden = false;
  historyPanel.hidden = false;
  statusEl.textContent = 'Demo mode'; statusEl.className = 'status status-loading';
  initCanvases(); confHistory = [];

  const scenarios = [
    ['doorbell', 'Doorbell'], ['phone', 'Phone'], ['baby', 'Baby crying'],
    ['smoke_alarm', 'Smoke alarm'], ['siren', 'Siren'],
  ];
  for (const [file, label] of scenarios) {
    if (!demoRunning || thisRun !== demoRunId) break;
    trainStatus && (trainStatus.textContent = `Demo: ${label}`);
    await playDemoSound(file);
    await sleep(1500);
  }
  if (thisRun === demoRunId) {
    demoRunning = false; demoBtn.disabled = false;
    statusEl.textContent = 'Demo complete'; statusEl.className = 'status status-ready';
  }
}

async function playDemoSound(name) {
  let surl = url(`sounds/${name}.wav`);
  let res = await fetch(surl);
  if (!res.ok) { surl = url(`sounds/${name}.ogg`); res = await fetch(surl); }
  if (!res.ok) { toast(name + ' (missing sound file)', '⚠️', 0, 'normal'); return; }

  try {
    const arr = await res.arrayBuffer();
    const decCtx = new AudioContext({ sampleRate: TARGET_RATE });
    const audioBuf = await decCtx.decodeAudioData(arr);
    await decCtx.close();

    const playCtx = new AudioContext();
    if (playCtx.state === 'suspended') await playCtx.resume();
    const pb = playCtx.createBufferSource(); pb.buffer = audioBuf; pb.connect(playCtx.destination); pb.start();
    pb.onended = () => playCtx.close();

    const samples = audioBuf.getChannelData(0);
    for (let i = 0; i + WINDOW <= samples.length; i += HOP) {
      if (!demoRunning) break;
      const win = samples.slice(i, i + WINDOW);
      const { probs, emb, spec, specShape } = await inferWindow(win);
      drawSpectrogram(spec, specShape); updateTop5(probs); decide(probs, emb); drawConfidenceChart();
      await sleep(25);
    }
  } catch (error) {
    console.warn('Demo playback failed', error);
  }
}

function sleep(ms) { return new Promise(resolve => setTimeout(resolve, ms)); }

demoBtn.addEventListener('click', runDemo);
$('demo-link').addEventListener('click', event => { event.preventDefault(); runDemo(); });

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
  tutorialDots.replaceChildren();
  for (let i = 0; i < TUTORIAL_TOTAL; i++) {
    const dot = document.createElement('span');
    dot.className = 'tutorial-dot' + (i === tutorialStep ? ' active' : '');
    dot.addEventListener('click', () => goToTutorialStep(i));
    tutorialDots.append(dot);
  }
}

function goToTutorialStep(n) {
  tutorialStep = n;
  tutorialSteps.querySelectorAll('.tutorial-step').forEach((step, i) => step.hidden = i !== n);
  tutorialBar.style.width = `${((n + 1) / TUTORIAL_TOTAL) * 100}%`;
  tutorialBack.disabled = n === 0;
  tutorialNext.textContent = n === TUTORIAL_TOTAL - 1 ? 'Get started' : 'Next';
  buildDots();
}

function openTutorial() { tutorialEl.hidden = false; goToTutorialStep(0); }
function closeTutorial() { tutorialEl.hidden = true; try { localStorage.setItem('auris_tutorial_seen', '1'); } catch {} }

tutorialNext.addEventListener('click', () => tutorialStep < TUTORIAL_TOTAL - 1 ? goToTutorialStep(tutorialStep + 1) : closeTutorial());
tutorialBack.addEventListener('click', () => tutorialStep > 0 && goToTutorialStep(tutorialStep - 1));
tutorialSkip.addEventListener('click', closeTutorial);
helpBtn.addEventListener('click', openTutorial);

// ---------- Wire up ----------
startBtn.addEventListener('click', start);
stopBtn.addEventListener('click', () => { ++demoRunId; demoRunning = false; stop(); });
init();

try {
  if (localStorage.getItem('auris_tutorial_seen') !== '1') openTutorial();
} catch { openTutorial(); }
