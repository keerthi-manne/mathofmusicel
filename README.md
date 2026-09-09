# Auris 👂 — Environmental Sound Awareness for Deaf & Hard-of-Hearing Users

> **Hear the sounds you can't.** Auris listens to your environment in real time and alerts you to doorbells, phones, smoke alarms, a crying baby, someone calling your name — right in your browser. **Audio never leaves your device.**

**Live demo:** https://georgefifth.github.io/auris/
**Source:** https://github.com/Georgefifth/auris

Built for **UPAI-Hackdays** (Sep 10, 2026).

## What it does

Auris gives deaf and hard-of-hearing users awareness of the sounds around them that they can't hear — using only a browser and a microphone.

- **Real-time on-device sound classification** of 521 AudioSet classes via YAMNet (TensorFlow.js). Preset alerts for: smoke alarm, siren, glass breaking, doorbell, phone ringing, baby crying, knocking, dog barking, alarm clock.
- **Priority-tiered alerts**: critical sounds (smoke alarm, siren, glass) trigger a **full-screen red overlay** + vibration; high-priority sounds (doorbell, phone, baby) show a prominent toast + short vibration; normal sounds get a quiet toast.
- **Personalized transfer learning**: record your own doorbell or your name in 5 seconds. Auris learns to recognize *your* sound, not a generic one — using YAMNet embeddings + cosine similarity. Only the embedding vector is stored (localStorage), **never the audio**.
- **Calibrated decision layer**: per-class confidence thresholds, multi-frame debouncing, cooldown, and "uncertain" labeling rather than hard guessing. Critical sounds use a low threshold (better to false-alarm than miss a smoke alarm).
- **Demo mode**: built-in test sounds play through speakers AND feed directly into inference, so the demo is 100% reproducible regardless of room noise.
- **Privacy-first**: all inference runs in the browser. No backend, no API keys, no audio upload. The app is a static site.

## How AI is used (meaningfully, not a chatbot wrapper)

Per the hackathon rules (Rule 3: AI/ML must play a meaningful role; simply adding an AI chatbot or API without meaningful integration is discouraged), Auris uses AI in three substantive ways:

1. **On-device audio classification** — TensorFlow.js loads the YAMNet graph model (trained on AudioSet's 521 sound classes, bundled locally) directly in the browser and runs real-time inference on the microphone stream. No server round-trip, no external model download.
2. **Personalized transfer learning** — the user records a 5-second sample; Auris extracts YAMNet's 1024-dim embedding averaged over the clip and stores it. At runtime, live embeddings are compared to stored templates via cosine similarity, so the model recognizes *your* doorbell — a capability commercial hardware products (which use fixed sound libraries) lack.
3. **Calibrated decision state machine** — each sound class has its own confidence threshold (critical sounds threshold low, normal sounds threshold high), with multi-frame debouncing and cooldown to suppress flicker, and explicit "uncertain" labeling when confidence falls in the gray zone. This is the "know when you don't know" pattern — a confident wrong answer is worse than no answer.

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| ML inference | TensorFlow.js + YAMNet (model bundled locally in `/public/model/`) | On-device, no backend, no API key, no external model download — works fully offline after first load |
| Audio capture | Web Audio API (`AudioContext`, `ScriptProcessorNode`) | Browser-native, no dependencies |
| Frontend | Vanilla JS + Vite | Minimal, fast, static deploy |
| Personalization | YAMNet embeddings + cosine similarity, stored in `localStorage` | Real transfer learning; only vectors stored, never audio |
| Alerts | DOM overlay + Vibration API | No UI framework needed |
| Deploy | GitHub Pages / Netlify (static) | Zero cost, stable URL |

## Run locally

```bash
npm install
npm run dev      # http://localhost:5173
npm run build    # production build into dist/
npm run preview  # preview the build
```

Open the page, click **Enable microphone**, grant permission. Or click **Demo mode** to play built-in test sounds (no mic needed).

To train a custom sound: type a name, click **Record 5s**, play your sound near the mic. It will be recognized in future.

## Project structure

```
Upai/
├── index.html              # Single-page UI
├── main.js                 # Inference loop, decision state machine, training, alerts
├── style.css               # Styling
├── package.json
├── public/
│   ├── yamnet_class_map.csv # 521 AudioSet class labels
│   ├── model/              # YAMNet TF.js model (model.json + 4 weight shards, ~15MB)
│   ├── sounds/             # Built-in demo sounds (doorbell, phone, baby, smoke_alarm, siren)
│   ├── manifest.json       # PWA manifest
│   ├── sw.js               # Service worker (offline cache)
│   ├── auris-processor.js  # AudioWorklet processor
│   └── icon.svg            # App icon
└── plan.md                 # Design rationale & competition analysis
```

## Privacy

- Audio is captured by the browser and processed **entirely on-device** by TensorFlow.js.
- No audio is recorded, uploaded, or transmitted. The mic stream is fed frame-by-frame into the model and discarded.
- Custom sound training stores only a 1024-float embedding vector in `localStorage` — never the recorded audio.
- No analytics, no third-party trackers, no backend.

## Real-world impact

- ~466 million people worldwide have disabling hearing loss (WHO). Many live alone and rely on hardware sound-alert devices that cost money, use fixed generic sound libraries, and can't recognize "your" doorbell.
- Auris runs on any device with a browser — phone, laptop, tablet — for free, and learns your own sounds.
- Critical-sound detection (smoke alarm, siren) can be life-saving for a deaf person sleeping or working alone.

## Future scope

- PWA + offline model caching (Service Worker) so it works with no network after first load — **done**
- Web Notifications for background-tab alerts
- Real-time spectrogram visualization
- Web Bluetooth wearable vibration pucks for sleep use
- Multiple custom sounds with incremental learning
- Multi-language alert text

## Credits

- YAMNet model by Google (AudioSet, Apache-2.0). The TF.js conversion is bundled locally in `public/model/` so the app works offline with no external dependency.
- Demo sounds: Wikimedia Commons (CC / public domain) — see `public/sounds/`.
- Class map: TensorFlow YAMNet repo.

## License

MIT — see [LICENSE](LICENSE).
