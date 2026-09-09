# Devpost Submission Text — Auris

## Project Name
Auris — Environmental Sound Awareness for Deaf & Hard-of-Hearing Users

## Description

### The problem
Around 466 million people worldwide have disabling hearing loss (WHO). Many live alone. When they sleep, work with noise-cancelling headphones, or are simply in another room, they miss critical environmental sounds: a doorbell, a phone ringing, a smoke alarm, a baby crying, someone knocking or calling their name. Existing solutions are either expensive hardware devices with fixed generic sound libraries, or smartphone apps that don't recognize *your* specific doorbell.

### The solution
**Auris** is a browser-based environmental sound awareness tool. Open the page on any device — phone, laptop, tablet — grant microphone permission, and it classifies sounds in real time using YAMNet (an on-device audio classification model trained on 521 AudioSet sound classes). 

- **Critical sounds** (smoke alarm, siren, glass breaking) trigger a **full-screen red alert overlay** with vibration — impossible to miss.
- **High-priority sounds** (doorbell, phone, baby crying, alarm clock) show a prominent toast notification + short vibration.
- **Normal sounds** (knocking, dog barking) get a quiet toast.
- **Personalized transfer learning**: record your own doorbell or your name in 5 seconds. Auris extracts a 1024-dim audio embedding and learns to recognize *your* specific sound — not a generic one. Only the embedding vector is stored, never the audio.
- **Calibrated decision layer**: each sound class has its own confidence threshold (critical sounds use a low threshold so they're never missed), with multi-frame debouncing and cooldown to prevent flicker. When uncertain, it says so rather than guessing.
- **Privacy-first**: all inference runs on-device in the browser. No backend, no API keys, no audio upload. The app is a static site (PWA) that works offline after first load.

### How AI is used (meaningfully)
Per the hackathon rules, AI must play a meaningful role — not just a chatbot wrapper. Auris uses AI in three substantive ways:

1. **On-device audio classification** — TensorFlow.js loads the YAMNet graph model (trained on AudioSet's 521 sound classes, bundled locally) and runs real-time inference on the microphone stream. No server round-trip, no external model download.

2. **Personalized transfer learning** — the user records a 5-second sample; Auris extracts YAMNet's 1024-dim embedding averaged over the clip and stores it. At runtime, live embeddings are compared to stored templates via cosine similarity, so the model recognizes *your* doorbell — a capability commercial hardware products (which use fixed sound libraries) lack.

3. **Calibrated decision state machine** — each sound class has its own confidence threshold (critical sounds threshold low, normal sounds threshold high), with multi-frame debouncing and cooldown, and explicit "uncertain" labeling when confidence falls in the gray zone. A confident wrong answer is worse than no answer.

### Technology stack
- **TensorFlow.js + YAMNet** (model bundled locally in `/public/model/`, ~15MB) — on-device audio classification, no backend
- **Web Audio API + AudioWorklet** — real-time audio capture with 16kHz resampling (ScriptProcessorNode fallback for older browsers)
- **Vanilla JS + Vite** — minimal, fast, static deployment
- **PWA** — manifest + service worker for installability and offline use
- **Web Notifications API + Vibration API** — alerts even when tab is backgrounded
- **GitHub Pages** — zero-cost static hosting

### Real-world impact
- ~466 million people with disabling hearing loss worldwide (WHO)
- Many live alone and rely on expensive hardware sound-alert devices
- Auris runs on any device with a browser — free — and learns your own sounds
- Critical-sound detection (smoke alarm, siren) can be life-saving for a deaf person sleeping or working alone
- Also useful for hearing people wearing noise-cancelling headphones while working

### Future scope
- PWA offline model caching (done) → fully offline after first load
- Web Notifications for background-tab alerts (done)
- Real-time spectrogram visualization (done)
- Web Bluetooth wearable vibration pucks for sleep use
- Multiple custom sounds with incremental learning
- Multi-language alert text
- Integration with smart home systems (Home Assistant, smart lights that flash)

## Project link
https://georgefifth.github.io/auris/

## Source code
https://github.com/Georgefifth/auris

## Demo video
[To be added — YouTube link]

## Team
Solo developer

## AI usage
See "How AI is used" section above. AI is the core of the product: on-device audio classification + personalized transfer learning + calibrated decision-making. No LLM chatbot wrapper.
