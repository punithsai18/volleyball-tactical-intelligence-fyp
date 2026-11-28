# 🏐 VolleyTactix AI — React Native Mobile Application

A cross-platform React Native / Expo mobile application for **Volleyball Tactical Coordination Intelligence**.
Users can upload broadcast or sideline match videos directly from their mobile device, run whole-team spatial tracking and tactical sequence classification, and receive annotated broadcast video with 2D court radar and telemetry.

---

## 📱 Features

1. **Video Ingestion & Recording:**
   - Pick match video files from the photo/video gallery (`MP4`, `MOV`).
   - Record live rallies directly using the smartphone camera.
   - Built-in 1-tap Paris 2024 Olympic match clip benchmark for instant testing.
2. **Tactical ML / DL Model Selection:**
   - Choose from 13 trained sequence models including:
     - 🏆 **HistGradientBoosting** (LOVO Rank #1 - 66.8% Accuracy)
     - ⚡ **InceptionTime DL** (Rank #2 - 64.9% Accuracy)
     - 🚀 **Mamba State Space Model** (Linear complexity SSM)
     - 🧠 **Bidirectional LSTM** (Recurrent memory cells)
3. **Strict Playing Player Tracking:**
   - Tracks **only our 6 active playing players** (Team USA in red / Libero Shoji in white).
   - **Zero opponent bounding boxes** (Brazil yellow jerseys filtered out).
   - **Zero connection lines** between players.
   - **High-jump persistence:** Retains track identity during mid-air spiker jumps up to 200px above the court.
4. **Live Ball Radar & Telemetry:**
   - 3D homography ball tracking with velocity estimation (e.g. 48.6 km/h) and `[SPIKE]` indicators.
5. **Interactive Results & Playback:**
   - Native video playback with playback controls, timeline scrubbing, and loop toggle.
   - Top-down 2D FIVB Court Radar visualization with dynamic player positioning (Setters, Spikers, Libero, Defenders).
   - Temporal formation sequence timeline with confidence meters and entropy.
   - Shareable tactical analysis summary.
6. **Built-In Server Configuration:**
   - Easily switch between Android Emulator (`http://10.0.2.2:8000`), Localhost (`http://127.0.0.1:8000`), or Local Wi-Fi IP (`http://192.168.x.x:8000`) with in-app ping test.
   - Offline demonstration fallback for instant showcase even without network connectivity.

---

## 🚀 Quick Start Guide

### 1. Prerequisites
You need **Node.js** (v18 or v20 LTS) installed on your development computer.
- Install via Windows Terminal:
  ```powershell
  winget install OpenJS.NodeJS.LTS
  ```
- Or download directly from [nodejs.org](https://nodejs.org/).

### 2. One-Click Launch (Windows)
Double-click `START_MOBILE_APP.bat` located inside this folder (or in the root project folder).
The script will:
1. Verify Node.js and npm.
2. Install npm dependencies automatically if not yet installed.
3. Start the Expo development server.

---

### 3. Running Manually via Terminal

```bash
cd react-native-app
npm install
npx expo start
```

### 4. Testing on Your Phone (Android / iOS)
1. Install **Expo Go** from the Google Play Store or Apple App Store.
2. Open Expo Go and scan the QR code displayed in the terminal.
3. The app will bundle and load directly on your physical smartphone!

> **Connecting to Local Backend:**
> When running on a physical phone connected to your Wi-Fi, ensure your phone and computer are on the same Wi-Fi network.
> In the app, tap the **⚙️ (Settings)** icon in the top right header and enter your computer's local IP address, e.g.:
> `http://192.168.1.15:8000` (Find your IP via `ipconfig` in PowerShell).

---

## 📁 Project Architecture

```
react-native-app/
├── assets/                  # App icons, adaptive icons, and splash screens
│   ├── icon.png
│   ├── adaptive-icon.png
│   ├── splash.png
│   └── favicon.png
├── src/
│   ├── components/          # Reusable UI components
│   │   ├── CourtRadar.tsx          # 2D top-down FIVB court SVG visualizer
│   │   ├── TacticBadge.tsx         # Color-coded tactical labels with glowing glow
│   │   ├── StatCard.tsx            # Performance metric cards (Speed, Coverage)
│   │   └── ServerConfigModal.tsx   # Live IP configuration modal & ping tester
│   ├── screens/             # Primary app flows
│   │   ├── UploadScreen.tsx        # Video picker, camera recorder, model selector
│   │   ├── ProcessingScreen.tsx    # Multi-stage radar telemetry scanning screen
│   │   └── ResultsScreen.tsx       # Video playback, 2D radar, tactical timeline
│   ├── services/
│   │   └── api.ts                  # Multipart video upload & FastAPI client
│   ├── theme/
│   │   └── colors.ts               # Sports Tech UI color palette & themes
│   └── types/
│       └── index.ts                # TypeScript interfaces for API & navigation
├── App.tsx                  # Root navigation stack & dark theme provider
├── app.json                 # Expo project manifest & platform permissions
├── package.json             # NPM package dependencies (Expo SDK 58, React Native 0.88, React 19)
├── babel.config.js          # Babel preset config
├── tsconfig.json            # TypeScript configuration
├── START_MOBILE_APP.bat     # Windows one-click launcher
└── README.md                # Documentation (this file)
```

---

## 📡 API Integration Details

The mobile app connects to the FastAPI backend running at `http://127.0.0.1:8000` (started via `START_WEBSITE.bat`).

- `GET /api/health`: Server connection health check and model availability.
- `POST /api/upload-video`: Accepts multipart `file`, `model_key`, `max_duration_sec`. Runs YOLO detection, Hungarian player tracking, sliding-window model sequence inference, and renders H.264 broadcast output.
- `POST /api/process-sample-video`: Runs immediate tactical analysis on benchmark rally samples.
- `/static/outputs/{output_filename}`: Serves the rendered annotated MP4 video with `+faststart` H.264 encoding for instant mobile streaming.

