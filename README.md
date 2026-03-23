# SonicAI — Intelligent Voice & Audio Enhancement

A multi-page, full-stack Python web application for AI-driven audio enhancement
and acoustic lie detection. Built with Flask, SQLite, Librosa, PyDub, SciPy, NumPy, and SoundFile.

---

## Features

| Page | Description |
|------|-------------|
| **Login / Register** | Secure authentication with SQLite database |
| **Dashboard** | Overview of all analyses and quick-launch tools |
| **Audio Enhancement** | Full DSP pipeline — spectral subtraction, Wiener filter, 3-Band EQ, compression |
| **Lie Detection** | 8-feature acoustic analysis to detect vocal stress indicators |
| **History** | Paginated log of all analyses with results |

---

## Tech Stack

| Library | Purpose |
|---------|---------|
| **Flask** | Web server, routing, REST API |
| **Flask-SQLAlchemy** | ORM for SQLite database |
| **Flask-Login** | Session-based user authentication |
| **Librosa** | Audio loading, STFT, pitch (pyin), MFCC, spectral features |
| **PyDub** | Dynamic range compression, normalisation, WAV export |
| **SciPy** | Biquad IIR filters (low shelf, peaking, high shelf) |
| **NumPy** | Array math, spectral operations |
| **SoundFile** | PCM-16 WAV encoding / decoding |
| **FFmpeg** | Codec support for MP3, M4A, AAC, OGG |

---

## DSP Enhancement Pipeline

```
Input Audio
    │
    ├─ 1.  Load @ 22050 Hz              (librosa.load)
    ├─ 2.  STFT                         (librosa.stft, n_fft=1024)
    ├─ 3.  Noise profile estimate        (percentile of sorted frames)
    ├─ 4.  Spectral Subtraction          (α × noise_profile)
    ├─ 5.  Wiener soft-mask             (MMSE SNR mask)
    ├─ 6.  De-reverberation             (optional, spectral mean)
    ├─ 7.  LPC residual whitening       (optional, librosa.lpc)
    ├─ 8.  ISTFT reconstruct            (librosa.istft)
    ├─ 9.  3-Band EQ                    (scipy biquad IIR)
    │       ├─ Low shelf   (bass boost)
    │       ├─ Peaking     (3 kHz presence)
    │       └─ High shelf  (8 kHz air)
    ├─ 10. Dynamics Compression         (pydub.effects.compress_dynamic_range)
    ├─ 11. Loudness normalise           (pydub.effects.normalize)
    └─ 12. Write WAV                    (soundfile PCM-16)

Metrics: SNR improvement · Noise reduction % · Clarity score (STOI-like)
```

---

## Lie Detection Pipeline

```
Input Speech
    │
    ├─ Load @ 16000 Hz
    ├─ Pitch Instability    (librosa.pyin → F0 coefficient of variation)        22%
    ├─ Micro-Tremor         (4–12 Hz bandpass on RMS frames, scipy.butter)      18%
    ├─ HNR Score            (HPSS-based harmonic/noise ratio via STFT)          14%
    ├─ Speech Rate Var.     (ZCR coefficient of variation)                      12%
    ├─ Energy Variance      (RMS frame variability)                             12%
    ├─ Spectral Flux        (frame-to-frame spectral change)                    10%
    ├─ MFCC Deviation       (librosa.feature.delta on 13 MFCCs)                 7%
    ├─ Jitter               (pitch period irregularity)                          5%
    └─ Weighted Score → Verdict: Likely Truthful / Uncertain / Likely Deceptive
```

> **Disclaimer:** Results are for research and educational purposes only.

---

## Setup & Run

### Prerequisites

**Install FFmpeg** (required by PyDub):

```bash
# Ubuntu / Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Windows — download from https://ffmpeg.org and add to PATH
```

### 1. Clone / extract the project

```bash
cd sonicai/
```

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Run

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

Register a new account and start analyzing audio.

---

## Project Structure

```
sonicai/
├── app.py                   ← Flask app, all routes, DSP + Lie Detection engines
├── requirements.txt         ← Python dependencies
├── README.md
├── instance/
│   └── sonicai.db           ← SQLite database (auto-created on first run)
├── templates/
│   ├── base.html            ← Shared layout (sidenav, topbar, player JS)
│   ├── login.html           ← Sign-in page
│   ├── register.html        ← Registration page
│   ├── dashboard.html       ← Stats + recent activity
│   ├── enhance.html         ← Audio Enhancement tool
│   ├── lie.html             ← Lie Detection tool
│   └── history.html         ← Paginated analysis history
├── uploads/                 ← Temporary uploaded audio files
└── outputs/                 ← Processed/enhanced audio files
```

---

## Database Schema

```
User
  id, username, email, password_hash, created_at

AudioAnalysis
  id, user_id, file_id, out_id, filename, mode, analysis_type
  snr_improvement, noise_reduction_pct, clarity_score   ← Enhancement metrics
  lie_probability, lie_verdict                          ← Lie detection results
  duration, sample_rate, created_at
```

---

## Supported Audio Formats

WAV · MP3 · FLAC · M4A · OGG · AAC · OPUS (max 50 MB)
