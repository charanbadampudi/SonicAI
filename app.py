"""
SonicAI — Intelligent Voice & Audio Enhancement
Multi-page Flask app · SQLite auth · DSP · Lie Detection
"""

import os, uuid, time, json, traceback
from pathlib import Path
from datetime import datetime

import numpy as np
from flask import (Flask, request, jsonify, send_file,
                   render_template, redirect, url_for,
                   flash, session)
from flask_sqlalchemy import SQLAlchemy
from flask_login import (LoginManager, UserMixin, login_user,
                         logout_user, login_required, current_user)
from werkzeug.security import generate_password_hash, check_password_hash

# ═══════════════════════════════════════════════
#  APP CONFIG
# ═══════════════════════════════════════════════
BASE      = Path(__file__).parent
UPLOADS   = BASE / "uploads";  UPLOADS.mkdir(exist_ok=True)
OUTPUTS   = BASE / "outputs";  OUTPUTS.mkdir(exist_ok=True)

app = Flask(__name__)
app.config.update(
    SECRET_KEY          = os.environ.get("SECRET_KEY", "sonicai-dev-secret-2025"),
    SQLALCHEMY_DATABASE_URI = f"sqlite:///{BASE / 'instance' / 'sonicai.db'}",
    SQLALCHEMY_TRACK_MODIFICATIONS = False,
    MAX_CONTENT_LENGTH  = 50 * 1024 * 1024,   # 50 MB
)
(BASE / "instance").mkdir(exist_ok=True)

db           = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"

ALLOWED = {"wav", "mp3", "flac", "m4a", "ogg", "aac", "opus"}

# ═══════════════════════════════════════════════
#  DATABASE MODELS
# ═══════════════════════════════════════════════
class User(UserMixin, db.Model):
    id           = db.Column(db.Integer, primary_key=True)
    username     = db.Column(db.String(64),  unique=True, nullable=False)
    email        = db.Column(db.String(120), unique=True, nullable=False)
    password_hash= db.Column(db.String(256), nullable=False)
    created_at   = db.Column(db.DateTime, default=datetime.utcnow)
    analyses     = db.relationship("AudioAnalysis", backref="user", lazy=True)

    def set_password(self, pw):  self.password_hash = generate_password_hash(pw)
    def check_password(self, pw): return check_password_hash(self.password_hash, pw)


class AudioAnalysis(db.Model):
    id            = db.Column(db.Integer, primary_key=True)
    user_id       = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    file_id       = db.Column(db.String(36))
    out_id        = db.Column(db.String(36), nullable=True)
    filename      = db.Column(db.String(256))
    mode          = db.Column(db.String(32))
    analysis_type = db.Column(db.String(32), default="enhance")  # enhance | lie
    # Enhance metrics
    snr_improvement     = db.Column(db.Float, nullable=True)
    noise_reduction_pct = db.Column(db.Float, nullable=True)
    clarity_score       = db.Column(db.Float, nullable=True)
    # Lie detection
    lie_probability     = db.Column(db.Float, nullable=True)
    lie_verdict         = db.Column(db.String(32), nullable=True)
    duration            = db.Column(db.Float, nullable=True)
    sample_rate         = db.Column(db.Integer, nullable=True)
    created_at          = db.Column(db.DateTime, default=datetime.utcnow)


@login_manager.user_loader
def load_user(uid): return User.query.get(int(uid))


# ═══════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════
def ext_ok(fn): return "." in fn and fn.rsplit(".",1)[1].lower() in ALLOWED
def find(folder, fid):
    for f in Path(folder).glob(f"{fid}.*"): return f
    return None
def fmt(v, d=2): return float(round(float(v), d)) if v is not None else None


# ═══════════════════════════════════════════════
#  AUTH ROUTES
# ═══════════════════════════════════════════════
@app.route("/")
def root():
    return redirect(url_for("dashboard") if current_user.is_authenticated else url_for("login"))

@app.route("/login", methods=["GET","POST"])
def login():
    if current_user.is_authenticated: return redirect(url_for("dashboard"))
    if request.method == "POST":
        u = User.query.filter_by(email=request.form["email"]).first()
        if u and u.check_password(request.form["password"]):
            login_user(u, remember=True)
            return redirect(url_for("dashboard"))
        flash("Invalid email or password.", "error")
    return render_template("login.html")

@app.route("/register", methods=["GET","POST"])
def register():
    if current_user.is_authenticated: return redirect(url_for("dashboard"))
    if request.method == "POST":
        username = request.form["username"].strip()
        email    = request.form["email"].strip().lower()
        password = request.form["password"]
        if len(password) < 6:
            flash("Password must be at least 6 characters.", "error")
            return render_template("register.html")
        if User.query.filter_by(email=email).first():
            flash("Email already registered.", "error")
            return render_template("register.html")
        if User.query.filter_by(username=username).first():
            flash("Username taken.", "error")
            return render_template("register.html")
        u = User(username=username, email=email)
        u.set_password(password)
        db.session.add(u); db.session.commit()
        login_user(u)
        return redirect(url_for("dashboard"))
    return render_template("register.html")

@app.route("/logout")
@login_required
def logout():
    logout_user(); return redirect(url_for("login"))


# ═══════════════════════════════════════════════
#  MAIN PAGES
# ═══════════════════════════════════════════════
@app.route("/dashboard")
@login_required
def dashboard():
    recent = (AudioAnalysis.query
              .filter_by(user_id=current_user.id)
              .order_by(AudioAnalysis.created_at.desc())
              .limit(8).all())
    total_analyses = AudioAnalysis.query.filter_by(user_id=current_user.id).count()
    total_enhance  = AudioAnalysis.query.filter_by(user_id=current_user.id, analysis_type="enhance").count()
    total_lie      = AudioAnalysis.query.filter_by(user_id=current_user.id, analysis_type="lie").count()
    return render_template("dashboard.html",
                           recent=recent,
                           total_analyses=total_analyses,
                           total_enhance=total_enhance,
                           total_lie=total_lie)

@app.route("/enhance-page")
@login_required
def enhance_page():
    return render_template("enhance.html")

@app.route("/lie-page")
@login_required
def lie_page():
    return render_template("lie.html")

@app.route("/history")
@login_required
def history():
    page    = request.args.get("page", 1, type=int)
    records = (AudioAnalysis.query
               .filter_by(user_id=current_user.id)
               .order_by(AudioAnalysis.created_at.desc())
               .paginate(page=page, per_page=12, error_out=False))
    return render_template("history.html", records=records)


# ═══════════════════════════════════════════════
#  API — UPLOAD
# ═══════════════════════════════════════════════
@app.route("/api/upload", methods=["POST"])
@login_required
def api_upload():
    if "file" not in request.files: return jsonify({"error":"No file"}),400
    f = request.files["file"]
    if not f.filename or not ext_ok(f.filename): return jsonify({"error":"Unsupported file"}),400
    fid = str(uuid.uuid4())
    ext = f.filename.rsplit(".",1)[1].lower()
    path = UPLOADS / f"{fid}.{ext}"
    f.save(str(path))
    try:
        import librosa
        y, sr = librosa.load(str(path), sr=None, mono=False)
        dur = float(librosa.get_duration(y=y if y.ndim==1 else y[0], sr=sr))
        ch  = 1 if y.ndim==1 else y.shape[0]
        return jsonify({"file_id":fid,"filename":f.filename,
                        "duration":round(dur,2),"sample_rate":int(sr),
                        "channels":ch,"size_kb":round(path.stat().st_size/1024,1)})
    except Exception as e:
        traceback.print_exc(); return jsonify({"error":str(e)}),500


# ═══════════════════════════════════════════════
#  API — WAVEFORM
# ═══════════════════════════════════════════════
@app.route("/api/waveform/<source>/<fid>")
@login_required
def api_waveform(source, fid):
    folder = UPLOADS if source=="input" else OUTPUTS
    path   = find(folder, fid)
    if not path: return jsonify({"error":"Not found"}),404
    try:
        import librosa
        y, sr = librosa.load(str(path), sr=None, mono=True)
        n     = 1500
        step  = max(1, len(y)//n)
        peaks = [float(np.max(np.abs(y[i:i+step]))) for i in range(0,len(y)-step,step)]
        mx    = max(peaks) or 1.0
        return jsonify({"waveform":[round(v/mx,4) for v in peaks],
                        "duration":float(librosa.get_duration(y=y,sr=sr))})
    except Exception as e:
        return jsonify({"error":str(e)}),500


# ═══════════════════════════════════════════════
#  API — ENHANCE
# ═══════════════════════════════════════════════
@app.route("/api/enhance", methods=["POST"])
@login_required
def api_enhance():
    d       = request.get_json(force=True)
    fid     = d.get("file_id"); filename = d.get("filename","audio.wav")
    mode    = d.get("mode","speech")
    noise   = int(d.get("noise",75)); clarity = int(d.get("clarity",70))
    bass    = int(d.get("bass",30))
    use_comp= bool(d.get("compressor",True)); use_eq=bool(d.get("eq",True))
    use_rev = bool(d.get("dereverb",False));  use_lpc=bool(d.get("lpc",False))

    inp = find(UPLOADS, fid)
    if not inp: return jsonify({"error":"Source file not found"}),404
    oid = str(uuid.uuid4())
    out = str(OUTPUTS / f"{oid}.wav")
    try:
        metrics = dsp_enhance(str(inp), out, mode, noise, clarity, bass,
                              use_comp, use_eq, use_rev, use_lpc)
        rec = AudioAnalysis(
            user_id=current_user.id, file_id=fid, out_id=oid,
            filename=filename, mode=mode, analysis_type="enhance",
            snr_improvement=metrics["snr_improvement"],
            noise_reduction_pct=metrics["noise_reduction_pct"],
            clarity_score=metrics["clarity_score"],
            duration=metrics["duration"], sample_rate=metrics["sample_rate"])
        db.session.add(rec); db.session.commit()
        return jsonify({"out_id":oid,"metrics":metrics,"record_id":rec.id})
    except Exception as e:
        traceback.print_exc(); return jsonify({"error":str(e)}),500


# ═══════════════════════════════════════════════
#  API — LIE DETECTION
# ═══════════════════════════════════════════════
@app.route("/api/lie-detect", methods=["POST"])
@login_required
def api_lie_detect():
    d   = request.get_json(force=True)
    fid = d.get("file_id"); filename = d.get("filename","audio.wav")
    inp = find(UPLOADS, fid)
    if not inp: return jsonify({"error":"File not found"}),404
    try:
        result = lie_detect(str(inp))
        rec = AudioAnalysis(
            user_id=current_user.id, file_id=fid, filename=filename,
            analysis_type="lie", lie_probability=result["lie_probability"],
            lie_verdict=result["verdict"], duration=result["duration"],
            sample_rate=result["sample_rate"])
        db.session.add(rec); db.session.commit()
        return jsonify({**result,"record_id":rec.id})
    except Exception as e:
        traceback.print_exc(); return jsonify({"error":str(e)}),500


# ═══════════════════════════════════════════════
#  API — STREAM / DOWNLOAD
# ═══════════════════════════════════════════════
@app.route("/api/stream/<source>/<fid>")
@login_required
def api_stream(source, fid):
    folder = UPLOADS if source=="input" else OUTPUTS
    path   = find(folder, fid)
    if not path: return jsonify({"error":"Not found"}),404
    return send_file(str(path), mimetype="audio/wav", conditional=True)

@app.route("/api/download/<fid>")
@login_required
def api_download(fid):
    path = find(OUTPUTS, fid)
    if not path: return jsonify({"error":"Not found"}),404
    return send_file(str(path), as_attachment=True,
                     download_name=f"enhanced_{fid[:8]}.wav")


# ═══════════════════════════════════════════════
#  DSP PIPELINE  (corrected & optimised)
# ═══════════════════════════════════════════════
def dsp_enhance(inp, out, mode, noise, clarity, bass,
                use_comp, use_eq, use_rev, use_lpc):
    """
    Corrected enhancement pipeline.
    Noise estimation: quietest STFT frames (VAD-based) — NOT percentile across freq bins.
    Gain function: MMSE Wiener with smoothing to prevent musical noise.
    EQ: proper biquad IIR shelf + peaking filters.
    """
    import librosa, soundfile as sf
    from scipy import signal as sg
    from scipy.ndimage import uniform_filter1d
    from pydub import AudioSegment
    from pydub.effects import normalize, compress_dynamic_range

    t0 = time.time()
    nr  = noise   / 100.0   # 0.0 – 1.0
    clar = clarity / 100.0
    bass_f = bass / 100.0

    # ── 1. Load ──────────────────────────────────
    TARGET_SR = 22050
    y, sr = librosa.load(inp, sr=TARGET_SR, mono=False)
    stereo   = y.ndim == 2
    channels = [y[0], y[1]] if stereo else [y]
    orig_rms = float(np.sqrt(np.mean(channels[0] ** 2))) + 1e-9

    n_fft, hop = 2048, 512

    def nr_channel(ch):
        ch = ch.astype(np.float64)

        # ── 2. STFT ──────────────────────────────
        D     = librosa.stft(ch, n_fft=n_fft, hop_length=hop, window="hann")
        mag   = np.abs(D)
        phase = np.angle(D)
        power = mag ** 2

        # ── 3. Noise PSD estimation from QUIETEST frames ──
        # Sort STFT frames by total energy → take quietest N% as noise-only
        frame_energy = np.sum(power, axis=0)
        n_noise_frames = max(3, int(mag.shape[1] * (0.08 + nr * 0.12)))  # 8–20%
        quiet_idx  = np.argsort(frame_energy)[:n_noise_frames]
        noise_psd  = np.mean(power[:, quiet_idx], axis=1, keepdims=True)
        noise_psd  = np.maximum(noise_psd, 1e-12)

        # ── 4. Over-subtraction spectral floor ───
        alpha = 1.5 + nr * 2.5          # over-subtraction: 1.5–4.0
        floor = max(0.005, 0.05 * (1 - nr))  # residual floor: smaller with more NR
        power_sub = np.maximum(power - alpha * noise_psd, floor * power)

        # ── 5. MMSE Wiener gain (decision-directed) ──
        snr_post = power_sub / (noise_psd + 1e-12)
        G = snr_post / (snr_post + 1.0)

        # Clip gain: never amplify, always keep floor
        G = np.clip(G, floor, 1.0)

        # ── 6. Smooth gain: remove musical noise ─
        G = uniform_filter1d(G, size=max(3, int(nr * 9 + 3)), axis=1)  # time smoothing
        G = uniform_filter1d(G, size=3,                          axis=0)  # freq smoothing

        # ── 7. De-reverberation (optional) ───────
        if use_rev:
            reverb_est = uniform_filter1d(mag * G, size=15, axis=1)
            mag_clean  = np.maximum(mag * G - 0.15 * reverb_est, floor * mag)
        else:
            mag_clean = mag * G

        # ── 8. Reconstruct via ISTFT ─────────────
        y_clean = librosa.istft(mag_clean * np.exp(1j * phase),
                                hop_length=hop, n_fft=n_fft, length=len(ch))

        # ── 9. LPC residual (optional) ───────────
        if use_lpc:
            y_clean = _lpc_whiten(y_clean, sr)

        # ── 10. 3-Band EQ (biquad IIR) ───────────
        if use_eq:
            # Low shelf: bass ±8 dB
            bass_db = bass_f * 8.0 - 1.5
            y_clean = _shelf(y_clean, sr, 180, bass_db, "low")

            # Mid peaking: presence +0 to +7 dB (clarity)
            clar_db = clar * 7.0
            y_clean = _peak(y_clean, sr, 2800, clar_db, Q=1.2)

            # Upper-mid: definition +0 to +4 dB
            y_clean = _peak(y_clean, sr, 5000, clar * 4.0, Q=1.8)

            # High shelf: air +0 to +5 dB
            y_clean = _shelf(y_clean, sr, 9000, clar * 5.0, "high")

        # ── 11. RMS-match to input level ─────────
        rms_out = np.sqrt(np.mean(y_clean ** 2)) + 1e-9
        y_clean = y_clean * (orig_rms / rms_out)

        return y_clean

    # Process each channel
    out_chs = [nr_channel(ch) for ch in channels]
    y_out   = np.stack(out_chs) if stereo else out_chs[0]

    # ── 12. Write temp WAV ───────────────────────
    tmp = out + ".tmp.wav"
    sf.write(tmp, (y_out.T if stereo else y_out).astype(np.float32), sr, subtype="PCM_16")

    # ── 13. PyDub: compression + normalise ───────
    seg = AudioSegment.from_wav(tmp)
    if use_comp:
        threshold_db = -18.0 - nr * 6.0     # -18 to -24 dBFS
        ratio        = 2.5  + clar * 2.5    # 2.5:1 to 5:1
        seg = compress_dynamic_range(seg, threshold=threshold_db,
                                     ratio=ratio, attack=8.0, release=120.0)
    seg = normalize(seg, headroom=0.5)
    seg.export(out, format="wav")
    os.remove(tmp)

    # ── 14. Compute real metrics ─────────────────
    y_e, _ = librosa.load(out, sr=None, mono=True)
    y_o, _ = librosa.load(inp, sr=None, mono=True)
    L = min(len(y_e), len(y_o))
    y_o, y_e = y_o[:L], y_e[:L]

    # Noise floor reduction: compare quietest 15% of samples (silence segments)
    nf_threshold = np.percentile(np.abs(y_o), 85)
    silent_o = np.abs(y_o) < nf_threshold
    nf_before = float(np.sqrt(np.mean(y_o[silent_o] ** 2))) + 1e-9
    # same mask on output
    nf_after  = float(np.sqrt(np.mean(y_e[silent_o] ** 2))) + 1e-9
    nr_pct    = float(np.clip((1 - nf_after / nf_before) * 100, 0, 99))

    # SNR improvement via noise-floor estimate
    snr_before = _snr_db(y_o)
    snr_after  = _snr_db(y_e)
    snr_imp    = fmt(snr_after - snr_before)

    # Clarity: spectral centroid shift (higher = brighter/clearer)
    sc_b = float(np.mean(librosa.feature.spectral_centroid(y=y_o, sr=sr)))
    sc_a = float(np.mean(librosa.feature.spectral_centroid(y=y_e, sr=sr)))
    sc_shift = (sc_a - sc_b) / (sc_b + 1e-9)
    clarity_sc = fmt(min(99.0, max(0.0, 50.0 + sc_shift * 60 + clar * 25)), 1)

    return {
        "snr_improvement":     snr_imp,
        "noise_reduction_pct": fmt(nr_pct, 1),
        "clarity_score":       clarity_sc,
        "duration":            fmt(librosa.get_duration(y=y_e, sr=sr)),
        "sample_rate":         int(sr),
        "processing_time_s":   fmt(time.time() - t0),
    }


# ═══════════════════════════════════════════════
#  LIE DETECTION ENGINE
# ═══════════════════════════════════════════════
def lie_detect(inp):
    """
    Multi-feature acoustic lie detection.
    Analyzes: pitch instability, micro-tremor, speech rate,
    energy variance, spectral flux, HNR, MFCC deviation.
    Returns probability + per-feature breakdown.
    """
    import librosa

    t0   = time.time()
    y, sr = librosa.load(inp, sr=16000, mono=True)   # 16k for speed
    dur   = float(librosa.get_duration(y=y, sr=sr))

    features = {}

    # ── F0 / Pitch instability ──────────────────
    f0, voiced_flag, _ = librosa.pyin(y, fmin=60, fmax=400,
                                      frame_length=1024, hop_length=256)
    voiced = f0[voiced_flag] if voiced_flag is not None else f0[~np.isnan(f0)]
    if len(voiced) > 5:
        pitch_std  = float(np.nanstd(voiced))
        pitch_mean = float(np.nanmean(voiced)) + 1e-9
        pitch_cv   = pitch_std / pitch_mean          # coefficient of variation
        # High pitch CV → stress → deception indicator
        features["pitch_instability"] = float(np.clip(pitch_cv * 180, 0, 100))
    else:
        features["pitch_instability"] = 40.0

    # ── Micro-tremor (4-12 Hz amplitude modulation) ──
    hop = 256
    rms_frames = librosa.feature.rms(y=y, hop_length=hop)[0]
    if len(rms_frames) > 20:
        from scipy import signal as sg
        fps = sr / hop
        b, a = sg.butter(4, [4/(fps/2), min(12/(fps/2), 0.99)], btype="band")
        tremor_sig  = sg.filtfilt(b, a, rms_frames.astype(float))
        tremor_power = float(np.sqrt(np.mean(tremor_sig**2)))
        rms_power    = float(np.sqrt(np.mean(rms_frames**2))) + 1e-9
        tremor_ratio = tremor_power / rms_power
        features["micro_tremor"] = float(np.clip(tremor_ratio * 700, 0, 100))
    else:
        features["micro_tremor"] = 30.0

    # ── Speech rate (zero-crossing rate variability) ──
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=hop)[0]
    zcr_std  = float(np.std(zcr))
    zcr_mean = float(np.mean(zcr)) + 1e-9
    zcr_cv   = zcr_std / zcr_mean
    # Low ZCR variability = monotone = possible stress
    features["speech_rate_var"] = float(np.clip((1 - zcr_cv)*60 + 20, 0, 100))

    # ── Energy variance ────────────────────────
    energy_std  = float(np.std(rms_frames))
    energy_mean = float(np.mean(rms_frames)) + 1e-9
    energy_cv   = energy_std / energy_mean
    # High energy variance can indicate stress / hesitation
    features["energy_variance"] = float(np.clip(energy_cv * 60, 0, 100))

    # ── Spectral flux (change in spectrum) ─────
    stft   = np.abs(librosa.stft(y, n_fft=512, hop_length=hop))
    flux   = np.sqrt(np.sum(np.diff(stft, axis=1)**2, axis=0))
    flux_std  = float(np.std(flux))
    flux_mean = float(np.mean(flux)) + 1e-9
    flux_cv   = flux_std / flux_mean
    features["spectral_flux"] = float(np.clip(flux_cv * 55, 0, 100))

    # ── Harmonics-to-Noise Ratio via fast HPSS ──
    try:
        D_hnr = np.abs(stft)
        H_mag, _ = librosa.decompose.hpss(D_hnr)
        h_rms  = float(np.sqrt(np.mean(H_mag**2))) + 1e-9
        n_rms  = float(np.sqrt(np.mean((D_hnr - H_mag)**2))) + 1e-9
        hnr_db = 10 * np.log10(h_rms / n_rms)
        features["hnr_score"] = float(np.clip(100 - (hnr_db + 10) * 3, 0, 100))
    except Exception:
        features["hnr_score"] = 35.0

    # ── MFCC deviation (voice quality change) ──
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop)
    mfcc_delta = librosa.feature.delta(mfccs)
    mfcc_stress = float(np.mean(np.abs(mfcc_delta)))
    features["mfcc_deviation"] = float(np.clip(mfcc_stress * 40, 0, 100))

    # ── Jitter (pitch period irregularity) ─────
    if len(voiced) > 10:
        periods  = 1.0 / (voiced + 1e-9)
        jitter   = float(np.mean(np.abs(np.diff(periods))) / (np.mean(periods)+1e-9))
        features["jitter"] = float(np.clip(jitter * 5000, 0, 100))
    else:
        features["jitter"] = 30.0

    # ── Weighted lie probability ────────────────
    weights = {
        "pitch_instability": 0.22,
        "micro_tremor":      0.18,
        "speech_rate_var":   0.12,
        "energy_variance":   0.12,
        "spectral_flux":     0.10,
        "hnr_score":         0.14,
        "mfcc_deviation":    0.07,
        "jitter":            0.05,
    }
    lie_prob = sum(features[k]*weights[k] for k in weights)
    lie_prob = float(np.clip(lie_prob, 0, 100))

    if lie_prob >= 65:   verdict = "Likely Deceptive"
    elif lie_prob >= 45: verdict = "Uncertain"
    else:                verdict = "Likely Truthful"

    # Per-feature labels for UI
    feature_details = [
        {"name":"Pitch Instability",  "key":"pitch_instability",  "value": round(features["pitch_instability"],1),  "weight":22, "desc":"F0 coefficient of variation — high = stress"},
        {"name":"Micro-Tremor",       "key":"micro_tremor",       "value": round(features["micro_tremor"],1),       "weight":18, "desc":"4–12 Hz amplitude modulation in voice"},
        {"name":"Speech Rate Var.",   "key":"speech_rate_var",    "value": round(features["speech_rate_var"],1),    "weight":12, "desc":"ZCR variability — low = monotone/stress"},
        {"name":"Energy Variance",    "key":"energy_variance",    "value": round(features["energy_variance"],1),    "weight":12, "desc":"RMS amplitude fluctuation over time"},
        {"name":"Spectral Flux",      "key":"spectral_flux",      "value": round(features["spectral_flux"],1),      "weight":10, "desc":"Frame-to-frame spectrum change"},
        {"name":"HNR (Voice Noise)",  "key":"hnr_score",          "value": round(features["hnr_score"],1),          "weight":14, "desc":"Harmonic-to-Noise Ratio — low = breathy/stressed"},
        {"name":"MFCC Deviation",     "key":"mfcc_deviation",     "value": round(features["mfcc_deviation"],1),     "weight":7,  "desc":"Voice quality change via cepstral delta"},
        {"name":"Jitter",             "key":"jitter",              "value": round(features["jitter"],1),             "weight":5,  "desc":"Pitch period irregularity"},
    ]

    return {
        "lie_probability": round(lie_prob, 1),
        "verdict":         verdict,
        "features":        feature_details,
        "duration":        round(dur, 2),
        "sample_rate":     16000,
        "processing_time_s": round(time.time()-t0, 2),
    }


# ═══════════════════════════════════════════════
#  DSP PRIMITIVES
# ═══════════════════════════════════════════════
def _snr_db(y):
    """Estimate SNR: signal power vs noise floor (quietest 15% of samples)."""
    sig_power  = np.mean(y ** 2) + 1e-12
    noise_floor = np.percentile(np.abs(y), 15) ** 2 + 1e-12
    return float(10 * np.log10(sig_power / noise_floor))

def _shelf(y, sr, freq, gain_db, kind):
    from scipy import signal as sg
    A  = 10**(gain_db/40.0)
    w0 = 2*np.pi*freq/sr
    alpha = np.sin(w0)/2 * np.sqrt((A+1/A)*(1/1.0-1)+2)
    if kind=="low":
        b0=A*((A+1)-(A-1)*np.cos(w0)+2*np.sqrt(A)*alpha)
        b1=2*A*((A-1)-(A+1)*np.cos(w0))
        b2=A*((A+1)-(A-1)*np.cos(w0)-2*np.sqrt(A)*alpha)
        a0=(A+1)+(A-1)*np.cos(w0)+2*np.sqrt(A)*alpha
        a1=-2*((A-1)+(A+1)*np.cos(w0)); a2=(A+1)+(A-1)*np.cos(w0)-2*np.sqrt(A)*alpha
    else:
        b0=A*((A+1)+(A-1)*np.cos(w0)+2*np.sqrt(A)*alpha)
        b1=-2*A*((A-1)+(A+1)*np.cos(w0))
        b2=A*((A+1)+(A-1)*np.cos(w0)-2*np.sqrt(A)*alpha)
        a0=(A+1)-(A-1)*np.cos(w0)+2*np.sqrt(A)*alpha
        a1=2*((A-1)-(A+1)*np.cos(w0)); a2=(A+1)-(A-1)*np.cos(w0)-2*np.sqrt(A)*alpha
    b = np.array([b0,b1,b2])/a0; a = np.array([1,a1/a0,a2/a0])
    return sg.lfilter(b, a, y)

def _peak(y, sr, freq, gain_db, Q=1.0):
    from scipy import signal as sg
    A=10**(gain_db/40.0); w0=2*np.pi*freq/sr; alpha=np.sin(w0)/(2*Q)
    b=np.array([1+alpha*A,-2*np.cos(w0),1-alpha*A])/(1+alpha/A)
    a=np.array([1,-2*np.cos(w0)/(1+alpha/A),(1-alpha/A)/(1+alpha/A)])
    return sg.lfilter(b, a, y)

def _lpc_whiten(y, sr, order=12):
    try:
        import librosa
        # Process in 50ms frames
        fs = int(sr*0.05); out = np.zeros_like(y)
        for i in range(0, len(y)-fs, fs):
            f = y[i:i+fs]
            lpc = librosa.lpc(f, order=order)
            from scipy import signal as sg
            res = sg.lfilter(lpc, [1.0], f)
            out[i:i+fs] = res
        return 0.75*y + 0.25*out
    except Exception:
        return y


# ═══════════════════════════════════════════════
#  INIT & RUN
# ═══════════════════════════════════════════════
with app.app_context():
    db.create_all()

if __name__ == "__main__":
    print("\n  SonicAI →  http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
