"""Audio analysis: decode, onset envelopes, constant-tempo BPM + beat phase,
downbeat, per-cell rhythm features and section intensity."""
import os
import subprocess
import tempfile

import numpy as np

SR = 22050
HOP = 256
FPS = SR / HOP
PHASE_LAG = 0.002     # seconds the spectral-flux peak trails the true attack (calibrated on the corpus)


def load_audio(path, sr=SR):
    """Mono float32 at `sr`. soundfile handles wav/flac/ogg/mp3; anything else goes through ffmpeg."""
    import soundfile as sf
    from scipy.signal import resample_poly
    try:
        y, r = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        import imageio_ffmpeg
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        try:
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", path, "-ac", "1", "-ar", str(sr), tmp],
                           check=True, capture_output=True)
            y, r = sf.read(tmp, dtype="float32", always_2d=True)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    y = y.mean(axis=1)
    if r != sr:
        from math import gcd
        g = gcd(int(r), sr)
        y = resample_poly(y, sr // g, int(r) // g).astype(np.float32)
    return y


def spectral(y):
    """Log-mel spectrogram and onset envelopes (full band, low, mid, high)."""
    import librosa
    S = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=HOP, n_mels=80, fmin=30, fmax=10000)
    L = np.log1p(10.0 * S)
    flux = np.maximum(0.0, np.diff(L, axis=1, prepend=L[:, :1]))
    env = flux.sum(0)
    bands = {"low": flux[:10].sum(0), "mid": flux[10:45].sum(0), "high": flux[45:].sum(0)}
    return L, env, bands


def _norm(env):
    """Remove the slow loudness trend so quiet and loud sections count alike."""
    from scipy.ndimage import uniform_filter1d
    w = int(FPS * 2.0)
    env = np.asarray(env, dtype=np.float64)
    e = env - uniform_filter1d(env, w)
    e = np.maximum(e, 0)
    scale = np.sqrt(np.maximum(uniform_filter1d(e * e, int(FPS * 8.0)), 0.0)) + 1e-6 + 0.1 * e.std()
    return e / scale


def _bpm_prior(bpm):
    # maimai 13+ songs centre around 170 BPM; broad log-normal
    return np.exp(-0.5 * (np.log2(bpm / 165.0) / 0.42) ** 2)


def estimate_tempo(env, lo=70.0, hi=260.0):
    """Constant-tempo fit. Returns (bpm, candidates[(bpm, score)])."""
    e = _norm(env)
    n = 1 << 21
    X = np.abs(np.fft.rfft(e, n=n))
    df = FPS / n                                  # Hz per bin

    def mag(bpm_arr, h):
        idx = np.asarray(bpm_arr) * h / 60.0 / df
        i0 = np.clip(idx.astype(int), 0, len(X) - 2)
        fr = idx - i0
        return X[i0] * (1 - fr) + X[i0 + 1] * fr

    grid = np.arange(lo, hi, 0.02)
    sc = mag(grid, 1) + mag(grid, 2) + 0.8 * mag(grid, 4)
    scp = sc * (0.35 + _bpm_prior(grid))
    # local maxima, best few
    pk = np.where((scp[1:-1] > scp[:-2]) & (scp[1:-1] >= scp[2:]))[0] + 1
    pk = pk[np.argsort(-scp[pk])][:6]
    cands = []
    for p in pk:
        b = grid[p]
        fine = np.arange(b - 0.4, b + 0.4, 0.001)
        fs = 0.5 * mag(fine, 1) + mag(fine, 2) + 1.5 * mag(fine, 4) + 1.5 * mag(fine, 8)
        bf = float(fine[np.argmax(fs)])
        # most songs sit on an integer (sometimes .5) BPM: snap when the fit barely changes
        for step in (1.0, 0.5):
            r = round(bf / step) * step
            if abs(r - bf) < 0.06:
                rs = 0.5 * mag([r], 1)[0] + mag([r], 2)[0] + 1.5 * mag([r], 4)[0] + 1.5 * mag([r], 8)[0]
                if rs >= 0.9 * fs.max():
                    bf = float(r)
                    break
        cands.append((bf, float(scp[p])))
    return cands[0][0], cands


def half_phase(env, bpm):
    """Time (s) of an 8th-note pulse, in [0, half a beat): fine timing only."""
    T2 = 30.0 / bpm
    nb = 96
    t = np.arange(len(env)) / FPS
    i0 = ((t % T2) / T2 * nb).astype(int) % nb
    e = _norm(env)
    p = np.bincount(i0, weights=e, minlength=nb) / np.maximum(1, np.bincount(i0, minlength=nb))
    k = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
    p = np.convolve(np.concatenate([p[-4:], p, p[:4]]), k / k.sum(), mode="valid")
    b = int(np.argmax(p))
    a, c0, c = p[(b - 1) % nb], p[b], p[(b + 1) % nb]
    den = a - 2 * c0 + c
    d = 0.5 * (a - c) / den if den != 0 else 0.0
    return ((b + 0.5 + d) / nb * T2 - PHASE_LAG) % T2


def bar_profile(env, bands, bpm, ph):
    """(4 bands, 8 half-beats) mean onset energy at each half-beat of a 4-beat cycle starting at `ph`."""
    T2 = 30.0 / bpm
    out = []
    n = int((len(env) / FPS - ph - 0.1) / T2)
    idx = np.clip(np.round((ph + PHASE_LAG + np.arange(n) * T2) * FPS).astype(int), 1, len(env) - 2)
    for e in (env, bands["low"], bands["mid"], bands["high"]):
        e = _norm(e)
        v = np.maximum(np.maximum(e[idx - 1], e[idx]), e[idx + 1])
        prof = np.array([v[j::8].mean() for j in range(8)])
        out.append((prof - prof.mean()) / (prof.std() + 1e-9))
    return np.array(out)


_phase_w = []


def bar_offset(env, bands, bpm):
    """Audio time of a bar line (first one at or after 0)."""
    import json
    T2 = 30.0 / bpm
    ph = half_phase(env, bpm)
    E = bar_profile(env, bands, bpm, ph)
    if not _phase_w:
        from . import corpus
        p = corpus.find("phase_model.json")
        _phase_w.append(np.array(json.load(open(p))["w"]) if os.path.exists(p) else None)
    w = _phase_w[0]
    if w is None:      # untrained fallback: kick drum on the beat
        k = int(np.argmax([E[1][(0 + j) % 8] + E[1][(4 + j) % 8] for j in range(8)]))
    else:
        k = int(np.argmax([np.roll(E, -j, axis=1).ravel() @ w for j in range(8)]))
    off = ph + k * T2
    return off - 8 * T2 * np.floor(off / (8 * T2))


def analyze(path, bpm=None, offset=None):
    """Full analysis. `offset` = audio time of beat 0 of bar 0 (may be given to skip detection)."""
    y = load_audio(path)
    L, env, bands = spectral(y)
    cands = []
    if bpm is None:
        bpm, cands = estimate_tempo(env)
    T = 60.0 / bpm
    if offset is None:
        offset = bar_offset(env, bands, bpm)
    return {"y": y, "L": L, "env": env, "bands": bands, "bpm": float(bpm), "offset": float(offset),
            "duration": len(y) / SR, "candidates": cands}


def grid_features(an, slots_per_beat=24):
    """Sample the onset envelope on the chart grid.

    Returns dict with
      A      : (n_cells, 48) onset salience per grid slot (2-beat cells)
      energy : (n_cells,) loudness in dB
      t0     : audio time of cell 0
    """
    from scipy.ndimage import maximum_filter1d
    bpm, off = an["bpm"], an["offset"]
    T = 60.0 / bpm
    env = _norm(an["env"])
    n_cells = int((an["duration"] - off) / (2 * T))
    slot_t = off + PHASE_LAG + np.arange(n_cells * 2 * slots_per_beat) * (T / slots_per_beat)
    # take the envelope maximum within +-half a slot (at least +-1 frame)
    half = max(1, int(round(T / slots_per_beat * FPS / 2)))
    em = maximum_filter1d(env, 2 * half + 1)
    idx = np.clip(np.round(slot_t * FPS).astype(int), 0, len(env) - 1)
    A = em[idx].reshape(n_cells, 2 * slots_per_beat)
    raw = env[idx].reshape(n_cells, 2 * slots_per_beat)
    rms = np.sqrt(np.maximum(1e-10, np.expm1(an["L"]).mean(0) / 10.0))
    cs = np.clip(np.round((off + np.arange(n_cells + 1) * 2 * T) * FPS).astype(int), 0, len(rms) - 1)
    energy = np.array([20 * np.log10(rms[a:max(b, a + 1)].mean() + 1e-6) for a, b in zip(cs[:-1], cs[1:])])
    flux = np.array([an["env"][a:max(b, a + 1)].mean() for a, b in zip(cs[:-1], cs[1:])])
    return {"A": A, "raw": raw, "energy": energy, "flux": flux, "t0": off, "n_cells": n_cells}
