"""
make_synthetic_wesad.py
=======================
Generate synthetic per-subject pickles that match the **exact WESAD schema**
(`signal/wrist/{BVP,EDA,TEMP,ACC}`, 700 Hz `label`, `subject`) and the exact
Empatica E4 sampling rates. The whole pipeline (loader -> features -> models)
runs on these files with zero code changes, and runs on the *real* WESAD
release the same way — just drop S2/S2.pkl ... into data/WESAD/ and rerun.

Why this exists
---------------
The real WESAD download (~2 GB) is now served only through a JavaScript-gated
university ownCloud share that cannot be fetched non-interactively in a
sandbox. Rather than ship results scraped from nowhere, we generate data whose
*structure* (schema, rates, label protocol) is identical and whose *statistics*
encode the established physiology of acute stress, so the modelling code is
genuinely exercised and the feature-importance story is faithful.

This is clearly synthetic and must NOT be reported as real WESAD findings — see
README. It exists to prove the pipeline runs and behaves sensibly.

The injected signal structure (per 60 s window, on average):
  state        HR     HRV(RMSSD)   EDA SCL   SCR rate   skin temp
  baseline     ~75     high         low       low        stable
  stress       ~90     low          high      high       falling
  amusement    ~82     mid          mid       mid        stable (more motion)
  meditation   ~68     high         low       low        stable/rising
"""
from __future__ import annotations
import argparse
import pickle
from pathlib import Path

import numpy as np

from . import config as C

# Condition "physiology" knobs.
#   hr        : mean heart rate (bpm)
#   ibi_std   : broadband beat-to-beat noise (s) -> drives RMSSD/SDNN magnitude
#   lf_amp    : amplitude of a ~0.10 Hz Mayer-wave IBI oscillation (sympathetic, LF band)
#   hf_amp    : amplitude of a ~0.25 Hz respiratory-sinus-arrhythmia oscillation (vagal, HF band)
#   scl       : tonic skin-conductance level (microsiemens)
#   scr_rate  : phasic SCR events per minute
#   temp      : baseline wrist skin temperature (degC)
#   temp_slope: within-condition temperature drift (degC/s)
#   motion    : accelerometer movement-burst intensity
# Stress: high LF + low HF -> high LF/HF and low RMSSD.  Meditation: opposite.
PROFILE = {
    1: dict(hr=75, ibi_std=0.045, lf_amp=0.020, hf_amp=0.040, scl=2.0, scr_rate=2.0,  temp=33.0, temp_slope=+0.0002, motion=0.05),  # baseline
    2: dict(hr=92, ibi_std=0.020, lf_amp=0.045, hf_amp=0.010, scl=6.5, scr_rate=10.0, temp=32.2, temp_slope=-0.0040, motion=0.08),  # stress
    3: dict(hr=83, ibi_std=0.035, lf_amp=0.035, hf_amp=0.025, scl=3.5, scr_rate=6.0,  temp=33.0, temp_slope=+0.0000, motion=0.18),  # amusement
    4: dict(hr=67, ibi_std=0.050, lf_amp=0.012, hf_amp=0.055, scl=1.6, scr_rate=1.5,  temp=33.3, temp_slope=+0.0010, motion=0.03),  # meditation
}
# Real WESAD-ish per-condition durations (seconds). Shorter than the real
# protocol to keep synthetic files small, but long enough for many 60 s windows.
PROTOCOL = [(1, 360), (0, 20), (2, 300), (0, 20), (3, 200), (0, 20), (4, 280)]


def _ppg_template(fs: int) -> np.ndarray:
    """A single normalised PPG (BVP) pulse: steep systolic up-stroke + dicrotic notch."""
    t = np.linspace(0, 1, fs, endpoint=False)
    systolic = np.exp(-((t - 0.20) ** 2) / (2 * 0.045 ** 2))
    dicrotic = 0.35 * np.exp(-((t - 0.45) ** 2) / (2 * 0.060 ** 2))
    pulse = systolic + dicrotic
    return pulse / pulse.max()


def _make_bvp(durations, states, fs, rng, hr_bias, hrv_scale, weak):
    """Build a continuous PPG signal by laying pulses at HRV-modulated beat times."""
    tmpl = _ppg_template(fs)
    beats = []
    t = 0.0
    for dur, st in zip(durations, states):
        if st == 0:                                  # transient: interpolate-ish calm beats
            p = PROFILE[1]
        else:
            p = PROFILE[st]
        mean_ibi = 60.0 / (p["hr"] + hr_bias)
        # weak-responder subjects show a blunted HR rise to stress
        if weak and st == 2:
            mean_ibi = 60.0 / (p["hr"] + hr_bias - 10)
        ibi_std = p["ibi_std"] * hrv_scale
        lf_amp  = p["lf_amp"] * hrv_scale
        hf_amp  = p["hf_amp"] * hrv_scale
        if weak and st == 2:                         # blunted autonomic shift too
            lf_amp *= 0.6
        t_end = t + dur
        while t < t_end:
            beats.append(t)
            # IBI modulated by a Mayer wave (LF ~0.1 Hz) and RSA (HF ~0.25 Hz)
            # plus broadband noise -> a tachogram with realistic spectral content.
            ibi = (mean_ibi
                   + lf_amp * np.sin(2 * np.pi * 0.10 * t)
                   + hf_amp * np.sin(2 * np.pi * 0.25 * t)
                   + rng.normal(0, ibi_std))
            ibi = max(0.34, ibi)
            t += ibi
    total = sum(durations)
    n = int(total * fs)
    sig = np.zeros(n)
    w = len(tmpl)
    for bt in beats:
        i = int(bt * fs)
        if i + w <= n:
            sig[i:i + w] += tmpl
    sig += 0.05 * np.sin(2 * np.pi * 0.25 * np.arange(n) / fs)   # baseline wander
    sig += rng.normal(0, 0.04, n)                                 # sensor noise
    return sig.astype(np.float32)


def _make_eda(durations, states, fs, rng, scl_bias, resp_scale, weak):
    n = int(sum(durations) * fs)
    sig = np.zeros(n)
    pos = 0
    for dur, st in zip(durations, states):
        seg_n = int(dur * fs)
        p = PROFILE[st if st in PROFILE else 1]
        scl = p["scl"] + scl_bias
        scr_rate = p["scr_rate"] * resp_scale
        if weak and st == 2:
            scl *= 0.6
            scr_rate *= 0.4
        seg = np.full(seg_n, scl, dtype=float)
        # phasic SCRs: exponential rise (~1 s) / decay (~4 s)
        n_scr = rng.poisson(scr_rate * dur / 60.0)
        for _ in range(n_scr):
            onset = rng.integers(0, max(seg_n - 1, 1))
            amp = rng.uniform(0.1, 0.8)
            tt = np.arange(seg_n - onset) / fs
            scr = amp * (np.exp(-tt / 4.0) - np.exp(-tt / 1.0))
            scr = np.clip(scr, 0, None)
            seg[onset:] += scr
        sig[pos:pos + seg_n] = seg
        pos += seg_n
    sig += rng.normal(0, 0.008, n)   # realistic, low E4 EDA noise
    return np.clip(sig, 0, None).astype(np.float32)


def _make_temp(durations, states, fs, rng, temp_bias):
    n = int(sum(durations) * fs)
    sig = np.zeros(n)
    pos = 0
    last = None
    for dur, st in zip(durations, states):
        seg_n = int(dur * fs)
        p = PROFILE[st if st in PROFILE else 1]
        base = p["temp"] + temp_bias
        tt = np.arange(seg_n) / fs
        seg = base + p["temp_slope"] * tt            # clean linear within-condition trend
        if last is not None:                         # ~10 s smooth transition from previous
            k = min(seg_n, fs * 10)
            ramp = np.linspace(0, 1, k)
            seg[:k] = (1 - ramp) * last + ramp * seg[:k]
        sig[pos:pos + seg_n] = seg
        last = seg[-1]
        pos += seg_n
    sig += rng.normal(0, 0.03, n)
    return sig.astype(np.float32)


def _make_acc(durations, states, fs, rng):
    n = int(sum(durations) * fs)
    acc = rng.normal(0, 0.02, (n, 3))
    acc[:, 2] += 1.0                                  # gravity on z (~1 g)
    pos = 0
    for dur, st in zip(durations, states):
        seg_n = int(dur * fs)
        motion = PROFILE[st if st in PROFILE else 1]["motion"]
        n_bursts = rng.poisson(motion * dur)          # movement events
        for _ in range(n_bursts):
            o = pos + rng.integers(0, max(seg_n - fs, 1))
            L = rng.integers(fs // 2, fs * 2)
            acc[o:o + L] += rng.normal(0, motion, (min(L, n - o), 3))
        pos += seg_n
    return acc.astype(np.float32)


def _make_labels(durations, states, fs):
    parts = [np.full(int(d * fs), s, dtype=int) for d, s in zip(durations, states)]
    return np.concatenate(parts)


def _inject_artifacts(wrist, rng):
    """Add realistic E4 failures: an EDA contact-loss dropout and a BVP flatline."""
    eda = wrist["EDA"]
    s = rng.integers(0, max(len(eda) - 4 * 30, 1))
    eda[s:s + 4 * 20] = 0.0                            # 20 s electrode dropout (4 Hz)
    bvp = wrist["BVP"]
    s2 = rng.integers(0, max(len(bvp) - 64 * 30, 1))
    bvp[s2:s2 + 64 * 10] = bvp[s2]                      # 10 s flatline (disconnect)
    return wrist


def generate_subject(subject: str, seed: int, weak: bool = False,
                     artifacts: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    states    = [s for s, _ in PROTOCOL]
    durations = [d for _, d in PROTOCOL]

    # per-subject biases => non-trivial LOSO (some subjects easier than others)
    hr_bias    = rng.normal(0, 4)
    hrv_scale  = rng.uniform(0.8, 1.25)
    scl_bias   = rng.normal(0, 0.6)
    resp_scale = rng.uniform(0.7, 1.3)
    temp_bias  = rng.normal(0, 0.4)

    wrist = {
        "BVP":  _make_bvp(durations, states, C.FS_WRIST["BVP"], rng, hr_bias, hrv_scale, weak).reshape(-1, 1),
        "EDA":  _make_eda(durations, states, C.FS_WRIST["EDA"], rng, scl_bias, resp_scale, weak).reshape(-1, 1),
        "TEMP": _make_temp(durations, states, C.FS_WRIST["TEMP"], rng, temp_bias).reshape(-1, 1),
        "ACC":  _make_acc(durations, states, C.FS_WRIST["ACC"], rng),
    }
    if artifacts:
        wrist = _inject_artifacts({k: v.copy() for k, v in wrist.items()}, rng)

    # minimal but schema-faithful chest dict at 700 Hz (UNUSED by the wrist-first
    # pipeline; present only so the file structure matches the real release).
    n_chest = int(sum(durations) * C.FS_CHEST)
    chest = {
        "ECG":  rng.normal(0, 0.1, (n_chest, 1)).astype(np.float32),
        "Resp": rng.normal(0, 0.1, (n_chest, 1)).astype(np.float32),
        "ACC":  rng.normal(0, 0.02, (n_chest, 3)).astype(np.float32),
    }
    label = _make_labels(durations, states, C.FS_LABEL)
    return {"subject": subject, "signal": {"chest": chest, "wrist": wrist}, "label": label}


def main():
    ap = argparse.ArgumentParser(description="Generate synthetic WESAD-schema pickles.")
    ap.add_argument("--subjects", type=int, default=6, help="number of subjects (>=3)")
    ap.add_argument("--out", type=Path, default=C.DATA_DIR)
    args = ap.parse_args()

    n = max(3, args.subjects)
    subjects = C.ALL_SUBJECTS[:n]
    args.out.mkdir(parents=True, exist_ok=True)
    for i, subj in enumerate(subjects):
        weak = (i == n - 1)            # last subject is a blunted/atypical responder
        artifacts = (i == 1)           # one subject carries sensor artefacts
        data = generate_subject(subj, seed=C.RANDOM_STATE + i, weak=weak, artifacts=artifacts)
        d = args.out / subj
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"{subj}.pkl", "wb") as fh:
            pickle.dump(data, fh, protocol=4)
        flags = (" [weak responder]" if weak else "") + (" [+artefacts]" if artifacts else "")
        print(f"  wrote {subj}.pkl  dur={len(data['label'])//C.FS_LABEL}s{flags}")
    print(f"Done: {n} subjects in {args.out}")


if __name__ == "__main__":
    main()
