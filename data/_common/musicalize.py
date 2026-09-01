#!/usr/bin/env python3
"""
Speech-to-song musicalization.

Implements the perceptual transform behind the speech-to-song illusion
(Deutsch et al.): a spoken phrase is nudged toward a sung percept by
(1) flattening each syllable's F0 into a stable plateau,
(2) snapping those plateaus onto the degrees of a musical scale, and
(3) regularizing syllable onsets onto an isochronous grid.

Everything is driven by a single `strength` in [0, 1] so a stimulus set can
sweep the speech->song continuum:
    strength = 0.0  -> audio is returned untouched (raw speech)
    strength = 1.0  -> full flattening, scale snapping and tempo regularization

Analysis/synthesis goes through WORLD (pyworld), which modifies F0 while
leaving the spectral envelope alone, so formants -- and therefore the speaker's
identity and intelligibility -- survive the transform.
"""

import numpy as np

try:
    import pyworld as pw
    PYWORLD_AVAILABLE = True
except ImportError:
    PYWORLD_AVAILABLE = False

FRAME_PERIOD_MS = 5.0

SCALES = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "pentatonic": (0, 2, 4, 7, 9),
    "chromatic": tuple(range(12)),
}

# A syllable nucleus shorter than this is treated as a transient, not a note.
MIN_NUCLEUS_S = 0.055
# How deep an energy dip must be, relative to the peaks flanking it, to count as
# a syllable boundary. Lower is stricter and splits less.
DIP_RATIO = 0.45
# Ceiling on how far any single syllable may be retuned, to avoid artifacts.
MAX_SHIFT_CENTS = 250.0


# ------------------------------------------------------------------
# F0 analysis
# ------------------------------------------------------------------

def _analyze(audio: np.ndarray, fs: int):
    """WORLD analysis -> (f0, time_axis, spectrogram, aperiodicity)."""
    x = np.asarray(audio, dtype=np.float64)
    f0, t = pw.harvest(x, fs, f0_floor=70.0, f0_ceil=500.0,
                       frame_period=FRAME_PERIOD_MS)
    f0 = pw.stonemask(x, f0, t, fs)
    sp = pw.cheaptrick(x, f0, t, fs)
    ap = pw.d4c(x, f0, t, fs)
    return f0, t, sp, ap


def _voiced_runs(f0: np.ndarray) -> list:
    """Contiguous [start, end) index ranges where F0 is defined."""
    voiced = f0 > 0
    runs, start = [], None
    for i, v in enumerate(voiced):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(voiced)))
    return runs


def _split_into_nuclei(f0: np.ndarray, energy: np.ndarray) -> list:
    """Split voiced runs into per-syllable nuclei.

    Syllables inside one voiced run are separated by energy dips (the
    intervocalic consonant), so we cut a run at local energy minima that sit
    clearly below the surrounding peaks.
    """
    min_frames = max(2, int(MIN_NUCLEUS_S * 1000.0 / FRAME_PERIOD_MS))
    nuclei = []

    for s, e in _voiced_runs(f0):
        if e - s < min_frames:
            continue
        seg = energy[s:e]
        if e - s < 2 * min_frames:
            nuclei.append((s, e))
            continue

        # Candidate cuts: interior local minima that are a real dip.
        cuts = []
        for i in range(min_frames, len(seg) - min_frames):
            if seg[i] <= seg[i - 1] and seg[i] <= seg[i + 1]:
                left = seg[max(0, i - min_frames):i].max()
                right = seg[i + 1:i + 1 + min_frames].max()
                if seg[i] < DIP_RATIO * min(left, right):
                    if not cuts or i - cuts[-1] >= min_frames:
                        cuts.append(i)

        prev = 0
        for c in cuts + [len(seg)]:
            if c - prev >= min_frames:
                nuclei.append((s + prev, s + c))
                prev = c
        if prev < len(seg) and nuclei and nuclei[-1][0] >= s:
            # Absorb a too-short tail into the preceding nucleus.
            nuclei[-1] = (nuclei[-1][0], e)

    return nuclei


def _frame_energy(audio: np.ndarray, fs: int, n_frames: int) -> np.ndarray:
    """RMS energy sampled on the WORLD frame grid."""
    hop = fs * FRAME_PERIOD_MS / 1000.0
    win = int(hop * 4)
    energy = np.zeros(n_frames)
    for i in range(n_frames):
        c = int(i * hop)
        a, b = max(0, c - win // 2), min(len(audio), c + win // 2)
        if b > a:
            energy[i] = np.sqrt(np.mean(audio[a:b] ** 2))
    return energy


# ------------------------------------------------------------------
# Scale fitting
# ------------------------------------------------------------------

def _fit_scale_offset(semitones: np.ndarray, scale: tuple) -> float:
    """Find the key offset (in semitones) that best explains the syllable pitches.

    Searches offsets on a 10-cent grid and returns the one minimising total
    distance from each syllable pitch to its nearest scale degree.
    """
    best_off, best_cost = 0.0, np.inf
    degrees = np.array(scale, dtype=float)
    for off in np.arange(0.0, 12.0, 0.1):
        rel = (semitones - off) % 12.0
        # circular distance to nearest degree
        d = np.abs(rel[:, None] - degrees[None, :])
        d = np.minimum(d, 12.0 - d)
        cost = d.min(axis=1).sum()
        if cost < best_cost:
            best_cost, best_off = cost, off
    return best_off


def _snap(semitone: float, offset: float, scale: tuple) -> float:
    """Snap one pitch to the nearest degree of the fitted scale."""
    rel = semitone - offset
    octave = np.floor(rel / 12.0)
    within = rel - 12.0 * octave
    degrees = np.array(scale, dtype=float)
    d = np.abs(within - degrees)
    # allow wrapping to the octave above
    best = degrees[np.argmin(d)]
    if abs(within - 12.0) < np.min(d):
        best = 12.0
    return offset + 12.0 * octave + best


# ------------------------------------------------------------------
# F0 contour construction
# ------------------------------------------------------------------

def _build_target_f0(f0: np.ndarray, nuclei: list, scale_name: str,
                     glide_ms: float = 45.0) -> np.ndarray:
    """Piecewise-constant, scale-snapped F0 target with short portamento."""
    target = f0.copy()
    if not nuclei:
        return target

    ref = np.median(f0[f0 > 0])
    scale = SCALES.get(scale_name, SCALES["major"])

    # Median pitch of each nucleus, in semitones relative to the phrase median.
    med_semi = np.array([
        12.0 * np.log2(np.median(f0[a:b][f0[a:b] > 0]) / ref)
        for a, b in nuclei
    ])
    offset = _fit_scale_offset(med_semi, scale)

    for (a, b), m in zip(nuclei, med_semi):
        snapped = _snap(m, offset, scale)
        # Never retune a syllable further than MAX_SHIFT_CENTS.
        shift = np.clip((snapped - m) * 100.0, -MAX_SHIFT_CENTS, MAX_SHIFT_CENTS)
        note_hz = ref * 2.0 ** ((m + shift / 100.0) / 12.0)
        target[a:b] = note_hz

    # Smooth note-to-note steps into a short glide, voiced frames only.
    win = max(1, int(glide_ms / FRAME_PERIOD_MS))
    if win > 1:
        voiced = target > 0
        lg = np.zeros_like(target)
        lg[voiced] = np.log(target[voiced])
        kernel = np.ones(win) / win
        num = np.convolve(lg, kernel, mode="same")
        den = np.convolve(voiced.astype(float), kernel, mode="same")
        smoothed = np.zeros_like(target)
        ok = den > 1e-9
        smoothed[ok] = np.exp(num[ok] / den[ok])
        target = np.where(voiced, smoothed, 0.0)

    return target


def _add_vibrato(f0: np.ndarray, nuclei: list, rate_hz: float,
                 depth_cents: float, strength: float) -> np.ndarray:
    """Delayed vibrato within each sustained note, as in sung tone."""
    out = f0.copy()
    dt = FRAME_PERIOD_MS / 1000.0
    for a, b in nuclei:
        n = b - a
        if n < int(0.12 / dt):        # too short to carry vibrato
            continue
        t = np.arange(n) * dt
        # ramp vibrato in over the first 40% of the note
        ramp = np.clip(t / (0.4 * n * dt + 1e-9), 0.0, 1.0)
        cents = depth_cents * strength * ramp * np.sin(2 * np.pi * rate_hz * t)
        out[a:b] = out[a:b] * 2.0 ** (cents / 1200.0)
    return out


# ------------------------------------------------------------------
# Rhythm
# ------------------------------------------------------------------

def _rhythm_warp_map(n_frames: int, nuclei: list, strength: float):
    """Frame index map that moves syllable onsets toward an isochronous grid.

    Returns (src_index_per_output_frame, beat_seconds), or (None, beat) when
    there is nothing to regularize. Warping is done on the WORLD parameter
    frames rather than on the waveform, so it changes timing without touching
    pitch or formants.
    """
    dt = FRAME_PERIOD_MS / 1000.0
    if len(nuclei) < 3 or strength <= 0:
        return None, None

    onsets = np.array([a for a, _ in nuclei], dtype=float)
    beat = float(np.median(np.diff(onsets)))
    if beat < 2.0:                       # fewer than 2 frames per beat
        return None, None

    grid = onsets[0] + np.round((onsets - onsets[0]) / beat) * beat
    for i in range(1, len(grid)):        # keep onsets strictly ordered
        if grid[i] <= grid[i - 1]:
            grid[i] = grid[i - 1] + beat
    targets = onsets + strength * (grid - onsets)

    tail = n_frames - onsets[-1]
    src_knots = np.concatenate(([0.0], onsets, [float(n_frames)]))
    dst_knots = np.concatenate(([0.0], targets, [targets[-1] + tail]))

    out_n = int(round(dst_knots[-1]))
    if out_n < 2:
        return None, None
    src_idx = np.interp(np.arange(out_n), dst_knots, src_knots)
    return src_idx, beat * dt


def _apply_warp(f0: np.ndarray, sp: np.ndarray, ap: np.ndarray,
                src_idx: np.ndarray):
    """Resample WORLD parameter streams onto a warped frame axis."""
    idx = np.clip(np.round(src_idx).astype(int), 0, len(f0) - 1)
    return f0[idx], np.ascontiguousarray(sp[idx]), np.ascontiguousarray(ap[idx])


# ------------------------------------------------------------------
# Public entry point
# ------------------------------------------------------------------

def musicalize(audio: np.ndarray, fs: int, strength: float = 1.0,
               scale: str = "major", add_vibrato: bool = True,
               vibrato_rate_hz: float = 5.5, vibrato_depth_cents: float = 30.0,
               tempo_regularize: bool = True, return_info: bool = False):
    """Move a spoken phrase along the speech->song continuum.

    Args:
        audio: mono waveform.
        fs: sample rate.
        strength: 0 returns `audio` unchanged; 1 applies the full transform.
        scale: scale to snap syllable pitches onto (see SCALES).
        add_vibrato: add delayed vibrato to sustained syllables.
        tempo_regularize: warp syllable onsets toward an isochronous grid.
        return_info: also return a dict describing the analysis (syllable
            count, estimated beat in seconds), which the caller needs to
            choose a gap that keeps the repetition loop isochronous.

    Returns:
        The transformed waveform, peak-matched to the input, or
        `(waveform, info)` when `return_info` is set. The input is returned
        unchanged if WORLD is unavailable or the phrase carries too little
        voiced material to analyze.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    info = {"n_syllables": 0, "beat_s": None, "applied": False}

    def _out(y):
        return (y, info) if return_info else y

    if len(audio) < fs // 20 or not PYWORLD_AVAILABLE:
        return _out(audio)

    peak_in = float(np.max(np.abs(audio))) if len(audio) else 0.0
    x = np.asarray(audio, dtype=np.float64)

    try:
        f0, _, sp, ap = _analyze(x, fs)
    except Exception:
        return _out(audio)
    if np.count_nonzero(f0) < 10:
        return _out(audio)

    energy = _frame_energy(x, fs, len(f0))
    nuclei = _split_into_nuclei(f0, energy)
    info["n_syllables"] = len(nuclei)
    if not nuclei:
        return _out(audio)

    # Report the natural syllable rate even when no transform is applied, so
    # the caller can still align the repetition loop to it.
    iois = np.diff([a for a, _ in nuclei])
    if len(iois):
        info["beat_s"] = float(np.median(iois)) * FRAME_PERIOD_MS / 1000.0
    if strength <= 0.0:
        return _out(audio)

    # 1. flatten each syllable to a plateau and snap it onto the scale
    target = _build_target_f0(f0, nuclei, scale)
    voiced = (f0 > 0) & (target > 0)
    f0_new = f0.copy()
    f0_new[voiced] = np.exp(
        (1.0 - strength) * np.log(f0[voiced]) + strength * np.log(target[voiced])
    )

    # 2. sung-voice vibrato
    if add_vibrato:
        f0_new = _add_vibrato(f0_new, nuclei, vibrato_rate_hz,
                              vibrato_depth_cents, strength)

    # 3. isochronous syllable onsets, warped on the parameter frames so that
    #    timing changes without disturbing pitch or formants
    if tempo_regularize:
        src_idx, beat_s = _rhythm_warp_map(len(f0_new), nuclei, strength)
        if src_idx is not None:
            f0_new, sp, ap = _apply_warp(f0_new, sp, ap, src_idx)
            info["beat_s"] = beat_s

    # 4. formant-preserving resynthesis
    try:
        y = pw.synthesize(np.ascontiguousarray(f0_new, dtype=np.float64),
                          sp, ap, fs, frame_period=FRAME_PERIOD_MS)
    except Exception:
        return _out(audio)

    peak_out = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak_out > 0 and peak_in > 0:
        y = y * (peak_in / peak_out)
    info["applied"] = True
    return _out(y.astype(np.float32))
