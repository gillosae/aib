#!/usr/bin/env python3
"""
Risset Rhythm Illusion Data Generator

Generates audio data for Risset rhythm experiments based on parameters from meta/risset_rhythm_meta.py.
Creates audio files in data/risset_rhythm/{stimulus_id}/ directory structure.

The Risset rhythm illusion creates the perception of continuously accelerating or decelerating rhythm
through overlapping layers at different octave speeds, similar to the Shepard tone but for rhythm.

This implementation follows the MATLAB algorithm for generating Risset rhythms with:
- Noise-based percussion sounds (snare, hihat)
- Harmonic bass drum sounds
- ADSR envelopes for instrument shaping
- Exponential tempo interpolation
- Instrument morphing over time
"""

import os
import sys
import json
import numpy as np
import soundfile as sf
from pathlib import Path
import csv
from typing import Dict, Any, List, Tuple
import math
from scipy import signal
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from functools import partial

# Deterministic per-stimulus seeding: without it the noise carriers differ on
# every run, so the same meta row cannot be re-rendered identically.
sys.path.insert(0, str(Path(__file__).resolve().parent / "_common"))
try:
    from seeding import seed_stimulus
except ImportError:                                  # seeding is optional
    def seed_stimulus(stimulus_id):
        return None


# Numba JIT compilation for performance-critical functions
try:
    from numba import jit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    # Fallback decorator that does nothing
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
    prange = range


# ============================================================
# Numba-optimized functions (must be outside class)
# ============================================================

@jit(nopython=True, cache=True, fastmath=True)
def _varispeed_playback_numba(sample: np.ndarray, rate: np.ndarray,
                               volume: np.ndarray, output_len: int) -> np.ndarray:
    """
    Numba-optimized variable-speed sample playback with linear interpolation.
    10-100x faster than pure Python loop.
    """
    output = np.zeros(output_len, dtype=np.float32)
    sample_len = len(sample)
    sample_pos = 0.0

    for i in range(output_len):
        vol = volume[i]

        # Only process if audible (optimization)
        if vol > 0.005:
            # Linear interpolation for smooth playback
            idx = int(sample_pos) % sample_len
            frac = sample_pos - int(sample_pos)
            next_idx = (idx + 1) % sample_len

            sample_val = sample[idx] * (1.0 - frac) + sample[next_idx] * frac
            output[i] = vol * sample_val

        # Advance sample position by current playback rate
        sample_pos += rate[i]

        # Keep sample_pos within reasonable bounds (wrap when too large)
        if sample_pos >= sample_len:
            sample_pos = sample_pos % sample_len

    return output


@jit(nopython=True, cache=True, fastmath=True)
def _risset_integrator_loop_numba(N: int, sample: np.ndarray, pos: np.ndarray,
                                   num_layers: int, octave_range: float,
                                   hanning: np.ndarray, hanning_size: int) -> np.ndarray:
    """
    Numba-optimized inner loop for Risset rhythm integrator.
    """
    y = np.zeros(N, dtype=np.float32)
    sample_len = len(sample)

    for layer_idx in range(num_layers):
        offset = layer_idx / num_layers
        sample_pos = 0.0

        for i in range(N):
            posses = (pos[i] + offset) % 1.0

            # Playback rate multiplier
            rate = 2.0 ** ((posses - 0.5) * octave_range)

            # Amplitude from Hanning window
            hanning_idx = int(posses * (hanning_size - 1))
            amp = hanning[hanning_idx]

            if amp > 0.01:
                # Get sample value with linear interpolation
                idx = int(sample_pos) % sample_len
                frac = sample_pos - int(sample_pos)
                next_idx = (idx + 1) % sample_len

                sample_val = sample[idx] * (1.0 - frac) + sample[next_idx] * frac
                y[i] += amp * sample_val

            # Advance sample position by rate
            sample_pos += rate
            if sample_pos >= sample_len * 1000:
                sample_pos = sample_pos % sample_len

    return y


def _process_single_stimulus(task: dict) -> bool:
    """Process a single stimulus for multiprocessing.

    This function must be at module level for multiprocessing to work.
    """
    try:
        stimulus_id = task['stimulus_id']
        params = json.loads(task['params_json'])
        is_control = task['is_control']
        is_miniset = task['is_miniset']
        data_dir = task['data_dir']
        fs = task['fs']

        # Create generator instance for this worker
        generator = RissetRhythmGenerator(data_dir=data_dir, fs=fs)

        # Generate and save
        seed_stimulus(stimulus_id)
        audio_data = generator.generate_stimulus(params)
        generator.save_stimulus(stimulus_id, audio_data, params, is_control, is_miniset)

        return True
    except Exception as e:
        print(f"Error generating {task.get('stimulus_id', 'unknown')}: {e}")
        return False

# Repo root, resolved relative to this file so the code is machine-independent
REPO_ROOT = Path(__file__).resolve().parents[1]


class RissetRhythmGenerator:
    def __init__(self, data_dir: str = str(REPO_ROOT / "data" / "risset_rhythm"), fs: int = 48000):
        self.data_dir = Path(data_dir)
        self.fs = fs
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # MATLAB-style building blocks
        self._setup_harmonic_grid()
        
    def _setup_harmonic_grid(self):
        """Setup harmonic grid for bass drum sounds (following MATLAB code)."""
        nharms = 10
        freq = 100
        self.harmonic_grid = np.zeros((nharms, self.fs))
        harmonic_spectrum = np.logspace(10, 5, nharms)
        
        # Generate timeline for 1 second
        t = np.linspace(0, 1, self.fs)
        
        for i in range(nharms):
            self.harmonic_grid[i, :] = (1/np.sum(harmonic_spectrum) * 
                                      harmonic_spectrum[i] * 
                                      np.sin(2 * np.pi * freq * (i+1) * t))
        
        # Sum harmonics and normalize
        harmonic_sum = np.sum(self.harmonic_grid, axis=0)
        self.harmonic_grid = harmonic_sum * (1 / np.max(np.abs(harmonic_sum)))
        
    def noisewave(self, amplitude: float, length_samples: int) -> np.ndarray:
        """Generate noise wave (MATLAB: noisewave)."""
        return amplitude * np.random.rand(length_samples)
        
    def hihatwave(self, amplitude: float, length_samples: int, hihat_alpha: float = 0.9) -> np.ndarray:
        """Generate filtered noise for hihat (MATLAB: hihatwave)."""
        noise = np.random.rand(length_samples)
        # Apply simple high-pass filter
        b = [hihat_alpha, -hihat_alpha]
        a = [1, hihat_alpha]
        filtered = signal.lfilter(b, a, noise)
        return amplitude * filtered
        
    def harmwave(self, amplitude: float, length_samples: int) -> np.ndarray:
        """Generate harmonic wave for bass drum (MATLAB: harmwave)."""
        if length_samples > len(self.harmonic_grid):
            # Repeat the harmonic grid if needed
            repeats = int(np.ceil(length_samples / len(self.harmonic_grid)))
            extended_grid = np.tile(self.harmonic_grid, repeats)
            return amplitude * extended_grid[:length_samples]
        else:
            return amplitude * self.harmonic_grid[:length_samples]
            
    def params_adsr(self, adsr_params: List[float]) -> np.ndarray:
        """Generate improved ADSR envelope with smooth curves (MATLAB: paramsADSR)."""
        attack_time, decay_time, sustain_time, release_time, sustain_level = adsr_params
        
        attack_samples = int(self.fs * attack_time)
        decay_samples = int(self.fs * decay_time)
        sustain_samples = int(self.fs * sustain_time)
        release_samples = int(self.fs * release_time)
        
        # Generate envelope segments with smooth curves instead of linear
        if attack_samples > 0:
            # Exponential attack for more natural sound
            t_attack = np.linspace(0, 1, attack_samples)
            attack = 1 - np.exp(-4 * t_attack)  # Exponential rise
        else:
            attack = np.array([])
            
        if decay_samples > 0:
            # Exponential decay for more natural sound
            t_decay = np.linspace(0, 1, decay_samples)
            decay = sustain_level + (1 - sustain_level) * np.exp(-3 * t_decay)
        else:
            decay = np.array([])
            
        if sustain_samples > 0:
            sustain = np.full(sustain_samples, sustain_level)
        else:
            sustain = np.array([])
            
        if release_samples > 0:
            # Exponential release for smoother fade-out
            t_release = np.linspace(0, 1, release_samples)
            release = sustain_level * np.exp(-4 * t_release)
        else:
            release = np.array([])
        
        envelope = np.concatenate([attack, decay, sustain, release])
        
        # Apply gentle fade-in/out to prevent clicks
        if len(envelope) > 0:
            fade_samples = min(int(0.001 * self.fs), len(envelope) // 20)  # 1ms or 5% of duration
            if fade_samples > 0:
                fade_window = 0.5 * (1 - np.cos(np.pi * np.linspace(0, 1, fade_samples)))
                envelope[:fade_samples] *= fade_window
                envelope[-fade_samples:] *= fade_window[::-1]
        
        return envelope
        
    def percent_adsr(self, adsr1: List[float], adsr2: List[float], perc1: float) -> np.ndarray:
        """Interpolate between two ADSR profiles (MATLAB: percentADSR)."""
        adsr1_arr = np.array(adsr1)
        adsr2_arr = np.array(adsr2)
        interpolated = adsr1_arr - perc1 * (adsr1_arr - adsr2_arr)
        return self.params_adsr(interpolated.tolist())
        
    def generate_snare(self, volume: float, envelope: np.ndarray) -> np.ndarray:
        """Generate snare sound (MATLAB: generateSnare)."""
        noise = self.noisewave(volume * 0.1, len(envelope))
        return noise * envelope
        
    def generate_bass(self, volume: float, envelope: np.ndarray) -> np.ndarray:
        """Generate bass drum sound (MATLAB: generateBass)."""
        harmonic = self.harmwave(volume, len(envelope))
        return harmonic * envelope
        
    def generate_hihat(self, volume: float, envelope: np.ndarray, hihat_alpha: float = 0.9) -> np.ndarray:
        """Generate hihat sound (MATLAB: generateHihat)."""
        filtered_noise = self.hihatwave(volume * 0.2, len(envelope), hihat_alpha)
        return filtered_noise * envelope
        
    def generate_hybrid(self, levels: List[float], envelope: np.ndarray, hihat_alpha: float = 0.9) -> np.ndarray:
        """Generate hybrid sound combining bass, snare, and hihat (MATLAB: generateHybrid)."""
        bass_level, snare_level, hihat_level = levels
        
        bass_sound = self.generate_bass(bass_level, envelope)
        snare_sound = self.generate_snare(snare_level, envelope)
        hihat_sound = self.generate_hihat(hihat_level, envelope, hihat_alpha)
        
        return bass_sound + snare_sound + hihat_sound
        
    def make_beat_onsets(self, tempo1: float, tempo2: float, nbeats: int) -> np.ndarray:
        """Generate beat onsets with exponential tempo interpolation (MATLAB: makeBeatOnsets)."""
        # Exponential interpolation for uniform perceived tempo change
        tempo_ratios = np.power(tempo2/tempo1, np.arange(nbeats) / nbeats)
        tempos = tempo_ratios * tempo1
        intervals = 60.0 / tempos  # Convert BPM to seconds per beat
        
        # Cumulative sum to get onset times, with 0 at start
        onsets = np.concatenate([[0], np.cumsum(intervals)])
        return onsets
        
    def generate_matlab_risset_rhythm(self, T1: float = 200, nbeats: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate Risset rhythm following the MATLAB algorithm exactly."""
        
        # ADSR parameters from MATLAB
        adsr_bass = [0.01, 0.07, 0, 0.3, 0.05]
        adsr_snare = [0.001, 0.05, 0, 0.14, 0.3]
        adsr_openhihat = [0.05, 0.03, 0, 1, 0.2]
        adsr_closedhihat = [0.01, 0.03, 0, 0, 0]
        hihat_alpha = 0.9
        
        # Generate beat onsets (double tempo over the loop)
        beat_onsets = self.make_beat_onsets(T1, T1 * 2, nbeats)
        
        # Beat indices (16th note positions within measures)
        beat_indices = np.arange(1, len(beat_onsets)) % 16
        beat_indices[beat_indices == 0] = 16
        
        # Volume patterns (MATLAB volIndices)
        vol_indices = np.array([
            [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],  # bass
            [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],  # snare
            [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],  # hihat
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]   # dissipating hihat
        ])
        
        # Transition parameter (A to B)
        ab_trans = 1 - np.linspace(0, 1, len(beat_onsets) - 1)
        
        # Initialize timeline (4 tracks)
        timeline_length = int(self.fs * (1 + np.max(beat_onsets)))
        timeline = np.zeros((4, timeline_length))
        
        # Generate all percussion
        for i in range(len(beat_onsets) - 1):
            ab = ab_trans[i]
            indx = int(beat_indices[i] - 1)  # Convert to 0-based index
            
            # Create instrument envelopes
            incumbent_bass_env = self.params_adsr(adsr_bass)
            bass_env = self.percent_adsr(adsr_bass, adsr_snare, 1 - ab)
            snare_env = self.percent_adsr(adsr_snare, adsr_closedhihat, 1 - ab)
            hihat_env = self.params_adsr(adsr_closedhihat)
            
            # Generate instrument sounds
            incumbent_bass_sound = self.generate_bass(vol_indices[0, indx] * (1 - ab), incumbent_bass_env)
            bass2snare_sound = self.generate_hybrid([vol_indices[1, indx] * ab, vol_indices[1, indx] * (1 - ab), 0], bass_env, hihat_alpha)
            snare2hihat_sound = self.generate_hybrid([0, vol_indices[2, indx] * ab, vol_indices[2, indx] * (1 - ab)], snare_env, hihat_alpha)
            hihat2ghost_sound = self.generate_hihat(vol_indices[3, indx] * ab, hihat_env, hihat_alpha)
            
            # Find longest sound and pad with zeros
            sounds = [incumbent_bass_sound, bass2snare_sound, snare2hihat_sound, hihat2ghost_sound]
            max_len = max(len(sound) for sound in sounds)
            
            # Pad all sounds to same length
            for j, sound in enumerate(sounds):
                if len(sound) < max_len:
                    sounds[j] = np.concatenate([sound, np.zeros(max_len - len(sound))])
            
            # Add to timeline
            t1 = max(0, int(beat_onsets[i] * self.fs))
            t2 = min(timeline_length, t1 + max_len)
            actual_len = t2 - t1
            
            if actual_len > 0:
                timeline[0, t1:t2] += sounds[0][:actual_len]
                timeline[1, t1:t2] += sounds[1][:actual_len]
                timeline[2, t1:t2] += sounds[2][:actual_len]
                timeline[3, t1:t2] += sounds[3][:actual_len]
        
        # Trim timeline to intended loop length
        loop_end_sample = int(np.max(beat_onsets) * self.fs)
        timeline_trimmed = timeline[:, :loop_end_sample]
        
        # Generate output variants
        # FULLSEQ: full sequence of bass->snare->hihat->silence
        full_seq = timeline_trimmed.T.flatten()
        
        # RISSETRHYTHM: looped 4 times
        risset_rhythm = np.tile(np.sum(timeline_trimmed, axis=0), 4)
        
        # RISSETCANON: canon with 1/4 loop offset
        full_len = len(full_seq)
        risset_canon = np.zeros(full_len * 2)
        for i in range(4):
            start_idx = i * (full_len // 4)
            end_idx = start_idx + full_len
            if end_idx <= len(risset_canon):
                risset_canon[start_idx:end_idx] += full_seq
        
        return full_seq, risset_rhythm, risset_canon
        
    def generate_click_train(self, bpm: float, duration_s: float, 
                           gain_db: float = 0, stereo_pos: float = 0) -> np.ndarray:
        """Generate a click train at specified BPM."""
        n_samples = int(duration_s * self.fs)
        signal = np.zeros(n_samples)
        
        # Calculate click interval
        click_interval_s = 60.0 / bpm
        click_interval_samples = int(click_interval_s * self.fs)
        
        # Generate clicks with improved envelope
        click_duration_samples = int(0.002 * self.fs)  # 2ms click (longer for smoother sound)
        # Use raised cosine for smoother click envelope
        t_click = np.linspace(0, 1, click_duration_samples)
        click_envelope = 0.5 * (1 + np.cos(np.pi * t_click)) * np.exp(-3 * t_click)
        
        current_sample = 0
        while current_sample + click_duration_samples < n_samples:
            # Add click
            signal[current_sample:current_sample + click_duration_samples] += click_envelope
            current_sample += click_interval_samples
            
        # Apply gain
        gain_linear = 10**(gain_db / 20)
        signal *= gain_linear
        
        return signal
        
    def generate_accelerating_layer(self, base_bpm: float, k_percent: float,
                                  duration_s: float, gain_db: float = 0,
                                  drum_pattern: str = "kick") -> np.ndarray:
        """Generate a single accelerating layer with drum sounds."""
        n_samples = int(duration_s * self.fs)
        signal = np.zeros(n_samples)

        # Calculate acceleration parameters
        k = k_percent / 100  # Convert percentage to decimal

        # ADSR parameters for different drum sounds
        adsr_kick = [0.01, 0.07, 0, 0.3, 0.05]  # Bass drum
        adsr_snare = [0.001, 0.05, 0, 0.14, 0.3]  # Snare
        adsr_hihat = [0.01, 0.03, 0, 0, 0]  # Closed hihat

        # Pre-generate drum sounds once (optimization)
        kick_env = self.params_adsr(adsr_kick)
        snare_env = self.params_adsr(adsr_snare)
        hihat_env = self.params_adsr(adsr_hihat)

        cached_kick = self.generate_bass(1.0, kick_env)
        cached_snare = self.generate_snare(1.0, snare_env)
        cached_snare_soft = self.generate_snare(0.8, snare_env)
        cached_hihat = self.generate_hihat(1.0, hihat_env)
        cached_hihat_soft = self.generate_hihat(0.6, hihat_env)

        # Generate drum sounds with exponential acceleration per beat
        current_time = 0
        beat_count = 0

        # Pre-compute log(1+k) once
        log_1_plus_k = np.log(1 + k) if k != 0 else 0

        while current_time < duration_s:
            # Calculate current BPM based on beat count (not time)
            exponent = beat_count * log_1_plus_k
            exponent = np.clip(exponent, -10, 10)
            current_bpm = base_bpm * np.exp(exponent)
            current_bpm = np.clip(current_bpm, 10, 1000)

            # Select pre-generated drum sound based on pattern
            sample_pos = int(current_time * self.fs)

            if drum_pattern == "kick":
                drum_sound = cached_kick
            elif drum_pattern == "snare":
                drum_sound = cached_snare
            elif drum_pattern == "hihat":
                drum_sound = cached_hihat
            else:  # mixed pattern
                beat_in_measure = beat_count % 16
                if beat_in_measure in [0, 8]:
                    drum_sound = cached_kick
                elif beat_in_measure in [4, 12]:
                    drum_sound = cached_snare_soft
                else:
                    drum_sound = cached_hihat_soft
            
            # Add drum sound at current position
            if sample_pos + len(drum_sound) < n_samples:
                signal[sample_pos:sample_pos + len(drum_sound)] += drum_sound
            elif sample_pos < n_samples:
                # Partial overlap at end
                remaining_samples = n_samples - sample_pos
                signal[sample_pos:] += drum_sound[:remaining_samples]
                
            # Calculate next beat time
            current_interval_s = 60.0 / current_bpm
            current_time += current_interval_s
            beat_count += 1
            
        # Apply gain
        gain_linear = 10**(gain_db / 20)
        signal *= gain_linear
        
        return signal
        
    def generate_risset_rhythm(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate Risset rhythm using advanced integrator-based algorithm."""
        
        # The physical accel/decel CONTROLS must be a real tempo ramp, never a
        # Risset illusion. This check has to come before the algorithm dispatch:
        # the advanced (default) path ignores the physical flags entirely, so
        # these controls used to render as ordinary Risset rhythms.
        if params.get("is_physical_acceleration", False) or params.get("is_physical_deceleration", False):
            return self._generate_physical_tempo_change(params)

        # Check if we should use the advanced algorithm (default)
        use_advanced_algorithm = params.get("use_advanced_algorithm", True)
        
        if use_advanced_algorithm:
            # Use the new advanced integrator-based algorithm
            return self._generate_advanced_risset_rhythm(params)
        else:
            # Use legacy algorithms for backward compatibility
            k_percent = params.get("k_percent_per_beat", 0)
            use_matlab_algorithm = params.get("use_matlab_algorithm", False)
            
            if k_percent == 0 and use_matlab_algorithm:
                # Use MATLAB algorithm for constant tempo patterns
                base_bpm = params["base_bpm"]
                loop_bars = params.get("loop_bars", 8)
                nbeats = loop_bars * 16  # 16th notes per bar * 4 bars
                
                full_seq, risset_rhythm, risset_canon = self.generate_matlab_risset_rhythm(base_bpm, nbeats)
                
                output_variant = params.get("output_variant", "risset_rhythm")
                if output_variant == "full_seq":
                    return full_seq
                elif output_variant == "risset_canon":
                    return risset_canon
                else:
                    return risset_rhythm
            else:
                # Use legacy layer-based algorithm
                return self._generate_legacy_risset_rhythm(params)
            
    def _generate_legacy_risset_rhythm(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate Risset rhythm with multiple overlapping layers (legacy method)."""
        base_bpm = params["base_bpm"]
        k_percent = params["k_percent_per_beat"]
        layers = params["layers"]
        octave_span = params["octave_span"]
        duration_s = params["duration_s"]
        gain_per_oct_db = params["gain_per_oct_db"]
        crossfade_curve = params["crossfade_curve"]
        
        # Check for physical acceleration/deceleration controls
        is_physical_accel = params.get("is_physical_acceleration", False)
        is_physical_decel = params.get("is_physical_deceleration", False)
        
        if is_physical_accel or is_physical_decel:
            # Generate simple physical acceleration/deceleration
            return self._generate_physical_tempo_change(params)
            
        # Generate multiple layers at different octave speeds
        layer_signals = []
        
        # Define drum patterns for different layers
        drum_patterns = ["mixed", "kick", "snare", "hihat"]
        
        for layer_idx in range(layers):
            # Calculate layer parameters
            octave_offset = (layer_idx / (layers - 1) - 0.5) * octave_span
            layer_bpm = base_bpm * (2 ** octave_offset)
            layer_gain_db = gain_per_oct_db * abs(octave_offset)
            
            # Select drum pattern for this layer
            drum_pattern = drum_patterns[layer_idx % len(drum_patterns)]
            
            # Generate layer
            if k_percent == 0:
                # Constant tempo layer - use click train for now (could be enhanced with drums too)
                layer_signal = self.generate_click_train(layer_bpm, duration_s, layer_gain_db)
            else:
                # Accelerating layer with drum sounds
                layer_signal = self.generate_accelerating_layer(
                    layer_bpm, k_percent, duration_s, layer_gain_db, drum_pattern
                )
                
            layer_signals.append(layer_signal)
            
        # Mix layers with crossfading
        mixed_signal = self._mix_layers_with_crossfade(layer_signals, crossfade_curve)
        
        return mixed_signal
        
    def _generate_physical_tempo_change(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate physical tempo change for control conditions."""
        base_bpm = params["base_bpm"]
        duration_s = params["duration_s"]
        
        # The meta CSV supplies the tempo trajectory endpoint as "final_bpm";
        # "physical_bpm_end" is only an older alias. Reading the alias alone made
        # every control fall back to the +-5% default, which sits at the tempo JND
        # and left the physical-change controls indistinguishable from constant.
        endpoint = params.get("final_bpm", params.get("physical_bpm_end"))
        if params.get("is_physical_acceleration", False):
            final_bpm = endpoint if endpoint is not None else base_bpm * 1.05
        elif params.get("is_physical_deceleration", False):
            final_bpm = endpoint if endpoint is not None else base_bpm * 0.95
        else:
            final_bpm = base_bpm
            
        # Generate linearly changing tempo
        n_samples = int(duration_s * self.fs)
        signal = np.zeros(n_samples)
        
        current_time = 0
        click_duration_samples = int(0.002 * self.fs)  # 2ms for smoother sound
        # Improved click envelope with raised cosine
        t_click = np.linspace(0, 1, click_duration_samples)
        click_envelope = 0.5 * (1 + np.cos(np.pi * t_click)) * np.exp(-3 * t_click)
        
        while current_time < duration_s:
            # Linear interpolation of BPM
            progress = current_time / duration_s
            current_bpm = base_bpm + (final_bpm - base_bpm) * progress
            
            # Add click
            sample_pos = int(current_time * self.fs)
            if sample_pos + click_duration_samples < n_samples:
                signal[sample_pos:sample_pos + click_duration_samples] += click_envelope
                
            # Next click time
            current_interval_s = 60.0 / current_bpm
            current_time += current_interval_s
            
        return signal
        
    def _mix_layers_with_crossfade(self, layer_signals: List[np.ndarray], 
                                 crossfade_curve: str) -> np.ndarray:
        """Mix multiple layers with improved crossfading and dynamic weighting."""
        if not layer_signals:
            return np.array([])
            
        # Ensure all layers have the same length
        max_length = max(len(layer) for layer in layer_signals)
        padded_layers = []
        
        for layer in layer_signals:
            if len(layer) < max_length:
                padding = max_length - len(layer)
                padded_layer = np.concatenate([layer, np.zeros(padding)])
            else:
                padded_layer = layer[:max_length]
            padded_layers.append(padded_layer)
            
        # Apply fade-in/out to each layer for smoother transitions
        fade_samples = min(int(0.02 * self.fs), max_length // 10)  # 20ms or 10% of duration
        
        for i, layer in enumerate(padded_layers):
            if fade_samples > 0:
                # Use raised cosine (Hann window) for smoother fades
                fade_window = 0.5 * (1 - np.cos(np.pi * np.linspace(0, 1, fade_samples)))
                
                # Apply fade-in at beginning
                layer[:fade_samples] *= fade_window
                
                # Apply fade-out at end
                layer[-fade_samples:] *= fade_window[::-1]
                
                padded_layers[i] = layer
            
        # Mix layers with improved weighting
        mixed = np.zeros(max_length)
        
        if crossfade_curve == "equal_power":
            # Improved equal power mixing with normalization
            for layer in padded_layers:
                mixed += layer / math.sqrt(len(padded_layers))
        else:  # linear
            # Improved linear mixing with RMS normalization
            total_rms = 0
            layer_rms = []
            
            for layer in padded_layers:
                rms = np.sqrt(np.mean(layer**2))
                layer_rms.append(rms)
                total_rms += rms
                
            # Normalize by RMS for more consistent loudness
            if total_rms > 0:
                for i, layer in enumerate(padded_layers):
                    if layer_rms[i] > 0:
                        weight = layer_rms[i] / total_rms
                        mixed += layer * weight
            else:
                # Fallback to simple averaging
                for layer in padded_layers:
                    mixed += layer / len(padded_layers)
                
        return mixed
        
    def _generate_advanced_risset_rhythm(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate Risset rhythm using varispeed sample playback.

        Algorithm (based on Canton Becker's JavaScript implementation):
        1. Master phase goes from 0 to 1 over tau seconds (cycle period)
        2. Each voice has an offset phase: (master + voice_idx/voice_count) % 1
        3. Playback rate = 2^((localPhase - 0.5) * voiceCount)
        4. Volume = 0.5 - 0.5 * cos(2π * localPhase)  (cosine window)

        The cosine window ensures that when a voice wraps from phase=1 to phase=0
        (causing a sudden rate change), its volume is at minimum, masking the transition.
        """
        base_bpm = params["base_bpm"]
        k_percent = params.get("k_percent_per_beat", 0)
        duration_s = params["duration_s"]

        # tau = cycle period (how many seconds for one complete 0→1 phase cycle)
        # This determines how fast the acceleration effect sounds
        # k_percent: positive = accelerating, negative = decelerating
        # Higher absolute value = faster perceived acceleration
        #
        # Based on Canton Becker's presets, tau should be 50-400 seconds
        # for a convincing effect. Short tau (< 30s) causes audible "cycling"
        if k_percent != 0:
            # Map k_percent to realistic tau values:
            # k=3% -> tau=200s (slow, subtle acceleration)
            # k=6% -> tau=100s (medium acceleration)
            # k=12% -> tau=50s (fast but still smooth)
            # k=24% -> tau=25s (very fast, experimental)
            tau = 600.0 / abs(k_percent)
        else:
            tau = 1000.0  # Essentially constant tempo

        # Number of voices - more voices = smoother blending
        voice_count = params.get("layers", 6)
        accelerating = (k_percent >= 0)

        return self._risset_varispeed(
            duration_s=duration_s,
            base_bpm=base_bpm,
            tau=tau,
            voice_count=voice_count,
            accelerating=accelerating
        )

    def _risset_varispeed(self, duration_s: float, base_bpm: float, tau: float,
                          voice_count: int = 6, accelerating: bool = True) -> np.ndarray:
        """
        Risset rhythm using varispeed sample playback.
        Optimized with Numba JIT compilation for 10-100x speedup.
        """
        N = int(duration_s * self.fs)
        t = np.arange(N, dtype=np.float64) / self.fs
        output = np.zeros(N, dtype=np.float32)

        # Generate drum loop sample (1 bar for cleaner looping)
        sample = self._generate_drum_loop(bpm=base_bpm, bars=1, style='simple')

        # Pre-convert sample to float32 for Numba (do once, not per voice)
        sample_f32 = sample.astype(np.float32)

        # Master phase: 0 -> 1 over tau seconds, then wraps
        inv_tau = 1.0 / tau  # Pre-compute division
        if accelerating:
            master_phase = (t * inv_tau) % 1.0
        else:
            master_phase = (1.0 - (t * inv_tau) % 1.0) % 1.0

        # Pre-compute constants
        two_pi = 2.0 * np.pi
        inv_sqrt_voice_count = 1.0 / np.sqrt(voice_count)

        for voice_idx in range(voice_count):
            # Voice phase offset
            offset = voice_idx / voice_count
            local_phase = (master_phase + offset) % 1.0

            # Playback rate: 2^((phase - 0.5) * voice_count)
            current_octave = (local_phase - 0.5) * voice_count
            playback_rate = np.power(2.0, current_octave).astype(np.float64)

            # Volume envelope: cosine window, normalized
            volume = ((0.5 - 0.5 * np.cos(two_pi * local_phase)) * inv_sqrt_voice_count).astype(np.float64)

            # Variable-rate sample playback (uses Numba-optimized function)
            voice_signal = _varispeed_playback_numba(sample_f32, playback_rate, volume, N)
            output += voice_signal

        # Normalize output
        peak = np.max(np.abs(output))
        if peak > 0:
            output = 0.85 * output / peak

        return output

    def _varispeed_playback(self, sample: np.ndarray, rate: np.ndarray,
                            volume: np.ndarray, output_len: int) -> np.ndarray:
        """
        Perform variable-speed sample playback with linear interpolation.
        Uses Numba-optimized function if available.
        """
        # Ensure correct dtypes for Numba
        sample_f32 = sample.astype(np.float32) if sample.dtype != np.float32 else sample
        rate_f64 = rate.astype(np.float64) if rate.dtype != np.float64 else rate
        volume_f64 = volume.astype(np.float64) if volume.dtype != np.float64 else volume

        return _varispeed_playback_numba(sample_f32, rate_f64, volume_f64, output_len)

    def _risset_event_scheduling(self, duration_s: float, base_bpm: float,
                                  tau: float, num_octaves: int = 6,
                                  accelerating: bool = True) -> np.ndarray:
        """
        Risset rhythm using event scheduling (Dan Stowell's paper).

        Algorithm:
        1. Define source events (drum hits) in a bar of duration T
        2. For each octave level v (-num_octaves/2 to +num_octaves/2):
           - Schedule events using Eq(4): t_e = τ(log_2((t_l + wT + 2^v)/T) - v)
           - Apply amplitude using Eq(3): cosine envelope based on playback rate
        3. Sum all streams

        Args:
            duration_s: Output duration in seconds
            base_bpm: Base tempo (center of audible range)
            tau: Metabar length (tempo-doubling period in seconds)
            num_octaves: Bandwidth in octaves (b in paper)
            accelerating: True for accelerando, False for decelerando
        """
        N = int(duration_s * self.fs)
        output = np.zeros(N, dtype=np.float32)

        # T = bar duration at base tempo
        T = 4 * 60.0 / base_bpm  # 4 beats = 1 bar

        # r_c = center rate (rate at which pattern plays at "normal" speed)
        r_c = 1.0

        # Generate source events (drum pattern)
        # Each event: (time_in_bar, sound_type, velocity)
        source_events = self._get_drum_pattern_events(T)

        # Generate drum sounds
        kick = self._generate_realistic_kick()
        snare = self._generate_realistic_snare()
        hihat = self._generate_realistic_hihat(open_hat=False)

        # Calculate how many metabars we need
        num_metabars = int(np.ceil(duration_s / tau)) + num_octaves

        # For each octave level (stream)
        half_oct = num_octaves // 2
        for v in range(-half_oct, half_oct + 1):
            # Process each metabar (w = metabar index)
            for w in range(num_metabars):
                # For each event in the source pattern
                for t_l, sound_type, velocity in source_events:
                    # Eq(4): Calculate output time t_e
                    # t_e = τ(log_2((t_l + wT + 2^v)/T) - v)
                    inner = (t_l + w * T + (2 ** v) * T) / T
                    if inner <= 0:
                        continue

                    t_e = tau * (np.log2(inner) - v)

                    if not accelerating:
                        # For decelerando, reverse time
                        t_e = duration_s - t_e

                    # Skip if outside output range
                    if t_e < 0 or t_e >= duration_s:
                        continue

                    # Calculate instantaneous playback rate at this time
                    # Eq(2): r = (T·ln2/τ) · 2^{(t_e/τ)+v}
                    r = (T * np.log(2) / tau) * (2 ** (t_e / tau + v))

                    # Eq(3): Power envelope (cosine window based on rate)
                    # p_r = ½(cos[πb/2 · log_2(r/r_c)] + 1), clipped to [-π, π]
                    log_ratio = np.log2(r / r_c) if r > 0 else -100
                    cos_arg = np.pi * num_octaves / 2 * log_ratio
                    cos_arg = np.clip(cos_arg, -np.pi, np.pi)
                    amplitude = 0.5 * (np.cos(cos_arg) + 1) * velocity

                    # Skip if too quiet
                    if amplitude < 0.01:
                        continue

                    # Select sound
                    if sound_type == 'kick':
                        sound = kick
                    elif sound_type == 'snare':
                        sound = snare
                    else:
                        sound = hihat

                    # Place sound at calculated time
                    sample_pos = int(t_e * self.fs)
                    end_pos = min(sample_pos + len(sound), N)

                    if sample_pos >= 0 and end_pos > sample_pos:
                        output[sample_pos:end_pos] += (amplitude * sound[:end_pos - sample_pos]).astype(np.float32)

        # Normalize
        peak = np.max(np.abs(output))
        if peak > 0:
            output = 0.9 * output / peak

        return output

    def _get_drum_pattern_events(self, T: float) -> list:
        """Get drum pattern events for one bar.

        Returns list of (time, sound_type, velocity) tuples.
        """
        events = []
        beat_dur = T / 4  # 4 beats per bar
        sixteenth = beat_dur / 4

        # Simple but effective pattern
        # Beat 1: kick
        events.append((0, 'kick', 1.0))
        events.append((0, 'hihat', 0.6))

        # Beat 1.5: hihat
        events.append((2 * sixteenth, 'hihat', 0.5))

        # Beat 2: snare + hihat
        events.append((beat_dur, 'snare', 0.9))
        events.append((beat_dur, 'hihat', 0.6))

        # Beat 2.5: hihat
        events.append((beat_dur + 2 * sixteenth, 'hihat', 0.5))

        # Beat 3: kick + hihat
        events.append((2 * beat_dur, 'kick', 0.95))
        events.append((2 * beat_dur, 'hihat', 0.6))

        # Beat 3.5: hihat
        events.append((2 * beat_dur + 2 * sixteenth, 'hihat', 0.5))

        # Beat 4: snare + hihat
        events.append((3 * beat_dur, 'snare', 0.85))
        events.append((3 * beat_dur, 'hihat', 0.6))

        # Beat 4.5: hihat
        events.append((3 * beat_dur + 2 * sixteenth, 'hihat', 0.5))

        return events

    def _generate_realistic_kick(self) -> np.ndarray:
        """Generate a more realistic kick drum sound."""
        duration = 0.3  # 300ms
        n_samples = int(duration * self.fs)
        t = np.arange(n_samples) / self.fs

        # Pitch envelope: starts high, drops quickly (characteristic of real kicks)
        pitch_env = 150 * np.exp(-40 * t) + 50  # 200Hz -> 50Hz

        # Generate with pitch envelope (FM-style)
        phase = np.cumsum(2 * np.pi * pitch_env / self.fs)
        body = np.sin(phase)

        # Add some harmonics for punch
        body += 0.3 * np.sin(2 * phase) * np.exp(-30 * t)

        # Amplitude envelope
        amp_env = np.exp(-8 * t) * (1 - np.exp(-500 * t))  # Fast attack, medium decay

        # Add transient click
        click_env = np.exp(-200 * t)
        click = 0.3 * np.random.randn(n_samples) * click_env

        kick = (body * amp_env + click) * 0.8

        # Soft clip for saturation
        kick = np.tanh(kick * 1.5) / 1.5

        return kick

    def _generate_realistic_snare(self) -> np.ndarray:
        """Generate a more realistic snare drum sound."""
        duration = 0.25  # 250ms
        n_samples = int(duration * self.fs)
        t = np.arange(n_samples) / self.fs

        # Body (tuned component) - around 200Hz
        body_freq = 180
        body = np.sin(2 * np.pi * body_freq * t) * np.exp(-20 * t)
        body += 0.5 * np.sin(2 * np.pi * body_freq * 1.5 * t) * np.exp(-25 * t)

        # Snare wires (filtered noise)
        noise = np.random.randn(n_samples)
        # Bandpass filter for snare character (2-8kHz feel)
        noise_env = np.exp(-15 * t) * (1 - np.exp(-1000 * t))
        snare_noise = noise * noise_env

        # High-pass the noise a bit (simple differencing)
        snare_noise = np.diff(snare_noise, prepend=0) * 0.5 + snare_noise * 0.5

        snare = (body * 0.6 + snare_noise * 0.8) * 0.7

        return snare

    def _generate_realistic_hihat(self, open_hat: bool = False) -> np.ndarray:
        """Generate a more realistic hihat sound."""
        duration = 0.15 if not open_hat else 0.4
        n_samples = int(duration * self.fs)
        t = np.arange(n_samples) / self.fs

        # Hihats are mostly high-frequency noise
        noise = np.random.randn(n_samples)

        # Multiple bandpass regions for metallic character
        # Simple approximation: high-pass + resonance
        hp_noise = np.diff(np.diff(noise, prepend=0), prepend=0)  # Crude high-pass

        # Add some metallic ring
        ring_freq = 8000 + np.random.rand() * 2000  # 8-10kHz
        ring = 0.3 * np.sin(2 * np.pi * ring_freq * t)

        # Envelope
        if open_hat:
            env = np.exp(-5 * t) * (1 - np.exp(-2000 * t))
        else:
            env = np.exp(-30 * t) * (1 - np.exp(-2000 * t))

        hihat = (hp_noise + ring) * env * 0.4

        return hihat

    def _generate_drum_loop(self, bpm: float = 120, bars: int = 2, style: str = 'breakbeat') -> np.ndarray:
        """Generate a realistic drum loop with humanization."""
        beats_per_bar = 4
        total_beats = bars * beats_per_bar
        beat_duration = 60.0 / bpm
        loop_duration = total_beats * beat_duration
        loop_samples = int(loop_duration * self.fs)

        loop = np.zeros(loop_samples)

        # Generate realistic drum sounds
        kick = self._generate_realistic_kick()
        snare = self._generate_realistic_snare()
        hihat_closed = self._generate_realistic_hihat(open_hat=False)
        hihat_open = self._generate_realistic_hihat(open_hat=True)

        samples_per_beat = int(beat_duration * self.fs)
        samples_per_16th = samples_per_beat // 4

        # Swing amount (0 = straight, 0.33 = triplet swing)
        swing = 0.15

        # Pattern definitions (16th note grid)
        # Pattern: 1 = kick, 2 = snare, 3 = closed hat, 4 = open hat, 0 = rest
        if style == 'breakbeat':
            # Classic breakbeat pattern (Amen-ish)
            pattern = [
                # Bar 1
                [1,3], [0,3], [0,3], [2,0],  # Beat 1
                [0,3], [0,3], [1,3], [0,3],  # Beat 2
                [0,3], [2,3], [0,3], [1,0],  # Beat 3
                [0,3], [0,3], [2,3], [0,3],  # Beat 4
                # Bar 2
                [1,3], [0,3], [0,3], [2,3],  # Beat 1
                [0,3], [1,3], [0,3], [0,3],  # Beat 2
                [2,3], [0,3], [1,3], [0,4],  # Beat 3
                [0,3], [2,3], [0,3], [0,3],  # Beat 4
            ]
        elif style == 'simple':
            # Simple clean 4/4 pattern - best for Risset rhythm perception
            # Kick on 1 and 3, snare on 2 and 4, hihats on every 8th note
            # This pattern makes the tempo perception clearer
            # 16th note grid: 4 16ths per beat, 4 beats per bar = 16 positions
            pattern_per_bar = [
                # Beat 1: kick + hat on downbeat
                [1,3], [0,0], [0,3], [0,0],
                # Beat 2: snare + hat on downbeat
                [2,3], [0,0], [0,3], [0,0],
                # Beat 3: kick + hat on downbeat
                [1,3], [0,0], [0,3], [0,0],
                # Beat 4: snare + hat on downbeat
                [2,3], [0,0], [0,3], [0,0],
            ]
            pattern = pattern_per_bar * bars
        else:  # default 4/4 with 16th notes
            pattern = [
                [1,3], [0,3], [0,3], [0,3],
                [2,3], [0,3], [0,3], [0,3],
                [1,3], [0,3], [0,3], [0,3],
                [2,3], [0,3], [0,3], [0,3],
            ] * bars

        # Place hits with humanization
        np.random.seed(42)  # Reproducible but "human"

        for i, hits in enumerate(pattern):
            # Calculate position with swing
            beat_idx = i // 4
            sixteenth_idx = i % 4

            # Apply swing to off-beats (positions 1 and 3)
            swing_offset = 0
            if sixteenth_idx in [1, 3]:
                swing_offset = int(swing * samples_per_16th)

            base_pos = beat_idx * samples_per_beat + sixteenth_idx * samples_per_16th + swing_offset

            # Humanize timing (±5ms)
            timing_humanize = int((np.random.rand() - 0.5) * 0.01 * self.fs)
            pos = max(0, base_pos + timing_humanize)

            # Velocity humanization (0.7 - 1.0)
            velocity = 0.7 + np.random.rand() * 0.3

            for hit in hits:
                if hit == 0:
                    continue

                if hit == 1:  # Kick
                    sound = kick * velocity
                elif hit == 2:  # Snare
                    sound = snare * velocity
                elif hit == 3:  # Closed hihat
                    sound = hihat_closed * velocity * 0.6
                elif hit == 4:  # Open hihat
                    sound = hihat_open * velocity * 0.7

                end = min(pos + len(sound), loop_samples)
                if end > pos:
                    loop[pos:end] += sound[:end-pos]

        # Add subtle room/ambience (very simple reverb approximation)
        room = np.zeros_like(loop)
        delays = [int(0.02 * self.fs), int(0.04 * self.fs), int(0.06 * self.fs)]
        for delay in delays:
            if delay < len(loop):
                room[delay:] += loop[:-delay] * 0.1

        loop = loop + room * 0.3

        # Final soft limiting
        loop = np.tanh(loop * 1.2) / 1.2

        # Normalize
        if np.max(np.abs(loop)) > 0:
            loop = loop / np.max(np.abs(loop)) * 0.85

        return loop

    def _risset_rhythm_integrator(self, D=20.0, fs=48000, Tc_bpm=120, r=0.1, K=5,
                                sigma=0.18, click_ms=4, click_type='sine', click_freq=1000,
                                octave_per_layer=0.25, use_sample=True):
        """
        Risset rhythm generator based on Dan Stowell's SuperCollider algorithm.
        Uses Numba-optimized inner loop for 10-100x speedup.
        """
        N = int(D * fs)
        t = np.arange(N) / fs

        num_layers = K
        octave_range = octave_per_layer

        # Master phase: ramps 0→1 at rate r, then wraps
        if r != 0:
            pos = (np.abs(r) * t) % 1.0
            if r < 0:
                pos = 1.0 - pos  # Reverse for deceleration
        else:
            pos = np.zeros_like(t)

        # Hanning window squared
        hanning_size = 1024
        hanning = (np.hanning(hanning_size) ** 2).astype(np.float32)

        # Generate or load drum loop sample
        if use_sample:
            sample = self._generate_drum_loop(bpm=Tc_bpm, bars=1)
        else:
            M = int(click_ms / 1000 * fs)
            sample = self._generate_click_waveform(M, click_type, click_freq, fs)

        # Ensure correct dtypes for Numba
        sample = sample.astype(np.float32)
        pos = pos.astype(np.float64)

        # Use Numba-optimized loop
        y = _risset_integrator_loop_numba(N, sample, pos, num_layers, octave_range,
                                          hanning, hanning_size)

        # Normalize
        peak = np.max(np.abs(y))
        if peak > 0:
            y = 0.9 * y / peak

        return y
        
    def _generate_click_waveform(self, M, click_type, click_freq, fs):
        """Generate click waveform based on type."""
        
        if click_type == 'sine':
            # Sine wave click with exponential decay
            c_t = np.arange(M) / fs
            click = np.sin(2 * np.pi * click_freq * c_t) * np.exp(-8 * c_t / c_t[-1])
            
        elif click_type == 'noise':
            # Short noise burst with Hanning window
            click = (np.random.randn(M) * 0.6) * np.hanning(M)
            
        elif click_type == 'drum':
            # Use drum sounds - cycle through different drum types
            drum_types = ['kick', 'snare', 'hihat']
            drum_type = drum_types[np.random.randint(0, len(drum_types))]
            
            # Generate longer drum sounds first, then truncate
            if drum_type == 'kick':
                adsr = [0.01, 0.07, 0, 0.3, 0.05]
                envelope = self.params_adsr(adsr)
                drum_sound = self.generate_bass(2.0, envelope)  # Higher volume
                
            elif drum_type == 'snare':
                adsr = [0.001, 0.05, 0, 0.14, 0.3]
                envelope = self.params_adsr(adsr)
                drum_sound = self.generate_snare(2.0, envelope)  # Higher volume
                
            else:  # hihat
                adsr = [0.01, 0.03, 0, 0.2, 0.1]  # Longer sustain for hihat
                envelope = self.params_adsr(adsr)
                drum_sound = self.generate_hihat(2.0, envelope)  # Higher volume
            
            # Take the first M samples or pad if needed
            if len(drum_sound) >= M:
                click = drum_sound[:M]
            else:
                click = np.pad(drum_sound, (0, M - len(drum_sound)), 'constant')
                
        else:
            # Default to simple click
            click = np.ones(M) * 0.1
            
        return click
        
    def generate_stimulus(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate complete stimulus based on parameters."""
        # Generate main Risset rhythm
        rhythm_signal = self.generate_risset_rhythm(params)
        
        # Add brief silence at beginning and end
        context_samples = int(0.1 * self.fs)  # 100ms context
        final_signal = np.concatenate([
            np.zeros(context_samples),
            rhythm_signal,
            np.zeros(context_samples)
        ])
        
        # Improved normalization to prevent clipping while maintaining consistent loudness
        max_val = np.max(np.abs(final_signal))
        if max_val > 0:
            # Use softer normalization to preserve dynamics
            target_peak = 0.8  # Leave more headroom
            if max_val > target_peak:
                final_signal = final_signal / max_val * target_peak
            
            # Apply gentle compression to even out level variations
            rms = np.sqrt(np.mean(final_signal**2))
            if rms > 0:
                # Soft compression: reduce dynamic range slightly
                compression_ratio = 0.85
                final_signal = final_signal * compression_ratio + (final_signal * (1 - compression_ratio) * 0.5)
            
        return final_signal
        
    def save_stimulus(self, stimulus_id: str, audio_data: np.ndarray, params: Dict[str, Any], is_control: bool = False, is_miniset: bool = False):
        """Save stimulus audio and metadata."""
        # Create directory for this stimulus
        stimulus_dir = self.data_dir / stimulus_id
        stimulus_dir.mkdir(parents=True, exist_ok=True)
        
        # Save audio file
        audio_path = stimulus_dir / f"{stimulus_id}.wav"
        sf.write(audio_path, audio_data, self.fs)
        
        # Save parameters as JSON
        params_path = stimulus_dir / "parameters.json"
        with open(params_path, 'w', encoding='utf-8') as f:
            json.dump(params, f, indent=2, ensure_ascii=False)
            
        # Save basic info
        info = {
            "stimulus_id": stimulus_id,
            "duration_s": len(audio_data) / self.fs,
            "fs_hz": self.fs,
            "max_amplitude": float(np.max(np.abs(audio_data))),
            "rms_level": float(np.sqrt(np.mean(audio_data**2))),
            "is_control": is_control,
            "is_miniset": is_miniset
        }
        
        info_path = stimulus_dir / "info.json"
        with open(info_path, 'w', encoding='utf-8') as f:
            json.dump(info, f, indent=2)
            
    def generate_from_csv(self, csv_path: str, n_workers: int = None):
        """Generate all stimuli from CSV file with optional multiprocessing.

        Args:
            csv_path: Path to CSV file
            n_workers: Number of parallel workers. Default: cpu_count() - 1
        """
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        if n_workers is None:
            n_workers = max(1, cpu_count() - 1)

        # Prepare arguments for parallel processing
        tasks = []
        for row in rows:
            tasks.append({
                'stimulus_id': row['stimulus_id'],
                'params_json': row['parameters'],
                'is_control': row.get("is_control", "False").lower() == "true",
                'is_miniset': str(row.get('is_miniset', False)).lower() in ['true', '1'],
                'data_dir': str(self.data_dir),
                'fs': self.fs
            })

        if n_workers > 1 and len(tasks) > 1:
            # Parallel processing
            print(f"Using {n_workers} workers for parallel generation...")
            with Pool(n_workers) as pool:
                list(tqdm(
                    pool.imap(_process_single_stimulus, tasks),
                    total=len(tasks),
                    desc="Risset Rhythm"
                ))
        else:
            # Sequential processing (fallback)
            for row in tqdm(rows, desc="Risset Rhythm"):
                stimulus_id = row['stimulus_id']
                params_json = row['parameters']

                try:
                    params = json.loads(params_json)
                    audio_data = self.generate_stimulus(params)
                    is_control = row.get("is_control", "False").lower() == "true"
                    is_miniset = str(row.get('is_miniset', False)).lower() in ['true', '1']
                    self.save_stimulus(stimulus_id, audio_data, params, is_control, is_miniset)

                except Exception as e:
                    tqdm.write(f"Error generating {stimulus_id}: {e}")
                    continue

def test_matlab_algorithm():
    """Test the MATLAB-based Risset rhythm generation."""
    print("Testing MATLAB-based Risset rhythm generation...")
    
    generator = RissetRhythmGenerator(fs=44100//4)  # Match MATLAB fs
    
    # Generate the three variants
    full_seq, risset_rhythm, risset_canon = generator.generate_matlab_risset_rhythm(T1=200, nbeats=64)
    
    # Create test output directory
    test_dir = Path("test_matlab_output")
    test_dir.mkdir(exist_ok=True)
    
    # Save the audio files
    sf.write(test_dir / "fullSeq.wav", full_seq, generator.fs)
    sf.write(test_dir / "rissetRhythm.wav", risset_rhythm, generator.fs)
    sf.write(test_dir / "rissetCanon.wav", risset_canon, generator.fs)
    
    print(f"Generated test files in {test_dir}/:")
    print(f"  fullSeq.wav: {len(full_seq)/generator.fs:.2f}s")
    print(f"  rissetRhythm.wav: {len(risset_rhythm)/generator.fs:.2f}s")
    print(f"  rissetCanon.wav: {len(risset_canon)/generator.fs:.2f}s")

def main():
    """Main function to generate Risset rhythm data."""
    import sys
    
    # Check if we should run the test
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        test_matlab_algorithm()
        return
    
    # Look for CSV file in meta directory
    csv_path = str(REPO_ROOT / "meta" / "risset_rhythm.csv")
    
    if not os.path.exists(csv_path):
        print(f"CSV file not found: {csv_path}")
        print("Please run meta/risset_rhythm_meta.py first to generate the CSV file.")
        return
        
    generator = RissetRhythmGenerator()
    generator.generate_from_csv(csv_path)

if __name__ == "__main__":
    main()
