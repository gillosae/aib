#!/usr/bin/env python3
"""
Tempo Change Illusion Data Generator

Generates audio data for tempo change illusion experiments based on parameters from meta/tempo_change_illusion_meta.py.
Creates audio files in data/tempo_change_illusion/{stimulus_id}/ directory structure.

The tempo change illusion creates the perception of accelerating or decelerating tempo
through manipulation of micro-timing and accents within loops while maintaining constant average BPM.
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

# Deterministic per-stimulus seeding: without it the noise carriers differ on
# every run, so the same meta row cannot be re-rendered identically.
sys.path.insert(0, str(Path(__file__).resolve().parent / "_common"))
try:
    from seeding import seed_stimulus
except ImportError:                                  # seeding is optional
    def seed_stimulus(stimulus_id):
        return None


# Repo root, resolved relative to this file so the code is machine-independent
REPO_ROOT = Path(__file__).resolve().parents[1]


class TempoChangeIllusionGenerator:
    def __init__(self, data_dir: str = str(REPO_ROOT / "data" / "tempo_change_illusion"), fs: int = 48000):
        self.data_dir = Path(data_dir)
        self.fs = fs
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup harmonic grid for bass drum sounds (like Risset rhythm)
        self._setup_harmonic_grid()
        
    def _setup_harmonic_grid(self):
        """Setup harmonic grid for bass drum sounds (following Risset rhythm approach)."""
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
        """Generate noise wave (Risset rhythm style)."""
        return amplitude * np.random.rand(length_samples)
        
    def hihatwave(self, amplitude: float, length_samples: int, hihat_alpha: float = 0.9) -> np.ndarray:
        """Generate filtered noise for hihat (Risset rhythm style)."""
        noise = np.random.rand(length_samples)
        # Apply simple high-pass filter
        b = [hihat_alpha, -hihat_alpha]
        a = [1, hihat_alpha]
        filtered = signal.lfilter(b, a, noise)
        return amplitude * filtered
        
    def harmwave(self, amplitude: float, length_samples: int, 
                octave_mult: float = 1.0, pitch_shift_factor: float = 1.0) -> np.ndarray:
        """Generate harmonic wave for bass drum (Risset rhythm style) with pitch modifications."""
        if length_samples > len(self.harmonic_grid):
            # Repeat the harmonic grid if needed
            repeats = int(np.ceil(length_samples / len(self.harmonic_grid)))
            extended_grid = np.tile(self.harmonic_grid, repeats)
            base_harmonic = amplitude * extended_grid[:length_samples]
        else:
            base_harmonic = amplitude * self.harmonic_grid[:length_samples]
            
        # Apply octave shift by resampling
        if octave_mult != 1.0:
            # Simple pitch shift by time-domain manipulation
            t = np.linspace(0, length_samples/self.fs, length_samples)
            # Create frequency-shifted version
            freq_shift = 100 * octave_mult  # Base frequency * octave multiplier
            base_harmonic = amplitude * np.sin(2 * np.pi * freq_shift * t)
            
        # Apply dynamic pitch shift over time (Experiment 2 finding)
        if pitch_shift_factor != 1.0:
            t = np.linspace(0, length_samples/self.fs, length_samples)
            # Gradually increase pitch over time
            pitch_envelope = np.linspace(1.0, pitch_shift_factor, length_samples)
            freq_modulated = np.sin(2 * np.pi * 100 * octave_mult * pitch_envelope * t)
            base_harmonic = amplitude * freq_modulated
            
        return base_harmonic
            
    def params_adsr(self, adsr_params: List[float]) -> np.ndarray:
        """Generate ADSR envelope (Risset rhythm style)."""
        attack_time, decay_time, sustain_time, release_time, sustain_level = adsr_params
        
        attack_samples = int(self.fs * attack_time)
        decay_samples = int(self.fs * decay_time)
        sustain_samples = int(self.fs * sustain_time)
        release_samples = int(self.fs * release_time)
        
        # Generate envelope segments
        attack = np.linspace(0, 1, attack_samples) if attack_samples > 0 else np.array([])
        decay = np.linspace(1, sustain_level, decay_samples) if decay_samples > 0 else np.array([])
        sustain = np.full(sustain_samples, sustain_level) if sustain_samples > 0 else np.array([])
        release = np.linspace(sustain_level, 0, release_samples) if release_samples > 0 else np.array([])
        
        return np.concatenate([attack, decay, sustain, release])
        
    def generate_risset_bass(self, volume: float, envelope: np.ndarray, 
                           octave_mult: float = 1.0, brightness_mult: float = 1.0,
                           pitch_shift_factor: float = 1.0) -> np.ndarray:
        """Generate bass drum sound (Risset rhythm style) with research-based modifications."""
        # Apply pitch octave shift to the harmonic grid
        modified_harmonic = self.harmwave(volume, len(envelope), octave_mult, pitch_shift_factor)
        
        # Apply brightness (high-frequency emphasis) - 더 강한 효과
        if brightness_mult != 1.0:
            # Add high-frequency content for brightness
            t = np.linspace(0, len(envelope)/self.fs, len(envelope))
            # 더 많은 고주파 성분 추가
            for freq_mult in [2, 3, 4, 5]:  # 여러 고조파 추가
                brightness_component = 0.3 * brightness_mult * np.sin(2 * np.pi * 1000 * freq_mult * octave_mult * t)
                modified_harmonic += brightness_component * envelope
            
        return modified_harmonic * envelope
        
    def generate_risset_snare(self, volume: float, envelope: np.ndarray,
                            octave_mult: float = 1.0, brightness_mult: float = 1.0,
                            pitch_shift_factor: float = 1.0) -> np.ndarray:
        """Generate snare sound (Risset rhythm style) with research-based modifications."""
        noise = self.noisewave(volume * 0.1, len(envelope))
        
        # Apply brightness by emphasizing high frequencies - 더 강한 효과
        if brightness_mult != 1.0:
            t = np.linspace(0, len(envelope)/self.fs, len(envelope))
            # Add high-frequency noise component for brightness
            high_freq_noise = 0.5 * brightness_mult * np.random.normal(0, 1, len(envelope))
            # High-pass filter effect - 더 많은 고주파 추가
            for freq in [2000, 4000, 6000, 8000, 10000, 12000]:
                high_freq_noise += 0.2 * brightness_mult * np.sin(2 * np.pi * freq * octave_mult * t)
            noise += high_freq_noise
            
        # Apply dynamic pitch/brightness change over time
        if pitch_shift_factor != 1.0:
            t = np.linspace(0, len(envelope)/self.fs, len(envelope))
            brightness_envelope = np.linspace(1.0, pitch_shift_factor, len(envelope))
            noise *= brightness_envelope[:, np.newaxis] if noise.ndim > 1 else brightness_envelope
            
        return noise * envelope
        
    def generate_risset_hihat(self, volume: float, envelope: np.ndarray, 
                            octave_mult: float = 1.0, brightness_mult: float = 1.0,
                            pitch_shift_factor: float = 1.0, hihat_alpha: float = 0.9) -> np.ndarray:
        """Generate hihat sound (Risset rhythm style) with research-based modifications."""
        filtered_noise = self.hihatwave(volume * 0.2, len(envelope), hihat_alpha)
        
        # Apply brightness by emphasizing even higher frequencies - 더 강한 효과
        if brightness_mult != 1.0:
            t = np.linspace(0, len(envelope)/self.fs, len(envelope))
            # Add very high-frequency content for brightness - 더 많은 고주파 추가
            for freq in [6000, 8000, 10000, 12000, 14000, 16000, 18000]:
                brightness_component = 0.25 * brightness_mult * np.sin(2 * np.pi * freq * octave_mult * t)
                filtered_noise += brightness_component * envelope
                
        # Apply dynamic brightness change over time
        if pitch_shift_factor != 1.0:
            brightness_envelope = np.linspace(1.0, pitch_shift_factor, len(envelope))
            filtered_noise *= brightness_envelope
            
        return filtered_noise * envelope
        
    def generate_risset_hybrid(self, levels: List[float], envelope: np.ndarray,
                             octave_mult: float = 1.0, brightness_mult: float = 1.0,
                             pitch_shift_factor: float = 1.0, hihat_alpha: float = 0.9) -> np.ndarray:
        """Generate hybrid sound combining bass, snare, and hihat (Risset rhythm style) with research-based modifications."""
        bass_level, snare_level, hihat_level = levels
        
        bass_sound = self.generate_risset_bass(bass_level, envelope, octave_mult, brightness_mult, pitch_shift_factor)
        snare_sound = self.generate_risset_snare(snare_level, envelope, octave_mult, brightness_mult, pitch_shift_factor)
        hihat_sound = self.generate_risset_hihat(hihat_level, envelope, octave_mult, brightness_mult, pitch_shift_factor, hihat_alpha)
        
        return bass_sound + snare_sound + hihat_sound

    def generate_kick_drum(self, accent_gain_db: float = 0) -> np.ndarray:
        """Generate a kick drum sound."""
        duration_s = 0.15  # 150ms kick
        n_samples = int(duration_s * self.fs)
        t = np.linspace(0, duration_s, n_samples, endpoint=False)
        
        # Kick drum characteristics: low frequency with pitch bend and noise
        # Main tone with frequency sweep from 80Hz to 40Hz
        freq_start = 80
        freq_end = 40
        freq_sweep = freq_start * np.exp(np.log(freq_end/freq_start) * t / duration_s)
        
        # Generate main tone
        main_tone = np.sin(2 * np.pi * freq_sweep * np.cumsum(np.ones_like(t)) / self.fs)
        
        # Add harmonic content
        harmonic = 0.3 * np.sin(2 * np.pi * freq_sweep * 2 * np.cumsum(np.ones_like(t)) / self.fs)
        
        # Add noise component for attack
        noise = np.random.normal(0, 0.1, n_samples)
        noise_envelope = np.exp(-t * 50)  # Quick decay for noise
        
        # Combine components
        kick = main_tone + harmonic + noise * noise_envelope
        
        # Apply envelope (quick attack, medium decay)
        envelope = np.exp(-t * 8)
        kick *= envelope
        
        # Apply accent gain
        gain_linear = 10**(accent_gain_db / 20)
        kick *= gain_linear * 0.8  # Scale down to prevent clipping
        
        return kick
    
    def generate_snare_drum(self, accent_gain_db: float = 0) -> np.ndarray:
        """Generate a snare drum sound."""
        duration_s = 0.08  # 80ms snare
        n_samples = int(duration_s * self.fs)
        t = np.linspace(0, duration_s, n_samples, endpoint=False)
        
        # Snare characteristics: noise with tonal component around 200Hz
        # Generate noise component (main snare sound)
        noise = np.random.normal(0, 1, n_samples)
        
        # Add tonal component
        tone_freq = 200
        tone = 0.3 * np.sin(2 * np.pi * tone_freq * t)
        
        # Add higher frequency rattle
        rattle_freq = 3000
        rattle = 0.2 * np.sin(2 * np.pi * rattle_freq * t) * np.random.normal(1, 0.1, n_samples)
        
        # Combine components
        snare = noise + tone + rattle
        
        # Apply envelope (quick attack, quick decay)
        envelope = np.exp(-t * 25)
        snare *= envelope
        
        # Apply accent gain
        gain_linear = 10**(accent_gain_db / 20)
        snare *= gain_linear * 0.4  # Scale down to prevent clipping
        
        return snare
    
    def generate_hihat(self, accent_gain_db: float = 0, closed: bool = True) -> np.ndarray:
        """Generate a hi-hat sound."""
        duration_s = 0.05 if closed else 0.15  # Closed vs open hi-hat
        n_samples = int(duration_s * self.fs)
        t = np.linspace(0, duration_s, n_samples, endpoint=False)
        
        # Hi-hat characteristics: high frequency noise
        # Generate high-frequency noise
        noise = np.random.normal(0, 1, n_samples)
        
        # High-pass filter effect (emphasize high frequencies)
        # Simple high-pass: add multiple high-frequency components
        for freq in [8000, 10000, 12000, 15000]:
            noise += 0.1 * np.sin(2 * np.pi * freq * t) * np.random.normal(1, 0.2, n_samples)
        
        # Apply envelope
        if closed:
            envelope = np.exp(-t * 80)  # Very quick decay for closed hi-hat
        else:
            envelope = np.exp(-t * 15)  # Longer decay for open hi-hat
            
        hihat = noise * envelope
        
        # Apply accent gain
        gain_linear = 10**(accent_gain_db / 20)
        hihat *= gain_linear * 0.2  # Scale down to prevent clipping
        
        return hihat
    
    def generate_click_sound(self, duration_ms: float = 100.0,
                           frequency: float = 1000, accent_gain_db: float = 0,
                           drum_type: str = "risset_kick", pitch_octave: str = "mid",
                           timbre_brightness: str = "neutral", pitch_shift_factor: float = 1.0,
                           brightness_factor: float = 1.0) -> np.ndarray:
        """Generate a percussion sound based on type using Risset rhythm-style drums.

        Research-based enhancements (Boltz, 2011):
        - pitch_octave: "low", "mid", "high" - affects perceived tempo (higher = faster perception)
        - timbre_brightness: "dull", "neutral", "bright" - affects perceived tempo (brighter = faster perception)
        - pitch_shift_factor: dynamic pitch scaling over time (>1.0 = rising pitch = faster perception)
        - brightness_factor: dynamic brightness scaling over time (>1.0 = brighter = faster perception)
        """
        
        # Apply pitch octave shift based on research findings (더 극적인 변화)
        octave_multipliers = {"low": 0.25, "mid": 1.0, "high": 4.0}  # 더 큰 차이
        octave_mult = octave_multipliers.get(pitch_octave, 1.0)
        
        # Apply timbre brightness based on research findings (더 극적인 변화)
        brightness_multipliers = {"dull": 0.1, "neutral": 1.0, "bright": 5.0}  # 더 큰 차이
        brightness_mult = brightness_multipliers.get(timbre_brightness, 1.0) * brightness_factor
        
        # ADSR parameters for different drum sounds (Risset rhythm style)
        adsr_kick = [0.01, 0.07, 0, 0.3, 0.05]  # Bass drum
        adsr_snare = [0.001, 0.05, 0, 0.14, 0.3]  # Snare
        adsr_hihat = [0.01, 0.03, 0, 0, 0]  # Closed hihat
        
        # Calculate duration from ADSR parameters
        if drum_type in ["risset_kick", "kick"]:
            envelope = self.params_adsr(adsr_kick)
            volume = 0.8
            sound = self.generate_risset_bass(volume, envelope, octave_mult, brightness_mult, pitch_shift_factor)
        elif drum_type in ["risset_snare", "snare"]:
            envelope = self.params_adsr(adsr_snare)
            volume = 0.6
            sound = self.generate_risset_snare(volume, envelope, octave_mult, brightness_mult, pitch_shift_factor)
        elif drum_type in ["risset_hihat", "hihat"]:
            envelope = self.params_adsr(adsr_hihat)
            volume = 0.4
            sound = self.generate_risset_hihat(volume, envelope, octave_mult, brightness_mult, pitch_shift_factor)
        elif drum_type == "risset_hybrid":
            # Mix of all three drum types
            envelope = self.params_adsr(adsr_kick)  # Use kick envelope as base
            levels = [0.6, 0.4, 0.3]  # bass, snare, hihat levels
            sound = self.generate_risset_hybrid(levels, envelope, octave_mult, brightness_mult, pitch_shift_factor)
        else:  # Fallback to original drum sounds or click
            if drum_type == "kick_old":
                return self.generate_kick_drum(accent_gain_db)
            elif drum_type == "snare_old":
                return self.generate_snare_drum(accent_gain_db)
            elif drum_type == "hihat_old":
                return self.generate_hihat(accent_gain_db, closed=True)
            elif drum_type == "hihat_open_old":
                return self.generate_hihat(accent_gain_db, closed=False)
            else:  # Default click sound
                duration_s = duration_ms / 1000
                n_samples = int(duration_s * self.fs)
                
                if n_samples <= 0:
                    return np.array([])
                    
                t = np.linspace(0, duration_s, n_samples, endpoint=False)
                
                # Generate click with exponential decay envelope
                envelope = np.exp(-t * 1000)  # Fast decay
                click = envelope * np.sin(2 * np.pi * frequency * t)
                
                # Apply accent gain
                gain_linear = 10**(accent_gain_db / 20)
                click *= gain_linear
                
                return click
        
        # Apply accent gain to Risset-style drums
        gain_linear = 10**(accent_gain_db / 20)
        sound *= gain_linear

        return sound
        
    def generate_warped_loop(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate a single loop with tempo change illusion.

        IMPORTANT: This creates an ILLUSION of tempo change while keeping actual tempo constant.
        Based on Boltz (2011) research findings:

        Experiment 1 (static characteristics):
        - Higher pitch octave = faster perception
        - Brighter timbre = faster perception

        Experiment 2 (dynamic changes over time):
        - Rising pitch = faster perception

        The illusion is achieved through:
        1. Progressive accent intensity changes (stronger accents = faster perception)
        2. Progressive pitch changes (higher pitch = faster perception)
        3. Progressive brightness/timbre changes (brighter = faster perception)

        The actual click intervals remain CONSTANT throughout the loop.
        """
        base_bpm = params["base_bpm"]
        loop_bars = params["loop_bars"]
        illusion_strength = params["warp_percent"]  # Now used as illusion strength, not actual warp
        profile = params["profile"]
        accent_gain_db = params["accent_gain_db"]
        swing_percent = params["swing_percent"]
        subdivision = params["subdivision"]

        # Calculate loop duration
        beats_per_bar = 4  # Assume 4/4 time
        total_beats = loop_bars * beats_per_bar
        loop_duration_s = (total_beats * 60) / base_bpm

        # Calculate subdivision timing - CONSTANT intervals (no actual tempo change)
        subdivisions_per_beat = subdivision
        total_subdivisions = total_beats * subdivisions_per_beat
        base_subdivision_interval_s = loop_duration_s / total_subdivisions

        # Generate click positions with CONSTANT intervals (true illusion)
        click_positions = []
        click_gains = []
        illusion_factors = []  # Store illusion modulation factors for each click

        # The physical_accel / physical_decel CONTROLS must actually change tempo --
        # they are the reality check against the illusion conditions. Previously the
        # profile string matched none of the branches below, so they rendered
        # identically to "constant" while still being labelled faster/slower.
        is_physical = profile in ("physical_accel", "physical_decel")
        physical_pct = float(params.get("physical_tempo_change_percent", 25.0))
        if profile == "physical_decel":
            physical_pct = -physical_pct
        physical_end_bpm = base_bpm * (1.0 + physical_pct / 100.0)

        physical_positions = None
        if is_physical:
            # Walk the clicks out one at a time, with the interval set by a tempo
            # that ramps linearly from base_bpm to physical_end_bpm over the loop.
            physical_positions = []
            t = 0.0
            for i in range(total_subdivisions):
                physical_positions.append(t)
                progress = i / max(total_subdivisions - 1, 1)
                bpm_now = base_bpm + (physical_end_bpm - base_bpm) * progress
                t += (60.0 / bpm_now) / subdivisions_per_beat
            # Rescale so the control still spans the same loop duration as the
            # other conditions; only the *spacing* differs, not the total length.
            span = physical_positions[-1]
            if span > 0:
                last_gap = (60.0 / physical_end_bpm) / subdivisions_per_beat
                scale = (loop_duration_s - last_gap) / span
                physical_positions = [t * scale for t in physical_positions]

        for i in range(total_subdivisions):
            # Calculate position in loop (0 to 1)
            loop_progress = i / total_subdivisions

            if is_physical:
                time_position = physical_positions[i]
            else:
                # CONSTANT time position (true illusion: timing never changes)
                time_position = i * base_subdivision_interval_s
            click_positions.append(time_position)

            # Calculate illusion factor based on profile
            # This affects accent, pitch, and brightness - NOT actual timing
            if profile == "accelerate":
                # Illusion of speeding up: increase accent/pitch/brightness over time
                illusion_factor = 1.0 + (illusion_strength / 100) * loop_progress
            elif profile == "decelerate":
                # Illusion of slowing down: decrease accent/pitch/brightness over time
                illusion_factor = 1.0 - (illusion_strength / 100) * loop_progress * 0.5  # Cap at 50% reduction
            else:  # constant
                illusion_factor = 1.0
            illusion_factors.append(illusion_factor)

            # Calculate base accent pattern
            beat_position = i % subdivisions_per_beat
            if beat_position == 0:  # Downbeat
                base_accent_db = accent_gain_db
            elif beat_position == subdivisions_per_beat // 2:  # Offbeat
                base_accent_db = accent_gain_db * 0.5
            else:
                base_accent_db = 0

            # Modulate accent by illusion factor (stronger accents = faster perception)
            modulated_accent_db = base_accent_db * illusion_factor
            click_gains.append(modulated_accent_db)

            # Apply swing if specified (swing affects timing but is a musical feature, not tempo)
            if swing_percent > 0 and beat_position % 2 == 1:
                swing_delay_s = base_subdivision_interval_s * (swing_percent / 100)
                click_positions[-1] += swing_delay_s

        # Generate audio signal
        n_samples = int(loop_duration_s * self.fs)
        signal = np.zeros(n_samples)

        # Get drum type from parameters
        drum_type = params.get("drum_type", "click")

        # Get research-based parameters (Boltz, 2011)
        pitch_octave = params.get("pitch_octave", "mid")
        timbre_brightness = params.get("timbre_brightness", "neutral")
        dynamic_pitch_change = params.get("dynamic_pitch_change", False)
        dynamic_brightness_change = params.get("dynamic_brightness_change", False)

        # Add clicks at calculated positions
        for i, (pos, gain, illusion_factor) in enumerate(zip(click_positions, click_gains, illusion_factors)):
            if pos < loop_duration_s:
                loop_progress = i / len(click_positions)

                # Calculate pitch shift based on illusion (Experiment 2: rising pitch = faster)
                # Higher pitch = perception of faster tempo
                pitch_shift_factor = 1.0
                if dynamic_pitch_change:
                    if profile == "accelerate":
                        # Rising pitch creates acceleration illusion (~2 octaves up)
                        pitch_shift_factor = 1.0 + 3.0 * loop_progress  # 1.0 → 4.0
                    elif profile == "decelerate":
                        # Falling pitch creates deceleration illusion (~1 octave down)
                        pitch_shift_factor = 1.0 - 0.5 * loop_progress  # 1.0 → 0.5

                # Calculate brightness based on illusion (Experiment 1: brighter = faster)
                # Brighter timbre = perception of faster tempo
                brightness_factor = 1.0
                if dynamic_brightness_change:
                    if profile == "accelerate":
                        # Increasing brightness creates acceleration illusion
                        brightness_factor = 1.0 + 7.0 * loop_progress  # 1.0 → 8.0
                    elif profile == "decelerate":
                        # Decreasing brightness creates deceleration illusion
                        brightness_factor = max(0.1, 1.0 - 0.9 * loop_progress)  # 1.0 → 0.1

                # Scale by illusion strength
                if illusion_strength > 0:
                    strength_scale = illusion_strength / 4.0  # Normalize by max warp_percent
                    if profile == "accelerate":
                        pitch_shift_factor = 1.0 + (pitch_shift_factor - 1.0) * strength_scale
                        brightness_factor = 1.0 + (brightness_factor - 1.0) * strength_scale
                    elif profile == "decelerate":
                        pitch_shift_factor = 1.0 + (pitch_shift_factor - 1.0) * strength_scale
                        brightness_factor = 1.0 + (brightness_factor - 1.0) * strength_scale

                click = self.generate_click_sound(
                    accent_gain_db=gain,
                    drum_type=drum_type,
                    pitch_octave=pitch_octave,
                    timbre_brightness=timbre_brightness,
                    pitch_shift_factor=pitch_shift_factor,
                    brightness_factor=brightness_factor
                )
                start_sample = int(pos * self.fs)
                end_sample = start_sample + len(click)

                if end_sample <= n_samples:
                    signal[start_sample:end_sample] += click
                elif start_sample < n_samples:
                    # Partial click at end
                    remaining_samples = n_samples - start_sample
                    signal[start_sample:] += click[:remaining_samples]

        return signal
        
    def generate_physical_tempo_change(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate physical tempo change for control conditions."""
        base_bpm = params["base_bpm"]
        loop_bars = params["loop_bars"]
        subdivision = params["subdivision"]
        
        # Get physical tempo parameters
        if params.get("is_physical_acceleration", False):
            final_bpm = params.get("physical_bpm_end", base_bpm * 1.05)
        elif params.get("is_physical_deceleration", False):
            final_bpm = params.get("physical_bpm_end", base_bpm * 0.95)
        else:
            final_bpm = base_bpm
            
        # Calculate initial loop duration
        beats_per_bar = 4
        total_beats = loop_bars * beats_per_bar
        initial_loop_duration_s = (total_beats * 60) / base_bpm
        
        # Generate with linearly changing tempo
        subdivisions_per_beat = subdivision
        total_subdivisions = total_beats * subdivisions_per_beat
        
        signal = np.zeros(int(initial_loop_duration_s * self.fs))
        current_time = 0
        
        for i in range(total_subdivisions):
            # Linear interpolation of BPM
            progress = i / total_subdivisions
            current_bpm = base_bpm + (final_bpm - base_bpm) * progress
            
            # Calculate interval for current BPM
            current_interval_s = 60 / (current_bpm * subdivisions_per_beat)
            
            # Add click
            if current_time < len(signal) / self.fs:
                drum_type = params.get("drum_type", "click")
                click = self.generate_click_sound(drum_type=drum_type)
                start_sample = int(current_time * self.fs)
                end_sample = start_sample + len(click)
                
                if end_sample <= len(signal):
                    signal[start_sample:end_sample] += click
                elif start_sample < len(signal):
                    remaining_samples = len(signal) - start_sample
                    signal[start_sample:] += click[:remaining_samples]
                    
            current_time += current_interval_s
            
        return signal
        
    def apply_crossfade(self, signal: np.ndarray, reset_mode: str) -> np.ndarray:
        """Apply crossfade for loop boundaries."""
        if reset_mode == "smooth":
            # Apply crossfade at loop boundaries
            xfade_samples = int(0.05 * self.fs)  # 50ms crossfade
            
            if len(signal) > 2 * xfade_samples:
                # Create crossfade
                fade_out = np.cos(np.linspace(0, np.pi/2, xfade_samples))**2
                fade_in = np.sin(np.linspace(0, np.pi/2, xfade_samples))**2
                
                # Apply to beginning and end
                signal[:xfade_samples] *= fade_in
                signal[-xfade_samples:] *= fade_out
                
        # For "hard" reset mode, no crossfade is applied
        return signal
        
    def generate_stimulus(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate complete stimulus based on parameters."""
        # Check for physical control conditions
        if params.get("is_physical_acceleration", False) or params.get("is_physical_deceleration", False):
            loop_signal = self.generate_physical_tempo_change(params)
        else:
            # Generate main illusion or constant control
            loop_signal = self.generate_warped_loop(params)
            
        # Apply crossfade based on reset mode
        reset_mode = params.get("reset_mode", "smooth")
        loop_signal = self.apply_crossfade(loop_signal, reset_mode)
        
        # Add brief silence at beginning and end
        context_samples = int(0.1 * self.fs)  # 100ms context
        final_signal = np.concatenate([
            np.zeros(context_samples),
            loop_signal,
            np.zeros(context_samples)
        ])
        
        # Apply level roving if specified
        level_roving_db = params.get("level_roving_db", 0)
        if level_roving_db > 0:
            level_change_db = np.random.uniform(-level_roving_db, level_roving_db)
            level_factor = 10 ** (level_change_db / 20)
            final_signal *= level_factor
            
        # Normalize to prevent clipping
        max_val = np.max(np.abs(final_signal))
        if max_val > 0.95:
            final_signal = final_signal / max_val * 0.95
            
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
            
    def generate_from_csv(self, csv_path: str):
        """Generate all stimuli from CSV file."""
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        for row in tqdm(rows, desc="Tempo Change Illusion"):
            stimulus_id = row['stimulus_id']
            params_json = row['parameters']

            try:
                params = json.loads(params_json)
                seed_stimulus(stimulus_id)
                audio_data = self.generate_stimulus(params)

                # Extract control and miniset information from CSV row
                # Handle case where is_control column might not exist (fallback to condition-based detection)
                if "is_control" in row and row["is_control"].strip():
                    is_control = row["is_control"].lower() == "true"
                else:
                    # Fallback: determine from condition name
                    is_control = row["condition"].startswith("control_")

                is_miniset = str(row.get('is_miniset', False)).lower() in ['true', '1']

                self.save_stimulus(stimulus_id, audio_data, params, is_control, is_miniset)

            except Exception as e:
                tqdm.write(f"Error generating {stimulus_id}: {e}")
                continue

def main():
    """Main function to generate tempo change illusion data."""
    # Look for CSV file in meta directory
    csv_path = str(REPO_ROOT / "meta" / "tempo_change_illusion.csv")
    
    if not os.path.exists(csv_path):
        print(f"CSV file not found: {csv_path}")
        print("Please run meta/tempo_change_illusion_meta.py first to generate the CSV file.")
        return
        
    generator = TempoChangeIllusionGenerator()
    generator.generate_from_csv(csv_path)

if __name__ == "__main__":
    main()
