#!/usr/bin/env python3
"""
Shepard Tone Illusion Data Generator

Generates audio data for Shepard tone experiments based on parameters from meta/shepard_tone_meta.py.
Creates audio files in data/shepard_tone/{stimulus_id}/ directory structure.

The Shepard tone illusion creates the perception of continuously ascending or descending pitch
through overlapping octave layers with Gaussian amplitude envelopes.
"""

import os
import sys
import json
import numpy as np
import soundfile as sf
from pathlib import Path
import csv
from typing import Dict, Any, List
import math
import argparse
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


class ShepardToneGenerator:
    def __init__(self, data_dir: str = str(REPO_ROOT / "data" / "shepard_tone"), fs: int = 48000):
        self.data_dir = Path(data_dir)
        self.fs = fs
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def generate_shepard_sequence(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate Shepard tone sequence."""
        direction = params["direction"]
        sigma_oct = params["sigma_oct"]
        layers = params["layers"]
        step_semitone = params["step_semitone"]
        steps_in_sequence = params["steps_in_sequence"]
        center_freq_hz = params["center_freq_hz"]
        step_dur_ms = params["step_dur_ms"]
        xfade_ms = params["xfade_ms"]
        fine_jitter_cent = params["fine_jitter_cent"]
        
        # Check for control conditions
        is_physical_scale = params.get("is_physical_scale", False)
        is_constant_pitch = params.get("is_constant_pitch", False)
        
        if is_physical_scale:
            return self._generate_physical_scale(params)
        elif is_constant_pitch:
            return self._generate_constant_pitch(params)
            
        # Generate main Shepard tone sequence
        step_samples = int(step_dur_ms * self.fs / 1000)
        xfade_samples = int(xfade_ms * self.fs / 1000)

        # Calculate total duration (crossfade OVERLAPS, so subtract)
        total_samples = steps_in_sequence * step_samples - (steps_in_sequence - 1) * xfade_samples
        sequence = np.zeros(total_samples)

        # Generate each step
        for step_idx in range(steps_in_sequence):
            # Calculate pitch for this step
            if direction == "up":
                pitch_offset_semitones = step_idx * step_semitone
            elif direction == "down":
                pitch_offset_semitones = -step_idx * step_semitone
            else:
                pitch_offset_semitones = 0

            # Add fine jitter
            if fine_jitter_cent > 0:
                jitter_semitones = np.random.uniform(-fine_jitter_cent/100, fine_jitter_cent/100)
                pitch_offset_semitones += jitter_semitones

            # Generate Shepard tone for this step
            step_tone = self._generate_shepard_tone_step(
                center_freq_hz, pitch_offset_semitones, sigma_oct, layers, step_samples
            )

            # Calculate position in sequence (steps overlap by xfade_samples)
            step_start = step_idx * (step_samples - xfade_samples)
            step_end = step_start + step_samples
            
            # Add to sequence with crossfading
            if step_idx == 0:
                # First step - no crossfade, just add directly
                sequence[step_start:min(step_end, len(sequence))] = step_tone[:min(step_samples, len(sequence))]
            else:
                # Crossfade with previous step in the overlap region
                if xfade_samples > 0:
                    # Overlap region: [step_start, step_start + xfade_samples]
                    overlap_end = min(step_start + xfade_samples, len(sequence))

                    # Create equal power crossfade curves
                    t_fade = np.linspace(0, 1, xfade_samples)
                    fade_out = np.sqrt(np.cos(t_fade * np.pi / 2))
                    fade_in = np.sqrt(np.sin(t_fade * np.pi / 2))

                    # Apply crossfade in the overlap region
                    actual_xfade = overlap_end - step_start
                    if actual_xfade > 0:
                        sequence[step_start:overlap_end] *= fade_out[:actual_xfade]
                        sequence[step_start:overlap_end] += step_tone[:actual_xfade] * fade_in[:actual_xfade]

                    # Add the non-overlapping part of step_tone
                    non_overlap_start = step_start + xfade_samples
                    non_overlap_end = min(step_end, len(sequence))
                    if non_overlap_start < non_overlap_end:
                        tone_start = xfade_samples
                        tone_end = tone_start + (non_overlap_end - non_overlap_start)
                        sequence[non_overlap_start:non_overlap_end] = step_tone[tone_start:tone_end]
                else:
                    # No crossfade - direct addition
                    sequence[step_start:min(step_end, len(sequence))] = step_tone[:min(step_samples, len(sequence) - step_start)]
                        
        return sequence
    
    def generate_loopable_shepard_sequence(self, params: Dict[str, Any], num_loops: int = 3) -> np.ndarray:
        """Generate Shepard tone sequence that loops seamlessly multiple times.

        Instead of generating separate loops and trying to connect them,
        we generate one long continuous sequence with the correct number of steps.
        The crossfades between steps are handled naturally by generate_shepard_sequence.
        """
        step_semitone = params["step_semitone"]

        # Calculate steps needed for exactly one octave cycle
        octave_steps = int(12 / step_semitone)

        # Generate a continuous sequence covering num_loops octaves
        # This ensures all step transitions (including at loop boundaries) have proper crossfades
        loop_params = params.copy()
        loop_params["steps_in_sequence"] = octave_steps * num_loops

        # Generate the full sequence - crossfades are handled internally
        return self.generate_shepard_sequence(loop_params)
        
    def _generate_shepard_tone_step(self, center_freq: float, pitch_offset_semitones: float,
                                  sigma_oct: float, layers: int, n_samples: int) -> np.ndarray:
        """Generate a single Shepard tone step with proper octave cycling for seamless looping.

        The key to the Shepard tone illusion is that pitch cycles within one octave (12 semitones).
        After moving up/down by 12 semitones, the spectrum returns to the same state, creating
        the illusion of endlessly ascending/descending pitch.
        """
        t = np.linspace(0, n_samples/self.fs, n_samples, endpoint=False)
        tone = np.zeros(n_samples)

        # CRITICAL FIX: Wrap pitch offset to one octave (0-12 semitones) for proper cycling
        # This ensures that after 12 semitones, the spectrum returns to the same state
        # Python's modulo handles negative values correctly: -1 % 12 = 11
        pitch_class = pitch_offset_semitones % 12

        # Calculate the pitch multiplier within one octave
        pitch_multiplier = 2 ** (pitch_class / 12)

        # Center of the Gaussian envelope in log2 frequency space
        log2_center = np.log2(center_freq)

        # Generate layers across octaves
        total_amplitude = 0
        for layer_idx in range(layers):
            # Calculate octave offset from center (layers spread symmetrically)
            octave_offset = layer_idx - layers // 2

            # Layer frequency: center_freq shifted by octaves, then by pitch class
            # This keeps the Gaussian envelope fixed while pitches cycle
            layer_freq = center_freq * (2 ** octave_offset) * pitch_multiplier

            # Skip if frequency is outside audible range
            if layer_freq < 20 or layer_freq > min(20000, self.fs / 2):
                continue

            # Gaussian amplitude based on absolute log-frequency position
            # The envelope is always centered at center_freq, creating the illusion
            log2_layer = np.log2(layer_freq)
            log_freq_distance = log2_layer - log2_center  # Distance in octaves from center

            # Handle sigma_oct = 0 (infinitely narrow Gaussian = only center octave layer)
            if sigma_oct <= 0:
                # When sigma=0, only the center octave layer (octave_offset=0) plays
                gaussian_amplitude = 1.0 if octave_offset == 0 else 0.0
            else:
                gaussian_amplitude = np.exp(-(log_freq_distance / sigma_oct)**2 / 2)

            # Generate sine wave
            phase = 2 * np.pi * layer_freq * t
            layer_signal = gaussian_amplitude * np.sin(phase)

            tone += layer_signal
            total_amplitude += gaussian_amplitude

        # Normalize for consistent amplitude
        if total_amplitude > 0:
            tone = tone / total_amplitude * 0.3

        # Apply smooth fade-in/out to reduce clicks
        fade_samples = min(int(0.02 * self.fs), n_samples // 4)
        if fade_samples > 0:
            fade_window = 0.5 * (1 - np.cos(np.pi * np.linspace(0, 1, fade_samples)))
            tone[:fade_samples] *= fade_window
            tone[-fade_samples:] *= fade_window[::-1]

        return tone
        
    def _generate_physical_tone_step(self, center_freq: float, pitch_offset_semitones: float,
                                      sigma_oct: float, layers: int, n_samples: int) -> np.ndarray:
        """Generate a physical tone step with multi-layer structure (no octave cycling).

        This produces a tone with the same timbral characteristics as Shepard tones
        (multiple octave layers with Gaussian weighting), but WITHOUT the modulo wrapping.
        The pitch actually moves up/down, making it suitable for control conditions.
        """
        t = np.linspace(0, n_samples/self.fs, n_samples, endpoint=False)
        tone = np.zeros(n_samples)

        # NO modulo wrapping - pitch actually shifts (this is the key difference from Shepard)
        pitch_multiplier = 2 ** (pitch_offset_semitones / 12)

        # Center of the Gaussian envelope in log2 frequency space
        log2_center = np.log2(center_freq)

        # Generate layers across octaves (same structure as Shepard tone)
        total_amplitude = 0
        for layer_idx in range(layers):
            octave_offset = layer_idx - layers // 2
            layer_freq = center_freq * (2 ** octave_offset) * pitch_multiplier

            # Skip if frequency is outside audible range
            if layer_freq < 20 or layer_freq > min(20000, self.fs / 2):
                continue

            # Gaussian amplitude based on absolute log-frequency position
            log2_layer = np.log2(layer_freq)
            log_freq_distance = log2_layer - log2_center

            # Handle sigma_oct = 0 (infinitely narrow Gaussian = only center octave layer)
            if sigma_oct <= 0:
                # When sigma=0, only the center octave layer (octave_offset=0) plays
                # This ensures we always have sound even with pitch shifts
                gaussian_amplitude = 1.0 if octave_offset == 0 else 0.0
            else:
                gaussian_amplitude = np.exp(-(log_freq_distance / sigma_oct)**2 / 2)

            # Generate sine wave
            phase = 2 * np.pi * layer_freq * t
            layer_signal = gaussian_amplitude * np.sin(phase)

            tone += layer_signal
            total_amplitude += gaussian_amplitude

        # Normalize for consistent amplitude
        if total_amplitude > 0:
            tone = tone / total_amplitude * 0.3

        # Apply smooth fade-in/out to reduce clicks
        fade_samples = min(int(0.02 * self.fs), n_samples // 4)
        if fade_samples > 0:
            fade_window = 0.5 * (1 - np.cos(np.pi * np.linspace(0, 1, fade_samples)))
            tone[:fade_samples] *= fade_window
            tone[-fade_samples:] *= fade_window[::-1]

        return tone

    def _generate_physical_scale(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate physical chromatic scale for control condition.

        Uses the same multi-layer timbral structure as Shepard tones, but without
        octave cycling - the pitch actually goes up/down.
        """
        direction = params["direction"]
        sigma_oct = params["sigma_oct"]
        layers = params["layers"]
        step_semitone = params["step_semitone"]
        steps_in_sequence = params["steps_in_sequence"]
        center_freq_hz = params["center_freq_hz"]
        step_dur_ms = params["step_dur_ms"]
        xfade_ms = params["xfade_ms"]

        step_samples = int(step_dur_ms * self.fs / 1000)
        xfade_samples = int(xfade_ms * self.fs / 1000)

        # Calculate total duration (crossfade OVERLAPS, so subtract)
        total_samples = steps_in_sequence * step_samples - (steps_in_sequence - 1) * xfade_samples
        sequence = np.zeros(total_samples)

        for step_idx in range(steps_in_sequence):
            # Calculate pitch for this step
            if direction == "up":
                pitch_offset_semitones = step_idx * step_semitone
            elif direction == "down":
                pitch_offset_semitones = -step_idx * step_semitone
            else:
                pitch_offset_semitones = 0

            # Generate multi-layer tone (same timbre as Shepard, but no cycling)
            step_tone = self._generate_physical_tone_step(
                center_freq_hz, pitch_offset_semitones, sigma_oct, layers, step_samples
            )

            # Calculate position in sequence (steps overlap by xfade_samples)
            step_start = step_idx * (step_samples - xfade_samples)
            step_end = step_start + step_samples

            # Add to sequence with crossfading
            if step_idx == 0:
                sequence[step_start:min(step_end, len(sequence))] = step_tone[:min(step_samples, len(sequence))]
            else:
                if xfade_samples > 0:
                    # Overlap region: [step_start, step_start + xfade_samples]
                    overlap_end = min(step_start + xfade_samples, len(sequence))

                    t_fade = np.linspace(0, 1, xfade_samples)
                    fade_out = np.sqrt(np.cos(t_fade * np.pi / 2))
                    fade_in = np.sqrt(np.sin(t_fade * np.pi / 2))

                    actual_xfade = overlap_end - step_start
                    if actual_xfade > 0:
                        sequence[step_start:overlap_end] *= fade_out[:actual_xfade]
                        sequence[step_start:overlap_end] += step_tone[:actual_xfade] * fade_in[:actual_xfade]

                    non_overlap_start = step_start + xfade_samples
                    non_overlap_end = min(step_end, len(sequence))
                    if non_overlap_start < non_overlap_end:
                        tone_start = xfade_samples
                        tone_end = tone_start + (non_overlap_end - non_overlap_start)
                        sequence[non_overlap_start:non_overlap_end] = step_tone[tone_start:tone_end]
                else:
                    sequence[step_start:min(step_end, len(sequence))] = step_tone[:min(step_samples, len(sequence) - step_start)]

        return sequence

    def _generate_constant_pitch(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate constant pitch for control condition.

        Uses the same multi-layer timbral structure as Shepard tones,
        but with no pitch movement at all.
        """
        sigma_oct = params["sigma_oct"]
        layers = params["layers"]
        center_freq_hz = params["center_freq_hz"]
        step_dur_ms = params["step_dur_ms"]
        steps_in_sequence = params["steps_in_sequence"]
        xfade_ms = params["xfade_ms"]

        step_samples = int(step_dur_ms * self.fs / 1000)
        xfade_samples = int(xfade_ms * self.fs / 1000)

        # Calculate total duration (crossfade OVERLAPS, so subtract)
        total_samples = steps_in_sequence * step_samples - (steps_in_sequence - 1) * xfade_samples
        sequence = np.zeros(total_samples)

        # Generate each step with constant pitch (0 offset)
        for step_idx in range(steps_in_sequence):
            step_tone = self._generate_physical_tone_step(
                center_freq_hz, 0, sigma_oct, layers, step_samples
            )

            # Calculate position in sequence (steps overlap by xfade_samples)
            step_start = step_idx * (step_samples - xfade_samples)
            step_end = step_start + step_samples

            if step_idx == 0:
                sequence[step_start:min(step_end, len(sequence))] = step_tone[:min(step_samples, len(sequence))]
            else:
                if xfade_samples > 0:
                    # Overlap region: [step_start, step_start + xfade_samples]
                    overlap_end = min(step_start + xfade_samples, len(sequence))

                    t_fade = np.linspace(0, 1, xfade_samples)
                    fade_out = np.sqrt(np.cos(t_fade * np.pi / 2))
                    fade_in = np.sqrt(np.sin(t_fade * np.pi / 2))

                    actual_xfade = overlap_end - step_start
                    if actual_xfade > 0:
                        sequence[step_start:overlap_end] *= fade_out[:actual_xfade]
                        sequence[step_start:overlap_end] += step_tone[:actual_xfade] * fade_in[:actual_xfade]

                    non_overlap_start = step_start + xfade_samples
                    non_overlap_end = min(step_end, len(sequence))
                    if non_overlap_start < non_overlap_end:
                        tone_start = xfade_samples
                        tone_end = tone_start + (non_overlap_end - non_overlap_start)
                        sequence[non_overlap_start:non_overlap_end] = step_tone[tone_start:tone_end]
                else:
                    sequence[step_start:min(step_end, len(sequence))] = step_tone[:min(step_samples, len(sequence) - step_start)]

        return sequence

    def generate_stimulus(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate complete stimulus based on parameters."""
        # Generate main Shepard tone sequence
        shepard_sequence = self.generate_shepard_sequence(params)

        # Apply smooth fade-in and fade-out to the sequence (500ms each)
        fade_duration_ms = 500
        fade_samples = int(fade_duration_ms * self.fs / 1000)
        fade_samples = min(fade_samples, len(shepard_sequence) // 4)  # Max 25% of signal

        if fade_samples > 0:
            # Raised cosine fade for smooth transitions
            fade_in = 0.5 * (1 - np.cos(np.pi * np.linspace(0, 1, fade_samples)))
            fade_out = 0.5 * (1 + np.cos(np.pi * np.linspace(0, 1, fade_samples)))
            shepard_sequence[:fade_samples] *= fade_in
            shepard_sequence[-fade_samples:] *= fade_out

        # Add brief silence at beginning and end
        context_samples = int(0.1 * self.fs)  # 100ms context
        final_signal = np.concatenate([
            np.zeros(context_samples),
            shepard_sequence,
            np.zeros(context_samples)
        ])

        # Apply level roving if specified
        level_roving_db = params.get("level_roving_db", 0)
        if level_roving_db > 0:
            level_change_db = np.random.uniform(-level_roving_db, level_roving_db)
            level_factor = 10 ** (level_change_db / 20)
            final_signal *= level_factor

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
    
    def generate_looped_stimulus(self, params: Dict[str, Any], num_loops: int = 3) -> np.ndarray:
        """Generate looped stimulus for infinite playback experience."""
        # Generate loopable Shepard tone sequence
        looped_sequence = self.generate_loopable_shepard_sequence(params, num_loops)

        # Apply smooth fade-in and fade-out to the sequence (500ms each)
        fade_duration_ms = 500
        fade_samples = int(fade_duration_ms * self.fs / 1000)
        fade_samples = min(fade_samples, len(looped_sequence) // 4)  # Max 25% of signal

        if fade_samples > 0:
            # Raised cosine fade for smooth transitions
            fade_in = 0.5 * (1 - np.cos(np.pi * np.linspace(0, 1, fade_samples)))
            fade_out = 0.5 * (1 + np.cos(np.pi * np.linspace(0, 1, fade_samples)))
            looped_sequence[:fade_samples] *= fade_in
            looped_sequence[-fade_samples:] *= fade_out

        # Add brief silence at beginning and end
        context_samples = int(0.1 * self.fs)  # 100ms context
        final_signal = np.concatenate([
            np.zeros(context_samples),
            looped_sequence,
            np.zeros(context_samples)
        ])

        # Apply level roving if specified
        level_roving_db = params.get("level_roving_db", 0)
        if level_roving_db > 0:
            level_change_db = np.random.uniform(-level_roving_db, level_roving_db)
            level_factor = 10 ** (level_change_db / 20)
            final_signal *= level_factor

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
            
    def generate_from_csv(self, csv_path: str, miniset_only: bool = False):
        """Generate all stimuli from CSV file."""
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        # Filter for miniset if requested
        if miniset_only:
            rows = [r for r in rows if str(r.get('is_miniset', False)).lower() in ['true', '1']]

        desc = "Shepard Tone (miniset)" if miniset_only else "Shepard Tone"
        for row in tqdm(rows, desc=desc):
            stimulus_id = row['stimulus_id']
            params_json = row['parameters']

            try:
                params = json.loads(params_json)
                # Generate regular stimulus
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

                # Generate looped version for main conditions (not control conditions)
                if not params.get("is_physical_scale", False) and not params.get("is_constant_pitch", False):
                    # Generate 3-loop version for better illusion experience
                    looped_audio = self.generate_looped_stimulus(params, num_loops=3)

                    # Save looped version with different suffix
                    looped_stimulus_id = f"{stimulus_id}_loop"
                    looped_params = params.copy()
                    looped_params["is_looped"] = True
                    looped_params["num_loops"] = 3

                    self.save_stimulus(looped_stimulus_id, looped_audio, looped_params)

            except Exception as e:
                tqdm.write(f"Error generating {stimulus_id}: {e}")
                continue

def main():
    """Main function to generate Shepard tone data."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Generate Shepard tone illusion data")
    parser.add_argument("--miniset", action="store_true", 
                       help="Generate only miniset (reduced number of samples)")
    args = parser.parse_args()
    
    # Look for CSV file in meta directory
    csv_path = str(REPO_ROOT / "meta" / "shepard_tone.csv")
    
    if not os.path.exists(csv_path):
        print(f"CSV file not found: {csv_path}")
        print("Please run meta/shepard_tone_meta.py first to generate the CSV file.")
        return
        
    generator = ShepardToneGenerator()
    generator.generate_from_csv(csv_path, miniset_only=args.miniset)

if __name__ == "__main__":
    main()
