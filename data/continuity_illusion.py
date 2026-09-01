#!/usr/bin/env python3
"""
Continuity Illusion Data Generator

Generates audio data for continuity illusion experiments based on parameters from meta/continuity_illusion_meta.py.
Creates audio files in data/continuity_illusion/{stimulus_id}/ directory structure.

The continuity illusion occurs when a brief gap in a target sound is 'filled in' by an overlapping masker,
making the target sound appear continuous even when it has a gap.
"""

import os
import sys
import json
import numpy as np
import soundfile as sf
from pathlib import Path
import csv
from typing import Dict, Any, Tuple
import librosa
from tqdm import tqdm

# Deterministic per-stimulus seeding: without it the noise carriers differ on
# every run, so the same meta row cannot be re-rendered identically.
sys.path.insert(0, str(Path(__file__).resolve().parent / "_common"))
try:
    from seeding import seed_stimulus
except ImportError:                                  # seeding is optional
    def seed_stimulus(stimulus_id):
        return None


# 도레미파솔라시도 음계 (C4-C5)
NOTE_FREQUENCIES = {
    "C4": 261.63,  # 도
    "D4": 293.66,  # 레
    "E4": 329.63,  # 미
    "F4": 349.23,  # 파
    "G4": 392.00,  # 솔
    "A4": 440.00,  # 라
    "B4": 493.88,  # 시
    "C5": 523.25,  # 도
}

# Repo root, resolved relative to this file so the code is machine-independent
REPO_ROOT = Path(__file__).resolve().parents[1]


class ContinuityIllusionGenerator:
    def __init__(self, data_dir: str = str(REPO_ROOT / "data" / "continuity_illusion"), fs: int = 48000):
        self.data_dir = Path(data_dir)
        self.fs = fs
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def generate_tone(self, frequency: float, duration_s: float) -> np.ndarray:
        """Generate pure tone at specified frequency."""
        n_samples = int(duration_s * self.fs)
        t = np.linspace(0, duration_s, n_samples, endpoint=False)
        signal = np.sin(2 * np.pi * frequency * t)
        # Normalize
        signal = signal / np.max(np.abs(signal)) * 0.7
        return signal

    def generate_target_signal(self, signal_type: str, duration_s: float, note: str = None) -> np.ndarray:
        """Generate the target signal based on signal type."""
        n_samples = int(duration_s * self.fs)

        if signal_type == "tone_scale" and note is not None:
            # Pure tone at specified note frequency
            freq = NOTE_FREQUENCIES.get(note, 440.0)
            return self.generate_tone(freq, duration_s)

        if signal_type == "tone_1k":
            # Pure tone at 1 kHz
            t = np.linspace(0, duration_s, n_samples, endpoint=False)
            signal = np.sin(2 * np.pi * 1000 * t)
            
        elif signal_type == "speech_syllable_ah":
            # Synthesized vowel /ah/ using formant synthesis
            t = np.linspace(0, duration_s, n_samples, endpoint=False)
            # Formant frequencies for /ah/: F1=730Hz, F2=1090Hz, F3=2440Hz
            f1, f2, f3 = 730, 1090, 2440
            # Create formant resonances using bandpass filtering of harmonics
            fundamental = 120  # Hz
            signal = np.zeros(n_samples)
            
            # Add harmonics up to Nyquist
            for h in range(1, int(self.fs // 2 // fundamental)):
                freq = h * fundamental
                if freq < self.fs // 2:
                    harmonic = np.sin(2 * np.pi * freq * t)
                    # Apply formant shaping (simplified)
                    if abs(freq - f1) < 200:
                        harmonic *= 2.0  # Boost F1
                    elif abs(freq - f2) < 300:
                        harmonic *= 1.5  # Boost F2
                    elif abs(freq - f3) < 400:
                        harmonic *= 1.2  # Boost F3
                    signal += harmonic / h  # Natural harmonic rolloff
                        
        elif signal_type == "narrowband_noise_1k_pm200":
            # Narrowband noise centered at 1kHz ±200Hz
            noise = np.random.randn(n_samples)
            # Bandpass filter 800-1200 Hz
            from scipy import signal as sp_signal
            nyquist = self.fs / 2
            low = 800 / nyquist
            high = 1200 / nyquist
            b, a = sp_signal.butter(4, [low, high], btype='band')
            signal = sp_signal.filtfilt(b, a, noise)
            
        else:
            raise ValueError(f"Unknown signal type: {signal_type}")
            
        # Normalize to prevent clipping
        signal = signal / np.max(np.abs(signal)) * 0.7
        return signal
        
    def generate_masker(self, masker_type: str, duration_s: float, target_signal: np.ndarray) -> np.ndarray:
        """Generate masker signal."""
        n_samples = int(duration_s * self.fs)
        
        if masker_type == "wideband_noise":
            # White noise
            masker = np.random.randn(n_samples)
            
        elif masker_type == "narrowband_noise_match":
            # Match the target signal's spectral characteristics
            noise = np.random.randn(n_samples)
            # Use target signal's spectrum as template
            target_fft = np.fft.fft(target_signal[:min(len(target_signal), n_samples)])
            target_magnitude = np.abs(target_fft)
            noise_fft = np.fft.fft(noise)
            # Shape noise to match target spectrum
            shaped_fft = noise_fft * target_magnitude / np.abs(noise_fft)
            masker = np.real(np.fft.ifft(shaped_fft))
            
        elif masker_type == "narrowband_noise_mismatch":
            # Deliberately off-band noise (2-4 kHz when target is ~1kHz)
            noise = np.random.randn(n_samples)
            from scipy import signal as sp_signal
            nyquist = self.fs / 2
            low = 2000 / nyquist
            high = 4000 / nyquist
            b, a = sp_signal.butter(4, [low, high], btype='band')
            masker = sp_signal.filtfilt(b, a, noise)

        elif masker_type == "pink_noise":
            # Pink noise (1/f noise) - more natural sounding
            white = np.random.randn(n_samples)
            # Apply 1/f filter in frequency domain
            fft = np.fft.rfft(white)
            freqs = np.fft.rfftfreq(n_samples, 1/self.fs)
            freqs[0] = 1  # Avoid division by zero
            fft = fft / np.sqrt(freqs)  # 1/f amplitude = 1/sqrt(f) power
            masker = np.fft.irfft(fft, n_samples)

        else:
            masker = np.zeros(n_samples)
            
        # Normalize
        if np.max(np.abs(masker)) > 0:
            masker = masker / np.max(np.abs(masker)) * 0.7
        return masker
        
    def apply_gap(self, signal: np.ndarray, gap_ms: int, gap_start_ratio: float = 0.5) -> np.ndarray:
        """Apply gap to signal at specified position."""
        if gap_ms <= 0:
            return signal
            
        gap_samples = int(gap_ms * self.fs / 1000)
        gap_start = int(len(signal) * gap_start_ratio - gap_samples // 2)
        gap_end = gap_start + gap_samples
        
        # Ensure gap is within signal bounds
        gap_start = max(0, gap_start)
        gap_end = min(len(signal), gap_end)
        
        gapped_signal = signal.copy()
        gapped_signal[gap_start:gap_end] = 0
        
        return gapped_signal
        
    def apply_ramp(self, signal: np.ndarray, ramp_ms: int) -> np.ndarray:
        """Apply onset/offset ramps to signal."""
        if ramp_ms <= 0:
            return signal
            
        ramp_samples = int(ramp_ms * self.fs / 1000)
        ramp_samples = min(ramp_samples, len(signal) // 4)  # Max 25% of signal
        
        if ramp_samples > 0:
            # Hann window ramps
            ramp_on = np.sin(np.linspace(0, np.pi/2, ramp_samples))**2
            ramp_off = np.sin(np.linspace(np.pi/2, 0, ramp_samples))**2
            
            ramped_signal = signal.copy()
            ramped_signal[:ramp_samples] *= ramp_on
            ramped_signal[-ramp_samples:] *= ramp_off
            return ramped_signal
            
        return signal
        
    def mix_signals(self, target: np.ndarray, masker: np.ndarray, snr_db: float, 
                   overlap_ms: int, alignment: str) -> np.ndarray:
        """Mix target and masker signals with specified SNR and timing."""
        if len(masker) == 0:
            return target
            
        # Calculate masker level based on SNR
        target_rms = np.sqrt(np.mean(target**2))
        masker_rms = np.sqrt(np.mean(masker**2))
        
        if masker_rms > 0:
            snr_linear = 10**(snr_db / 20)
            masker_gain = target_rms / (masker_rms * snr_linear)
            masker = masker * masker_gain
        
        # Determine masker timing
        overlap_samples = int(overlap_ms * self.fs / 1000)
        
        if alignment == "aligned":
            # Masker covers the gap region plus overlap
            masker_start = len(target) // 2 - len(masker) // 2
        elif alignment == "misaligned":
            # Masker is offset to not effectively cover the gap
            masker_start = len(target) // 4  # Start earlier
        else:
            masker_start = 0
            
        # Create output signal
        output_len = max(len(target), masker_start + len(masker))
        output = np.zeros(output_len)
        
        # Add target
        output[:len(target)] += target
        
        # Add masker
        masker_end = masker_start + len(masker)
        if masker_start >= 0 and masker_start < output_len:
            actual_masker_end = min(masker_end, output_len)
            actual_masker_len = actual_masker_end - masker_start
            output[masker_start:actual_masker_end] += masker[:actual_masker_len]
            
        return output
        
    def generate_stimulus(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate complete stimulus based on parameters with repetitive beep-noise pattern."""
        # Extract parameters
        signal_type = params["signal"]
        include_gap = params["include_gap"]
        gap_ms = params["gap_ms"]
        masker_type = params["masker"]
        snr_db = params.get("snr_db", 0)
        overlap_ms = params["masker_overlap_ms_each_side"]
        ramp_ms = params["masker_ramp_ms"]
        alignment = params["alignment"]
        context_ms = params["context_ms_each_side"]
        clip_duration_s = params["clip_duration_s"]
        note_sequence = params.get("note_sequence", None)  # List of notes like ["C4", "E4", "G4", ...]

        # Calculate durations for repetitive pattern
        context_s = context_ms / 1000
        available_duration_s = clip_duration_s - 2 * context_s

        # Define repetitive pattern: beep (150ms) -> gap+masker -> beep -> gap+masker -> beep
        beep_duration_ms = 150
        beep_duration_s = beep_duration_ms / 1000
        gap_duration_s = gap_ms / 1000
        masker_duration_s = (gap_ms + 2 * overlap_ms) / 1000

        # Calculate number of repetitions that fit in available duration
        pattern_duration_s = beep_duration_s + gap_duration_s  # One beep + one gap
        n_beeps = max(3, int(available_duration_s / pattern_duration_s))  # At least 3 beeps
        # Never emit more beeps than the declared note_sequence: the extra beeps
        # used to fall back to a hard-coded A4 that appears nowhere in
        # parameters.json, so the metadata misdescribed the rendered audio.
        if note_sequence:
            n_beeps = min(n_beeps, len(note_sequence))

        # Build the repetitive pattern
        pattern_segments = []

        for i in range(n_beeps):
            # Get note for this beep
            if note_sequence and i < len(note_sequence):
                note = note_sequence[i]
            else:
                note = "A4"  # Default fallback

            # Generate beep with the specified note
            beep = self.generate_target_signal(signal_type, beep_duration_s, note=note)

            # Add beep
            pattern_segments.append(beep.copy())
            
            # Add gap with masker (except after the last beep)
            if i < n_beeps - 1:
                if include_gap and gap_ms > 0:
                    # Create gap (silence)
                    gap_samples = int(gap_duration_s * self.fs)
                    gap_segment = np.zeros(gap_samples)
                    
                    # Generate masker if needed
                    if masker_type != "none" and masker_type is not None:
                        masker = self.generate_masker(masker_type, masker_duration_s, beep)
                        masker = self.apply_ramp(masker, ramp_ms)
                        
                        # Calculate masker level based on SNR
                        beep_rms = np.sqrt(np.mean(beep**2))
                        masker_rms = np.sqrt(np.mean(masker**2))
                        
                        if masker_rms > 0:
                            snr_linear = 10**(snr_db / 20)
                            masker_gain = beep_rms / (masker_rms * snr_linear)
                            masker = masker * masker_gain
                        
                        # Position masker based on alignment
                        if alignment == "aligned":
                            # Masker covers the gap region
                            masker_start_in_gap = max(0, (len(gap_segment) - len(masker)) // 2)
                            masker_end_in_gap = min(len(gap_segment), masker_start_in_gap + len(masker))
                            gap_segment[masker_start_in_gap:masker_end_in_gap] += masker[:masker_end_in_gap-masker_start_in_gap]
                        elif alignment == "misaligned":
                            # Masker is offset to not effectively cover the gap
                            masker_start_in_gap = len(gap_segment) // 4  # Start earlier in gap
                            masker_end_in_gap = min(len(gap_segment), masker_start_in_gap + len(masker))
                            if masker_end_in_gap > masker_start_in_gap:
                                gap_segment[masker_start_in_gap:masker_end_in_gap] += masker[:masker_end_in_gap-masker_start_in_gap]
                    
                    pattern_segments.append(gap_segment)
                else:
                    # No gap case - beeps abut directly. This branch previously
                    # inserted a fixed 50 ms silence, which made control_no_gap the
                    # MOST discontinuous condition in the set (150 ms of unmasked
                    # silence per stimulus) even though it is labelled "continuous"
                    # and serves as the continuity reference.
                    pass
        
        # Concatenate all segments
        mixed = np.concatenate(pattern_segments)
        
        # Add context (silence) at beginning and end
        context_samples = int(context_s * self.fs)
        final_signal = np.concatenate([
            np.zeros(context_samples),
            mixed,
            np.zeros(context_samples)
        ])
        
        # Final normalization and clipping prevention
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

        for row in tqdm(rows, desc="Continuity Illusion"):
            stimulus_id = row['stimulus_id']
            params_json = row['parameters']

            try:
                params = json.loads(params_json)
                seed_stimulus(stimulus_id)
                audio_data = self.generate_stimulus(params)

                # Extract control and miniset information from CSV row
                is_control = row.get('is_control', 'False').lower() == 'true'
                is_miniset = str(row.get('is_miniset', False)).lower() in ['true', '1']

                self.save_stimulus(stimulus_id, audio_data, params, is_control, is_miniset)

            except Exception as e:
                tqdm.write(f"Error generating {stimulus_id}: {e}")
                continue

def main():
    """Main function to generate continuity illusion data."""
    # Look for CSV file in meta directory
    csv_path = str(REPO_ROOT / "meta" / "continuity_illusion.csv")
    
    if not os.path.exists(csv_path):
        print(f"CSV file not found: {csv_path}")
        print("Please run meta/continuity_illusion_meta.py first to generate the CSV file.")
        return
        
    generator = ContinuityIllusionGenerator()
    generator.generate_from_csv(csv_path)

if __name__ == "__main__":
    main()
