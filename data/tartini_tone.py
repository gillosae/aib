#!/usr/bin/env python3
"""
Tartini Tone (Combination Tone) Data Generator

Generates audio data for Tartini tone experiments based on parameters from meta/tartini_tone_meta.py.
Creates audio files in data/tartini_tone/{stimulus_id}/ directory structure.

Tartini tones are combination tones (difference tones) perceived due to cochlear nonlinearity
when two pure tones are presented simultaneously at sufficient levels.
"""

import os
import sys
import json
import numpy as np
import soundfile as sf
from pathlib import Path
import csv
from typing import Dict, Any, Optional
from scipy import signal as sp_signal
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


class TartiniToneGenerator:
    def __init__(self, data_dir: str = str(REPO_ROOT / "data" / "tartini_tone"), fs: int = 48000):
        self.data_dir = Path(data_dir)
        self.fs = fs
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def generate_two_tone_complex(self, f1_hz: float, f2_hz: float, 
                                level_db_spl: float, duration_ms: int,
                                ramp_ms: int = 5) -> np.ndarray:
        """Generate two-tone complex that produces Tartini tone."""
        duration_s = duration_ms / 1000
        n_samples = int(duration_s * self.fs)
        t = np.linspace(0, duration_s, n_samples, endpoint=False)
        
        # Generate the two primary tones
        tone1 = np.sin(2 * np.pi * f1_hz * t)
        tone2 = np.sin(2 * np.pi * f2_hz * t)
        
        # Combine tones
        complex_tone = tone1 + tone2
        
        # Apply level (simplified - just amplitude scaling)
        # In real implementation, this would be calibrated to actual SPL
        amplitude = 10**((level_db_spl - 60) / 20) * 0.5  # Rough calibration
        complex_tone *= amplitude
        
        # Apply onset/offset ramps
        if ramp_ms > 0:
            ramp_samples = int(ramp_ms * self.fs / 1000)
            ramp_samples = min(ramp_samples, n_samples // 4)
            
            if ramp_samples > 0:
                # Hann window ramps
                ramp_on = np.sin(np.linspace(0, np.pi/2, ramp_samples))**2
                ramp_off = np.sin(np.linspace(np.pi/2, 0, ramp_samples))**2
                
                complex_tone[:ramp_samples] *= ramp_on
                complex_tone[-ramp_samples:] *= ramp_off
                
        return complex_tone
        
    def generate_single_tone(self, freq_hz: float, level_db_spl: float, 
                           duration_ms: int, ramp_ms: int = 5) -> np.ndarray:
        """Generate single pure tone for control conditions."""
        duration_s = duration_ms / 1000
        n_samples = int(duration_s * self.fs)
        t = np.linspace(0, duration_s, n_samples, endpoint=False)
        
        # Generate tone
        tone = np.sin(2 * np.pi * freq_hz * t)
        
        # Apply level
        amplitude = 10**((level_db_spl - 60) / 20) * 0.5
        tone *= amplitude
        
        # Apply ramps
        if ramp_ms > 0:
            ramp_samples = int(ramp_ms * self.fs / 1000)
            ramp_samples = min(ramp_samples, n_samples // 4)
            
            if ramp_samples > 0:
                ramp_on = np.sin(np.linspace(0, np.pi/2, ramp_samples))**2
                ramp_off = np.sin(np.linspace(np.pi/2, 0, ramp_samples))**2
                
                tone[:ramp_samples] *= ramp_on
                tone[-ramp_samples:] *= ramp_off
                
        return tone
        
    def generate_masking_noise(self, center_freq: float, bandwidth_factor: float,
                             level_db: float, duration_ms: int) -> np.ndarray:
        """Generate narrowband masking noise."""
        duration_s = duration_ms / 1000
        n_samples = int(duration_s * self.fs)
        
        # Generate white noise
        noise = np.random.randn(n_samples)
        
        # Calculate bandwidth (simplified ERB calculation)
        erb_hz = 24.7 * (4.37 * center_freq / 1000 + 1)
        bandwidth_hz = erb_hz * bandwidth_factor
        
        # Bandpass filter the noise
        nyquist = self.fs / 2
        low_freq = max(20, center_freq - bandwidth_hz / 2)
        high_freq = min(nyquist * 0.95, center_freq + bandwidth_hz / 2)
        
        if low_freq < high_freq:
            low_norm = low_freq / nyquist
            high_norm = high_freq / nyquist
            
            b, a = sp_signal.butter(4, [low_norm, high_norm], btype='band')
            noise = sp_signal.filtfilt(b, a, noise)
            
        # Apply level
        amplitude = 10**((level_db - 60) / 20) * 0.5
        noise *= amplitude
        
        # Normalize to prevent clipping
        if np.max(np.abs(noise)) > 0:
            noise = noise / np.max(np.abs(noise)) * amplitude
            
        return noise
        
    def add_probe_tone(self, signal: np.ndarray, probe_freq: float, 
                      probe_level_db: float) -> np.ndarray:
        """Add probe tone for control conditions."""
        if probe_freq is None or probe_freq <= 0:
            return signal
            
        # Generate probe tone
        t = np.linspace(0, len(signal)/self.fs, len(signal), endpoint=False)
        probe_amplitude = 10**((probe_level_db - 60) / 20) * 0.5
        probe = probe_amplitude * np.sin(2 * np.pi * probe_freq * t)
        
        # Add to signal
        return signal + probe
        
    def apply_masking(self, signal: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        """Apply masking based on masker mode."""
        masker_mode = params.get("masker_mode", "none")
        
        if masker_mode == "none":
            return signal
            
        f1_hz = params["f1_hz"]
        f2_hz = params["f2_hz"]
        duration_ms = params["duration_ms"]
        masker_snr_db = params.get("masker_snr_db", -10)
        bandwidth_factor = params.get("masker_bandwidth_factor", 1/3)
        level_db_spl = params["level_db_spl"]
        
        # Calculate masker level (SNR relative to primaries)
        masker_level_db = level_db_spl - masker_snr_db
        
        if masker_mode == "NB_at_f2_minus_f1":
            # Mask the f2-f1 difference tone
            masker_freq = abs(f2_hz - f1_hz)
        elif masker_mode == "NB_at_2f1_minus_f2":
            # Mask the 2f1-f2 difference tone
            masker_freq = abs(2*f1_hz - f2_hz)
        else:
            return signal
            
        # Generate masking noise
        masker = self.generate_masking_noise(
            masker_freq, bandwidth_factor, masker_level_db, duration_ms
        )
        
        # Ensure same length
        min_len = min(len(signal), len(masker))
        return signal[:min_len] + masker[:min_len]
        
    def generate_stimulus(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate complete stimulus based on parameters."""
        control_type = params.get("control_type")
        
        if control_type == "positive_probe_at_DP":
            # Add probe tone at difference frequency
            signal = self.generate_two_tone_complex(
                params["f1_hz"], params["f2_hz"], 
                params["level_db_spl"], params["duration_ms"], params["ramp_ms"]
            )
            signal = self.add_probe_tone(
                signal, params["added_probe_freq"], params["added_probe_level_db"]
            )
            
        elif control_type == "negative_far_probe":
            # Add probe tone at frequency far from DP
            signal = self.generate_two_tone_complex(
                params["f1_hz"], params["f2_hz"],
                params["level_db_spl"], params["duration_ms"], params["ramp_ms"]
            )
            if params.get("added_probe_freq"):
                signal = self.add_probe_tone(
                    signal, params["added_probe_freq"], params["added_probe_level_db"]
                )
                
        elif control_type == "masker_only":
            # Present only masking noise
            masker_freq = params["masker_freq"]
            masker_level_db = params["masker_level_db"]
            bandwidth_factor = params["masker_bandwidth_factor"]
            
            signal = self.generate_masking_noise(
                masker_freq, bandwidth_factor, masker_level_db, params["duration_ms"]
            )
            
        elif control_type == "single_primary_f1":
            # Present only f1
            signal = self.generate_single_tone(
                params["f1_hz"], params["level_db_spl"], 
                params["duration_ms"], params["ramp_ms"]
            )
            
        elif control_type == "single_primary_f2":
            # Present only f2
            signal = self.generate_single_tone(
                params["f2_hz"], params["level_db_spl"],
                params["duration_ms"], params["ramp_ms"]
            )
            
        else:
            # Main condition: two-tone complex
            signal = self.generate_two_tone_complex(
                params["f1_hz"], params["f2_hz"],
                params["level_db_spl"], params["duration_ms"], params["ramp_ms"]
            )
            
            # Apply masking if specified
            signal = self.apply_masking(signal, params)
            
        # Add brief silence at beginning and end
        context_samples = int(0.1 * self.fs)  # 100ms context
        final_signal = np.concatenate([
            np.zeros(context_samples),
            signal,
            np.zeros(context_samples)
        ])
        
        # Final normalization to prevent clipping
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
            
    def generate_from_csv(self, csv_path: str, miniset_only: bool = False):
        """Generate all stimuli from CSV file."""
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        # Filter for miniset if requested
        if miniset_only:
            rows = [r for r in rows if str(r.get('is_miniset', False)).lower() in ['true', '1']]

        desc = "Tartini Tone (miniset)" if miniset_only else "Tartini Tone"
        for row in tqdm(rows, desc=desc):
            stimulus_id = row['stimulus_id']
            params_json = row['parameters']

            try:
                params = json.loads(params_json)
                seed_stimulus(stimulus_id)
                audio_data = self.generate_stimulus(params)
                # Extract control and miniset information from CSV row
                is_control = row.get("is_control", "False").lower() == "true"
                is_miniset = str(row.get('is_miniset', False)).lower() in ['true', '1']

                self.save_stimulus(stimulus_id, audio_data, params, is_control, is_miniset)

            except Exception as e:
                tqdm.write(f"Error generating {stimulus_id}: {e}")
                continue

def main():
    """Main function to generate Tartini tone data."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Generate Tartini tone illusion data")
    parser.add_argument("--miniset", action="store_true",
                       help="Generate only miniset (reduced number of samples)")
    args = parser.parse_args()

    # Look for CSV file in meta directory
    csv_path = str(REPO_ROOT / "meta" / "tartini_tone.csv")

    if not os.path.exists(csv_path):
        print(f"CSV file not found: {csv_path}")
        print("Please run meta/tartini_tone_meta.py first to generate the CSV file.")
        return

    generator = TartiniToneGenerator()
    generator.generate_from_csv(csv_path, miniset_only=args.miniset)

if __name__ == "__main__":
    main()
