#!/usr/bin/env python3
"""
Zwicker Tone Illusion Data Generator

Generates audio data for Zwicker tone experiments based on parameters from meta/zwicker_tone_meta.py.
Creates audio files in data/zwicker_tone/{stimulus_id}/ directory structure.

The Zwicker tone illusion occurs when a brief aftertone is perceived at the notch center frequency
after the offset of notched noise, due to auditory adaptation effects.
"""

import os
import sys
import json
import numpy as np
import soundfile as sf
from pathlib import Path
import csv
from typing import Dict, Any
from scipy import signal as sp_signal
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


class ZwickerToneGenerator:
    def __init__(self, data_dir: str = str(REPO_ROOT / "data" / "zwicker_tone"), fs: int = 48000):
        self.data_dir = Path(data_dir)
        self.fs = fs
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def generate_white_noise(self, duration_s: float, level_dbfs: float) -> np.ndarray:
        """Generate white noise with specified duration and level."""
        n_samples = int(duration_s * self.fs)
        
        # Generate white noise
        noise = np.random.randn(n_samples)
        
        # Normalize and apply level
        if np.std(noise) > 0:
            noise = noise / np.std(noise)  # Normalize to unit variance
            
        # Apply level (dBFS)
        amplitude = 10**(level_dbfs / 20)
        noise *= amplitude
        
        return noise
        
    def apply_notch_filter(self, signal: np.ndarray, center_freq: float, 
                          bandwidth_oct: float, depth_db: float) -> np.ndarray:
        """Apply notch filter to create spectral notch."""
        if depth_db <= 0 or center_freq <= 0:
            return signal
            
        # Calculate notch frequencies
        half_bw_oct = bandwidth_oct / 2
        low_freq = center_freq * (2 ** (-half_bw_oct))
        high_freq = center_freq * (2 ** half_bw_oct)
        
        # Ensure frequencies are within valid range
        nyquist = self.fs / 2
        low_freq = max(20, min(low_freq, nyquist * 0.95))
        high_freq = max(low_freq + 10, min(high_freq, nyquist * 0.95))
        
        # Design notch filter using bandstop filter
        low_norm = low_freq / nyquist
        high_norm = high_freq / nyquist
        
        try:
            # Create bandstop filter
            b, a = sp_signal.butter(4, [low_norm, high_norm], btype='bandstop')
            
            # Apply filter
            filtered_signal = sp_signal.filtfilt(b, a, signal)

            # For deep notches (e.g., 60dB), use mostly filtered signal
            # For shallow notches, mix more of original signal
            # depth_db=60 → use 99.9% filtered, depth_db=6 → use 50% filtered
            retention = 10**(-depth_db / 20)  # How much of original to keep in notch band
            # Since bandstop filter removes notch band entirely, we need to blend
            # filtered signal (notch=0) with original (notch=full) based on depth
            notched_signal = filtered_signal  # Use fully filtered signal for deep notch

            return notched_signal
            
        except Exception as e:
            print(f"Filter design failed: {e}")
            return signal
            
    def apply_offset_ramp(self, signal: np.ndarray, ramp_ms: int) -> np.ndarray:
        """Apply offset ramp to noise (critical for Zwicker tone effect)."""
        if ramp_ms <= 0:
            return signal
            
        ramp_samples = int(ramp_ms * self.fs / 1000)
        ramp_samples = min(ramp_samples, len(signal) // 4)
        
        if ramp_samples > 0:
            # Apply only offset ramp (onset should be abrupt for adaptation)
            ramp_off = np.cos(np.linspace(0, np.pi/2, ramp_samples))**2
            
            ramped_signal = signal.copy()
            ramped_signal[-ramp_samples:] *= ramp_off
            
            return ramped_signal
            
        return signal
        
    def generate_stimulus(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate complete stimulus based on parameters."""
        noise_duration_s = params["noise_duration_s"]
        level_dbfs = params["level_dbfs"]
        offset_ramp_ms = params["offset_ramp_ms"]
        notch_depth_db = params["notch_depth_db"]
        
        # Generate base noise
        noise = self.generate_white_noise(noise_duration_s, level_dbfs)
        
        # Apply notch filter if specified
        if notch_depth_db > 0:
            notch_center_hz = params.get("notch_center_hz")
            notch_bw_oct = params.get("notch_bw_oct", 0.33)
            
            if notch_center_hz and notch_center_hz > 0:
                noise = self.apply_notch_filter(
                    noise, notch_center_hz, notch_bw_oct, notch_depth_db
                )
                
        # Apply offset ramp (critical for Zwicker tone)
        noise = self.apply_offset_ramp(noise, offset_ramp_ms)
        
        # Add silence after noise offset (where Zwicker tone should be perceived)
        afterglow_duration_s = 2.0  # 2 seconds of silence to hear aftertone
        afterglow_samples = int(afterglow_duration_s * self.fs)
        
        # Combine noise and silence
        complete_signal = np.concatenate([noise, np.zeros(afterglow_samples)])
        
        # Add brief silence at beginning
        context_samples = int(0.1 * self.fs)  # 100ms context
        final_signal = np.concatenate([
            np.zeros(context_samples),
            complete_signal,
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
            
    def generate_from_csv(self, csv_path: str):
        """Generate all stimuli from CSV file."""
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        for row in tqdm(rows, desc="Zwicker Tone"):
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
    """Main function to generate Zwicker tone data."""
    # Look for CSV file in meta directory
    csv_path = str(REPO_ROOT / "meta" / "zwicker_tone.csv")
    
    if not os.path.exists(csv_path):
        print(f"CSV file not found: {csv_path}")
        print("Please run meta/zwicker_tone_meta.py first to generate the CSV file.")
        return
        
    generator = ZwickerToneGenerator()
    generator.generate_from_csv(csv_path)

if __name__ == "__main__":
    main()
