#!/usr/bin/env python3
"""
Missing Fundamental Illusion Data Generator

Generates audio data for missing fundamental experiments based on parameters from meta/missing_fundamental_meta.py.
Creates audio files in data/missing_fundamental/{stimulus_id}/ directory structure.

The missing fundamental illusion occurs when a complex tone with missing fundamental frequency
is perceived to have the same pitch as a pure tone at the fundamental frequency.
"""

import os
import sys
import json
import numpy as np
import soundfile as sf
from pathlib import Path
import csv
from typing import Dict, Any, List
import random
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


class MissingFundamentalGenerator:
    def __init__(self, data_dir: str = str(REPO_ROOT / "data" / "missing_fundamental"), fs: int = 48000):
        self.data_dir = Path(data_dir)
        self.fs = fs
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def generate_complex_tone(self, virtual_f0: float, harmonics: List[int], 
                            rolloff_db_per_oct: float, stretch_percent: float,
                            phase_pattern: str, f0_presence_db: str, duration_ms: int) -> np.ndarray:
        """Generate complex tone with specified harmonics."""
        duration_s = duration_ms / 1000
        n_samples = int(duration_s * self.fs)
        t = np.linspace(0, duration_s, n_samples, endpoint=False)
        
        signal = np.zeros(n_samples)
        
        # Calculate stretch factor
        stretch_factor = 1 + stretch_percent / 100
        
        # Generate harmonics
        for h in harmonics:
            freq = virtual_f0 * h * stretch_factor
            
            # Skip if frequency is too high
            if freq >= self.fs / 2:
                continue
                
            # Calculate amplitude with rolloff
            octaves_above_f0 = np.log2(h)
            rolloff_factor = 10 ** (-rolloff_db_per_oct * octaves_above_f0 / 20)
            amplitude = rolloff_factor
            
            # Generate phase
            if phase_pattern == "Flat":
                phase = 0
            elif phase_pattern == "Peaky":
                # Random phase for each harmonic
                phase = np.random.uniform(0, 2 * np.pi)
            else:
                phase = 0
                
            # Add harmonic to signal
            harmonic_signal = amplitude * np.sin(2 * np.pi * freq * t + phase)
            signal += harmonic_signal
            
        # Add fundamental if present
        if f0_presence_db != "Missing":
            f0_level_db = float(f0_presence_db)
            f0_amplitude = 10 ** (f0_level_db / 20)
            f0_signal = f0_amplitude * np.sin(2 * np.pi * virtual_f0 * t)
            signal += f0_signal
            
        # Apply onset/offset ramps
        ramp_samples = int(0.01 * self.fs)  # 10ms ramps
        if ramp_samples > 0:
            ramp_on = np.sin(np.linspace(0, np.pi/2, ramp_samples))**2
            ramp_off = np.sin(np.linspace(np.pi/2, 0, ramp_samples))**2
            signal[:ramp_samples] *= ramp_on
            signal[-ramp_samples:] *= ramp_off
            
        # Normalize
        if np.max(np.abs(signal)) > 0:
            signal = signal / np.max(np.abs(signal)) * 0.7
            
        return signal
        
    def generate_pure_tone(self, frequency: float, duration_ms: int) -> np.ndarray:
        """Generate pure tone."""
        duration_s = duration_ms / 1000
        n_samples = int(duration_s * self.fs)
        t = np.linspace(0, duration_s, n_samples, endpoint=False)
        
        signal = 0.7 * np.sin(2 * np.pi * frequency * t)
        
        # Apply onset/offset ramps
        ramp_samples = int(0.01 * self.fs)  # 10ms ramps
        if ramp_samples > 0:
            ramp_on = np.sin(np.linspace(0, np.pi/2, ramp_samples))**2
            ramp_off = np.sin(np.linspace(np.pi/2, 0, ramp_samples))**2
            signal[:ramp_samples] *= ramp_on
            signal[-ramp_samples:] *= ramp_off
            
        return signal
        
    def apply_level_roving(self, signal: np.ndarray, rov_db: float) -> np.ndarray:
        """Apply random level roving."""
        if rov_db > 0:
            # Random level change within ±rov_db
            level_change_db = np.random.uniform(-rov_db, rov_db)
            level_factor = 10 ** (level_change_db / 20)
            return signal * level_factor
        return signal
        
    def make_harmonics_list(self, H_tag: str) -> List[int]:
        """Convert H_tag to list of harmonics."""
        if H_tag == "3-11":
            return list(range(3, 12))
        elif H_tag == "6-14":
            return list(range(6, 15))
        elif H_tag == "10-18":
            return list(range(10, 19))
        elif H_tag == "pure_tone":
            return []  # No harmonics for pure tone
        else:
            raise ValueError(f"Unknown H_tag: {H_tag}")
            
    def generate_pair_stimulus(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate pair stimulus (A and B with ISI)."""
        # Extract pair parameters
        A_params = params["A"]
        B_params = params["B"]
        isi_ms = params["isi_ms"]
        level_rov_db = params["level_rov_db"]
        
        # Generate signal A
        if A_params["type"] == "complex":
            harmonics = self.make_harmonics_list(A_params["H_tag"])
            signal_A = self.generate_complex_tone(
                virtual_f0=A_params["virtual_f0"],
                harmonics=harmonics,
                rolloff_db_per_oct=A_params["rolloff_db_per_oct"],
                stretch_percent=A_params["stretch_percent"],
                phase_pattern=A_params["phase_pattern"],
                f0_presence_db=A_params["f0_presence_db"],
                duration_ms=A_params["duration_ms"]
            )
        else:  # pure tone
            signal_A = self.generate_pure_tone(
                frequency=A_params["frequency"],
                duration_ms=A_params["duration_ms"]
            )
            
        # Generate signal B
        if B_params["type"] == "complex":
            harmonics = self.make_harmonics_list(B_params["H_tag"])
            signal_B = self.generate_complex_tone(
                virtual_f0=B_params["virtual_f0"],
                harmonics=harmonics,
                rolloff_db_per_oct=B_params["rolloff_db_per_oct"],
                stretch_percent=B_params["stretch_percent"],
                phase_pattern=B_params["phase_pattern"],
                f0_presence_db=B_params["f0_presence_db"],
                duration_ms=B_params["duration_ms"]
            )
        else:  # pure tone
            signal_B = self.generate_pure_tone(
                frequency=B_params["frequency"],
                duration_ms=B_params["duration_ms"]
            )
            
        # Apply level roving independently to A and B
        signal_A = self.apply_level_roving(signal_A, level_rov_db)
        signal_B = self.apply_level_roving(signal_B, level_rov_db)
        
        # Create ISI (inter-stimulus interval)
        isi_samples = int(isi_ms * self.fs / 1000)
        isi_silence = np.zeros(isi_samples)
        
        # Concatenate A + ISI + B
        pair_signal = np.concatenate([signal_A, isi_silence, signal_B])
        
        # Add brief silence at beginning and end
        context_samples = int(0.1 * self.fs)  # 100ms context
        final_signal = np.concatenate([
            np.zeros(context_samples),
            pair_signal,
            np.zeros(context_samples)
        ])
        
        # Final normalization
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

        desc = "Missing Fundamental (miniset)" if miniset_only else "Missing Fundamental"
        for row in tqdm(rows, desc=desc):
            stimulus_id = row['stimulus_id']
            params_json = row['parameters']

            try:
                params = json.loads(params_json)
                seed_stimulus(stimulus_id)
                audio_data = self.generate_pair_stimulus(params)

                # Extract control and miniset information from CSV row
                is_control = row.get('is_control', 'False').lower() == 'true'
                is_miniset = str(row.get('is_miniset', False)).lower() in ['true', '1']

                self.save_stimulus(stimulus_id, audio_data, params, is_control, is_miniset)

            except Exception as e:
                tqdm.write(f"Error generating {stimulus_id}: {e}")
                continue

def main():
    """Main function to generate missing fundamental data."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Generate missing fundamental illusion data")
    parser.add_argument("--miniset", action="store_true", 
                       help="Generate only miniset (reduced number of samples)")
    args = parser.parse_args()
    
    # Look for CSV file in meta directory
    csv_path = str(REPO_ROOT / "meta" / "missing_fundamental.csv")
    
    if not os.path.exists(csv_path):
        print(f"CSV file not found: {csv_path}")
        print("Please run meta/missing_fundamental_meta.py first to generate the CSV file.")
        return
        
    generator = MissingFundamentalGenerator()
    generator.generate_from_csv(csv_path, miniset_only=args.miniset)

if __name__ == "__main__":
    main()
