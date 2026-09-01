#!/usr/bin/env python3
"""
Temporal Gap Detection Experiment Generator

Generates audio data for temporal gap detection experiments based on psychoacoustic research.
Implements forced-choice procedure with sinusoidal markers of same or different frequencies.

Based on research methodology from gap detection threshold studies:
- Forced-choice procedure with adaptive gap duration
- Sinusoidal markers with frequency separations (F1 vs F2)
- Continuous noise masker to minimize gating transients
- Random onset phase for second sinusoid
- Roex filter modeling capability

References:
- Gap detection thresholds with frequency-separated markers
- Minimization of gating transient and duration cues
- Roex filter model fitting (7% bandwidth)
"""

import os
import sys
import json
import numpy as np
import soundfile as sf
from pathlib import Path
import csv
from typing import Dict, Any, Tuple
from scipy import signal
from scipy.signal import butter, filtfilt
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


class TemporalGapGenerator:
    def __init__(self, data_dir: str = str(REPO_ROOT / "data" / "temporal_gap"), fs: int = 48000):
        self.data_dir = Path(data_dir)
        self.fs = fs
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Research parameters from the paper
        self.f1_frequencies = [500, 1000, 1500, 2000, 4000]  # Hz, first marker frequencies
        self.frequency_separations = [0.0, 0.02, 0.05, 0.24, 0.50]  # Percentage differences for F2
        self.gap_durations = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25, 32, 40, 50, 64, 80, 90]  # ms
        self.marker_durations = [200, 300, 400]  # ms, duration of each marker (increased for better perception)
        self.noise_levels = [0, 10, 20, 30]  # dB SNR for masking noise
        
    def generate_sinusoidal_marker(self, frequency: float, duration_ms: float, 
                                 onset_phase: float = 0.0, ramp_ms: float = 5.0) -> np.ndarray:
        """Generate sinusoidal marker with specified onset phase and ramping."""
        duration_s = duration_ms / 1000
        n_samples = int(duration_s * self.fs)
        t = np.linspace(0, duration_s, n_samples, endpoint=False)
        
        # Generate sinusoid with specified onset phase
        marker = np.sin(2 * np.pi * frequency * t + onset_phase)
        
        # Apply onset/offset ramps to minimize spectral splatter
        ramp_samples = int(ramp_ms * self.fs / 1000)
        if ramp_samples > 0 and len(marker) > 2 * ramp_samples:
            # Raised cosine ramps
            ramp_on = 0.5 * (1 - np.cos(np.pi * np.arange(ramp_samples) / ramp_samples))
            ramp_off = 0.5 * (1 - np.cos(np.pi * (ramp_samples - np.arange(ramp_samples)) / ramp_samples))
            
            marker[:ramp_samples] *= ramp_on
            marker[-ramp_samples:] *= ramp_off
            
        return marker
        
    def generate_masking_noise(self, duration_s: float, noise_type: str = 'white', 
                             filter_params: Dict = None) -> np.ndarray:
        """Generate masking noise (white, pink, or bandpass filtered)."""
        n_samples = int(duration_s * self.fs)
        
        if noise_type == 'white':
            noise = np.random.randn(n_samples)
        elif noise_type == 'pink':
            # Generate pink noise using filtering
            white_noise = np.random.randn(n_samples)
            # Simple pink noise filter (1/f characteristic)
            b, a = butter(1, 0.1, btype='low')
            noise = filtfilt(b, a, white_noise)
        elif noise_type == 'bandpass' and filter_params:
            # Generate bandpass filtered noise
            white_noise = np.random.randn(n_samples)
            low_freq = filter_params.get('low_freq', 100)
            high_freq = filter_params.get('high_freq', 8000)
            nyquist = self.fs / 2
            low = low_freq / nyquist
            high = high_freq / nyquist
            b, a = butter(4, [low, high], btype='band')
            noise = filtfilt(b, a, white_noise)
        else:
            noise = np.random.randn(n_samples)
            
        # Normalize noise
        noise = noise / np.sqrt(np.mean(noise**2))
        return noise
        
    def calculate_f2_frequency(self, f1: float, separation_percent: float) -> float:
        """Calculate F2 frequency based on F1 and percentage separation."""
        if separation_percent == 0.0:
            return f1
        else:
            return f1 * (1 + separation_percent)
            
    def generate_gap_detection_stimulus(self, f1: float, f2: float, gap_duration_ms: float,
                                      marker_duration_ms: float, noise_level_db: float = 0,
                                      randomize_marker_duration: bool = True,
                                      randomize_onset_phase: bool = True) -> Tuple[np.ndarray, Dict]:
        """
        Generate gap detection stimulus following research methodology.
        
        Args:
            f1: Frequency of first marker (Hz)
            f2: Frequency of second marker (Hz) 
            gap_duration_ms: Duration of gap between markers (ms)
            marker_duration_ms: Base duration of each marker (ms)
            noise_level_db: SNR of masking noise (dB, 0 = no noise)
            randomize_marker_duration: Whether to randomize marker durations
            randomize_onset_phase: Whether to randomize onset phase of second marker
            
        Returns:
            Tuple of (audio_signal, metadata_dict)
        """
        
        # Randomize marker durations if specified (to minimize duration cues)
        if randomize_marker_duration:
            marker1_duration = marker_duration_ms + np.random.uniform(-20, 20)  # ±20ms variation
            marker2_duration = marker_duration_ms + np.random.uniform(-20, 20)
        else:
            marker1_duration = marker2_duration = marker_duration_ms
            
        # Generate random onset phase for second marker if specified
        if randomize_onset_phase:
            phase2 = np.random.uniform(0, 2 * np.pi)
        else:
            phase2 = 0.0
            
        # Generate markers
        marker1 = self.generate_sinusoidal_marker(f1, marker1_duration, onset_phase=0.0)
        marker2 = self.generate_sinusoidal_marker(f2, marker2_duration, onset_phase=phase2)
        
        # Calculate gap in samples
        gap_samples = int(gap_duration_ms * self.fs / 1000)
        
        # Construct stimulus: marker1 + gap + marker2
        stimulus = np.concatenate([marker1, np.zeros(gap_samples), marker2])
        
        # Add masking noise if specified
        if noise_level_db > 0:
            total_duration_s = len(stimulus) / self.fs
            # Generate continuous noise that spans the entire stimulus
            noise = self.generate_masking_noise(total_duration_s, noise_type='white')
            
            # Ensure noise and stimulus have the same length
            if len(noise) != len(stimulus):
                if len(noise) > len(stimulus):
                    noise = noise[:len(stimulus)]
                else:
                    # Pad noise with zeros if it's shorter
                    noise = np.pad(noise, (0, len(stimulus) - len(noise)), mode='constant')
            
            # Calculate noise level based on SNR
            signal_rms = np.sqrt(np.mean(stimulus**2))
            if signal_rms > 0:  # Avoid division by zero
                noise_rms = signal_rms / (10**(noise_level_db/20))
                noise_std = np.sqrt(np.mean(noise**2))
                if noise_std > 0:  # Avoid division by zero
                    noise = noise * noise_rms / noise_std
            
            # Add noise to stimulus
            stimulus = stimulus + noise
            
        # Add longer silence at beginning and end for better perception
        silence_samples = int(0.5 * self.fs)  # 500ms (increased from 50ms)
        stimulus = np.concatenate([
            np.zeros(silence_samples),
            stimulus,
            np.zeros(silence_samples)
        ])
        
        # Normalize to prevent clipping
        max_amplitude = 0.8
        if np.max(np.abs(stimulus)) > 0:
            stimulus = stimulus / np.max(np.abs(stimulus)) * max_amplitude
            
        # Create metadata
        metadata = {
            'f1_hz': f1,
            'f2_hz': f2,
            'frequency_separation_percent': (f2 - f1) / f1 if f1 > 0 else 0,
            'gap_duration_ms': gap_duration_ms,
            'marker1_duration_ms': marker1_duration,
            'marker2_duration_ms': marker2_duration,
            'noise_level_db': noise_level_db,
            'onset_phase_marker2_rad': phase2,
            'total_duration_s': len(stimulus) / self.fs,
            'fs_hz': self.fs,
            'randomized_durations': randomize_marker_duration,
            'randomized_phase': randomize_onset_phase
        }
        
        return stimulus, metadata
    def generate_roex_filter_response(self, center_freq: float, bandwidth_percent: float = 0.07) -> Dict:
        """
        Generate roex (rounded exponential) filter response for modeling gap detection.
        
        Args:
            center_freq: Center frequency of the filter (Hz)
            bandwidth_percent: Filter bandwidth as percentage of center frequency (default 7%)
            
        Returns:
            Dictionary with filter parameters and response
        """
        # Calculate filter parameters
        bandwidth_hz = center_freq * bandwidth_percent
        
        # Roex filter parameters (simplified model)
        p = 4 * center_freq / bandwidth_hz  # Shape parameter
        
        # Frequency range for filter response
        freq_range = np.logspace(np.log10(center_freq/4), np.log10(center_freq*4), 1000)
        
        # Roex filter response: (1 + p*g) * exp(-p*g)
        # where g = |f - fc| / fc
        g = np.abs(freq_range - center_freq) / center_freq
        response = (1 + p * g) * np.exp(-p * g)
        
        return {
            'center_freq_hz': center_freq,
            'bandwidth_hz': bandwidth_hz,
            'bandwidth_percent': bandwidth_percent,
            'shape_parameter': p,
            'frequencies': freq_range,
            'response': response
        }
        
    def generate_stimulus(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate stimulus based on parameters (updated for research methodology)."""
        
        # Extract parameters with new naming convention
        f1 = params.get("f1_hz", params.get("carrier_freq_Hz", 1000))
        f2 = params.get("f2_hz", f1)  # Default to same frequency if not specified
        gap_duration_ms = params.get("gap_duration_ms", 10)
        marker_duration_ms = params.get("marker_duration_ms", 150)
        noise_level_db = params.get("noise_level_db", 0)
        
        # Control condition handling
        condition_type = params.get("condition_type", "main")
        
        if condition_type == "control_no_gap":
            # Generate continuous tone (no gap)
            total_duration_ms = 2 * marker_duration_ms + gap_duration_ms
            continuous_tone = self.generate_sinusoidal_marker(f1, total_duration_ms)
            
            # Add silence padding
            silence_samples = int(0.05 * self.fs)
            signal = np.concatenate([
                np.zeros(silence_samples),
                continuous_tone,
                np.zeros(silence_samples)
            ])
            
        elif condition_type == "control_clear_gap":
            # Generate stimulus with large, easily detectable gap
            large_gap_ms = max(64, gap_duration_ms * 4)  # At least 64ms gap
            signal, _ = self.generate_gap_detection_stimulus(
                f1, f2, large_gap_ms, marker_duration_ms, 
                noise_level_db=0,  # No noise for clear gap condition
                randomize_marker_duration=False,
                randomize_onset_phase=False
            )
            
        else:
            # Main experimental condition
            randomize_durations = params.get("randomize_marker_duration", True)
            randomize_phase = params.get("randomize_onset_phase", True)
            
            signal, _ = self.generate_gap_detection_stimulus(
                f1, f2, gap_duration_ms, marker_duration_ms,
                noise_level_db, randomize_durations, randomize_phase
            )
            
        # Final amplitude normalization
        max_amplitude = 0.7
        if np.max(np.abs(signal)) > 0:
            signal = signal / np.max(np.abs(signal)) * max_amplitude
            
        return signal
        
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
            
    def generate_research_experiment_design(self) -> list:
        """
        Generate complete experimental design following research methodology.
        
        Returns:
            List of parameter dictionaries for each experimental condition
        """
        conditions = []
        condition_id = 1
        
        # Main experimental conditions: F1 x frequency_separation x gap_duration x marker_duration x noise_level
        for f1 in self.f1_frequencies:
            for freq_sep in self.frequency_separations:
                f2 = self.calculate_f2_frequency(f1, freq_sep)
                
                for gap_dur in self.gap_durations:
                    for marker_dur in self.marker_durations:
                        for noise_level in self.noise_levels:
                            
                            # Main condition
                            condition = {
                                "stimulus_id": f"TGD_{condition_id:04d}",
                                "condition_type": "main",
                                "f1_hz": f1,
                                "f2_hz": f2,
                                "frequency_separation_percent": freq_sep,
                                "gap_duration_ms": gap_dur,
                                "marker_duration_ms": marker_dur,
                                "noise_level_db": noise_level,
                                "randomize_marker_duration": True,
                                "randomize_onset_phase": True,
                                "expected_threshold_ms": self._estimate_gap_threshold(f1, f2, noise_level),
                                "difficulty_level": self._calculate_difficulty(gap_dur, freq_sep, noise_level)
                            }
                            conditions.append(condition)
                            condition_id += 1
                            
        # Add control conditions (subset of main conditions)
        control_sample_size = min(50, len(conditions) // 10)  # 10% of main conditions
        np.random.seed(42)  # For reproducible sampling
        control_indices = np.random.choice(len(conditions), control_sample_size, replace=False)
        
        for idx in control_indices:
            base_condition = conditions[idx]
            
            # No-gap control
            no_gap_condition = base_condition.copy()
            no_gap_condition.update({
                "stimulus_id": f"TGD_{condition_id:04d}",
                "condition_type": "control_no_gap",
                "gap_duration_ms": 0,
                "randomize_marker_duration": False,
                "randomize_onset_phase": False
            })
            conditions.append(no_gap_condition)
            condition_id += 1
            
            # Clear gap control
            clear_gap_condition = base_condition.copy()
            clear_gap_condition.update({
                "stimulus_id": f"TGD_{condition_id:04d}",
                "condition_type": "control_clear_gap",
                "gap_duration_ms": 80,  # Large, easily detectable gap
                "noise_level_db": 0,  # No noise for clear detection
                "randomize_marker_duration": False,
                "randomize_onset_phase": False
            })
            conditions.append(clear_gap_condition)
            condition_id += 1
            
        return conditions
        
    def _estimate_gap_threshold(self, f1: float, f2: float, noise_level: float) -> float:
        """Estimate gap detection threshold based on frequency separation and noise."""
        # Base threshold (from research literature)
        base_threshold = 5.0  # ms
        
        # Frequency separation effect
        freq_sep = abs(f2 - f1) / f1 if f1 > 0 else 0
        if freq_sep > 0:
            # Threshold increases with frequency separation (up to 90ms for half octave)
            freq_factor = min(18, 1 + freq_sep * 170)  # Based on paper findings
            base_threshold *= freq_factor
            
        # Noise effect
        if noise_level > 0:
            noise_factor = 1 + (noise_level / 30)  # Increase threshold with noise
            base_threshold *= noise_factor
            
        return min(base_threshold, 90)  # Cap at 90ms as per paper
        
    def _calculate_difficulty(self, gap_duration: float, freq_separation: float, noise_level: float) -> str:
        """Calculate difficulty level of the condition."""
        estimated_threshold = self._estimate_gap_threshold(1000, 1000 * (1 + freq_separation), noise_level)
        
        if gap_duration >= estimated_threshold * 2:
            return "easy"
        elif gap_duration >= estimated_threshold:
            return "medium"
        else:
            return "hard"
        
    def generate_from_csv(self, csv_path: str):
        """Generate all stimuli from CSV file."""
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        for row in tqdm(rows, desc="Temporal Gap"):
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
        
    def generate_research_dataset(self, output_csv: str = None):
        """Generate complete research dataset with proper experimental design."""
        # Generate experimental design
        conditions = self.generate_research_experiment_design()

        # Generate audio stimuli
        for condition in tqdm(conditions, desc="Temporal Gap (research)"):
            try:
                audio_data = self.generate_stimulus(condition)

                # Extract control and miniset information from condition
                is_control = condition.get('condition_type', '') != 'main'
                is_miniset = str(condition.get('is_miniset', False)).lower() in ['true', '1']

                self.save_stimulus(condition['stimulus_id'], audio_data, condition, is_control, is_miniset)

            except Exception as e:
                tqdm.write(f"Error generating {condition['stimulus_id']}: {e}")
                continue

        # Save experimental design as CSV if requested
        if output_csv:
            self._save_experimental_design_csv(conditions, output_csv)
        
        # Print summary statistics
        self._print_dataset_summary(conditions)
        
    def _save_experimental_design_csv(self, conditions: list, csv_path: str):
        """Save experimental design to CSV file."""
        fieldnames = [
            'stimulus_id', 'condition_type', 'f1_hz', 'f2_hz', 'frequency_separation_percent',
            'gap_duration_ms', 'marker_duration_ms', 'noise_level_db', 
            'expected_threshold_ms', 'difficulty_level', 'randomize_marker_duration',
            'randomize_onset_phase'
        ]
        
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for condition in conditions:
                # Create row with only the fields we want in CSV
                row = {field: condition.get(field, '') for field in fieldnames}
                writer.writerow(row)
                
        print(f"Experimental design saved to: {csv_path}")
        
    def _print_dataset_summary(self, conditions: list):
        """Print summary statistics of the generated dataset."""
        print("\n=== Dataset Summary ===")
        
        # Condition type breakdown
        condition_types = {}
        for condition in conditions:
            ctype = condition['condition_type']
            condition_types[ctype] = condition_types.get(ctype, 0) + 1
            
        for ctype, count in condition_types.items():
            print(f"{ctype}: {count} conditions")
            
        # Difficulty distribution (main conditions only)
        main_conditions = [c for c in conditions if c['condition_type'] == 'main']
        difficulty_dist = {}
        for condition in main_conditions:
            diff = condition['difficulty_level']
            difficulty_dist[diff] = difficulty_dist.get(diff, 0) + 1
            
        print(f"\nDifficulty distribution (main conditions):")
        for diff, count in difficulty_dist.items():
            print(f"  {diff}: {count} conditions")
            
        # Frequency and gap duration ranges
        f1_values = sorted(set(c['f1_hz'] for c in main_conditions))
        gap_values = sorted(set(c['gap_duration_ms'] for c in main_conditions))
        
        print(f"\nF1 frequencies: {f1_values} Hz")
        print(f"Gap durations: {gap_values} ms")
        print(f"Frequency separations: {sorted(set(c['frequency_separation_percent'] for c in main_conditions))}")
        print(f"Noise levels: {sorted(set(c['noise_level_db'] for c in main_conditions))} dB")

def main():
    """Main function to generate temporal gap data."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate temporal gap detection stimuli')
    parser.add_argument('--mode', choices=['csv', 'research'], default='csv',
                       help='Generation mode: csv (from existing CSV) or research (generate research dataset)')
    parser.add_argument('--csv', default=str(REPO_ROOT / "meta" / "temporal_gap.csv"),
                       help='Path to CSV file (for csv mode)')
    parser.add_argument('--output-csv', 
                       help='Path to save experimental design CSV (for research mode)')
    
    args = parser.parse_args()
    
    generator = TemporalGapGenerator()
    
    if args.mode == 'csv':
        if not os.path.exists(args.csv):
            print(f"CSV file not found: {args.csv}")
            print("Please run meta/temporal_gap_meta.py first to generate the CSV file.")
            return
        generator.generate_from_csv(args.csv)
        
    elif args.mode == 'research':
        output_csv = args.output_csv or 'temporal_gap_research_design.csv'
        generator.generate_research_dataset(output_csv)

if __name__ == "__main__":
    main()
