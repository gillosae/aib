#!/usr/bin/env python3
"""
Temporal Gap Detection Research Experiment CSV Generator

Generates comprehensive experimental design CSV for research-grade temporal gap detection experiments.
Based on psychoacoustic research methodology with proper controls for confounding factors.

Experimental Design Features:
- Forced-choice procedure with sinusoidal markers
- Frequency separations: F1 vs F2 (0%, 2%, 5%, 24%, 50%)
- Gap durations: 1-90ms (adaptive range based on research findings)
- Masking noise conditions to minimize gating transients
- Randomized marker durations and onset phases
- Control conditions (no-gap, clear-gap)
- Roex filter modeling capability

Task format: Two-interval forced choice (2IFC) or Yes/No gap detection
Response options: {yes, no} or {Interval 1, Interval 2}

References:
- Gap detection thresholds with frequency-separated markers
- Roex filter model (7% bandwidth)
- Minimization of gating transient and duration cues
"""

import csv
import itertools
import json
import random
import numpy as np
from pathlib import Path

# 재현성을 위한 global seed 고정
random.seed(42)

class TemporalGapResearchDesign:
    def __init__(self):
        # Research parameters based on the referenced paper
        self.f1_frequencies = [500, 1000, 1500, 2000, 4000]  # Hz, 5 frequencies (논문: 500-4000Hz)
        self.frequency_separations = [0.0, 0.02, 0.05, 0.24, 0.50]  # 5 separations (논문: 0%, 2%, 5%, 24%, 50%)
        self.gap_durations = [5, 8, 12, 16, 24, 32, 48, 64, 90]  # ms, 9 durations (논문: 5-90ms)
        self.marker_durations = [200, 300]  # ms, 2 durations
        self.noise_levels = [0, 10, 20]  # dB SNR, 3 levels
        
        # Experimental design parameters
        self.miniset_percentage = 0.10  # 10% of conditions for quick testing
        self.control_percentage = 0.20  # 20% of main conditions get controls
        
    def calculate_f2_frequency(self, f1: float, separation_percent: float) -> float:
        """Calculate F2 frequency based on F1 and percentage separation."""
        if separation_percent == 0.0:
            return f1
        else:
            return f1 * (1 + separation_percent)
            
    def estimate_gap_threshold(self, f1: float, f2: float, noise_level: float) -> float:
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
        
    def calculate_difficulty(self, gap_duration: float, freq_separation: float, noise_level: float) -> str:
        """Calculate difficulty level of the condition."""
        estimated_threshold = self.estimate_gap_threshold(1000, 1000 * (1 + freq_separation), noise_level)
        
        if gap_duration >= estimated_threshold * 2:
            return "easy"
        elif gap_duration >= estimated_threshold:
            return "medium"
        else:
            return "hard"
            
    def create_balanced_miniset(self, all_combinations, target_percentage=0.15, random_seed=42):
        """Create a balanced miniset that ensures all parameter values are well represented."""
        random.seed(random_seed)
        np.random.seed(random_seed)
        
        # Calculate target size
        target_size = max(1, int(len(all_combinations) * target_percentage))
        
        # Group combinations by each parameter value to ensure balanced representation
        param_groups = {}
        for combo in all_combinations:
            f1, freq_sep, gap_dur, marker_dur, noise_level = combo
            
            # Group by each parameter
            for i, value in enumerate(combo):
                key = (i, value)
                if key not in param_groups:
                    param_groups[key] = []
                param_groups[key].append(combo)
        
        # Start with empty selection
        selected = set()
        remaining = set(all_combinations)
        
        # First, ensure each parameter value appears at least once
        for (param_idx, param_value), combos in param_groups.items():
            if not any(combo[param_idx] == param_value for combo in selected):
                # Select one combination that has this parameter value
                available_combos = [c for c in combos if c in remaining]
                if available_combos:
                    chosen = random.choice(available_combos)
                    selected.add(chosen)
                    remaining.discard(chosen)
        
        # Fill remaining slots randomly
        while len(selected) < target_size and remaining:
            chosen = random.choice(list(remaining))
            selected.add(chosen)
            remaining.discard(chosen)
        
        return selected
        
    def generate_experimental_conditions(self):
        """Generate all experimental conditions."""
        conditions = []
        condition_id = 1
        
        # Generate all main condition combinations
        all_main_combinations = list(itertools.product(
            self.f1_frequencies, 
            self.frequency_separations,
            self.gap_durations,
            self.marker_durations,
            self.noise_levels
        ))
        
        # Create balanced miniset
        miniset_combinations = self.create_balanced_miniset(
            all_main_combinations, 
            target_percentage=self.miniset_percentage
        )
        
        print(f"Generated {len(all_main_combinations)} total combinations")
        print(f"Selected {len(miniset_combinations)} for miniset ({self.miniset_percentage*100:.1f}%)")
        
        # Generate main experimental conditions
        for f1, freq_sep, gap_dur, marker_dur, noise_level in all_main_combinations:
            f2 = self.calculate_f2_frequency(f1, freq_sep)
            
            # Determine if this is in the miniset
            is_miniset = (f1, freq_sep, gap_dur, marker_dur, noise_level) in miniset_combinations
            
            condition = {
                "stimulus_id": f"TGD_{condition_id:04d}",
                "illusion_name": "Temporal gap detection",
                "condition": "main",
                "parameters": json.dumps({
                    "condition_type": "main",
                    "f1_hz": f1,
                    "f2_hz": f2,
                    "frequency_separation_percent": freq_sep,
                    "gap_duration_ms": gap_dur,
                    "marker_duration_ms": marker_dur,
                    "noise_level_db": noise_level,
                    "randomize_marker_duration": True,
                    "randomize_onset_phase": True
                }),
                "label_set": "yes|no",
                "gt_label": "yes",  # gap actually exists in the audio
                "illusion_label": "no",  # but listener fails to perceive it due to noise/freq separation
                "is_miniset": "True" if is_miniset else "False",
                "question": "Did you hear a brief silent break between the two tones? (yes/no)",
                "is_control": False,
                # Design columns for analysis
                "f1_hz": f1,
                "f2_hz": f2,
                "frequency_separation_percent": freq_sep,
                "gap_duration_ms": gap_dur,
                "marker_duration_ms": marker_dur,
                "noise_level_db": noise_level,
                "expected_threshold_ms": self.estimate_gap_threshold(f1, f2, noise_level),
                "difficulty_level": self.calculate_difficulty(gap_dur, freq_sep, noise_level)
            }
            conditions.append(condition)
            condition_id += 1
            
        # Generate control conditions for a subset of main conditions
        control_sample_size = int(len(all_main_combinations) * self.control_percentage)
        random.seed(42)
        control_combinations = random.sample(all_main_combinations, control_sample_size)
        
        for f1, freq_sep, gap_dur, marker_dur, noise_level in control_combinations:
            f2 = self.calculate_f2_frequency(f1, freq_sep)
            is_miniset = (f1, freq_sep, gap_dur, marker_dur, noise_level) in miniset_combinations
            
            # No-gap control condition
            no_gap_condition = {
                "stimulus_id": f"TGD_{condition_id:04d}",
                "illusion_name": "Temporal gap detection",
                "condition": "control_no_gap",
                "parameters": json.dumps({
                    "condition_type": "control_no_gap",
                    "f1_hz": f1,
                    "f2_hz": f2,
                    "frequency_separation_percent": freq_sep,
                    "gap_duration_ms": 0,  # No gap
                    "marker_duration_ms": marker_dur,
                    "noise_level_db": noise_level,
                    "randomize_marker_duration": False,
                    "randomize_onset_phase": False
                }),
                "label_set": "yes|no",
                "gt_label": "no",  # control: same as illusion_label
                "illusion_label": "no",
                "is_miniset": "True" if is_miniset else "False",
                "question": "Did you hear a brief silent break between the two tones?",
                "is_control": True,
                # Design columns
                "f1_hz": f1,
                "f2_hz": f2,
                "frequency_separation_percent": freq_sep,
                "gap_duration_ms": 0,
                "marker_duration_ms": marker_dur,
                "noise_level_db": noise_level,
                "expected_threshold_ms": 0,
                "difficulty_level": "control"
            }
            conditions.append(no_gap_condition)
            condition_id += 1
            
            # Clear gap control condition
            clear_gap_condition = {
                "stimulus_id": f"TGD_{condition_id:04d}",
                "illusion_name": "Temporal gap detection",
                "condition": "control_clear_gap",
                "parameters": json.dumps({
                    "condition_type": "control_clear_gap",
                    "f1_hz": f1,
                    "f2_hz": f2,
                    "frequency_separation_percent": freq_sep,
                    "gap_duration_ms": 80,  # Large, easily detectable gap
                    "marker_duration_ms": marker_dur,
                    "noise_level_db": 0,  # No noise for clear detection
                    "randomize_marker_duration": False,
                    "randomize_onset_phase": False
                }),
                "label_set": "yes|no",
                "gt_label": "yes",  # control: same as illusion_label
                "illusion_label": "yes",
                "is_miniset": "True" if is_miniset else "False",
                "question": "Did you hear a brief silent break between the two tones?",
                "is_control": True,
                # Design columns
                "f1_hz": f1,
                "f2_hz": f2,
                "frequency_separation_percent": freq_sep,
                "gap_duration_ms": 80,
                "marker_duration_ms": marker_dur,
                "noise_level_db": 0,
                "expected_threshold_ms": 0,
                "difficulty_level": "control"
            }
            conditions.append(clear_gap_condition)
            condition_id += 1
            
        return conditions
        
    def save_to_csv(self, conditions, output_path):
        """Save conditions to CSV file."""
        fieldnames = [
            "illusion_name", "stimulus_id", "condition", "is_control", "is_miniset",
            "label_set", "gt_label", "illusion_label", "question", "parameters"
        ]
        
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_ALL, extrasaction='ignore')
            writer.writeheader()
            for condition in conditions:
                writer.writerow(condition)
                
        print(f"CSV file written: {output_path}")
        
    def print_statistics(self, conditions):
        """Print statistics about the generated conditions."""
        print(f"\nTotal conditions: {len(conditions)}")
        
        # Condition breakdown
        condition_counts = {}
        for condition in conditions:
            cond_type = condition["condition"]
            condition_counts[cond_type] = condition_counts.get(cond_type, 0) + 1
            
        print("\nCondition breakdown:")
        for cond_type, count in condition_counts.items():
            print(f"  {cond_type}: {count}")
            
        # Miniset breakdown
        miniset_count = sum(1 for c in conditions if c["is_miniset"] == "True")
        print(f"\nMiniset conditions: {miniset_count} ({miniset_count/len(conditions)*100:.1f}%)")
        
        # Difficulty distribution (main conditions only)
        main_conditions = [c for c in conditions if c["condition"] == "main_experiment"]
        difficulty_dist = {}
        for condition in main_conditions:
            diff = condition["difficulty_level"]
            difficulty_dist[diff] = difficulty_dist.get(diff, 0) + 1
            
        print(f"\nDifficulty distribution (main conditions):")
        for diff, count in difficulty_dist.items():
            print(f"  {diff}: {count}")
            
        # Parameter ranges
        print(f"\nParameter ranges:")
        print(f"  F1 frequencies: {sorted(set(c['f1_hz'] for c in main_conditions))} Hz")
        print(f"  Gap durations: {sorted(set(c['gap_duration_ms'] for c in main_conditions))} ms")
        print(f"  Frequency separations: {sorted(set(c['frequency_separation_percent'] for c in main_conditions))}")
        print(f"  Noise levels: {sorted(set(c['noise_level_db'] for c in main_conditions))} dB")
        
        # Response balance
        gap_present = sum(1 for c in conditions if c["illusion_label"] == "yes")
        no_gap = sum(1 for c in conditions if c["illusion_label"] == "no")
        print(f"\nResponse balance:")
        print(f"  yes: {gap_present}")
        print(f"  no: {no_gap}")
        print(f"  Ratio: {gap_present/no_gap:.2f}" if no_gap > 0 else "  Ratio: N/A")

def main():
    """Generate research-grade temporal gap detection experimental design."""
    output_path = str(Path(__file__).resolve().parents[1] / "meta" / "temporal_gap.csv")
    
    print("Generating research-grade temporal gap detection experimental design...")
    
    designer = TemporalGapResearchDesign()
    conditions = designer.generate_experimental_conditions()
    designer.save_to_csv(conditions, output_path)
    designer.print_statistics(conditions)
    
    print(f"\nExperimental design complete!")
    print(f"Use this CSV with: python data/temporal_gap.py --mode csv --csv {output_path}")
    print(f"Or generate directly with: python data/temporal_gap.py --mode research")

if __name__ == "__main__":
    main()
