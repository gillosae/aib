#!/usr/bin/env python3
"""
Shepard Tone Illusion CSV Generator

Generates comprehensive experimental design CSV for Shepard tone perception experiments.
1. main_illusion: Shepard tone with various parameters (illusion condition)
2. control_physical_scale: Real chromatic scale up/down (sensitivity control)
3. control_constant_pitch: Same pitch repeated (baseline condition)

"""

import csv
import itertools
import json
import random
import hashlib
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.improved_miniset_sampling import create_balanced_miniset_with_conditions

from pathlib import Path as _Path
REPO_ROOT = _Path(__file__).resolve().parents[1]

# 재현성을 위한 global seed 고정
random.seed(42)

# ==== Parameter grids ====

# direction: target direction for judgment task (자극은 up/down 두 버전 모두 합성)
direction_list = ["up", "down"]

# sigma_oct: gaussian width in octaves (폭이 넓으면 옥타브 경계 단서가 줄어 착시 매끈함↑)
# 모든 레이어가 충분히 들리도록 1.0-1.5로 설정 (모든 지정된 레이어가 동시에 들림)
sigma_oct_list = [1.0, 1.2, 1.5]

# layers: number of octave overlaps (층이 많을수록 에너지 누락/경계가 덜 보여 순환감↑)
# 기존 6-10개는 과도함. 4-6개로 줄이고 sigma_oct 증가로 실제 들리는 레이어 수 증가
layers_list = [4, 5, 6]

# step_semitone: step size in semitones (1이 표준, 0.5는 더 연속적, 2는 빠른 진행)
step_semitone_list = [0.5, 1.0, 2.0]

# steps_in_sequence: sequence length (충분한 반복으로 연속적 상승/하강 일루젼 경험)
steps_in_sequence_list = [24, 36, 48]  # 2-4 옥타브 반복으로 일루젼 효과 극대화

# center_freq_hz: spectral center frequency (가우시안의 μ, wrap 지점 조절)
center_freq_hz_list = [220, 440]

# crossfade_curve: note transition method (equal_power가 경계 매끈, linear는 경계감 약간 남음)
crossfade_curve_list = ["equal_power", "linear"]

# fine_jitter_cent: micro pitch jitter per step (20 cents 지터는 기계적 규칙성 단서 줄임)
fine_jitter_cent_list = [0, 20]

# stereo_mode: fixed to off (스테레오로 층을 벌리면 분리 단서가 생겨 착시가 깨질 수 있음)
stereo_mode = "off"  # Fixed

# ==== Synthesis parameters (fixed) ====
step_dur_ms = 200  # Each step duration (더 빠른 전환으로 부드러운 일루젼)
xfade_ms = 40     # Crossfade between steps (적절한 크로스페이드)
rms_ref_db = -12  # RMS reference level
level_roving_db = 3  # ±3 dB roving between trials

# ==== Output CSV path ====
out_path = str(REPO_ROOT / "meta" / "shepard_tone.csv")

# ==== Miniset helper ====
def create_balanced_miniset(all_combinations, target_percentage=0.1, random_seed=42):
    """Create a balanced miniset that ensures all parameter values are well represented.
    
    Args:
        all_combinations: List of all parameter combinations (tuples)
        target_percentage: Target percentage of combinations to include (default 10%)
        random_seed: Random seed for reproducibility
    
    Returns:
        Set of selected combinations
    """
    import random
    from collections import defaultdict
    
    random.seed(random_seed)
    
    # Calculate target size
    target_size = max(1, int(len(all_combinations) * target_percentage))
    
    # Parameter indices for shepard tone:
    # (direction, sigma_oct, layers, step_semitone, steps_in_sequence, center_freq_hz, crossfade_curve, fine_jitter_cent)
    param_names = ['direction', 'sigma_oct', 'layers', 'step_semitone', 'steps_in_sequence', 
                   'center_freq_hz', 'crossfade_curve', 'fine_jitter_cent']
    
    # Group combinations by each parameter value to ensure balanced representation
    param_groups = defaultdict(list)
    for combo in all_combinations:
        for i, value in enumerate(combo):
            param_groups[(i, value)].append(combo)
    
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

def is_miniset_combination(*, direction: str, sigma_oct: float, layers: int, 
                          step_semitone: float, steps_in_sequence: int, 
                          center_freq_hz: int, crossfade_curve: str, 
                          fine_jitter_cent: int) -> bool:
    """Check if combination is in the randomly selected miniset."""
    # This will be populated after miniset selection
    return (direction, sigma_oct, layers, step_semitone, steps_in_sequence, center_freq_hz, crossfade_curve, fine_jitter_cent) in miniset_combinations

# ==== Generate rows ====
rows = []
counter = 1

# Generate all parameter combinations
all_combinations = list(itertools.product(
    direction_list, sigma_oct_list, layers_list, step_semitone_list, 
    steps_in_sequence_list, center_freq_hz_list, crossfade_curve_list, fine_jitter_cent_list
))

# Separate main and control combinations for balanced miniset
main_combinations = all_combinations  # All combinations are main for Shepard tone
control_combinations = random.sample(all_combinations, len(all_combinations) // 5)  # 20% for control to achieve 4:1 ratio

# Create balanced minisets
param_names = ['direction', 'sigma_oct', 'layers', 'step_semitone', 'steps_in_sequence', 'center_freq_hz', 'crossfade_curve', 'fine_jitter_cent']
selected_main, selected_control = create_balanced_miniset_with_conditions(
    main_combinations=main_combinations,
    control_combinations=control_combinations,
    target_percentage=0.1,
    maintain_ratio=True,  # Maintain 4:1 to 5:1 ratio
    target_main_control_ratio=4.5,
    random_seed=42,
    param_names=param_names
)

miniset_main_set = set(selected_main)
miniset_control_set = set(selected_control)
control_set = set(control_combinations)

# Main illusion conditions
for direction, sigma_oct, layers, step_semitone, steps_in_sequence, center_freq_hz, crossfade_curve, fine_jitter_cent in all_combinations:
    
    params_base = {
        # Design-view parameters
        "direction": direction,
        "sigma_oct": sigma_oct,
        "layers": layers,
        "step_semitone": step_semitone,
        "steps_in_sequence": steps_in_sequence,
        "center_freq_hz": center_freq_hz,
        "crossfade_curve": crossfade_curve,
        "fine_jitter_cent": fine_jitter_cent,
        "stereo_mode": stereo_mode,
        # Synthesis parameters
        "step_dur_ms": step_dur_ms,
        "xfade_ms": xfade_ms,
        "rms_ref_db": rms_ref_db,
        "level_roving_db": level_roving_db,
        # Derived parameters
        "total_duration_s": (steps_in_sequence * step_dur_ms + (steps_in_sequence - 1) * xfade_ms) / 1000.0,
        "frequency_range_hz": [center_freq_hz / (2**(sigma_oct * 2)), center_freq_hz * (2**(sigma_oct * 2))],
    }
    
    combo = (direction, sigma_oct, layers, step_semitone, steps_in_sequence, center_freq_hz, crossfade_curve, fine_jitter_cent)
    miniset_flag = "True" if combo in miniset_main_set else "False"
    
    question = "Did the sequence seem to go up, go down, or stay the same? Answer with one word only: (up/down/same)"

    # Determine expected response based on direction
    if direction == "up":
        expected_response = "up"
    elif direction == "down":
        expected_response = "down"
    else:
        expected_response = "same"
    
    # Main illusion condition
    rows.append({
        "stimulus_id": f"ST_{counter:04d}",
        "illusion_name": "Shepard tone",
        "condition": "main",
        "parameters": json.dumps(params_base),
        "label_set": "up|down|same",
        "gt_label": "same",  # main: steady/same for 3-option illusions
        "illusion_label": expected_response,
        "is_miniset": miniset_flag,
        "question": question,
        "is_control": False
    })
    counter += 1
    
    # Generate control conditions only for selected combinations
    if combo in control_set:
        control_miniset_flag = "True" if combo in miniset_control_set else "False"
        # Control #1: Physical chromatic scale (positive control)
        params_control_physical = {
            **params_base,
            "layers": 1,  # Single layer to avoid illusion
            "sigma_oct": 0.0,  # No gaussian envelope
            "fine_jitter_cent": 0,  # No jitter for clear physical change
            "is_physical_scale": True,  # Flag for synthesis engine
            "scale_type": "chromatic",  # Chromatic scale
        }
        
        rows.append({
            "stimulus_id": f"ST_{counter:04d}",
            "illusion_name": "Shepard tone",
            "condition": "control_physical_scale",
            "parameters": json.dumps(params_control_physical),
            "label_set": "up|down|same",
            "gt_label": expected_response,  # control: same as illusion_label
            "illusion_label": expected_response,  # Same direction as main condition
            "is_miniset": control_miniset_flag,  # Same miniset status as main condition
            "question": question,
            "is_control": True
        })
        counter += 1
        
        # Control #2: Constant pitch (negative control)
        params_control_constant = {
            **params_base,
            "step_semitone": 0.0,  # No pitch change
            "layers": 1,  # Single layer
            "sigma_oct": 0.0,  # No gaussian envelope
            "fine_jitter_cent": 0,  # No jitter
            "is_constant_pitch": True,  # Flag for synthesis engine
        }
        
        rows.append({
            "stimulus_id": f"ST_{counter:04d}",
            "illusion_name": "Shepard tone",
            "condition": "control_constant_pitch",
            "parameters": json.dumps(params_control_constant),
            "label_set": "up|down|same",
            "gt_label": "same",  # control: same as illusion_label
            "illusion_label": "same",  # No pitch change
            "is_miniset": control_miniset_flag,  # Same miniset status as main condition
            "question": question,
            "is_control": True
        })
        counter += 1

# ==== Write CSV ====
fieldnames = [
    "illusion_name", "stimulus_id", "condition", "is_control", "is_miniset",
    "label_set", "gt_label", "illusion_label", "question", "parameters"
]

with open(out_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
    writer.writeheader()
    for row in rows:
        writer.writerow(row)

print(f"CSV file written: {out_path}")
print(f"Total rows: {len(rows)}")

# ==== Statistics ====
main_count = sum(1 for row in rows if row["condition"] == "main")
physical_count = sum(1 for row in rows if row["condition"] == "control_physical_scale")
constant_count = sum(1 for row in rows if row["condition"] == "control_constant_pitch")
control_count = physical_count + constant_count
miniset_count = sum(1 for row in rows if row["is_miniset"] == "True")

print(f"\nCondition breakdown:")
print(f"  Main conditions: {main_count}")
print(f"  Control physical scale: {physical_count}")
print(f"  Control constant pitch: {constant_count}")
print(f"  Total control: {control_count}")
print(f"  Main:Control ratio: {main_count/control_count:.1f}:1" if control_count > 0 else "  Main:Control ratio: inf:1")
print(f"  Miniset conditions: {miniset_count}")

# Verify parameter space
expected_main = len(direction_list) * len(sigma_oct_list) * len(layers_list) * len(step_semitone_list) * len(steps_in_sequence_list) * len(center_freq_hz_list) * len(crossfade_curve_list) * len(fine_jitter_cent_list)
expected_control = len(control_combinations) * 2  # 2 control types per selected combination
expected_total = expected_main + expected_control
print(f"\nParameter space verification:")
print(f"  Expected main conditions: {expected_main}")
print(f"  Actual main conditions: {main_count}")
print(f"  Expected control conditions: {expected_control}")
print(f"  Actual control conditions: {control_count}")
print(f"  Expected total conditions: {expected_total}")
print(f"  Actual total conditions: {len(rows)}")
print(f"  Main match: {'✓' if expected_main == main_count else '✗'}")
print(f"  Control match: {'✓' if expected_control == control_count else '✗'}")
print(f"  Total match: {'✓' if expected_total == len(rows) else '✗'}")

# Calculate miniset size
expected_miniset_main = 2 * 3 * 3 * 3 * 2 * 1 * 1 * 2  # Based on updated miniset criteria
print(f"  Expected miniset main: {expected_miniset_main}")
print(f"  Actual miniset total: {miniset_count}")

# Direction balance check
up_count = sum(1 for row in rows if row["illusion_label"] == "up")
down_count = sum(1 for row in rows if row["illusion_label"] == "down")
no_change_count = sum(1 for row in rows if row["illusion_label"] == "same")
print(f"\nDirection balance:")
print(f"  up: {up_count}")
print(f"  down: {down_count}")
print(f"  same: {no_change_count}")
print(f"  Balance ratio (up:down): {up_count/down_count:.2f}" if down_count > 0 else "  Balance ratio: N/A")