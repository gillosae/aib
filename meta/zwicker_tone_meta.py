#!/usr/bin/env python3
"""
Generate zwicker_tone.csv with a fixed parameter sweep.

Illusion: Zwicker tone (brief aftertone at the notch center after noise offset)
Conditions per parameter set:
  - notch                 -> illusion_label: aftertone:yes;band:<low|mid|high>
  - control_fullband      -> illusion_label: no

Columns:
  stimulus_id, illusion_name, condition, parameters(JSON), label_set, illusion_label
"""

import csv
import itertools
import json
import random

from pathlib import Path as _Path
REPO_ROOT = _Path(__file__).resolve().parents[1]

# 재현성을 위한 global seed 고정
random.seed(42)

# ===== Fixed parameter grid (mono-friendly) =====
# Notch center frequencies and widths
notch_center_hz_list = [1000, 1500, 2500, 3500]    # map to low/mid/high bands for labeling
notch_bw_oct_list    = [0.167, 0.33, 0.5]          # ~1/6, 1/3, 1/2 octave

# Noise duration & offset ramp
noise_seconds_list   = [4.0, 8.0, 12.0]            # exposure time (longer -> stronger adaptation)
offset_ramp_ms_list  = [0, 1, 3, 5]               # abrupt to slightly smoothed offset

# Overall level proxy (renderer to respect SPL safety)
level_dbfs_list      = [-24, -18, -12]            # design-time value; synthesis stage applies

# Notch depth for main condition
notch_depth_db_main  = 60                          # deep notch (~complete removal)

# Output path
out_path = str(REPO_ROOT / "meta" / "zwicker_tone.csv")

# ===== Miniset helper =====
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
    
    # Parameter indices for zwicker tone:
    # (center, bw_oct, noise_s, ramp_ms, level_dbfs)
    param_names = ['notch_center_hz', 'notch_bw_oct', 'noise_duration_s', 'offset_ramp_ms', 'level_dbfs']
    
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

def is_miniset_combination(*, center: int, bw_oct: float, noise_s: float, 
                          ramp_ms: int, level_dbfs: int) -> bool:
    """Check if combination is in the randomly selected miniset."""
    # This will be populated after miniset selection
    return (center, bw_oct, noise_s, ramp_ms, level_dbfs) in miniset_combinations

def band_label_from_center(freq_hz: int) -> str:
    """Coarse band label used for human/LALM multiple-choice."""
    if freq_hz < 1500:
        return "low"
    elif freq_hz <= 3000:
        return "mid"
    else:
        return "high"

rows = []
counter = 1

# Generate all parameter combinations
all_combinations = list(itertools.product(
    notch_center_hz_list, notch_bw_oct_list, noise_seconds_list, offset_ramp_ms_list, level_dbfs_list
))

# Create balanced miniset (10% of all combinations)
miniset_combinations = create_balanced_miniset(all_combinations, target_percentage=0.1, random_seed=42)

# Select 5% for control (Main:Control = 3:1 비율 달성)
random.seed(42)
control_sample_size = len(all_combinations) // 20
control_combinations = random.sample(all_combinations, control_sample_size)
control_set = set(control_combinations)

for (center, bw_oct, noise_s, ramp_ms, level_dbfs) in all_combinations:
    # Check if this is a miniset combination
    miniset_flag = "True" if is_miniset_combination(
        center=center, bw_oct=bw_oct, noise_s=noise_s, 
        ramp_ms=ramp_ms, level_dbfs=level_dbfs
    ) else "False"
    
    # Common parameter bundle (renderer should implement band-stop with given depth)
    base_params = {
        "noise_type": "white",
        "notch_center_hz": center,
        "notch_bw_oct": bw_oct,
        "noise_duration_s": noise_s,
        "offset_ramp_ms": ramp_ms,           # 0 = most abrupt (strongest effect)
        "level_dbfs": level_dbfs,
        "fs_hz": 48000                        # suggest sample rate for synthesis
    }

    # Main condition: Deep notch (illusion condition)
    params_notch = {**base_params, "notch_depth_db": notch_depth_db_main}
    band = band_label_from_center(center)
    rows.append({
        "stimulus_id": f"ZW_{counter:04d}",
        "illusion_name": "Zwicker tone",
        "condition": "main",
        "parameters": json.dumps(params_notch, separators=(",", ":")),
        "label_set": "yes|no",
        "gt_label": "no",  # main: opposite of illusion_label
        "illusion_label": f"yes",
        "is_miniset": miniset_flag,
        "question": "Did you hear an aftertone when the noise stopped? (yes/no)",
        "is_control": False
    }); counter += 1

    # Generate control conditions: for miniset always include, for others use 5% sampling
    should_generate_control = (
        miniset_flag == "True" or  # Always generate control for miniset
        (center, bw_oct, noise_s, ramp_ms, level_dbfs) in control_set  # 5% sampling for others
    )
    
    if should_generate_control:
        # Control: Fullband (no notch) - clear negative control
        params_full = {**base_params, "notch_depth_db": 0, "notch_bw_oct": 0.0, "notch_center_hz": None}
        rows.append({
            "stimulus_id": f"ZW_{counter:04d}",
            "illusion_name": "Zwicker tone",
            "condition": "control_fullband",
            "parameters": json.dumps(params_full, separators=(",", ":")),
            "label_set": "yes|no",
            "gt_label": "no",  # control: same as illusion_label
            "illusion_label": "no",
            "is_miniset": miniset_flag,
            "question": "Did you hear an aftertone when the noise stopped? (yes/no)",
            "is_control": True
        }); counter += 1

# Write CSV
fieldnames = ["illusion_name", "stimulus_id", "condition", "is_control", "is_miniset", "label_set", "gt_label", "illusion_label", "question", "parameters"]
with open(out_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(rows)

# ===== Statistics =====
total_conditions = len(rows)
main_conditions = len([r for r in rows if r["condition"] == "main"])
control_conditions = len([r for r in rows if "control" in r["condition"]])
miniset_conditions = len([r for r in rows if r["is_miniset"] == "True"])

print(f"=== ZWICKER TONE SUMMARY ===")
print(f"Total conditions: {total_conditions}")
print(f"Main conditions: {main_conditions}")
print(f"Control conditions: {control_conditions}")
print(f"Main:Control ratio: {main_conditions/control_conditions:.1f}:1" if control_conditions > 0 else "Main:Control ratio: inf:1")
print(f"Miniset conditions: {miniset_conditions}")
print(f"Control ratio: {control_conditions/total_conditions*100:.1f}%")
print(f"Miniset ratio: {miniset_conditions/total_conditions*100:.1f}%")

# Parameter space verification
expected_main = len(notch_center_hz_list) * len(notch_bw_oct_list) * len(noise_seconds_list) * len(offset_ramp_ms_list) * len(level_dbfs_list)
# Control is generated for: miniset OR 5% sampled combinations (union)
control_generation_set = miniset_combinations | control_set
expected_control = len(control_generation_set)  # 1 control type (fullband) per
expected_total = expected_main + expected_control
# Miniset includes both main and control rows for miniset combinations
# Each miniset combo generates 1 main + 1 control = 2 rows
expected_miniset = len(miniset_combinations) * 2

print(f"\nParameter space verification:")
print(f"  Expected main conditions: {expected_main}")
print(f"  Actual main conditions: {main_conditions}")
print(f"  Expected control conditions: {expected_control}")
print(f"  Actual control conditions: {control_conditions}")
print(f"  Expected total conditions: {expected_total}")
print(f"  Actual total conditions: {total_conditions}")
print(f"  Expected miniset: {expected_miniset}")
print(f"  Actual miniset total: {miniset_conditions}")
print(f"  Main match: {'✓' if expected_main == main_conditions else '✗'}")
print(f"  Control match: {'✓' if expected_control == control_conditions else '✗'}")
print(f"  Total match: {'✓' if expected_total == total_conditions else '✗'}")
print(f"  Miniset match: {'✓' if expected_miniset == miniset_conditions else '✗'}")

print(f"\nCSV written to: {out_path}")