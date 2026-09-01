#!/usr/bin/env python3
"""
Tempo Change Illusion CSV Generator

Generates comprehensive experimental design CSV for tempo change perception experiments.
Creates single-segment yes/No task conditions:
1. main_illusion: Tempo change illusion with various warp parameters (illusion condition)
2. control_constant: Constant tempo (warp=0%) - baseline condition  
3. control_physical_accel: Physical acceleration - sensitivity control
4. control_physical_decel: Physical deceleration - sensitivity control (optional)

Task format: Single segment yes/No response to "Did the loop speed up gradually?"
Response options: {yes, no}

The illusion works by manipulating micro-timing/accents within loops to induce 
"speeding up/slowing down" perception while maintaining constant average BPM.
"""

import csv
import itertools
import json
import random
import hashlib

from pathlib import Path as _Path
REPO_ROOT = _Path(__file__).resolve().parents[1]

# 재현성을 위한 global seed 고정
random.seed(42)

# ==== Parameter grids ====

# warp_percent: relative acceleration/deceleration amount within loop (%/loop)
# Positive = accelerating feel, Negative = decelerating feel
warp_percent_list = [2.0, 4.0]  # Further reduced to 2 values

# profile: direction/shape of change
profile_list = ["accelerate", "decelerate"]

# accent_gain_db: accent contrast within loop (metric anchor effect)
accent_gain_db_list = [0, 6]  # Keep 2 values

# base_bpm: baseline tempo (avoid too slow/fast for stable trend judgment)
base_bpm_list = [90, 120]

# loop_bars: loop length in 4/4 bars (longer = better trend detection, more fatigue)
loop_bars_list = [8, 12]

# reset_mode: loop boundary handling
reset_mode_list = ["smooth"]  # Keep 1 value (smooth is better for illusion)

# swing_percent: micro swing for off-axis cues (0-10% to avoid confusion)
swing_percent_list = [0]  # Keep 1 value (no swing for cleaner effect)

# subdivision: clicks per beat (fixed at 4 recommended)
subdivision = 4  # Fixed

# drum_type: type of percussion sound to use (Risset rhythm-style drums)
drum_type_list = ["risset_kick", "risset_snare"]  # Keep 2 values

# Research-based parameters from music cognition study:
# pitch_octave: affects perceived tempo (higher pitch = faster perception)
pitch_octave_list = ["low", "high"]  # Keep 2 values

# timbre_brightness: affects perceived tempo (brighter timbre = faster perception)
timbre_brightness_list = ["dull", "bright"]  # Keep 2 values

# dynamic_pitch_change: gradually increase pitch over time (Experiment 2 - Boltz 2011)
dynamic_pitch_change_list = [False, True]

# dynamic_brightness_change: gradually increase brightness over time (Experiment 1 - Boltz 2011)
dynamic_brightness_change_list = [False, True]

# ==== Output CSV path ====
out_path = str(REPO_ROOT / "meta" / "tempo_change_illusion.csv")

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
    
    # Parameter indices for tempo change illusion:
    # (warp_percent, profile, accent_gain_db, base_bpm, loop_bars, reset_mode, swing_percent, drum_type,
    #  pitch_octave, timbre_brightness, dynamic_pitch_change, dynamic_brightness_change)
    param_names = ['warp_percent', 'profile', 'accent_gain_db', 'base_bpm',
                   'loop_bars', 'reset_mode', 'swing_percent', 'drum_type',
                   'pitch_octave', 'timbre_brightness', 'dynamic_pitch_change', 'dynamic_brightness_change']
    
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

def is_miniset_combination(*, warp_percent: float, profile: str, accent_gain_db: int,
                          base_bpm: int, loop_bars: int, reset_mode: str, 
                          swing_percent: int, drum_type: str, pitch_octave: str,
                          timbre_brightness: str, dynamic_pitch_change: bool, 
                          dynamic_brightness_change: bool) -> bool:
    """Check if combination is in the randomly selected miniset."""
    # This will be populated after miniset selection
    return (warp_percent, profile, accent_gain_db, base_bpm, loop_bars, reset_mode, swing_percent, drum_type,
            pitch_octave, timbre_brightness, dynamic_pitch_change, dynamic_brightness_change) in miniset_combinations

# ==== Generate rows ====
rows = []
counter = 1

# Generate all parameter combinations (including research-based parameters)
all_combinations_raw = list(itertools.product(
    warp_percent_list, profile_list, accent_gain_db_list, base_bpm_list,
    loop_bars_list, reset_mode_list, swing_percent_list, drum_type_list,
    pitch_octave_list, timbre_brightness_list, dynamic_pitch_change_list, dynamic_brightness_change_list
))

# Filter out invalid combinations where no illusion effect exists
# Illusion requires at least one of: dynamic_pitch_change, dynamic_brightness_change, or accent_gain_db > 0
def has_illusion_effect(combo):
    """Check if combination has at least one active illusion mechanism."""
    # Indices: 0=warp_percent, 1=profile, 2=accent_gain_db, ..., 10=dynamic_pitch_change, 11=dynamic_brightness_change
    accent_gain_db = combo[2]
    dynamic_pitch_change = combo[10]
    dynamic_brightness_change = combo[11]

    # At least one illusion mechanism must be active
    return dynamic_pitch_change or dynamic_brightness_change or accent_gain_db > 0

all_combinations = [c for c in all_combinations_raw if has_illusion_effect(c)]

print(f"Filtered {len(all_combinations_raw) - len(all_combinations)} invalid combinations (no illusion effect)")
print(f"Valid combinations: {len(all_combinations)}")

# Create balanced miniset (10% of all combinations)
miniset_combinations = create_balanced_miniset(all_combinations, target_percentage=0.1, random_seed=42)

# Select 20% for control (Main:Control = 4:1 비율 달성)
random.seed(42)
control_sample_size = len(all_combinations) // 5  # 20% for control
control_combinations = random.sample(all_combinations, control_sample_size)
control_set = set(control_combinations)

# Main illusion conditions with corresponding controls
for warp_percent, profile, accent_gain_db, base_bpm, loop_bars, reset_mode, swing_percent, drum_type, pitch_octave, timbre_brightness, dynamic_pitch_change, dynamic_brightness_change in all_combinations:
    
    params_base = {
        # Design-view parameters
        "warp_percent": warp_percent,
        "profile": profile,
        "accent_gain_db": accent_gain_db,
        "base_bpm": base_bpm,
        "loop_bars": loop_bars,
        "reset_mode": reset_mode,
        "swing_percent": swing_percent,
        "subdivision": subdivision,
        "drum_type": drum_type,
        # Research-based parameters
        "pitch_octave": pitch_octave,
        "timbre_brightness": timbre_brightness,
        "dynamic_pitch_change": dynamic_pitch_change,
        "dynamic_brightness_change": dynamic_brightness_change,
        # Derived parameters for synthesis
        "step_dur_ms": 60000 / base_bpm / subdivision,
        "duration_s": (loop_bars * 60.0) / base_bpm * 4,  # assuming 4/4 time
        "xfade_ms": 50,  # crossfade duration for smooth mode
        "rms_ref_db": -20,  # reference RMS level
        "level_roving_db": 3,  # ±3dB level roving
    }
    
    miniset_flag = "True" if is_miniset_combination(
        warp_percent=warp_percent, profile=profile, accent_gain_db=accent_gain_db,
        base_bpm=base_bpm, loop_bars=loop_bars, reset_mode=reset_mode,
        swing_percent=swing_percent, drum_type=drum_type,
        pitch_octave=pitch_octave, timbre_brightness=timbre_brightness,
        dynamic_pitch_change=dynamic_pitch_change, dynamic_brightness_change=dynamic_brightness_change
    ) else "False"
    
    question = "Did the speed of the rhythm seem to change? (faster/slower/steady)"

    # Determine expected response based on profile
    if profile == "accelerate":
        expected_response = "faster"
    else:  # decelerate
        expected_response = "slower"

    # Main illusion condition
    rows.append({
        "stimulus_id": f"TC_{counter:04d}",
        "illusion_name": "Tempo change illusion",
        "condition": "main",
        "parameters": json.dumps(params_base),
        "label_set": "faster|slower|steady",
        "gt_label": "steady",  # main: steady for 3-option illusions
        "illusion_label": expected_response,
        "is_miniset": miniset_flag,
        "question": question,
        "is_control": False,
        # Design columns for convenience
        "warp_percent": warp_percent,
        "profile": profile,
        "accent_gain_db": accent_gain_db,
        "base_bpm": base_bpm,
        "loop_bars": loop_bars,
        "reset_mode": reset_mode,
        "swing_percent": swing_percent,
        "subdivision": subdivision,
        "drum_type": drum_type,
        "pitch_octave": pitch_octave,
        "timbre_brightness": timbre_brightness,
        "dynamic_pitch_change": dynamic_pitch_change,
        "dynamic_brightness_change": dynamic_brightness_change,
    })
    counter += 1
    
    # Generate control conditions only for selected combinations (5% sampling)
    if (warp_percent, profile, accent_gain_db, base_bpm, loop_bars, reset_mode, swing_percent, drum_type, pitch_octave, timbre_brightness, dynamic_pitch_change, dynamic_brightness_change) in control_set:
        # Control 1: Constant tempo (warp=0%) - baseline condition
        params_control_constant = {
            **params_base,
            "warp_percent": 0.0,  # No tempo change
            "profile": "constant",  # Override profile
        }
        
        rows.append({
            "stimulus_id": f"TC_{counter:04d}",
            "illusion_name": "Tempo change illusion",
            "condition": "control_constant",
            "parameters": json.dumps(params_control_constant),
            "label_set": "faster|slower|steady",
            "gt_label": "steady",  # control: same as illusion_label
            "illusion_label": "steady",  # No tempo change
            "is_miniset": miniset_flag,  # Same miniset status as main condition
            "question": question,
            "is_control": True,
            # Design columns
            "warp_percent": 0.0,
            "profile": "constant",
            "accent_gain_db": accent_gain_db,
            "base_bpm": base_bpm,
            "loop_bars": loop_bars,
            "reset_mode": reset_mode,
            "swing_percent": swing_percent,
            "subdivision": subdivision,
            "drum_type": drum_type,
            "pitch_octave": pitch_octave,
            "timbre_brightness": timbre_brightness,
            "dynamic_pitch_change": dynamic_pitch_change,
            "dynamic_brightness_change": dynamic_brightness_change,
        })
        counter += 1
        
        # Control 2: Physical acceleration - sensitivity control
        params_control_physical_accel = {
            **params_base,
            "warp_percent": 0.0,  # No illusion warp
            "profile": "physical_accel",
            "physical_bpm_start": base_bpm,
            "physical_bpm_end": base_bpm * 1.05,  # ~5% increase per loop
            "is_physical_acceleration": True,  # Flag for synthesis engine
        }
        
        rows.append({
            "stimulus_id": f"TC_{counter:04d}",
            "illusion_name": "Tempo change illusion",
            "condition": "control_physical_accel",
            "parameters": json.dumps(params_control_physical_accel),
            "label_set": "faster|slower|steady",
            "gt_label": "faster",  # control: same as illusion_label
            "illusion_label": "faster",  # Physical acceleration
            "is_miniset": miniset_flag,  # Same miniset status as main condition
            "question": question,
            "is_control": True,
            # Design columns (showing physical control parameters)
            "warp_percent": 0.0,  # No illusion warp
            "profile": "physical_accel",
            "accent_gain_db": accent_gain_db,
            "base_bpm": base_bpm,
            "loop_bars": loop_bars,
            "reset_mode": reset_mode,
            "swing_percent": swing_percent,
            "subdivision": subdivision,
            "drum_type": drum_type,
            "pitch_octave": pitch_octave,
            "timbre_brightness": timbre_brightness,
            "dynamic_pitch_change": dynamic_pitch_change,
            "dynamic_brightness_change": dynamic_brightness_change,
        })
        counter += 1
        
        # Control 3: Physical deceleration - sensitivity control
        params_control_physical_decel = {
            **params_base,
            "warp_percent": 0.0,  # No illusion warp
            "profile": "physical_decel",
            "physical_bpm_start": base_bpm,
            "physical_bpm_end": base_bpm * 0.95,  # ~5% decrease per loop
            "is_physical_deceleration": True,  # Flag for synthesis engine
        }
        
        rows.append({
            "stimulus_id": f"TC_{counter:04d}",
            "illusion_name": "Tempo change illusion",
            "condition": "control_physical_decel",
            "parameters": json.dumps(params_control_physical_decel),
            "label_set": "faster|slower|steady",
            "gt_label": "slower",  # control: same as illusion_label
            "illusion_label": "slower",  # Physical deceleration
            "is_miniset": miniset_flag,  # Same miniset status as main condition
            "question": question,
            "is_control": True,
            # Design columns (showing physical control parameters)
            "warp_percent": 0.0,  # No illusion warp
            "profile": "physical_decel",
            "accent_gain_db": accent_gain_db,
            "base_bpm": base_bpm,
            "loop_bars": loop_bars,
            "reset_mode": reset_mode,
            "swing_percent": swing_percent,
            "subdivision": subdivision,
            "drum_type": drum_type,
            "pitch_octave": pitch_octave,
            "timbre_brightness": timbre_brightness,
            "dynamic_pitch_change": dynamic_pitch_change,
            "dynamic_brightness_change": dynamic_brightness_change,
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
constant_count = sum(1 for row in rows if row["condition"] == "control_constant")
physical_accel_count = sum(1 for row in rows if row["condition"] == "control_physical_accel")
physical_decel_count = sum(1 for row in rows if row["condition"] == "control_physical_decel")
control_count = constant_count + physical_accel_count + physical_decel_count
miniset_count = sum(1 for row in rows if row["is_miniset"] == "True")

print(f"\nCondition breakdown:")
print(f"  Main conditions: {main_count}")
print(f"  Control constant: {constant_count}")
print(f"  Control physical accel: {physical_accel_count}")
print(f"  Control physical decel: {physical_decel_count}")
print(f"  Total control: {control_count}")
print(f"  Main:Control ratio: {main_count/control_count:.1f}:1" if control_count > 0 else "  Main:Control ratio: inf:1")
print(f"  Miniset conditions: {miniset_count}")

# Verify parameter space
expected_main = (len(warp_percent_list) * len(profile_list) * len(accent_gain_db_list) * len(base_bpm_list) * 
                len(loop_bars_list) * len(reset_mode_list) * len(swing_percent_list) * len(drum_type_list) *
                len(pitch_octave_list) * len(timbre_brightness_list) * len(dynamic_pitch_change_list) * len(dynamic_brightness_change_list))
expected_control = control_sample_size * 3  # 3 control types per selected combination
expected_total = expected_main + expected_control
expected_miniset_main = int(expected_main * 0.1)  # 10% of main conditions

print(f"\nParameter space verification:")
print(f"  Expected main conditions: {expected_main}")
print(f"  Actual main conditions: {main_count}")
print(f"  Expected control conditions: {expected_control}")
print(f"  Actual control conditions: {control_count}")
print(f"  Expected total conditions: {expected_total}")
print(f"  Actual total conditions: {len(rows)}")
print(f"  Expected miniset main: {expected_miniset_main}")
print(f"  Actual miniset total: {miniset_count}")
print(f"  Main match: {'✓' if expected_main == main_count else '✗'}")
print(f"  Control match: {'✓' if expected_control == control_count else '✗'}")
print(f"  Total match: {'✓' if expected_total == len(rows) else '✗'}")

# Direction balance check (for main conditions only)
main_rows = [row for row in rows if row["condition"] == "main"]
accelerate_count = sum(1 for row in main_rows if row["profile"] == "accelerate")
decelerate_count = sum(1 for row in main_rows if row["profile"] == "decelerate")
faster_count = sum(1 for row in rows if row["illusion_label"] == "faster")
slower_count = sum(1 for row in rows if row["illusion_label"] == "slower")
steady_count = sum(1 for row in rows if row["illusion_label"] == "steady")

print(f"\nDirection balance (main conditions only):")
print(f"  Accelerate profile: {accelerate_count}")
print(f"  Decelerate profile: {decelerate_count}")
print(f"  Balance ratio (Accel:Decel): {accelerate_count/decelerate_count:.2f}" if decelerate_count > 0 else "  Balance ratio: N/A")

print(f"\nResponse balance (all conditions):")
print(f"  faster: {faster_count}")
print(f"  slower: {slower_count}")
print(f"  steady: {steady_count}")
print(f"  Balance ratio (faster:slower): {faster_count/slower_count:.2f}" if slower_count > 0 else "  Balance ratio: N/A")

# Warp strength distribution
print(f"\nWarp strength distribution (main conditions only):")
for warp in warp_percent_list:
    warp_count = sum(1 for row in main_rows if row["warp_percent"] == warp)
    print(f"  {warp}%: {warp_count} conditions")

print(f"\n=== SUMMARY ===")
print(f"Full parameter space: {expected_total} conditions")
print(f"Miniset: {expected_miniset_main} main conditions")
print(f"Control ratio: {control_count/len(rows)*100:.1f}%")
print(f"Miniset ratio: {miniset_count/len(rows)*100:.1f}%")
