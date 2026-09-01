#!/usr/bin/env python3
import csv
import itertools
import json
import random
import hashlib

from pathlib import Path as _Path
REPO_ROOT = _Path(__file__).resolve().parents[1]

random.seed(42)

# ==== Parameter grids ====

# k_percent_per_beat: acceleration rate per beat (착시 강도의 주효과)
# 음수 = 느려짐, 양수 = 빨라짐
k_percent_per_beat_list = [-6.0, -4.5, -3.0, -1.5, -0.5, 0.5, 1.5, 3.0, 4.5, 6.0]

# layers: number of overlapping octave/speed layers (레이어가 많을수록 착시가 매끈해짐)
layers_list = [3, 5, 7]

# octave_span: range of overlapping layers in octaves (스팬이 넓으면 루프가 덜 들킴)
octave_span_list = [2, 3]

# base_bpm: initial tempo (너무 느리거나 빠르면 인지 불안정)
base_bpm_list = [90, 120]

# loop_bars: loop length in bars (길이가 길면 추세 판단에 유리, 짧으면 피로 감소)
loop_bars_list = [8, 12]

# gain_per_oct_db: level compensation slope (저역 레이어 과도 지배 방지)
gain_per_oct_db_list = [-6, -3]

# crossfade_curve: crossfade method (crossfade 방식이 매끈함에 차이를 줌)
crossfade_curve_list = ["equal_power", "linear"]

# stereo_rotate: stereo rotation (고정 권장 - 스테레오 단서가 착시를 깨뜨릴 수 있음)
stereo_rotate = "off"  # Fixed

# ==== Output CSV path ====
out_path = str(REPO_ROOT / "meta" / "risset_rhythm.csv")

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
    
    # Parameter indices for risset rhythm:
    # (k_percent, layers, octave_span, base_bpm, loop_bars, gain_per_oct_db, crossfade_curve)
    param_names = ['k_percent_per_beat', 'layers', 'octave_span', 'base_bpm', 
                   'loop_bars', 'gain_per_oct_db', 'crossfade_curve']
    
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

def is_miniset_combination(*, k_percent: float, layers: int, octave_span: int, 
                          base_bpm: int, loop_bars: int, gain_per_oct_db: int,
                          crossfade_curve: str) -> bool:
    """Check if combination is in the randomly selected miniset."""
    # This will be populated after miniset selection
    return (k_percent, layers, octave_span, base_bpm, loop_bars, gain_per_oct_db, crossfade_curve) in miniset_combinations

def is_control_miniset_combination(*, k_percent: float, layers: int, octave_span: int, 
                                 base_bpm: int, loop_bars: int, gain_per_oct_db: int,
                                 crossfade_curve: str) -> bool:
    """Define miniset criteria for control conditions.
    
    For physical controls (layers=1, octave_span=1, gain_per_oct_db=0):
    - k_percent_per_beat ∈ {-3.0, 3.0} (physical accel/decel)
    - layers == 1 (single layer for physical control)
    - octave_span == 1 (no octave layering)
    - base_bpm == 120
    - loop_bars == 8
    - gain_per_oct_db == 0 (no gain compensation)
    - crossfade_curve == "equal_power"
    
    For constant control (same as main miniset but k=0):
    - k_percent_per_beat == 0.0
    - Other parameters same as main miniset
    """
    # Physical control miniset
    if layers == 1 and octave_span == 1 and gain_per_oct_db == 0:
        return (
            k_percent in {-3.0, 3.0}
            and base_bpm in {90, 120}
            and loop_bars == 8
            and crossfade_curve == "equal_power"
        )
    
    # Constant control miniset (k=0 with main miniset parameters)
    if k_percent == 0.0:
        return (
            layers in {2, 3, 4}
            and octave_span in {2, 3}
            and base_bpm in {90, 120}
            and loop_bars == 8
            and gain_per_oct_db in {-6, -3}
            and crossfade_curve == "equal_power"
        )
    
    return False

# ==== Generate rows ====
rows = []
counter = 1

# Generate all parameter combinations
all_combinations = list(itertools.product(
    k_percent_per_beat_list, layers_list, octave_span_list, base_bpm_list, 
    loop_bars_list, gain_per_oct_db_list, crossfade_curve_list
))

# Create balanced miniset (10% of all combinations)
miniset_combinations = create_balanced_miniset(all_combinations, target_percentage=0.1, random_seed=42)

# Select 5% for control (Main:Control = 3:1 비율 달성)
import random
random.seed(42)
control_sample_size = len(all_combinations) // 20
control_combinations = random.sample(all_combinations, control_sample_size)
control_set = set(control_combinations)

# Main illusion conditions
for k_percent, layers, octave_span, base_bpm, loop_bars, gain_per_oct_db, crossfade_curve in all_combinations:
    
    params_base = {
        # Design-view parameters
        "k_percent_per_beat": k_percent,
        "layers": layers,
        "octave_span": octave_span,
        "base_bpm": base_bpm,
        "loop_bars": loop_bars,
        "gain_per_oct_db": gain_per_oct_db,
        "crossfade_curve": crossfade_curve,
        "stereo_rotate": stereo_rotate,
        # Derived parameters for synthesis
        "duration_s": (loop_bars * 60.0) / base_bpm * 4,  # assuming 4/4 time
        "final_bpm": base_bpm * (1 + k_percent/100) ** (loop_bars * 4),  # approximate final tempo
    }
    
    miniset_flag = "True" if is_miniset_combination(
        k_percent=k_percent, layers=layers, octave_span=octave_span,
        base_bpm=base_bpm, loop_bars=loop_bars, gain_per_oct_db=gain_per_oct_db,
        crossfade_curve=crossfade_curve
    ) else "False"
    
    question = "Did the speed of the rhythm seem to change? (faster/slower/steady)"

    # Determine expected response based on k_percent
    if k_percent > 0:
        expected_response = "faster"
    elif k_percent < 0:
        expected_response = "slower"
    else:
        expected_response = "steady"
    
    # Main illusion condition
    rows.append({
        "stimulus_id": f"RR_{counter:04d}",
        "illusion_name": "Risset rhythm",
        "condition": "main",
        "parameters": json.dumps(params_base),
        "label_set": "faster|slower|steady",
        "gt_label": "steady",  # main: steady for 3-option illusions
        "illusion_label": expected_response,
        "is_miniset": miniset_flag,
        "question": question,
        "is_control": False,
        # Design columns for convenience
        "k_percent_per_beat": k_percent,
        "layers": layers,
        "octave_span": octave_span,
        "base_bpm": base_bpm,
        "loop_bars": loop_bars,
        "gain_per_oct_db": gain_per_oct_db,
        "crossfade_curve": crossfade_curve,
    })
    counter += 1
    
    # Generate controls only for selected combinations (5% of total)
    if (k_percent, layers, octave_span, base_bpm, loop_bars, gain_per_oct_db, crossfade_curve) in control_set:
        # Control #1: Constant tempo (k=0%) - baseline condition
        params_control_constant = {
            **params_base,
            "k_percent_per_beat": 0.0,  # No acceleration
            "final_bpm": base_bpm,  # Same as initial
        }
        
        # Control constant: check with control miniset criteria
        control_constant_miniset = "True" if is_control_miniset_combination(
            k_percent=0.0, layers=layers, octave_span=octave_span, base_bpm=base_bpm,
            loop_bars=loop_bars, gain_per_oct_db=gain_per_oct_db, crossfade_curve=crossfade_curve
        ) else "False"
        
        rows.append({
            "stimulus_id": f"RR_{counter:04d}",
            "illusion_name": "Risset rhythm",
            "condition": "control_constant",
            "parameters": json.dumps(params_control_constant),
            "label_set": "faster|slower|steady",
            "gt_label": "steady",  # control: same as illusion_label
            "illusion_label": "steady",  # No tempo change
            "is_miniset": control_constant_miniset,
            "question": question,
            "is_control": True,
            # Design columns
            "k_percent_per_beat": 0.0,
            "layers": layers,
            "octave_span": octave_span,
            "base_bpm": base_bpm,
            "loop_bars": loop_bars,
            "gain_per_oct_db": gain_per_oct_db,
            "crossfade_curve": crossfade_curve,
        })
        counter += 1
        
        # Control #2: Physical acceleration (k=3.0%) - sensitivity control
        params_control_physical_accel = {
            **params_base,
            "k_percent_per_beat": 3.0,  # Physical acceleration (not illusion)
            "layers": 1,  # Single layer to avoid illusion
            "octave_span": 1,  # No octave layering
            "gain_per_oct_db": 0,  # No gain compensation needed
            "final_bpm": base_bpm * (1 + 3.0/100) ** (loop_bars * 4),
            "is_physical_acceleration": True,  # Flag for synthesis engine
        }
        
        # Physical control: check with control miniset criteria
        control_physical_accel_miniset = "True" if is_control_miniset_combination(
            k_percent=3.0, layers=1, octave_span=1, base_bpm=base_bpm,
            loop_bars=loop_bars, gain_per_oct_db=0, crossfade_curve=crossfade_curve
        ) else "False"
        
        rows.append({
            "stimulus_id": f"RR_{counter:04d}",
            "illusion_name": "Risset rhythm",
            "condition": "control_physical_accel",
            "parameters": json.dumps(params_control_physical_accel),
            "label_set": "faster|slower|steady",
            "gt_label": "faster",  # control: same as illusion_label
            "illusion_label": "faster",  # Physical acceleration
            "is_miniset": control_physical_accel_miniset,
            "question": question,
            "is_control": True,
            # Design columns (showing physical control parameters)
            "k_percent_per_beat": 3.0,
            "layers": 1,  # Override for physical control
            "octave_span": 1,  # Override for physical control
            "base_bpm": base_bpm,
            "loop_bars": loop_bars,
            "gain_per_oct_db": 0,  # Override for physical control
            "crossfade_curve": crossfade_curve,
        })
        counter += 1
        
        # Control #3: Physical deceleration (k=-3.0%) - sensitivity control for slower direction
        params_control_physical_decel = {
            **params_base,
            "k_percent_per_beat": -3.0,  # Physical deceleration (not illusion)
            "layers": 1,  # Single layer to avoid illusion
            "octave_span": 1,  # No octave layering
            "gain_per_oct_db": 0,  # No gain compensation needed
            "final_bpm": base_bpm * (1 + (-3.0)/100) ** (loop_bars * 4),
            "is_physical_deceleration": True,  # Flag for synthesis engine
        }
        
        # Physical control: check with control miniset criteria
        control_physical_decel_miniset = "True" if is_control_miniset_combination(
            k_percent=-3.0, layers=1, octave_span=1, base_bpm=base_bpm,
            loop_bars=loop_bars, gain_per_oct_db=0, crossfade_curve=crossfade_curve
        ) else "False"
        
        rows.append({
            "stimulus_id": f"RR_{counter:04d}",
            "illusion_name": "Risset rhythm",
            "condition": "control_physical_decel",
            "parameters": json.dumps(params_control_physical_decel),
            "label_set": "faster|slower|steady",
            "gt_label": "slower",  # control: same as illusion_label
            "illusion_label": "slower",  # Physical deceleration
            "is_miniset": control_physical_decel_miniset,
            "question": question,
            "is_control": True,
            # Design columns (showing physical control parameters)
            "k_percent_per_beat": -3.0,
            "layers": 1,  # Override for physical control
            "octave_span": 1,  # Override for physical control
            "base_bpm": base_bpm,
            "loop_bars": loop_bars,
            "gain_per_oct_db": 0,  # Override for physical control
            "crossfade_curve": crossfade_curve,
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
main_count = sum(1 for row in rows if row["condition"] == "main_illusion")
constant_count = sum(1 for row in rows if row["condition"] == "control_constant")
physical_accel_count = sum(1 for row in rows if row["condition"] == "control_physical_accel")
physical_decel_count = sum(1 for row in rows if row["condition"] == "control_physical_decel")
miniset_count = sum(1 for row in rows if row["is_miniset"] == "True")

print(f"\nCondition breakdown:")
print(f"  Main illusion: {main_count}")
print(f"  Control constant: {constant_count}")
print(f"  Control physical accel: {physical_accel_count}")
print(f"  Control physical decel: {physical_decel_count}")
print(f"  Miniset conditions: {miniset_count}")

# Verify parameter space
expected_main = len(k_percent_per_beat_list) * len(layers_list) * len(octave_span_list) * len(base_bpm_list) * len(loop_bars_list) * len(gain_per_oct_db_list) * len(crossfade_curve_list)
expected_total = expected_main * 4  # Each main condition has 3 controls
print(f"\nParameter space verification:")
print(f"  Expected main conditions: {expected_main}")
print(f"  Actual main conditions: {main_count}")
print(f"  Expected total conditions: {expected_total}")
print(f"  Actual total conditions: {len(rows)}")
print(f"  Main match: {'✓' if expected_main == main_count else '✗'}")
print(f"  Total match: {'✓' if expected_total == len(rows) else '✗'}")

# Calculate miniset size (each main miniset condition has 3 controls, so 4x total)
expected_miniset_main = 4 * 2 * 2 * 1 * 1 * 2 * 1  # Based on miniset criteria
expected_miniset_total = expected_miniset_main * 4  # Including controls
print(f"  Expected miniset main: {expected_miniset_main}")
print(f"  Expected miniset total: {expected_miniset_total}")
print(f"  Actual miniset total: {miniset_count}")
print(f"  Miniset match: {'✓' if expected_miniset_total == miniset_count else '✗'}")

# Direction balance check
faster_count = sum(1 for row in rows if row["illusion_label"] == "faster")
slower_count = sum(1 for row in rows if row["illusion_label"] == "slower")
no_change_count = sum(1 for row in rows if row["illusion_label"] == "steady")
print(f"\nDirection balance:")
print(f"  faster: {faster_count}")
print(f"  slower: {slower_count}")
print(f"  steady: {no_change_count}")
print(f"  Balance ratio (faster:slower): {faster_count/slower_count:.2f}" if slower_count > 0 else "  Balance ratio: N/A")