#!/usr/bin/env python3
"""
Missing Fundamental Illusion - Pair Test Only

Generates only pair comparison tests for missing fundamental pitch perception.
Simplified version focusing on the core illusion with manageable condition count.

Task: "Were the pitches of the two audios the same? (Same/different)"
- A: Missing fundamental complex
- B: Pure tone at virtual F0 frequency
- Response: Same/different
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

# ==== Miniset Parameter Grid ====
# Focused parameters for pair test
virtual_f0_list = [330, 370, 440, 520, 590]  # Hz - core frequencies (440 as average)
H_tags = ["3-11", "6-14", "10-18"]      # Harmonic sets
rolloff_db_per_oct_list = [0, 6, 12]    # Amplitude rolloff
stretch_percent_list = [0.0, 0.6, 1.2]  # Slight mistuning
phase_patterns = ["Flat", "Peaky"]      # Phase relationships
f0_presence_levels = ["Missing", -10]    # Missing vs weak F0
duration_ms = 500                        # Fixed duration

# Control conditions
semitone_offsets = [0, 1, -1]           # Same pitch, +1ST, -1ST

def make_harmonics(tag: str):
    if tag == "3-11":
        return list(range(3, 12))
    if tag == "6-14":
        return list(range(6, 15))
    if tag == "10-18":
        return list(range(10, 19))
    raise ValueError(f"Unknown H set tag: {tag}")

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
    
    # Parameter indices for missing fundamental:
    # (f0, H_tag, rolloff, stretch, phase_pattern, f0_presence)
    param_names = ['virtual_f0', 'H_tag', 'rolloff_db_per_oct', 'stretch_percent', 'phase_pattern', 'f0_presence_level']
    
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

def is_miniset_combination(*, f0: float, H_tag: str, rolloff: int, stretch: float,
                           phase_pattern: str, f0_presence) -> bool:
    """Check if combination is in the randomly selected miniset."""
    # This will be populated after miniset selection
    return (f0, H_tag, rolloff, stretch, phase_pattern, f0_presence) in miniset_combinations

# ==== Generate Pair Conditions ====
rows = []
counter = 1

# Generate base parameter combinations
base_combinations = list(itertools.product(
    virtual_f0_list, H_tags, rolloff_db_per_oct_list, stretch_percent_list,
    phase_patterns, f0_presence_levels
))

# Create balanced miniset (10% of all combinations)
miniset_combinations = create_balanced_miniset(base_combinations, target_percentage=0.1, random_seed=42)

# Shuffle for randomization
random.seed(42)  # Reproducible randomization
random.shuffle(base_combinations)

for f0, H_tag, rolloff, stretch, phase_pat, f0_pres in base_combinations:
    harms = make_harmonics(H_tag)
    amp_slope = -float(rolloff)
    phase_for_engine = "zero" if phase_pat == "Flat" else "random"
    include_f0 = (f0_pres != "Missing")
    
    # Check if this is a miniset combination
    miniset_flag = "True" if is_miniset_combination(
        f0=f0, H_tag=H_tag, rolloff=rolloff, stretch=stretch,
        phase_pattern=phase_pat, f0_presence=f0_pres
    ) else "False"
    
    # Generate pairs for each semitone offset (5% control ratio for 3:1)
    for semitone_offset in semitone_offsets:
        # Calculate pure tone frequency
        if semitone_offset == 0:
            pure_freq = f0
            expected_response = "same"
            condition_type = "main"
        else:
            # Generate control selectively for balanced Main:Control ratio
            import hashlib
            combo_hash = hashlib.md5(f"{f0}_{H_tag}_{rolloff}_{stretch}_{phase_pat}_{f0_pres}_{semitone_offset}".encode()).hexdigest()
            
            if miniset_flag == "True":
                # For miniset: generate control for 40% of combinations for Main > Control
                should_generate_control = int(combo_hash, 16) % 5 < 2  # 40% selection (2/5)
            else:
                # For fullset: use 5% sampling as before
                should_generate_control = int(combo_hash, 16) % 20 == 0  # 5% selection
            
            if should_generate_control:
                pure_freq = f0 * (2 ** (semitone_offset / 12))
                expected_response = "different"
                condition_type = "control_diff_semitone"
            else:
                continue  # Skip this control condition
        
        # Parameters for the complex tone (A)
        params_complex = {
            "type": "complex",
            "virtual_f0": f0,
            "H_tag": H_tag,
            "harmonics": harms,
            "rolloff_db_per_oct": rolloff,
            "stretch_percent": stretch,
            "phase_pattern": phase_pat,
            "f0_presence_db": f0_pres,
            "duration_ms": duration_ms,
            "amp_slope_db_per_oct": amp_slope,
            "phase": phase_for_engine,
            "include_f0_in_complex": include_f0,
            "f0_level_offset_db": (f0_pres if isinstance(f0_pres, (int, float)) else 0),
        }
        
        # Parameters for the pure tone (B)
        params_pure = {
            "type": "pure",
            "frequency": pure_freq,
            "duration_ms": duration_ms,
        }
        
        # Create stimulus hash for uniqueness
        param_str = f"{f0}_{H_tag}_{rolloff}_{stretch}_{phase_pat}_{f0_pres}_{semitone_offset}"
        stimulus_hash = hashlib.md5(param_str.encode()).hexdigest()[:10]
        
        # Generate both AB and BA orders
        for order in ["AB", "BA"]:
            pair_params = {
                "A": params_complex if order == "AB" else params_pure,
                "B": params_pure if order == "AB" else params_complex,
                "order": order,
                "isi_ms": 500,  # Inter-stimulus interval
                "rms_ref_db": -12,  # Reference level
                "level_rov_db": 3,  # Level roving ±3dB
            }
            
            is_control = condition_type != "main"
            # gt_label: control=same as illusion_label, main=opposite
            gt_label = expected_response if is_control else ("different" if expected_response == "same" else "same")
            rows.append({
                "stimulus_id": f"MF_{counter:04d}",
                "illusion_name": "Missing fundamental",
                "condition": condition_type,
                "parameters": json.dumps({
                    **pair_params,
                    "virtual_f0": str(f0),
                    "H_tag": H_tag,
                    "rolloff_db_per_oct": str(rolloff),
                    "stretch_percent": str(stretch),
                    "phase_pattern": phase_pat,
                    "f0_presence_db": str(f0_pres),
                    "semitone_offset": str(semitone_offset),
                    "order": order,
                    "stimulus_hash": stimulus_hash
                }, separators=(",", ":")),
                "label_set": "same|different",
                "gt_label": gt_label,
                "illusion_label": expected_response,
                "is_miniset": miniset_flag,
                "question": "Did the two sounds have the same musical note? (same/different)",
                "is_control": is_control
            })
            counter += 1

# ==== Additional Control: Same Pure Tones ====
# Add control conditions with identical pure tones for clear "Same" baseline
print("Adding same pure tone control conditions...")

# Select a subset of f0 values for pure tone controls
pure_tone_f0_list = [330, 370, 440, 520, 590]  # Use all f0 values for comprehensive coverage

for f0 in pure_tone_f0_list:
    # Parameters for both identical pure tones
    params_pure_a = {
        "type": "pure",
        "frequency": f0,
        "duration_ms": duration_ms,
    }
    
    params_pure_b = {
        "type": "pure", 
        "frequency": f0,
        "duration_ms": duration_ms,
    }
    
    # Check if this f0 is in miniset
    miniset_flag = "True" if f0 in {370, 520} else "False"
    
    # Generate both AB and BA orders (though they're identical)
    for order in ["AB", "BA"]:
        pair_params = {
            "A": params_pure_a,
            "B": params_pure_b,
            "order": order,
            "isi_ms": 500,  # Inter-stimulus interval
            "rms_ref_db": -12,  # Reference level
            "level_rov_db": 3,  # Level roving ±3dB
        }
        
        # Create stimulus hash
        param_str = f"pure_same_{f0}_{order}"
        stimulus_hash = hashlib.md5(param_str.encode()).hexdigest()[:10]
        
        rows.append({
            "stimulus_id": f"MF_{counter:04d}",
            "illusion_name": "Missing fundamental",
            "condition": "control_same_pure",
            "parameters": json.dumps({
                **pair_params,
                "virtual_f0": str(f0),
                "H_tag": "pure_tone",
                "rolloff_db_per_oct": "0",
                "stretch_percent": "0.0",
                "phase_pattern": "N/A",
                "f0_presence_db": "pure",
                "semitone_offset": "0",
                "order": order,
                "stimulus_hash": stimulus_hash
            }, separators=(",", ":")),
            "label_set": "same|different",
            "gt_label": "same",  # control: same as illusion_label
            "illusion_label": "same",
            "is_miniset": miniset_flag,
            "question": "Did the two sounds have the same musical note? (same/different)",
            "is_control": True
        })
        counter += 1

# ==== Write CSV ====
out_path = str(REPO_ROOT / "meta" / "missing_fundamental.csv")
fieldnames = [
    "illusion_name", "stimulus_id", "condition", "is_control", "is_miniset",
    "label_set", "gt_label", "illusion_label", "question", "parameters"
]

with open(out_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
    w.writeheader()
    w.writerows(rows)

# ==== Statistics ====
total_conditions = len(rows)
main_conditions = len([r for r in rows if r["condition"] == "main"])
control_diff_conditions = len([r for r in rows if r["condition"] == "control_diff_semitone"])
control_same_pure_conditions = len([r for r in rows if r["condition"] == "control_same_pure"])
total_control_conditions = control_diff_conditions + control_same_pure_conditions
miniset_conditions = len([r for r in rows if r["is_miniset"] == "True"])

print(f"=== MISSING FUNDAMENTAL PAIRS SUMMARY ===")
print(f"Total pairs: {total_conditions}")
print(f"Main conditions (complex vs pure, same pitch): {main_conditions}")
print(f"Control conditions (different pitch): {control_diff_conditions}")
print(f"Control conditions (same pure tones): {control_same_pure_conditions}")
print(f"Total control conditions: {total_control_conditions}")
print(f"Main:Control ratio: {main_conditions/total_control_conditions:.1f}:1" if total_control_conditions > 0 else "Main:Control ratio: inf:1")
print(f"Miniset conditions: {miniset_conditions}")
print(f"Control ratio: {total_control_conditions/total_conditions*100:.1f}%")
print(f"Miniset ratio: {miniset_conditions/total_conditions*100:.1f}%")

# Parameter space verification
base_combinations_count = len(base_combinations)
pairs_per_combination = len(semitone_offsets) * 2  # 2 orders per offset
expected_total = base_combinations_count * pairs_per_combination

print(f"\nParameter space:")
print(f"Base combinations: {base_combinations_count}")
print(f"Pairs per combination: {pairs_per_combination}")
print(f"Expected total: {expected_total}")
print(f"Actual total: {total_conditions}")
print(f"Match: {'✓' if expected_total == total_conditions else '✗'}")

# Miniset calculation
miniset_base = len([c for c in base_combinations if is_miniset_combination(
    f0=c[0], H_tag=c[1], rolloff=c[2], stretch=c[3], 
    phase_pattern=c[4], f0_presence=c[5]
)])
expected_miniset = miniset_base * pairs_per_combination

print(f"\nMiniset calculation:")
print(f"Miniset base combinations: {miniset_base}")
print(f"Expected miniset total: {expected_miniset}")
print(f"Actual miniset total: {miniset_conditions}")
print(f"Miniset match: {'✓' if expected_miniset == miniset_conditions else '✗'}")

print(f"\nCSV written to: {out_path}")

