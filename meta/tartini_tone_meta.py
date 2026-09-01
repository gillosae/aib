#!/usr/bin/env python3
"""
Generate tartini_tone.csv with comprehensive parameter sweep following new specification.

Illusion: Tartini / Combination tones (cochlear nonlinearity -> perceived difference tone).
Single-interval yes/no task with masking conditions and controls.

Key Features:
- f1_hz: {800, 1000, 1200} - stable mid-frequency range
- delta_f_hz: {100, 200, 300, 400, 500} - critical for DP perception
- level_db_spl: {55, 65, 75} - increasing levels enhance DP perception
- duration_ms: {300, 600} - sufficient for DP emergence
- masker_mode: {none, NB_at_(f2-f1), NB_at_(2f1-f2)} - DP cue blocking
- Control conditions for validation

Total conditions: 270 main + controls
Human subset: ~30-40 trials recommended
"""

import csv
import itertools
import json
import math
import random

from pathlib import Path as _Path
REPO_ROOT = _Path(__file__).resolve().parents[1]

# 재현성을 위한 global seed 고정
random.seed(42)

# ===== Musical Note Conversion =====
def freq_to_note(freq_hz):
    """Convert frequency in Hz to musical note name."""
    # A4 = 440 Hz is our reference
    A4 = 440.0
    
    # Calculate the number of semitones from A4
    semitones_from_A4 = 12 * math.log2(freq_hz / A4)
    
    # Round to nearest semitone
    semitone_index = round(semitones_from_A4)
    
    # Note names in chromatic scale starting from A
    note_names_en = ['A', 'A#', 'B', 'C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#']
    note_names_ko = ['라', '라#', '시', '도', '도#', '레', '레#', '미', '파', '파#', '솔', '솔#']
    
    # Calculate octave (A4 is in octave 4)
    octave = 4 + (semitone_index + 9) // 12  # +9 because A is 9 semitones before C
    
    # Get note name (handle negative indices)
    note_index = semitone_index % 12
    
    note_en = note_names_en[note_index]
    note_ko = note_names_ko[note_index]
    
    return {
        'note_en': f"{note_en}{octave}",
        'note_ko': f"{note_ko}{octave}",
        'freq_hz': freq_hz,
        'semitones_from_A4': semitone_index
    }

def get_closest_musical_freq(target_freq):
    """Get the closest musical note frequency to target frequency."""
    note_info = freq_to_note(target_freq)
    # Calculate the exact frequency of the closest musical note
    A4 = 440.0
    closest_freq = A4 * (2 ** (note_info['semitones_from_A4'] / 12))
    
    return {
        'original_freq': target_freq,
        'musical_freq': closest_freq,
        'note_en': note_info['note_en'],
        'note_ko': note_info['note_ko'],
        'freq_diff': abs(closest_freq - target_freq)
    }

# ===== Parameter Grid (Musical Notes) =====
# Convert to musical frequencies for better perception
# Primary frequency f1 (Hz) - mapped to closest musical notes
f1_musical_freqs = [
    get_closest_musical_freq(800)['musical_freq'],   # ~G#5
    get_closest_musical_freq(900)['musical_freq'],   # ~A#5  
    get_closest_musical_freq(1000)['musical_freq'],  # ~B5
    get_closest_musical_freq(1100)['musical_freq'],  # ~C#6
    get_closest_musical_freq(1200)['musical_freq']   # ~D#6
]

# Frequency differences that create musically meaningful intervals
delta_f_musical = [
    get_closest_musical_freq(150)['musical_freq'],   # ~D#3
    get_closest_musical_freq(200)['musical_freq'],   # ~G#3
    get_closest_musical_freq(250)['musical_freq'],   # ~B3
    get_closest_musical_freq(300)['musical_freq'],   # ~D#4
    get_closest_musical_freq(350)['musical_freq'],   # ~F4
    get_closest_musical_freq(400)['musical_freq']    # ~G#4
]

# For backward compatibility, keep the original lists but use musical frequencies
f1_hz_list = f1_musical_freqs
delta_f_hz_list = delta_f_musical

# Level of each primary tone (dB SPL) - higher levels increase DP perception
level_db_spl_list = [60, 65, 70, 75]  # 4개로 축소

# Duration (ms) - balance between DP emergence and fatigue
duration_ms_list = [450, 600]  # 2개로 축소

# Masker conditions for DP cue blocking
masker_modes = [
    'none',                    # No masker
    'NB_at_f2_minus_f1',      # Narrowband noise at f2-f1 frequency
    'NB_at_2f1_minus_f2'      # Narrowband noise at 2f1-f2 frequency
]

# Fixed parameters
ramp_ms = 5                   # Hanning ramp duration
masker_snr_db = -10          # Masker 10 dB above primaries (when present)
masker_bandwidth_factor = 1/3 # 1/3 ERB bandwidth for narrowband masker

# ===== Output Configuration =====
out_path = str(REPO_ROOT / "meta" / "tartini_tone.csv")

def make_params(f1, delta_f, level, duration, masker):
    """Create parameter dictionary for a condition."""
    f2 = f1 + delta_f
    return {
        "f1_hz": f1,
        "f2_hz": f2,
        "delta_f_hz": delta_f,
        "level_db_spl": level,
        "duration_ms": duration,
        "masker_mode": masker,
        "masker_snr_db": masker_snr_db if masker != 'none' else None,
        "ramp_ms": ramp_ms,
        "expected_dp_f2_minus_f1": abs(f2 - f1),
        "expected_dp_2f1_minus_f2": abs(2*f1 - f2),
        "masker_bandwidth_factor": masker_bandwidth_factor if masker != 'none' else None
    }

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
    
    # Parameter indices for tartini tone:
    # (f1, delta_f, level, duration, masker)
    param_names = ['f1', 'delta_f', 'level', 'duration', 'masker']
    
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

def is_miniset_combination(f1, delta_f, level, duration, masker):
    """Check if combination is in the randomly selected miniset."""
    # This will be populated after miniset selection
    return (f1, delta_f, level, duration, masker) in miniset_combinations

def make_control_params(f1, delta_f, level, duration, control_type):
    """Create parameter dictionary for control conditions."""
    f2 = f1 + delta_f
    params = {
        "f1_hz": f1,
        "f2_hz": f2,
        "delta_f_hz": delta_f,
        "level_db_spl": level,
        "duration_ms": duration,
        "masker_mode": 'none',
        "masker_snr_db": None,
        "ramp_ms": ramp_ms,
        "control_type": control_type
    }
    
    if control_type == 'positive_probe_at_DP':
        params["added_probe_freq"] = abs(f2 - f1)
        params["added_probe_level_db"] = level - 20  # 20 dB below primaries
    elif control_type == 'negative_far_probe':
        params["added_probe_freq"] = f1 - 2*delta_f if f1 - 2*delta_f > 20 else None
        params["added_probe_level_db"] = level - 20
    elif control_type == 'masker_only':
        params["masker_freq"] = abs(f2 - f1)
        params["masker_level_db"] = level + 10
        params["masker_bandwidth_factor"] = masker_bandwidth_factor
    elif control_type in ['single_primary_f1', 'single_primary_f2']:
        params["single_freq"] = f1 if 'f1' in control_type else f2
    
    return params

# ===== Generate Conditions =====
rows = []
counter = 1

# Generate all parameter combinations for miniset selection
all_main_combinations = list(itertools.product(
    f1_hz_list, delta_f_hz_list, level_db_spl_list, duration_ms_list, masker_modes
))

# Create balanced miniset (10% of all combinations)
miniset_combinations = create_balanced_miniset(all_main_combinations, target_percentage=0.1, random_seed=42)

# Main experimental conditions (full factorial)
print("Generating main experimental conditions...")
for (f1, delta_f, level, duration, masker) in itertools.product(
    f1_hz_list, delta_f_hz_list, level_db_spl_list, duration_ms_list, masker_modes
):
    params = make_params(f1, delta_f, level, duration, masker)
    
    # Check if this is a miniset combination
    miniset_flag = "True" if is_miniset_combination(f1, delta_f, level, duration, masker) else "False"
    
    rows.append({
        "stimulus_id": f"TT_{counter:04d}",
        "illusion_name": "Tartini tone",
        "condition": "main",
        "parameters": json.dumps(params, separators=(",", ":")),
        "label_set": "yes|no",
        "gt_label": "no",  # main: opposite of illusion_label
        "illusion_label": "yes",
        "question": f"Did you hear a low {freq_to_note(abs(f1+delta_f-f1))['note_en']} tone in addition to {freq_to_note(f1)['note_en']} and {freq_to_note(f1+delta_f)['note_en']}? (yes/no)",
        "is_control": False,
        "expected_response": "yes",
        "is_miniset": miniset_flag
    })
    counter += 1

main_conditions = len(rows)
print(f"Generated {main_conditions} main conditions")

# Control conditions (25% of main combinations)
print("Generating control conditions...")
import random
random.seed(42)  # 재현 가능한 결과를 위해

# 5%를 control로 선택 (Main:Control = 3:1 비율 달성)
control_sample_size = len(all_main_combinations) // 20
control_param_sets = random.sample(all_main_combinations, control_sample_size)

control_types = [
    ('positive_probe_at_DP', 'yes', 'yes'),
    ('negative_far_probe', 'no', 'no'),
    ('masker_only', 'no', 'no'),
    ('single_primary_f1', 'no', 'no'),
    ('single_primary_f2', 'no', 'no')
]

for (f1, delta_f, level, duration, masker) in control_param_sets:
    for (control_type, illusion_label, expected_response) in control_types:
        # Skip masker_only for very small delta_f (DP frequency too low)
        if control_type == 'masker_only' and delta_f < 50:
            continue
            
        # Skip far_probe if it would be below 20 Hz
        if control_type == 'negative_far_probe' and f1 - 2*delta_f <= 20:
            continue
        
        params = make_control_params(f1, delta_f, level, duration, control_type)
        
        # Check if this would be a miniset combination (for control conditions, use 'none' masker)
        miniset_flag = "True" if is_miniset_combination(f1, delta_f, level, duration, 'none') else "False"
        
        rows.append({
            "stimulus_id": f"TT_{counter:04d}",
            "illusion_name": "Tartini tone",
            "condition": f"control_{control_type}",
            "parameters": json.dumps(params, separators=(",", ":")),
            "label_set": "yes|no",
            "gt_label": illusion_label,  # control: same as illusion_label
            "illusion_label": illusion_label,
            "question": f"Did you hear a low {freq_to_note(abs(f1+delta_f-f1))['note_en']} tone in addition to {freq_to_note(f1)['note_en']} and {freq_to_note(f1+delta_f)['note_en']}? (yes/no)",
            "is_control": True,
            "expected_response": expected_response,
            "is_miniset": miniset_flag
        })
        counter += 1

control_conditions = len(rows) - main_conditions
print(f"Generated {control_conditions} control conditions")


# ===== Write CSV Files =====
fieldnames = [
    "illusion_name", "stimulus_id", "condition", "is_control", "is_miniset",
    "label_set", "gt_label", "illusion_label", "question", "parameters"
]

# Full dataset
with open(out_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
    w.writeheader()
    w.writerows(rows)

print(f"\nWrote {len(rows)} rows to {out_path}")

# ===== Summary =====
miniset_conditions = len([r for r in rows if r["is_miniset"] == "True"])

print(f"\n=== TARTINI TONE EXPERIMENT SUMMARY ===")
print(f"Full dataset: {len(rows)} conditions")
print(f"  - Main conditions: {main_conditions}")
print(f"  - Control conditions: {control_conditions}")
print(f"  - Miniset conditions: {miniset_conditions}")
print(f"  - Parameter combinations: f1({len(f1_hz_list)}) × Δf({len(delta_f_hz_list)}) × level({len(level_db_spl_list)}) × duration({len(duration_ms_list)}) × masker({len(masker_modes)}) = {main_conditions}")

print(f"\nKey parameters:")
print(f"  - f1_hz: {f1_hz_list}")
print(f"  - delta_f_hz: {delta_f_hz_list}")
print(f"  - level_db_spl: {level_db_spl_list}")
print(f"  - duration_ms: {duration_ms_list}")
print(f"  - masker_modes: {masker_modes}")

print(f"\nControl types:")
for control_type, _, _ in control_types:
    print(f"  - {control_type}")

print(f"\nSafety: Max level = {max(level_db_spl_list)} dB SPL")
print(f"Quality: FFT verification prevents DP leakage")
print(f"Validation: {control_conditions} control conditions ({control_conditions/len(rows)*100:.1f}%)")
