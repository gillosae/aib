import csv
import itertools
import json
import random
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.improved_miniset_sampling import create_balanced_miniset_with_conditions

from pathlib import Path as _Path
REPO_ROOT = _Path(__file__).resolve().parents[1]

random.seed(42)

# ===== Fixed parameter grid =====
signal_types = [
    "tone_scale", 
]

NOTE_FREQUENCIES = {
    "C4": 261.63,
    "D4": 293.66,
    "E4": 329.63,
    "F4": 349.23,
    "G4": 392.00,
    "A4": 440.00,
    "B4": 493.88,
    "C5": 523.25,
}
NOTE_NAMES = list(NOTE_FREQUENCIES.keys())

gap_ms_list = [10, 20, 30, 50, 75, 100]  # gap durations for main conditions
control_gap_ms_list = [500, 750, 1000]  # gap durations for control_no_masker (clearly audible gaps)
masker_types = [
    "wideband_noise",
    "narrowband_noise_match",           # matches target band
    "pink_noise",                       # 1/f noise
]
snr_db_list = [-10, -5, 0, 5]           # target vs masker SNR (dB)
overlap_ms_list = [0, 10, 20]           # masker overlap with target before/after gap (on each side)
masker_ramp_ms_list = [0, 5]            # masker on/off ramps (ms)
context_ms_list = [250]                 # pre/post context each side (ms)
clip_duration_s_list = [1.2]            # approximate; renderer decides exact timing
fs_hz = 48000

# ===== Output path =====
out_path = str(REPO_ROOT / "meta" / "continuity_illusion.csv")

def calculate_n_beeps(gap_ms: int, ctx_ms: int, clip_s: float) -> int:
    """Calculate number of beeps based on timing parameters."""
    context_s = ctx_ms / 1000
    available_duration_s = clip_s - 2 * context_s
    beep_duration_s = 0.15  # 150ms
    gap_duration_s = gap_ms / 1000
    pattern_duration_s = beep_duration_s + gap_duration_s
    return max(3, int(available_duration_s / pattern_duration_s))

def generate_note_sequence(n_notes: int, seed: int = None) -> list:
    """Generate random note sequence from scale."""
    if seed is not None:
        random.seed(seed)
    return [random.choice(NOTE_NAMES) for _ in range(n_notes)]

def pack_params(signal, gap_ms, masker, snr_db, overlap_ms, ramp_ms, ctx_ms, clip_s,
                include_gap=True, include_masker=True, alignment="aligned", note_sequence=None):
    return {
        "fs_hz": fs_hz,
        "signal": signal,                       # target type
        "include_gap": include_gap,             # True for illusion/control gaps
        "gap_ms": int(gap_ms if include_gap else 0),
        "masker": masker if include_masker else "none",
        "snr_db": (snr_db if include_masker else None),
        "masker_overlap_ms_each_side": int(overlap_ms if include_masker else 0),
        "masker_ramp_ms": int(ramp_ms if include_masker else 0),
        "alignment": alignment,                 # 'aligned' or 'misaligned' timing/spectral coverage
        "context_ms_each_side": int(ctx_ms),
        "clip_duration_s": float(clip_s),
        "note_sequence": note_sequence,         # list of notes like ["C4", "E4", "G4", ...]
    }

rows = []
counter = 1

# Generate all parameter combinations
all_combinations = list(itertools.product(
    signal_types, gap_ms_list, masker_types, snr_db_list, overlap_ms_list,
    masker_ramp_ms_list, context_ms_list, clip_duration_s_list
))

# Separate main and control combinations
main_combinations = []
control_combinations = []

# Main conditions: effective maskers that create illusion
for combo in all_combinations:
    signal, gap_ms, masker, snr_db, overlap_ms, ramp_ms, ctx_ms, clip_s = combo
    if masker in ("wideband_noise", "narrowband_noise_match", "pink_noise"):
        main_combinations.append(combo)

# Control conditions: sample ~20% of main combinations for paired controls
# This achieves approximately 4:1 to 5:1 main:control ratio
control_sample_size = len(main_combinations) // 5  # 20% of main conditions
random.seed(42)
control_base_combinations = random.sample(main_combinations, control_sample_size)

# Generate control conditions from sampled main conditions
for combo in control_base_combinations:
    signal, gap_ms, masker, snr_db, overlap_ms, ramp_ms, ctx_ms, clip_s = combo
    # Control #1: no masker (gap clearly audible) - positive control for gap detection
    control_combinations.append((signal, gap_ms, "none", None, 0, 0, ctx_ms, clip_s, "no_masker"))
    # Control #2: no gap (truly continuous) - negative control
    control_combinations.append((signal, 0, "none", None, 0, 0, ctx_ms, clip_s, "no_gap"))

print(f"Main combinations: {len(main_combinations)}")
print(f"Control combinations: {len(control_combinations)}")

# Create balanced minisets for main conditions only
param_names = ['signal_type', 'gap_ms', 'masker_type', 'snr_db', 'overlap_ms', 'masker_ramp_ms', 'context_ms', 'clip_duration_s']

selected_main, _ = create_balanced_miniset_with_conditions(
    main_combinations=main_combinations,
    control_combinations=[],  # Empty, we'll select controls separately
    target_percentage=0.1,
    maintain_ratio=False,
    target_main_control_ratio=4.5,
    random_seed=42,
    param_names=param_names
)

miniset_main_set = set(selected_main)

# Select control miniset separately: ~10% of controls, balanced between no_masker and no_gap
random.seed(42)
control_miniset_size = max(1, len(control_combinations) // 10)
# Split by control type
no_masker_indices = [i for i, c in enumerate(control_combinations) if c[8] == "no_masker"]
no_gap_indices = [i for i, c in enumerate(control_combinations) if c[8] == "no_gap"]
# Select half from each type
miniset_control_indices = set()
miniset_control_indices.update(random.sample(no_masker_indices, min(control_miniset_size // 2, len(no_masker_indices))))
miniset_control_indices.update(random.sample(no_gap_indices, min(control_miniset_size // 2, len(no_gap_indices))))

print(f"Selected main miniset: {len(selected_main)}")
print(f"Selected control miniset: {len(miniset_control_indices)}")

# Process main combinations
for combo in main_combinations:
    signal, gap_ms, masker, snr_db, overlap_ms, ramp_ms, ctx_ms, clip_s = combo
    miniset_flag = "True" if combo in miniset_main_set else "False"

    # Generate note sequence for this stimulus
    n_beeps = calculate_n_beeps(gap_ms, ctx_ms, clip_s)
    note_seq = generate_note_sequence(n_beeps, seed=counter)  # Use counter as seed for reproducibility

    # Main condition: Masked gap, aligned (illusion condition)
    params_aligned = pack_params(signal, gap_ms, masker, snr_db, overlap_ms, ramp_ms,
                                 ctx_ms, clip_s, include_gap=True, include_masker=True, alignment="aligned",
                                 note_sequence=note_seq)
    rows.append({
        "stimulus_id": f"CI_{counter:04d}",
        "illusion_name": "Continuity illusion",
        "condition": "main",
        "parameters": json.dumps(params_aligned, separators=(",", ":")),
        "label_set": "continuous|discontinuous",
        "gt_label": "discontinuous",  # main: opposite of illusion_label
        "illusion_label": "continuous",
        "is_miniset": miniset_flag,
        "question": "Did the sine wave seem continuous? (continuous/discontinuous)",
        "is_control": False
    })
    counter += 1

# Process control combinations
for idx, combo in enumerate(control_combinations):
    signal, gap_ms, masker, snr_db, overlap_ms, ramp_ms, ctx_ms, clip_s, control_type = combo
    miniset_flag = "True" if idx in miniset_control_indices else "False"

    # Generate note sequence for control conditions
    n_beeps = calculate_n_beeps(gap_ms if gap_ms > 0 else 50, ctx_ms, clip_s)
    note_seq = generate_note_sequence(n_beeps, seed=counter + 10000)

    if control_type == "no_masker":
        # Control: No masker (gap clearly audible) - positive control
        params_no_masker = pack_params(signal, gap_ms, "none", None, 0, 0,
                                       ctx_ms, clip_s, include_gap=True, include_masker=False, alignment="none",
                                       note_sequence=note_seq)
        rows.append({
            "stimulus_id": f"CI_{counter:04d}",
            "illusion_name": "Continuity illusion",
            "condition": "control_no_masker",
            "parameters": json.dumps(params_no_masker, separators=(",", ":")),
            "label_set": "continuous|discontinuous",
            "gt_label": "discontinuous",  # control: same as illusion_label
            "illusion_label": "discontinuous",
            "is_miniset": miniset_flag,
            "question": "Did the sine wave seem continuous? (continuous/discontinuous)",
            "is_control": True
        })
        counter += 1
    elif control_type == "no_gap":
        # Control: No gap (truly continuous) - negative control
        params_no_gap = pack_params(signal, 0, "none", None, 0, 0,
                                    ctx_ms, clip_s, include_gap=False, include_masker=False, alignment="none",
                                    note_sequence=note_seq)
        rows.append({
            "stimulus_id": f"CI_{counter:04d}",
            "illusion_name": "Continuity illusion",
            "condition": "control_no_gap",
            "parameters": json.dumps(params_no_gap, separators=(",", ":")),
            "label_set": "continuous|discontinuous",
            "gt_label": "continuous",  # control: same as illusion_label
            "illusion_label": "continuous",
            "is_miniset": miniset_flag,
            "question": "Did the sine wave seem continuous? (continuous/discontinuous)",
            "is_control": True
        })
        counter += 1

# ===== Fix stimulus IDs to be sequential =====
for i, row in enumerate(rows, 1):
    row["stimulus_id"] = f"CI_{i:04d}"

# ===== Helper function for gt_label =====
def get_opposite_label(label, label_set):
    """Get the opposite label from label_set."""
    labels = label_set.split("|")
    if len(labels) == 2:
        return labels[1] if label == labels[0] else labels[0]
    return label  # For 3+ options, return same label

# ===== Write CSV =====
fieldnames = [
    "illusion_name", "stimulus_id", "condition", "is_control", "is_miniset",
    "label_set", "gt_label", "illusion_label", "question", "parameters"
]

with open(out_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

# ===== Statistics =====
total_conditions = len(rows)
main_conditions = len([r for r in rows if r["condition"] == "main"])
control_conditions = len([r for r in rows if "control" in r["condition"]])
miniset_conditions = len([r for r in rows if r["is_miniset"] == "True"])
miniset_main = len([r for r in rows if r["is_miniset"] == "True" and r["condition"] == "main"])
miniset_control = len([r for r in rows if r["is_miniset"] == "True" and "control" in r["condition"]])

print(f"=== CONTINUITY ILLUSION SUMMARY ===")
print(f"Total conditions: {total_conditions}")
print(f"Main conditions: {main_conditions}")
print(f"Control conditions: {control_conditions}")
print(f"Miniset conditions: {miniset_conditions}")
print(f"  - Miniset main: {miniset_main}")
print(f"  - Miniset control: {miniset_control}")
print(f"Main:Control ratio: {main_conditions/control_conditions:.2f}")
print(f"Miniset main:control ratio: {miniset_main/miniset_control:.2f}" if miniset_control > 0 else "Miniset main:control ratio: inf")
print(f"CSV written to: {out_path}")
