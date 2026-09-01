#!/usr/bin/env python3
"""
Generate phonemic_restoration.csv with Phonemic Restoration Illusion parameters.

Phonemic Restoration Illusion: 음소가 마스킹되어도 문맥에 의해 복원되어 들리는 착시 현상

Pre-calculates segment information for each template sentence:
- Synthesizes each template once with gTTS
- Detects speech segments using waveform energy analysis
- Pre-computes mask positions (initial/middle/final) with exact sample offsets
- For "middle" position, uses random offset within valid range

Parameters:
- mask_type: {silence, noise} - 마스킹 유형
- masking_SNR_dB: {-12, -9, -6, -3, 0, 3} - 신호 대비 잡음 SNR (noise 타입만 해당)
- mask_dur_ms: {50, 100} - 마스킹 길이
- mask_position: {initial, middle, final} - 덩어리 내 마스킹 위치
- carrier_sentence_length: {short, long} - 문장 길이
- segment_index: 0-indexed segment number (pre-calculated)

Controls:
- control_no_mask: 마스킹 없는 클린 스피치
- control_silence_noise: 무음 구간에 노이즈 추가 (발화 없는 구간)
"""

import csv
import json
import random
import os

# 재현성을 위한 global seed 고정
random.seed(42)
import tempfile
from collections import defaultdict
from typing import List, Tuple, Dict, Any

import numpy as np
import librosa
from scipy import ndimage
from gtts import gTTS
import soundfile as sf

# ===== Core Parameters =====
FS = 48000  # Sample rate
mask_types = ["silence", "noise"]
masking_SNR_dB_list = [-12, -9, -6, -3, 0, 3]  # noise 타입에만 적용
mask_dur_ms_list = [50, 100]
mask_positions = ["initial", "middle", "final"]  # 덩어리 내 위치
carrier_sentence_lengths = ["short", "long"]

# ===== Sentence Templates =====
# Main illusion: 번갈아가며 사용 (다양하게)
# Control: 모든 템플릿 사용
sentence_templates = {
    "short": [
        # 기본 3개 (main에서 주로 사용)
        "The cat caught the mouse",
        "The dog chased the ball",
        "Birds fly in the sky",
        # 추가 템플릿 (control용 + main 다양성)
        "She sells sea shells",
        "The rain falls down",
        "He runs very fast",
        "They play the game",
        "We read good books",
        "The sun shines bright",
        "Fish swim in water",
        "The wind blows hard",
        "Stars light the night",
        "Leaves fall from trees",
        "The clock ticks loud",
        "Snow covers the ground",
    ],
    "long": [
        # 기본 3개 (main에서 주로 사용)
        "Yesterday evening our family had a delicious dinner together at home",
        "The teacher wrote important notes on the blackboard for all students",
        "Children played happily in the park until the sun went down",
        # 추가 템플릿 (control용 + main 다양성)
        "The beautiful garden was filled with colorful flowers and butterflies",
        "My grandmother always tells interesting stories about her childhood",
        "The scientist discovered a new species of butterfly in the rainforest",
        "Students gathered in the library to prepare for their final exams",
        "The musician played a wonderful melody on his old wooden guitar",
        "Workers finished building the new bridge across the wide river",
        "The chef prepared a special dish using fresh ingredients from the market",
        "Travelers explored the ancient ruins hidden deep in the mountains",
        "The artist painted a stunning portrait of the city at sunset",
        "Engineers designed an innovative solution to reduce energy consumption",
        "The photographer captured breathtaking images of wildlife in Africa",
        "Volunteers helped clean up the beach after the summer festival",
    ]
}

# Main에서 사용할 템플릿 수 (번갈아가며 선택)
MAIN_TEMPLATES_PER_LENGTH = 3

# ===== Output path =====
script_dir = os.path.dirname(os.path.abspath(__file__))
out_path = os.path.join(script_dir, "phonemic_restoration.csv")


# ===== Segment Detection Functions =====
def synthesize_speech_gtts(text: str, output_path: str) -> bool:
    """Synthesize speech using Google TTS."""
    try:
        tts = gTTS(text=text, lang='en', slow=False)

        with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as temp_mp3:
            temp_mp3_path = temp_mp3.name
            tts.save(temp_mp3_path)

        # Convert MP3 to WAV
        audio, sr = librosa.load(temp_mp3_path, sr=None)
        sf.write(output_path, audio, sr)
        os.unlink(temp_mp3_path)
        return True

    except Exception as e:
        print(f"Error with gTTS: {e}")
        return False


def trim_segment_by_db(audio: np.ndarray, start: int, end: int,
                       fs: int = FS, db_threshold: float = -20,
                       frame_ms: float = 10) -> Tuple[int, int]:
    """
    Trim segment boundaries based on dB threshold relative to peak.

    Removes quiet parts (like trailing 's' sounds) from segment boundaries.

    Args:
        audio: Full audio array
        start: Segment start sample
        end: Segment end sample
        fs: Sample rate
        db_threshold: dB below peak to consider as valid speech (e.g., -20dB)
        frame_ms: Frame size for RMS calculation

    Returns:
        (trimmed_start, trimmed_end)
    """
    segment = audio[start:end]
    if len(segment) == 0:
        return start, end

    frame_samples = int(frame_ms * fs / 1000)
    hop_samples = frame_samples // 2

    # Calculate RMS per frame
    n_frames = max(1, (len(segment) - frame_samples) // hop_samples + 1)
    rms_values = []

    for i in range(n_frames):
        frame_start = i * hop_samples
        frame_end = min(frame_start + frame_samples, len(segment))
        frame = segment[frame_start:frame_end]
        rms = np.sqrt(np.mean(frame**2) + 1e-10)
        rms_values.append((frame_start, rms))

    if not rms_values:
        return start, end

    # Find peak RMS
    peak_rms = max(r[1] for r in rms_values)

    # Calculate threshold in linear scale
    threshold_linear = peak_rms * (10 ** (db_threshold / 20))

    # Find first and last frames above threshold
    first_valid = 0
    last_valid = len(rms_values) - 1

    for i, (pos, rms) in enumerate(rms_values):
        if rms >= threshold_linear:
            first_valid = i
            break

    for i in range(len(rms_values) - 1, -1, -1):
        pos, rms = rms_values[i]
        if rms >= threshold_linear:
            last_valid = i
            break

    # Convert back to samples
    trimmed_start = start + first_valid * hop_samples
    trimmed_end = start + min((last_valid + 1) * hop_samples + frame_samples, len(segment))

    # Ensure minimum segment length (50ms)
    min_samples = int(0.05 * fs)
    if trimmed_end - trimmed_start < min_samples:
        # Fall back to original if too short after trimming
        return start, end

    return trimmed_start, trimmed_end


def detect_speech_segments(audio: np.ndarray, fs: int = FS,
                           min_segment_ms: float = 50,
                           energy_threshold_percentile: float = 20,
                           trim_db: float = -20) -> List[Tuple[int, int]]:
    """
    Detect speech segments in audio based on energy.

    Args:
        audio: Audio signal
        fs: Sample rate
        min_segment_ms: Minimum segment duration
        energy_threshold_percentile: Percentile for speech/silence threshold
        trim_db: dB threshold for trimming quiet edges (e.g., -20dB)

    Returns:
        List of (start_sample, end_sample) tuples for each speech segment
    """
    if len(audio) == 0:
        return []

    # Calculate short-time energy
    frame_length = int(0.02 * fs)  # 20ms frames
    hop_length = int(0.01 * fs)    # 10ms hop

    # RMS energy per frame
    energy = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]

    # Threshold based on percentile
    threshold = np.percentile(energy, energy_threshold_percentile)

    # Binary speech/non-speech decision
    is_speech = energy > threshold

    # Morphological operations to clean up
    is_speech = ndimage.binary_closing(is_speech, structure=np.ones(3))
    is_speech = ndimage.binary_opening(is_speech, structure=np.ones(2))

    # Find continuous segments
    raw_segments = []
    in_segment = False
    start_frame = 0

    for i, speech in enumerate(is_speech):
        if speech and not in_segment:
            start_frame = i
            in_segment = True
        elif not speech and in_segment:
            # Check minimum duration
            duration_ms = (i - start_frame) * hop_length / fs * 1000
            if duration_ms >= min_segment_ms:
                start_sample = start_frame * hop_length
                end_sample = i * hop_length
                raw_segments.append((start_sample, end_sample))
            in_segment = False

    # Handle segment that extends to end
    if in_segment:
        duration_ms = (len(is_speech) - start_frame) * hop_length / fs * 1000
        if duration_ms >= min_segment_ms:
            start_sample = start_frame * hop_length
            end_sample = min(len(audio), len(is_speech) * hop_length)
            raw_segments.append((start_sample, end_sample))

    # Trim segments based on dB threshold
    trimmed_segments = []
    for start, end in raw_segments:
        trimmed_start, trimmed_end = trim_segment_by_db(audio, start, end, fs, trim_db)
        trimmed_segments.append((trimmed_start, trimmed_end))

    return trimmed_segments


def detect_silence_gaps(audio: np.ndarray, segments: List[Tuple[int, int]],
                        fs: int = FS, min_gap_ms: float = 30) -> List[Tuple[int, int]]:
    """
    Detect silence gaps between speech segments.

    Returns:
        List of (start_sample, end_sample) tuples for silence gaps
    """
    gaps = []
    min_gap_samples = int(min_gap_ms * fs / 1000)

    # Gap before first segment (but not at the very beginning)
    if segments and segments[0][0] > min_gap_samples:
        gaps.append((min_gap_samples // 2, segments[0][0]))

    # Gaps between segments
    for i in range(len(segments) - 1):
        gap_start = segments[i][1]
        gap_end = segments[i + 1][0]
        if gap_end - gap_start >= min_gap_samples:
            gaps.append((gap_start, gap_end))

    return gaps


def calculate_mask_position(segment_start: int, segment_end: int,
                            mask_position: str, mask_dur_ms: float,
                            fs: int = FS, random_seed: int = None) -> Tuple[int, int]:
    """
    Calculate mask start/end samples based on position within segment.

    For "middle" position, uses random offset within valid range.

    Returns:
        (mask_start_sample, mask_end_sample)
    """
    mask_dur_samples = int(mask_dur_ms * fs / 1000)
    segment_duration = segment_end - segment_start

    # Ensure mask doesn't exceed segment
    mask_dur_samples = min(mask_dur_samples, segment_duration)

    if mask_position == "initial":
        mask_start = segment_start
        mask_end = segment_start + mask_dur_samples
    elif mask_position == "final":
        mask_start = segment_end - mask_dur_samples
        mask_end = segment_end
    else:  # middle - random within valid range
        # Define middle region: from 20% to 80% of segment
        margin = int(segment_duration * 0.2)
        valid_start_min = segment_start + margin
        valid_start_max = segment_end - margin - mask_dur_samples

        # Ensure valid range
        if valid_start_max <= valid_start_min:
            # Fall back to center
            center = (segment_start + segment_end) // 2
            mask_start = center - mask_dur_samples // 2
        else:
            if random_seed is not None:
                random.seed(random_seed)
            mask_start = random.randint(valid_start_min, valid_start_max)

        mask_end = mask_start + mask_dur_samples

    # Ensure bounds
    mask_start = max(segment_start, mask_start)
    mask_end = min(segment_end, mask_end)

    return mask_start, mask_end


def precompute_template_segments() -> Dict[str, Dict[str, Any]]:
    """
    Pre-compute segment information for all template sentences.

    Returns:
        Dict mapping template sentence -> {
            "segments": [(start, end), ...],
            "num_segments": int,
            "silence_gaps": [(start, end), ...],
            "audio_duration_samples": int
        }
    """
    template_info = {}

    print("Pre-computing segment information for templates...")

    for length, templates in sentence_templates.items():
        for template in templates:
            print(f"  Processing: {template[:40]}...")

            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                temp_path = temp_file.name

            try:
                if not synthesize_speech_gtts(template, temp_path):
                    print(f"    Failed to synthesize, skipping")
                    continue

                audio, sr = librosa.load(temp_path, sr=FS)
                segments = detect_speech_segments(audio, FS)
                gaps = detect_silence_gaps(audio, segments, FS)

                template_info[template] = {
                    "segments": segments,
                    "num_segments": len(segments),
                    "silence_gaps": gaps,
                    "audio_duration_samples": len(audio),
                    "carrier_sentence_length": length
                }

                print(f"    Found {len(segments)} segments, {len(gaps)} silence gaps")

            finally:
                if os.path.exists(temp_path):
                    os.unlink(temp_path)

    return template_info


# ===== Helper functions =====
def create_balanced_miniset(all_combinations, target_percentage=0.1, random_seed=42):
    """Create a balanced miniset ensuring all parameter values are represented."""
    random.seed(random_seed)
    target_size = max(1, int(len(all_combinations) * target_percentage))

    param_groups = defaultdict(list)
    for combo in all_combinations:
        for i, value in enumerate(combo):
            param_groups[(i, value)].append(combo)

    selected = set()
    remaining = set(all_combinations)

    for (param_idx, param_value), combos in param_groups.items():
        if not any(combo[param_idx] == param_value for combo in selected):
            available_combos = [c for c in combos if c in remaining]
            if available_combos:
                chosen = random.choice(available_combos)
                selected.add(chosen)
                remaining.discard(chosen)

    while len(selected) < target_size and remaining:
        chosen = random.choice(list(remaining))
        selected.add(chosen)
        remaining.discard(chosen)

    return selected


def make_params(mask_type, masking_SNR_dB, mask_dur_ms, mask_position,
                carrier_sentence_length, sentence_template, segment_index,
                mask_start_sample, mask_end_sample, num_segments,
                is_control=False, control_type=None):
    """Create parameter dictionary for stimulus generation."""
    params = {
        "fs_hz": FS,
        "sentence_template": sentence_template,
        "mask_type": mask_type,
        "masking_SNR_dB": masking_SNR_dB if mask_type == "noise" else None,
        "mask_dur_ms": mask_dur_ms,
        "mask_position": mask_position,
        "carrier_sentence_length": carrier_sentence_length,
        "segment_index": segment_index,
        "mask_start_sample": mask_start_sample,
        "mask_end_sample": mask_end_sample,
        "num_segments": num_segments,
        "is_control": is_control,
        "control_type": control_type,
    }
    return params


# ===== Main generation =====
def generate_meta():
    """Generate the meta CSV with pre-computed segment information."""

    # Pre-compute segment info for all templates
    template_info = precompute_template_segments()

    if not template_info:
        print("Error: No template info computed. Exiting.")
        return

    rows = []
    counter = 1

    all_main_combinations = []

    # Build main combinations - use 3 templates per condition, rotating selection
    print("\nBuilding main combinations (3 templates per condition, rotating)...")

    # Create condition index for rotation
    condition_idx = 0

    for sentence_len in carrier_sentence_lengths:
        all_templates = sentence_templates[sentence_len]
        num_templates = len(all_templates)

        # For main conditions, use 3 templates per parameter combo (rotating which 3)
        for snr_db in masking_SNR_dB_list:
            for mask_dur in mask_dur_ms_list:
                for mask_pos in mask_positions:
                    # Select 3 templates starting from rotation offset
                    start_idx = condition_idx % num_templates
                    selected_indices = [(start_idx + i) % num_templates for i in range(MAIN_TEMPLATES_PER_LENGTH)]
                    condition_idx += 1

                    for template_idx in selected_indices:
                        sentence = all_templates[template_idx]

                        if sentence not in template_info:
                            continue

                        info = template_info[sentence]
                        segments = info["segments"]
                        num_segments = info["num_segments"]

                        # For each segment in this template
                        for seg_idx, (seg_start, seg_end) in enumerate(segments):
                            seed = hash((sentence, seg_idx, mask_pos, mask_dur)) % (2**31)
                            mask_start, mask_end = calculate_mask_position(
                                seg_start, seg_end, mask_pos, mask_dur, FS, seed
                            )

                            all_main_combinations.append(
                                ("noise", snr_db, mask_dur, mask_pos, sentence_len,
                                 template_idx, seg_idx, mask_start, mask_end, num_segments, sentence)
                            )

        # Silence type (no SNR variation)
        for mask_dur in mask_dur_ms_list:
            for mask_pos in mask_positions:
                start_idx = condition_idx % num_templates
                selected_indices = [(start_idx + i) % num_templates for i in range(MAIN_TEMPLATES_PER_LENGTH)]
                condition_idx += 1

                for template_idx in selected_indices:
                    sentence = all_templates[template_idx]

                    if sentence not in template_info:
                        continue

                    info = template_info[sentence]
                    segments = info["segments"]
                    num_segments = info["num_segments"]

                    for seg_idx, (seg_start, seg_end) in enumerate(segments):
                        seed = hash((sentence, seg_idx, mask_pos, mask_dur)) % (2**31)
                        mask_start, mask_end = calculate_mask_position(
                            seg_start, seg_end, mask_pos, mask_dur, FS, seed
                        )

                        all_main_combinations.append(
                            ("silence", None, mask_dur, mask_pos, sentence_len,
                             template_idx, seg_idx, mask_start, mask_end, num_segments, sentence)
                        )

    print(f"Total main combinations: {len(all_main_combinations)}")

    # Create miniset - simple random sampling (~10%)
    random.seed(42)
    target_miniset_size = max(1, int(len(all_main_combinations) * 0.1))
    miniset_combinations = set(random.sample(all_main_combinations, target_miniset_size))

    print(f"Miniset size: {len(miniset_combinations)}")

    # Main experimental conditions
    for combo in all_main_combinations:
        (mask_type, snr_db, mask_dur, mask_pos, sentence_len,
         template_idx, seg_idx, mask_start, mask_end, num_segments, sentence) = combo

        miniset_flag = "True" if combo in miniset_combinations else "False"
        params = make_params(
            mask_type, snr_db, mask_dur, mask_pos, sentence_len, sentence,
            seg_idx, mask_start, mask_end, num_segments
        )

        rows.append({
            "stimulus_id": f"PR_{counter:04d}",
            "illusion_name": "phonemic_restoration",
            "condition": "main",
            "parameters": json.dumps(params, separators=(",", ":")),
            "label_set": "complete|incomplete",
            "gt_label": "incomplete",  # main: opposite of illusion_label
            "illusion_label": "complete",
            "is_miniset": miniset_flag,
            "question": "Did the sentence sound complete, as if no part was missing? (complete/incomplete)",
            "is_control": False,
            "mask_type": mask_type,
            "masking_SNR_dB": snr_db,
            "mask_dur_ms": mask_dur,
            "mask_position": mask_pos,
            "carrier_sentence_length": sentence_len,
            "segment_index": seg_idx,
            "mask_start_sample": mask_start,
            "mask_end_sample": mask_end,
            "num_segments": num_segments
        })
        counter += 1

    # ===== Control conditions - use ALL templates =====
    random.seed(42)

    control_no_mask_count = 0
    control_silence_noise_count = 0
    miniset_control_count = 0

    # Control 1: no_mask (clean speech) - ALL templates
    print("\nGenerating control_no_mask for ALL templates...")
    control_no_mask_list = []
    for sentence_len in carrier_sentence_lengths:
        all_templates = sentence_templates[sentence_len]
        for template_idx, sentence in enumerate(all_templates):
            if sentence not in template_info:
                continue
            control_no_mask_list.append((sentence_len, template_idx, sentence))

    # Select 10% for miniset
    random.seed(43)
    miniset_no_mask_size = max(1, int(len(control_no_mask_list) * 0.1))
    miniset_no_mask_indices = set(random.sample(range(len(control_no_mask_list)), miniset_no_mask_size))

    for idx, (sentence_len, template_idx, sentence) in enumerate(control_no_mask_list):
        info = template_info[sentence]

        is_miniset = idx in miniset_no_mask_indices
        miniset_flag = "True" if is_miniset else "False"
        if is_miniset:
            miniset_control_count += 1

        params = make_params(
            "none", None, 0, "none", sentence_len, sentence,
            None, 0, 0, info["num_segments"],
            is_control=True, control_type="no_mask"
        )

        rows.append({
            "stimulus_id": f"PR_{counter:04d}",
            "illusion_name": "phonemic_restoration",
            "condition": "control_no_mask",
            "parameters": json.dumps(params, separators=(",", ":")),
            "label_set": "complete|incomplete",
            "gt_label": "complete",  # control: same as illusion_label
            "illusion_label": "complete",
            "is_miniset": miniset_flag,
            "question": "Did the sentence sound complete, as if no part was missing? (complete, incomplete)",
            "is_control": True,
            "mask_type": "none",
            "masking_SNR_dB": None,
            "mask_dur_ms": 0,
            "mask_position": "none",
            "carrier_sentence_length": sentence_len,
            "segment_index": None,
            "mask_start_sample": 0,
            "mask_end_sample": 0,
            "num_segments": info["num_segments"]
        })
        counter += 1
        control_no_mask_count += 1

    # Control 2: silence_noise - ALL templates × multiple variations
    print("Generating control_silence_noise for ALL templates...")
    control_snr_values = [-12, -6, 0]  # 3 SNR levels for control
    control_mask_durs = [50, 100]  # 2 durations

    # First, collect all valid silence_noise conditions
    silence_noise_conditions = []
    for sentence_len in carrier_sentence_lengths:
        all_templates = sentence_templates[sentence_len]
        for template_idx, sentence in enumerate(all_templates):
            if sentence not in template_info:
                continue

            info = template_info[sentence]
            gaps = info["silence_gaps"]

            if not gaps:
                continue

            gap_start, gap_end = gaps[0]
            gap_duration = gap_end - gap_start

            for snr_db in control_snr_values:
                for mask_dur in control_mask_durs:
                    mask_dur_samples = int(mask_dur * FS / 1000)
                    mask_dur_samples = min(mask_dur_samples, gap_duration)

                    if mask_dur_samples < int(30 * FS / 1000):
                        continue

                    mask_start = gap_start + (gap_duration - mask_dur_samples) // 2
                    mask_end = mask_start + mask_dur_samples

                    silence_noise_conditions.append({
                        "sentence_len": sentence_len,
                        "template_idx": template_idx,
                        "sentence": sentence,
                        "snr_db": snr_db,
                        "mask_dur": mask_dur,
                        "mask_start": mask_start,
                        "mask_end": mask_end,
                        "num_segments": info["num_segments"]
                    })

    # Select 10% for miniset
    random.seed(44)
    miniset_sn_size = max(1, int(len(silence_noise_conditions) * 0.1))
    miniset_sn_indices = set(random.sample(range(len(silence_noise_conditions)), miniset_sn_size))

    for idx, cond in enumerate(silence_noise_conditions):
        is_miniset = idx in miniset_sn_indices
        miniset_flag = "True" if is_miniset else "False"
        if is_miniset:
            miniset_control_count += 1

        params = make_params(
            "noise", cond["snr_db"], cond["mask_dur"], "silence_gap",
            cond["sentence_len"], cond["sentence"],
            "silence_gap", cond["mask_start"], cond["mask_end"], cond["num_segments"],
            is_control=True, control_type="silence_noise"
        )

        rows.append({
            "stimulus_id": f"PR_{counter:04d}",
            "illusion_name": "phonemic_restoration",
            "condition": "control_silence_noise",
            "parameters": json.dumps(params, separators=(",", ":")),
            "label_set": "complete|incomplete",
            "gt_label": "complete",  # control: same as illusion_label
            "illusion_label": "complete",
            "is_miniset": miniset_flag,
            "question": "Did the sentence sound complete, as if no part was missing? (complete, incomplete)",
            "is_control": True,
            "mask_type": "noise",
            "masking_SNR_dB": cond["snr_db"],
            "mask_dur_ms": cond["mask_dur"],
            "mask_position": "silence_gap",
            "carrier_sentence_length": cond["sentence_len"],
            "segment_index": "silence_gap",
            "mask_start_sample": cond["mask_start"],
            "mask_end_sample": cond["mask_end"],
            "num_segments": cond["num_segments"]
        })
        counter += 1
        control_silence_noise_count += 1

    print(f"  control_no_mask: {control_no_mask_count}")
    print(f"  control_silence_noise: {control_silence_noise_count}")

    # ===== Write CSV =====
    fieldnames = [
        "illusion_name", "stimulus_id", "condition", "is_control", "is_miniset",
        "label_set", "gt_label", "illusion_label", "question", "parameters"
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)

    # ===== Statistics =====
    total_conditions = len(rows)
    main_conditions = len([r for r in rows if r["condition"] == "main"])
    control_no_mask = len([r for r in rows if r["condition"] == "control_no_mask"])
    control_silence_noise = len([r for r in rows if r["condition"] == "control_silence_noise"])
    miniset_conditions = len([r for r in rows if r["is_miniset"] == "True"])

    noise_conditions = len([r for r in rows if r["mask_type"] == "noise" and r["condition"] == "main"])
    silence_conditions = len([r for r in rows if r["mask_type"] == "silence" and r["condition"] == "main"])

    print(f"\n=== PHONEMIC RESTORATION ILLUSION SUMMARY ===")
    print(f"Total conditions: {total_conditions}")
    print(f"  - Main conditions: {main_conditions}")
    print(f"    - Noise masking: {noise_conditions}")
    print(f"    - Silence masking: {silence_conditions}")
    print(f"  - Control conditions: {control_no_mask + control_silence_noise}")
    print(f"    - control_no_mask: {control_no_mask}")
    print(f"    - control_silence_noise: {control_silence_noise}")
    print(f"  - Miniset conditions: {miniset_conditions}")
    print(f"CSV written to: {out_path}")
    print()
    print("=== SEGMENT INFO ===")
    for sentence, info in template_info.items():
        print(f"  \"{sentence[:40]}...\"")
        print(f"    Segments: {info['num_segments']}, Gaps: {len(info['silence_gaps'])}")
    print()
    print("=== PARAMETER RANGES ===")
    print(f"mask_type: {mask_types}")
    print(f"masking_SNR_dB (noise only): {masking_SNR_dB_list}")
    print(f"mask_dur_ms: {mask_dur_ms_list}")
    print(f"mask_position: {mask_positions}")
    print(f"carrier_sentence_length: {carrier_sentence_lengths}")
    print(f"sentences per length: {len(sentence_templates['short'])}")


if __name__ == "__main__":
    generate_meta()
