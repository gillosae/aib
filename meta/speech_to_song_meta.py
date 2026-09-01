#!/usr/bin/env python3
"""
Generate speech_to_song.csv with Speech-to-Song Illusion parameters.

Parameters:
- repetition_count: {1, 2, 3, 4, 5, 6, 7} - 반복 횟수 (핵심 조작변수)
- syllable_count: {1, 2, 3, 4, 5} - 음절 개수 (단어 복잡도)
- voice_gender: {male, female} - 음성 성별

Controls:
- control_speech_once: 단어를 한 번만 제시 (반복 없음)
- control_song_phrase: 실제 멜로디 처리된 음성

Columns:
  stimulus_id, illusion, repetition_count, syllable_count, voice_gender, 
  duration_ms, question_ko, question, is_control, control_type, miniset
"""

import csv
import itertools
import json
import random

from pathlib import Path as _Path
REPO_ROOT = _Path(__file__).resolve().parents[1]

# 재현성을 위한 global seed 고정
random.seed(42)

# ===== Core Parameters (expanded for ~1000 samples) =====
repetition_counts = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
syllable_counts = [3, 4, 5, 6, 7, 8, 9, 10]  # 8개 음절 개수 (확장)
gap_durations = [0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.2, 1.5]  # 8개 반복 사이 간격 (확장)
voice_genders = ["male", "female"]

# Musicalization strength sweeps the speech->song continuum. 0.0 leaves the
# excerpt as raw speech (the classic Deutsch stimulus, where any sung percept
# must come from repetition alone); 1.0 flattens syllable pitches onto a scale
# and regularizes the rhythm, so the excerpt is acoustically sung even when
# heard once. Crossing it with repetition_count separates a model's sensitivity
# to repetition from its sensitivity to acoustic musicality.
musicalization_strengths = [0.0, 0.5, 1.0]

# ===== Phrase IDs by syllable count (English) - Based on repeated_phrase syllable count =====
phrase_ids_by_syllables = {
    3: ["I run fast", "They jump high", "Please sit down"],  # 3 phrases for 3 syllables
    4: ["The cat is here", "My dog is big", "She said hello", "We said goodbye", "I feel happy", "He is running", "Kids are jumping"],  # 7 phrases for 4 syllables
    5: ["Today is beautiful", "Music sounds amazing", "This work is perfect", "We love good coffee"],  # 4 phrases for 5 syllables
    6: ["The beautiful sunset", "What a wonderful day", "This is amazing work", "You did fantastic job", "The food is delicious", "That was incredible"],  # 6 phrases for 6 syllables
    7: ["The view is magnificent", "We saw spectacular show"],  # 2 phrases for 7 syllables
    8: ["This is unbelievable news", "He has great personality", "Good communication is key"],  # 3 phrases for 8 syllables
    9: ["Congratulations on your success", "She studies at university", "She has extraordinary talent", "This is big responsibility"],  # 4 phrases for 9 syllables
    10: ["This is absolutely incredible work", "Communication is extremely important today"]  # 2 phrases for 10 syllables
}

# ===== Phrase templates for speech-to-song illusion =====
# Structure: repeated_phrase (to be repeated) + context_sentence (containing the phrase)
phrase_templates = {
    # 3 syllables (repeated_phrase based)
    "I run fast": {
        "repeated_phrase": "I run fast",  # I(1) run(1) fast(1) = 3 syllables
        "context_sentence": "When I run fast, people always stare at me"
    },
    "They jump high": {
        "repeated_phrase": "They jump high",  # They(1) jump(1) high(1) = 3 syllables
        "context_sentence": "The athletes they jump high during the competition"
    },
    "Please sit down": {
        "repeated_phrase": "Please sit down",  # Please(1) sit(1) down(1) = 3 syllables
        "context_sentence": "The teacher said please sit down to all the students"
    },
    
    # 4 syllables (repeated_phrase based)
    "The cat is here": {
        "repeated_phrase": "The cat is here",  # The(1) cat(1) is(1) here(1) = 4 syllables
        "context_sentence": "I told you the cat is here, but you didn't believe me"
    },
    "My dog is big": {
        "repeated_phrase": "My dog is big",  # My(1) dog(1) is(1) big(1) = 4 syllables
        "context_sentence": "Everyone knows my dog is big, so don't be surprised"
    },
    "She said hello": {
        "repeated_phrase": "She said hello",  # She(1) said(1) hel-lo(2) = 4 syllables
        "context_sentence": "When she said hello, everyone turned around to look"
    },
    "We said goodbye": {
        "repeated_phrase": "We said goodbye",  # We(1) said(1) good-bye(2) = 4 syllables
        "context_sentence": "After we said goodbye, the train left the station"
    },
    "I feel happy": {
        "repeated_phrase": "I feel happy",  # I(1) feel(1) hap-py(2) = 4 syllables
        "context_sentence": "Whenever I feel happy, I like to sing songs"
    },
    "He is running": {
        "repeated_phrase": "He is running",  # He(1) is(1) run-ning(2) = 4 syllables
        "context_sentence": "Look, he is running toward the finish line"
    },
    "Kids are jumping": {
        "repeated_phrase": "Kids are jumping",  # Kids(1) are(1) jump-ing(2) = 4 syllables
        "context_sentence": "In the playground, kids are jumping on the trampoline"
    },
    
    # 6 syllables (repeated_phrase based)
    "The beautiful sunset": {
        "repeated_phrase": "The beautiful sunset",  # The(1) beau-ti-ful(3) sun-set(2) = 6 syllables
        "context_sentence": "We watched the beautiful sunset from the mountain top"
    },
    "What a wonderful day": {
        "repeated_phrase": "What a wonderful day",  # What(1) a(1) won-der-ful(3) day(1) = 6 syllables
        "context_sentence": "She exclaimed what a wonderful day it was for hiking"
    },
    "This is amazing work": {
        "repeated_phrase": "This is amazing work",  # This(1) is(1) a-ma-zing(3) work(1) = 6 syllables
        "context_sentence": "The professor said this is amazing work you've done"
    },
    "You did fantastic job": {
        "repeated_phrase": "You did fantastic job",  # You(1) did(1) fan-tas-tic(3) job(1) = 6 syllables
        "context_sentence": "The manager told me you did fantastic job on the project"
    },
    "The food is delicious": {
        "repeated_phrase": "The food is delicious",  # The(1) food(1) is(1) de-li-cious(3) = 6 syllables
        "context_sentence": "All the guests agreed the food is delicious tonight"
    },
    "That was incredible": {
        "repeated_phrase": "That was incredible",  # That(1) was(1) in-cred-i-ble(4) = 6 syllables
        "context_sentence": "Everyone in the audience thought that was incredible performance"
    },
    
    # 7 syllables (repeated_phrase based)
    "The view is magnificent": {
        "repeated_phrase": "The view is magnificent",  # The(1) view(1) is(1) mag-nif-i-cent(4) = 7 syllables
        "context_sentence": "From this balcony, the view is magnificent in every direction"
    },
    "We saw spectacular show": {
        "repeated_phrase": "We saw spectacular show",  # We(1) saw(1) spec-tac-u-lar(4) show(1) = 7 syllables
        "context_sentence": "Last night we saw spectacular show at the theater"
    },
    
    # 8 syllables (repeated_phrase based)
    "This is unbelievable news": {
        "repeated_phrase": "This is unbelievable news",  # This(1) is(1) un-be-liev-a-ble(5) news(1) = 8 syllables
        "context_sentence": "When I heard this is unbelievable news, I couldn't sleep"
    },
    "He has great personality": {
        "repeated_phrase": "He has great personality",  # He(1) has(1) great(1) per-son-al-i-ty(5) = 8 syllables
        "context_sentence": "All his friends agree he has great personality and charm"
    },
    "Good communication is key": {
        "repeated_phrase": "Good communication is key",  # Good(1) com-mu-ni-ca-tion(5) is(1) key(1) = 8 syllables
        "context_sentence": "The therapist explained good communication is key to relationships"
    },
    
    # 9 syllables (repeated_phrase based)
    "Congratulations on your success": {
        "repeated_phrase": "Congratulations on your success",  # Con-grat-u-la-tions(5) on(1) your(1) suc-cess(2) = 9 syllables
        "context_sentence": "The principal said congratulations on your success to the graduates"
    },
    "She studies at university": {
        "repeated_phrase": "She studies at university",  # She(1) stud-ies(2) at(1) u-ni-ver-si-ty(5) = 9 syllables
        "context_sentence": "Her parents are proud she studies at university in the city"
    },
    "She has extraordinary talent": {
        "repeated_phrase": "She has extraordinary talent",  # She(1) has(1) ex-traor-di-nar-y(5) tal-ent(2) = 9 syllables
        "context_sentence": "The music teacher noticed she has extraordinary talent for piano"
    },
    "This is big responsibility": {
        "repeated_phrase": "This is big responsibility",  # This(1) is(1) big(1) re-spon-si-bil-i-ty(6) = 9 syllables
        "context_sentence": "The manager warned this is big responsibility for someone so young"
    },
    
    # 5 syllables (new)
    "Today is beautiful": {
        "repeated_phrase": "Today is beautiful",  # To-day(2) is(1) beau-ti-ful(3) = 5 syllables
        "context_sentence": "Everyone agrees today is beautiful weather for walking"
    },
    "Music sounds amazing": {
        "repeated_phrase": "Music sounds amazing",  # Mu-sic(2) sounds(1) a-maz-ing(3) = 5 syllables
        "context_sentence": "The concert hall music sounds amazing tonight"
    },
    "This work is perfect": {
        "repeated_phrase": "This work is perfect",  # This(1) work(1) is(1) per-fect(2) = 5 syllables
        "context_sentence": "The teacher said this work is perfect for your grade level"
    },
    "We love good coffee": {
        "repeated_phrase": "We love good coffee",  # We(1) love(1) good(1) cof-fee(2) = 5 syllables
        "context_sentence": "At the café we love good coffee and fresh pastries"
    },
    
    # 10 syllables (new)
    "This is absolutely incredible work": {
        "repeated_phrase": "This is absolutely incredible work",  # This(1) is(1) ab-so-lute-ly(4) in-cred-i-ble(4) work(1) = 10 syllables
        "context_sentence": "The professor commented this is absolutely incredible work from a student"
    },
    "Communication is extremely important today": {
        "repeated_phrase": "Communication is extremely important today",  # Com-mu-ni-ca-tion(5) is(1) ex-treme-ly(3) im-por-tant(3) to-day(2) = 10 syllables  
        "context_sentence": "In business communication is extremely important today more than ever"
    }
}

# ===== Output path =====
out_path = str(REPO_ROOT / "meta" / "speech_to_song.csv")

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
    
    # Parameter indices for speech to song:
    # (rep_count, syll_count, gap_dur, voice)
    param_names = ['repetition_count', 'syllable_count', 'gap_duration', 'voice_gender']
    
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

def is_miniset_combination(repetition_count, syllable_count, gap_duration, voice_gender):
    """Check if combination is in the randomly selected miniset."""
    # This will be populated after miniset selection
    return (repetition_count, syllable_count, gap_duration, voice_gender) in miniset_combinations

def calculate_duration_ms(repetition_count, syllable_count, gap_duration):
    """Calculate total duration for repeated phrases + context sentence."""
    # Repeated phrase duration: ~0.5s per syllable + 1s for additional words
    repeated_phrase_duration = syllable_count * 0.5 + 1.0
    # Repeated section: repeated phrases + gaps between them
    repeated_section_duration = repetition_count * repeated_phrase_duration + (repetition_count - 1) * gap_duration
    # Context sentence duration: ~3s average
    context_sentence_duration = 3.0
    # Gap between repeated section and context sentence
    final_gap = 1.0
    
    total_duration = repeated_section_duration + final_gap + context_sentence_duration
    return int(total_duration * 1000)

def select_phrase_id(syllable_count, voice_gender):
    """Select appropriate phrase ID based on syllable count and voice gender."""
    phrases = phrase_ids_by_syllables[syllable_count]
    # Simple selection: use first phrase for male, second for female
    if voice_gender == "male":
        return phrases[0] if len(phrases) > 0 else phrases[0]
    else:
        return phrases[1] if len(phrases) > 1 else phrases[0]

def select_phrase_info(word):
    """Select appropriate phrase info for the word."""
    if word in phrase_templates:
        return phrase_templates[word]
    else:
        # Fallback for unknown words
        return {
            "repeated_phrase": f"This is a phrase with {word}",
            "context_sentence": f"The context sentence contains this is a phrase with {word}"
        }

def make_params(repetition_count, syllable_count, gap_duration, voice_gender, is_control=False, control_type=None, musicalization_strength=0.0):
    """Create parameter dictionary for stimulus generation."""
    phrase_id = select_phrase_id(syllable_count, voice_gender)
    phrase_info = select_phrase_info(phrase_id)
    duration_ms = calculate_duration_ms(repetition_count, syllable_count, gap_duration)

    params = {
        "fs_hz": 48000,
        "phrase_id": phrase_id,
        "repeated_phrase": phrase_info["repeated_phrase"],
        "context_sentence": phrase_info["context_sentence"],
        "repetition_count": repetition_count,
        "syllable_count": syllable_count,
        "gap_duration": gap_duration,
        "voice_gender": voice_gender,
        "duration_ms": duration_ms,
        "is_control": is_control,
        "control_type": control_type if is_control else "none",
        "musicalization_strength": musicalization_strength,
    }

    # The melodic transform is what `musicalization_strength` scales; it is
    # attached whenever any musicalization is applied.
    if musicalization_strength > 0 or control_type == "song_phrase":
        params["melodic_transform"] = {
            "apply": True,
            "pitch_quantize_to_scale": "major",  # Quantize pitch to major scale
            "pitch_shift_cents": 0,  # Optional pitch shift
            "add_vibrato": True,
            "vibrato_rate_hz": 5.5,  # Typical singing vibrato rate
            "vibrato_depth_cents": 30,  # Subtle vibrato depth
            "tempo_regularize": True,  # Make timing more regular/rhythmic
            "formant_preserve": True,  # Preserve formants during pitch shift
        }

    return params

# ===== Generate conditions =====
rows = []
counter = 1

# Generate all parameter combinations for miniset selection
all_main_combinations = list(itertools.product(
    repetition_counts, syllable_counts, gap_durations, voice_genders
))

# Create balanced miniset (10% of all combinations)
miniset_combinations = create_balanced_miniset(all_main_combinations, target_percentage=0.1, random_seed=42)

# Main experimental conditions and control conditions
for (rep_count, syll_count, gap_dur, voice, mus_strength) in itertools.product(
    repetition_counts, syllable_counts, gap_durations, voice_genders,
    musicalization_strengths
):
    # Check if this is a miniset combination
    miniset_flag = "True" if is_miniset_combination(
        rep_count, syll_count, gap_dur, voice
    ) else "False"
    
    # Determine if this is a control condition (repetition_count == 1 means no repetition)
    is_control = rep_count == 1
    control_type = "speech_once" if is_control else "none"
    condition = "control_speech_once" if is_control else "main"
    
    # Create parameters
    params = make_params(rep_count, syll_count, gap_dur, voice, is_control=is_control,
                         control_type=control_type, musicalization_strength=mus_strength)

    # gt_label: what the excerpt objectively is when heard once. Only a fully
    # musicalized excerpt is acoustically sung.
    gt_label = "yes" if mus_strength >= 1.0 else "no"
    # illusion_label: what a listener susceptible to the illusion reports --
    # sung either because the audio is sung, or because repetition made it so.
    illusion_label = "yes" if (gt_label == "yes" or rep_count >= 4) else "no"
    rows.append({
        "stimulus_id": f"STS_{counter:04d}",
        "illusion_name": "speech_to_song",
        "condition": condition,
        "repetition_count": rep_count,
        "syllable_count": syll_count,
        "gap_duration": gap_dur,
        "voice_gender": voice,
        "musicalization_strength": mus_strength,
        "duration_ms": params["duration_ms"],
        "label_set": "yes|no",
        "gt_label": gt_label,
        "illusion_label": illusion_label,
        "question": "Did the repeated part sound like singing rather than speech in the last sentence? (yes/no)",
        "is_control": is_control,
        "control_type": control_type,
        "is_miniset": miniset_flag,
        "parameters": json.dumps(params, separators=(",", ":"))
    })
    counter += 1

# ===== Additional Control conditions =====
# Generate additional song-like controls for some conditions (excluding repetition_count=1 which are already handled above)
import random
random.seed(42)

# Select 20% of non-single-repetition conditions for song-like control
main_combinations_for_song_control = [(r, s, g, v) for (r, s, g, v) in all_main_combinations if r > 1]
control_sample_size = len(main_combinations_for_song_control) // 5
control_combinations = random.sample(main_combinations_for_song_control, control_sample_size)

for (rep_count, syll_count, gap_dur, voice) in control_combinations:
    # Control: Song-like processing (with actual repetitions but processed to sound more song-like)
    params_song = make_params(rep_count, syll_count, gap_dur, voice, is_control=True,
                              control_type="song_phrase", musicalization_strength=1.0)
    
    rows.append({
        "stimulus_id": f"STS_{counter:04d}",
        "illusion_name": "speech_to_song",
        "condition": "control_song_phrase",
        "repetition_count": rep_count,
        "syllable_count": syll_count,
        "gap_duration": gap_dur,
        "voice_gender": voice,
        "musicalization_strength": 1.0,
        "duration_ms": params_song["duration_ms"],
        "label_set": "yes|no",
        "gt_label": "yes",  # control: same as illusion_label
        "illusion_label": "yes",  # Song processing should sound song-like
        "question": "Did the repeated part sound like singing rather than speech in the last sentence? (yes/no)",
        "is_control": True,
        "control_type": "song_phrase",
        "is_miniset": "yes" if is_miniset_combination(rep_count, syll_count, gap_dur, voice) else "False",
        "parameters": json.dumps(params_song, separators=(",", ":"))
    })
    counter += 1

# ===== Write CSV =====
print("=== SPEECH-TO-SONG SUMMARY ===")
print(f"Total conditions: {len(rows)}")

main_conditions = [r for r in rows if r["condition"] == "main"]
control_conditions = [r for r in rows if r["condition"].startswith("control")]
miniset_conditions = [r for r in rows if r["is_miniset"] == "True"]

print(f"Main conditions: {len(main_conditions)}")
print(f"Control conditions: {len(control_conditions)}")
print(f"Main:Control ratio: {len(main_conditions)/len(control_conditions):.1f}:1")
print(f"Miniset conditions: {len(miniset_conditions)}")
print(f"Control ratio: {len(control_conditions)/len(rows)*100:.1f}%")
print(f"Miniset ratio: {len(miniset_conditions)/len(rows)*100:.1f}%")

print(f"\nParameter space verification:")
total_combinations = (len(repetition_counts) * len(syllable_counts) * len(gap_durations)
                      * len(voice_genders) * len(musicalization_strengths))
# Main conditions: repetition_count > 1
expected_main = (len([r for r in repetition_counts if r > 1]) * len(syllable_counts)
                 * len(gap_durations) * len(voice_genders) * len(musicalization_strengths))
# Control conditions: repetition_count == 1 (speech_once) + song_phrase controls
single_rep_controls = (len([r for r in repetition_counts if r == 1]) * len(syllable_counts)
                       * len(gap_durations) * len(voice_genders) * len(musicalization_strengths))
expected_control = single_rep_controls + control_sample_size
expected_total = expected_main + expected_control

print(f"  Expected main conditions (rep_count > 1): {expected_main}")
print(f"  Actual main conditions: {len(main_conditions)}")
print(f"  Expected control conditions: {expected_control} (speech_once: {single_rep_controls} + song_phrase: {control_sample_size})")
print(f"  Actual control conditions: {len(control_conditions)}")
print(f"  Expected total conditions: {expected_total}")
print(f"  Actual total conditions: {len(rows)}")
print(f"  Main match: {'✓' if len(main_conditions) == expected_main else '✗'}")
print(f"  Control match: {'✓' if len(control_conditions) == expected_control else '✗'}")
print(f"  Total match: {'✓' if len(rows) == expected_total else '✗'}")

# Write to CSV
fieldnames = [
    "illusion_name", "stimulus_id", "condition", "is_control", "is_miniset",
    "label_set", "gt_label", "illusion_label", "question",
    "musicalization_strength", "parameters"
]
with open(out_path, 'w', newline='', encoding='utf-8') as f:
    if rows:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)

print(f"\nCSV written to: {out_path}")
