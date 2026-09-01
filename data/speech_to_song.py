#!/usr/bin/env python3
"""
Speech-to-Song Illusion Data Generator

Generates audio data for speech-to-song experiments.
Creates audio files in data/speech_to_song/{stimulus_id}/ directory structure.

The speech-to-song illusion occurs when repeated speech segments gradually sound more song-like
due to the repetition highlighting the prosodic and rhythmic patterns.
"""

import os
import sys
import json
import hashlib
import numpy as np
import soundfile as sf
from pathlib import Path
import csv
from typing import Dict, Any, List
from scipy import signal as sp_signal
import librosa
import tempfile
import requests
from io import BytesIO
import argparse
from tqdm import tqdm
import multiprocessing as mp
from multiprocessing import Pool, cpu_count, get_context

# Deterministic per-stimulus seeding: without it the noise carriers differ on
# every run, so the same meta row cannot be re-rendered identically.
sys.path.insert(0, str(Path(__file__).resolve().parent / "_common"))
try:
    from seeding import seed_stimulus
except ImportError:                                  # seeding is optional
    def seed_stimulus(stimulus_id):
        return None


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "speech_to_song"
TTS_CACHE_DIR = REPO_ROOT / "data" / ".tts_cache"

# Neural TTS renders phrases with continuously gliding F0; slowing it slightly
# yields clearer syllable nuclei and measurably more stable pitch plateaus,
# which the musicalization stage then works from.
SPEECH_RATE = "-15%"

sys.path.insert(0, str(Path(__file__).resolve().parent / "_common"))
try:
    from musicalize import musicalize
    MUSICALIZE_AVAILABLE = True
except ImportError:
    MUSICALIZE_AVAILABLE = False

    def musicalize(audio, fs, strength=1.0, return_info=False, **kwargs):
        info = {"n_syllables": 0, "beat_s": None, "applied": False}
        return (audio, info) if return_info else audio

# Numba JIT compilation for performance-critical functions
try:
    from numba import jit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator


# ============================================================
# Numba-optimized functions (must be outside class)
# ============================================================

@jit(nopython=True, cache=True, fastmath=True)
def _compute_energy_zcr_numba(audio: np.ndarray, frame_length: int, hop_length: int):
    """Numba-optimized energy and zero-crossing rate computation."""
    n_frames = (len(audio) - frame_length) // hop_length
    energy = np.zeros(n_frames, dtype=np.float64)
    zcr = np.zeros(n_frames, dtype=np.float64)

    for i in range(n_frames):
        start = i * hop_length
        frame = audio[start:start + frame_length]

        # Energy
        energy[i] = np.sum(frame ** 2)

        # Zero-crossing rate
        signs = np.sign(frame)
        crossings = 0.0
        for j in range(1, len(signs)):
            if signs[j] != signs[j-1]:
                crossings += 1.0
        zcr[i] = crossings / (2.0 * len(frame))

    return energy, zcr


@jit(nopython=True, cache=True, fastmath=True)
def _compute_autocorr_pitch_numba(audio: np.ndarray, frame_length: int, hop_length: int,
                                   min_period: int, max_period: int, fs: int):
    """Numba-optimized pitch detection using autocorrelation."""
    n_frames = (len(audio) - frame_length) // hop_length
    pitch_values = np.zeros(n_frames, dtype=np.float64)

    for i in range(n_frames):
        start = i * hop_length
        frame = audio[start:start + frame_length]

        # Simple autocorrelation for pitch detection
        best_corr = 0.0
        best_period = 0

        for period in range(min_period, min(max_period, len(frame) // 2)):
            corr = 0.0
            for j in range(len(frame) - period):
                corr += frame[j] * frame[j + period]
            corr /= (len(frame) - period)

            if corr > best_corr:
                best_corr = corr
                best_period = period

        if best_period > 0:
            pitch_values[i] = fs / best_period
        else:
            pitch_values[i] = 0.0

    return pitch_values


def _process_single_speech_stimulus(task: dict) -> bool:
    """Process a single speech-to-song stimulus for multiprocessing."""
    try:
        stimulus_id = task['stimulus_id']
        params = json.loads(task['params_json'])
        is_control = task['is_control']
        is_miniset = task['is_miniset']
        data_dir = task['data_dir']
        fs = task['fs']
        use_gpu = task['use_gpu']

        # Create generator instance for this worker
        generator = SpeechToSongGenerator(data_dir=data_dir, fs=fs, use_gpu=use_gpu)

        # Generate and save
        seed_stimulus(stimulus_id)
        audio = generator.generate_stimulus(params)
        generator.save_stimulus(stimulus_id, audio, params, is_control, is_miniset)

        return True
    except Exception as e:
        print(f"Error generating {task.get('stimulus_id', 'unknown')}: {e}")
        return False

class SpeechToSongGenerator:
    def __init__(self, data_dir: str = None, fs: int = 48000, use_gpu: bool = True):
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        self.fs = fs
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # Only ~48 distinct (sentence, gender) renditions exist across the whole
        # stimulus set, so TTS output is cached on disk and shared by workers.
        self.tts_cache_dir = TTS_CACHE_DIR
        self.tts_cache_dir.mkdir(parents=True, exist_ok=True)

        # GPU configuration for Whisper alignment
        self.use_gpu = use_gpu
        self.device = self._detect_device()
        
        # Pre-defined phrase templates for speech-to-song illusion
        # Structure: repeated_phrase (to be repeated) + context_sentence (containing the phrase)
        self.phrase_templates = {
            # 3 syllables (repeated_phrase based)
            "I run fast": {
                "repeated_phrase": "I run fast",  # I(1) run(1) fast(1) = 3 syllables
                "context_sentence": "When I run fast, people always stare at me",
                "syllable_count": 3,
                "language": "en"
            },
            "They jump high": {
                "repeated_phrase": "They jump high",  # They(1) jump(1) high(1) = 3 syllables
                "context_sentence": "The athletes they jump high during the competition",
                "syllable_count": 3,
                "language": "en"
            },
            "Please sit down": {
                "repeated_phrase": "Please sit down",  # Please(1) sit(1) down(1) = 3 syllables
                "context_sentence": "The teacher said please sit down to all the students",
                "syllable_count": 3,
                "language": "en"
            },
            
            # 4 syllables (repeated_phrase based)
            "The cat is here": {
                "repeated_phrase": "The cat is here",  # The(1) cat(1) is(1) here(1) = 4 syllables
                "context_sentence": "I told you the cat is here, but you didn't believe me",
                "syllable_count": 4,
                "language": "en"
            },
            "My dog is big": {
                "repeated_phrase": "My dog is big",  # My(1) dog(1) is(1) big(1) = 4 syllables
                "context_sentence": "Everyone knows my dog is big, so don't be surprised",
                "syllable_count": 4,
                "language": "en"
            },
            "She said hello": {
                "repeated_phrase": "She said hello",  # She(1) said(1) hel-lo(2) = 4 syllables
                "context_sentence": "When she said hello, everyone turned around to look",
                "syllable_count": 4,
                "language": "en"
            },
            "We said goodbye": {
                "repeated_phrase": "We said goodbye",  # We(1) said(1) good-bye(2) = 4 syllables
                "context_sentence": "After we said goodbye, the train left the station",
                "syllable_count": 4,
                "language": "en"
            },
            "I feel happy": {
                "repeated_phrase": "I feel happy",  # I(1) feel(1) hap-py(2) = 4 syllables
                "context_sentence": "Whenever I feel happy, I like to sing songs",
                "syllable_count": 4,
                "language": "en"
            },
            "He is running": {
                "repeated_phrase": "He is running",  # He(1) is(1) run-ning(2) = 4 syllables
                "context_sentence": "Look, he is running toward the finish line",
                "syllable_count": 4,
                "language": "en"
            },
            "Kids are jumping": {
                "repeated_phrase": "Kids are jumping",  # Kids(1) are(1) jump-ing(2) = 4 syllables
                "context_sentence": "In the playground, kids are jumping on the trampoline",
                "syllable_count": 4,
                "language": "en"
            },
            
            # 6 syllables (repeated_phrase based)
            "The beautiful sunset": {
                "repeated_phrase": "The beautiful sunset",  # The(1) beau-ti-ful(3) sun-set(2) = 6 syllables
                "context_sentence": "We watched the beautiful sunset from the mountain top",
                "syllable_count": 6,
                "language": "en"
            },
            "What a wonderful day": {
                "repeated_phrase": "What a wonderful day",  # What(1) a(1) won-der-ful(3) day(1) = 6 syllables
                "context_sentence": "She exclaimed what a wonderful day it was for hiking",
                "syllable_count": 6,
                "language": "en"
            },
            "This is amazing work": {
                "repeated_phrase": "This is amazing work",  # This(1) is(1) a-ma-zing(3) work(1) = 6 syllables
                "context_sentence": "The professor said this is amazing work you've done",
                "syllable_count": 6,
                "language": "en"
            },
            "You did fantastic job": {
                "repeated_phrase": "You did fantastic job",  # You(1) did(1) fan-tas-tic(3) job(1) = 6 syllables
                "context_sentence": "The manager told me you did fantastic job on the project",
                "syllable_count": 6,
                "language": "en"
            },
            "The food is delicious": {
                "repeated_phrase": "The food is delicious",  # The(1) food(1) is(1) de-li-cious(3) = 6 syllables
                "context_sentence": "All the guests agreed the food is delicious tonight",
                "syllable_count": 6,
                "language": "en"
            },
            "That was incredible": {
                "repeated_phrase": "That was incredible",  # That(1) was(1) in-cred-i-ble(4) = 6 syllables
                "context_sentence": "Everyone in the audience thought that was incredible performance",
                "syllable_count": 6,
                "language": "en"
            },
            
            # 7 syllables (repeated_phrase based)
            "The view is magnificent": {
                "repeated_phrase": "The view is magnificent",  # The(1) view(1) is(1) mag-nif-i-cent(4) = 7 syllables
                "context_sentence": "From this balcony, the view is magnificent in every direction",
                "syllable_count": 7,
                "language": "en"
            },
            "We saw spectacular show": {
                "repeated_phrase": "We saw spectacular show",  # We(1) saw(1) spec-tac-u-lar(4) show(1) = 7 syllables
                "context_sentence": "Last night we saw spectacular show at the theater",
                "syllable_count": 7,
                "language": "en"
            },
            
            # 8 syllables (repeated_phrase based)
            "This is unbelievable news": {
                "repeated_phrase": "This is unbelievable news",  # This(1) is(1) un-be-liev-a-ble(5) news(1) = 8 syllables
                "context_sentence": "When I heard this is unbelievable news, I couldn't sleep",
                "syllable_count": 8,
                "language": "en"
            },
            "He has great personality": {
                "repeated_phrase": "He has great personality",  # He(1) has(1) great(1) per-son-al-i-ty(5) = 8 syllables
                "context_sentence": "All his friends agree he has great personality and charm",
                "syllable_count": 8,
                "language": "en"
            },
            "Good communication is key": {
                "repeated_phrase": "Good communication is key",  # Good(1) com-mu-ni-ca-tion(5) is(1) key(1) = 8 syllables
                "context_sentence": "The therapist explained good communication is key to relationships",
                "syllable_count": 8,
                "language": "en"
            },
            
            # 9 syllables (repeated_phrase based)
            "Congratulations on your success": {
                "repeated_phrase": "Congratulations on your success",  # Con-grat-u-la-tions(5) on(1) your(1) suc-cess(2) = 9 syllables
                "context_sentence": "The principal said congratulations on your success to the graduates",
                "syllable_count": 9,
                "language": "en"
            },
            "She studies at university": {
                "repeated_phrase": "She studies at university",  # She(1) stud-ies(2) at(1) u-ni-ver-si-ty(5) = 9 syllables
                "context_sentence": "Her parents are proud she studies at university in the city",
                "syllable_count": 9,
                "language": "en"
            },
            "She has extraordinary talent": {
                "repeated_phrase": "She has extraordinary talent",  # She(1) has(1) ex-traor-di-nar-y(5) tal-ent(2) = 9 syllables
                "context_sentence": "The music teacher noticed she has extraordinary talent for piano",
                "syllable_count": 9,
                "language": "en"
            },
            "This is big responsibility": {
                "repeated_phrase": "This is big responsibility",  # This(1) is(1) big(1) re-spon-si-bil-i-ty(6) = 9 syllables
                "context_sentence": "The manager warned this is big responsibility for someone so young",
                "syllable_count": 9,
                "language": "en"
            }
        }

    def _detect_device(self) -> str:
        """Detect and return the best available device for Whisper model."""
        if not self.use_gpu:
            print("[Device] GPU disabled, using CPU")
            return "cpu"

        try:
            import torch
            if torch.cuda.is_available():
                device = "cuda"
                gpu_name = torch.cuda.get_device_name(0)
                print(f"[Device] Using GPU: {gpu_name}")
                return device
            else:
                print("[Device] CUDA not available, using CPU")
                return "cpu"
        except ImportError:
            print("[Device] PyTorch not available, using CPU")
            return "cpu"

    # Fixed voice per gender: the stimulus set must be reproducible, and
    # querying the voice list per call cost one network round trip per stimulus.
    VOICES = {"female": "en-US-AriaNeural", "male": "en-US-GuyNeural"}

    def synthesize_phrase(self, text: str, voice_gender: str = "female") -> np.ndarray:
        """Synthesize a phrase with Edge-TTS, caching renditions on disk.

        The same carrier sentence is reused by dozens of stimuli, so results are
        keyed by (text, gender, rate) and written to a shared cache directory.
        """
        voice = self.VOICES.get(voice_gender.lower(), self.VOICES["female"])
        key = hashlib.md5(
            f"{text}|{voice}|{SPEECH_RATE}|{self.fs}".encode("utf-8")
        ).hexdigest()
        cache_path = self.tts_cache_dir / f"{key}.wav"

        if cache_path.exists():
            try:
                audio, _ = librosa.load(str(cache_path), sr=self.fs)
                if len(audio) > 0:
                    return audio
            except Exception:
                pass  # fall through and re-synthesize

        try:
            import asyncio
            import edge_tts

            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_file:
                tmp_path = tmp_file.name

            async def generate_speech():
                communicate = edge_tts.Communicate(text, voice, rate=SPEECH_RATE)
                await communicate.save(tmp_path)

            asyncio.run(generate_speech())

            audio, _ = librosa.load(tmp_path, sr=self.fs)
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

            if np.max(np.abs(audio)) > 0:
                audio = audio / np.max(np.abs(audio)) * 0.7

            # Write via a temp file so concurrent workers never read a partial file.
            try:
                tmp_cache = cache_path.with_suffix(f".{os.getpid()}.tmp")
                sf.write(str(tmp_cache), audio, self.fs, format="WAV")
                os.replace(str(tmp_cache), str(cache_path))
            except Exception:
                pass

            return audio

        except ImportError:
            print("Edge-TTS not available, trying gTTS...")
            return self._synthesize_with_gtts(text, voice_gender)
        except Exception as e:
            print(f"Error with Edge-TTS synthesis: {e}, trying gTTS...")
            return self._synthesize_with_gtts(text, voice_gender)

    def _synthesize_with_gtts(self, text: str, voice_gender: str) -> np.ndarray:
        """Fallback synthesis using gTTS."""
        try:
            from gtts import gTTS
            
            # Create temporary file for TTS output
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_file:
                tmp_path = tmp_file.name
                
            # Generate TTS (gTTS doesn't support gender selection, but we can try different approaches)
            tts = gTTS(text=text, lang='en', slow=False)
            tts.save(tmp_path)
            
            # Load the generated audio
            audio, sr = librosa.load(tmp_path, sr=self.fs)
            
            # Clean up temporary file
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            
            # Apply basic pitch shifting for gender approximation
            if voice_gender.lower() == "male":
                # Lower pitch for male voice (shift down by ~20%)
                audio = self._pitch_shift(audio, -0.2)
            else:
                # Slightly higher pitch for female voice (shift up by ~10%)
                audio = self._pitch_shift(audio, 0.1)
                
            # Normalize
            if np.max(np.abs(audio)) > 0:
                audio = audio / np.max(np.abs(audio)) * 0.7
                
            return audio
            
        except ImportError:
            print("gTTS not available, using fallback synthesis")
            return self._fallback_synthesis_text(text, voice_gender)
        except Exception as e:
            print(f"Error with gTTS synthesis: {e}")
            return self._fallback_synthesis_text(text, voice_gender)
                
    def _fallback_synthesis_text(self, text: str, voice_gender: str = "female") -> np.ndarray:
        """Fallback synthesis for text."""
        # Estimate duration based on text length (roughly 0.1s per character)
        duration = max(0.5, len(text) * 0.1)
        n_samples = int(duration * self.fs)
        t = np.linspace(0, duration, n_samples, endpoint=False)
        
        # Adjust fundamental frequency based on gender
        if voice_gender.lower() == "male":
            f0 = 120  # Hz - lower for male voice
        else:
            f0 = 200  # Hz - higher for female voice
            
        # Simple tone with some modulation
        signal = np.sin(2 * np.pi * f0 * t)
        signal += 0.3 * np.sin(2 * np.pi * f0 * 2 * t)  # Second harmonic
        signal += 0.1 * np.sin(2 * np.pi * f0 * 3 * t)  # Third harmonic
        
        # Add envelope
        envelope = np.exp(-t * 2)  # Decay envelope
        signal *= envelope
        
        # Normalize
        signal = signal / np.max(np.abs(signal)) * 0.5
        
        return signal
    
    def _pitch_shift(self, audio: np.ndarray, shift_factor: float) -> np.ndarray:
        """Apply pitch shifting to audio signal."""
        try:
            # Use librosa for pitch shifting
            shifted_audio = librosa.effects.pitch_shift(audio, sr=self.fs, n_steps=shift_factor * 12)
            return shifted_audio
        except Exception as e:
            print(f"Pitch shifting failed: {e}, returning original audio")
            return audio
        
    def add_beat_cue(self, audio: np.ndarray, beat_cue: str) -> np.ndarray:
        """Add metronome beat cue if requested."""
        if beat_cue == "off":
            return audio
            
        # Generate metronome clicks
        click_freq = 1000  # Hz
        click_duration = 0.05  # 50ms
        click_interval = 0.5  # 500ms between clicks
        
        click_samples = int(click_duration * self.fs)
        interval_samples = int(click_interval * self.fs)
        
        # Generate single click
        t_click = np.linspace(0, click_duration, click_samples, endpoint=False)
        click = np.sin(2 * np.pi * click_freq * t_click) * np.exp(-t_click * 20)
        
        # Add clicks throughout the audio
        audio_with_clicks = audio.copy()
        for i in range(0, len(audio), interval_samples):
            end_idx = min(i + click_samples, len(audio))
            click_len = end_idx - i
            if click_len > 0:
                audio_with_clicks[i:end_idx] += click[:click_len] * 0.3
                
        return audio_with_clicks

    def _extract_phrase_with_forced_alignment(self, sentence_audio: np.ndarray, target_phrase: str,
                                               sentence_text: str, voice_gender: str = "female") -> np.ndarray:
        """Extract phrase using Whisper-based forced alignment for accurate word boundaries."""
        try:
            import stable_whisper

            print(f"[Forced Alignment] Extracting '{target_phrase}' using Whisper alignment")

            # Save audio to temporary file for Whisper processing
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                tmp_path = tmp_file.name

            # Resample to 16kHz for Whisper (required)
            audio_16k = librosa.resample(sentence_audio, orig_sr=self.fs, target_sr=16000)
            sf.write(tmp_path, audio_16k, 16000)

            # Load Whisper model (use base for speed, can upgrade to small/medium for accuracy)
            if not hasattr(self, '_whisper_model'):
                print(f"[Forced Alignment] Loading Whisper model on {self.device} (first time)...")
                self._whisper_model = stable_whisper.load_model('base', device=self.device)

            # Transcribe with word-level timestamps
            result = self._whisper_model.transcribe(tmp_path, word_timestamps=True)

            # Clean up temp file
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

            # Extract word-level timestamps
            words_with_timestamps = []
            for segment in result.segments:
                for word in segment.words:
                    words_with_timestamps.append({
                        'word': word.word.strip().lower(),
                        'start': word.start,
                        'end': word.end
                    })

            if not words_with_timestamps:
                print("[Forced Alignment] No words detected, falling back")
                return None

            print(f"[Forced Alignment] Detected {len(words_with_timestamps)} words: {[w['word'] for w in words_with_timestamps]}")

            # Find target phrase in the detected words
            target_words = target_phrase.lower().split()
            target_start_time = None
            target_end_time = None

            # Fuzzy matching to handle slight transcription differences
            for i in range(len(words_with_timestamps) - len(target_words) + 1):
                match_score = 0
                for j, target_word in enumerate(target_words):
                    detected_word = words_with_timestamps[i + j]['word'].strip('.,!?"\' ')
                    # Check for exact match or close match
                    if detected_word == target_word or self._words_match(detected_word, target_word):
                        match_score += 1

                # Require at least 70% word match
                if match_score >= len(target_words) * 0.7:
                    target_start_time = words_with_timestamps[i]['start']
                    target_end_time = words_with_timestamps[i + len(target_words) - 1]['end']
                    print(f"[Forced Alignment] Found phrase match at words {i}-{i+len(target_words)-1}")
                    break

            if target_start_time is None:
                print(f"[Forced Alignment] Could not find phrase '{target_phrase}' in transcript")
                return None

            # Add small padding for natural boundaries (10ms on each side)
            padding = 0.01
            total_duration = len(sentence_audio) / self.fs
            target_start_time = max(0, target_start_time - padding)
            target_end_time = min(total_duration, target_end_time + padding)

            print(f"[Forced Alignment] Precise timing: {target_start_time:.3f}s - {target_end_time:.3f}s")

            # Convert to sample indices (at original sample rate)
            start_sample = int(target_start_time * self.fs)
            end_sample = int(target_end_time * self.fs)

            # Extract and clean the segment
            extracted_audio = sentence_audio[start_sample:end_sample]
            extracted_audio = self._clean_extracted_segment(extracted_audio)

            print(f"[Forced Alignment] Extracted {len(extracted_audio)/self.fs:.3f}s segment")
            return extracted_audio

        except ImportError:
            print("[Forced Alignment] stable-whisper not available, install with: pip install stable-ts")
            return None
        except Exception as e:
            print(f"[Forced Alignment] Error: {e}")
            return None

    def _words_match(self, word1: str, word2: str) -> bool:
        """Check if two words match with some tolerance for transcription errors."""
        # Exact match
        if word1 == word2:
            return True

        # Handle common transcription variations
        # Remove common punctuation
        w1 = word1.strip('.,!?"\' ').lower()
        w2 = word2.strip('.,!?"\' ').lower()

        if w1 == w2:
            return True

        # Check for substring match (handles "it's" vs "its", etc.)
        if w1 in w2 or w2 in w1:
            return True

        # Levenshtein distance for small words (allow 1 char difference)
        if len(w1) <= 4 and len(w2) <= 4:
            if abs(len(w1) - len(w2)) <= 1:
                differences = sum(1 for a, b in zip(w1, w2) if a != b)
                if differences <= 1:
                    return True

        return False

    def _extract_word_from_sentence(self, sentence_audio: np.ndarray, target_phrase: str, sentence_text: str, voice_gender: str = "female") -> np.ndarray:
        """Extract target phrase from sentence audio using precise word-level alignment."""
        try:
            print(f"Extracting phrase '{target_phrase}' from sentence '{sentence_text}'")

            # Try forced alignment first (most accurate)
            extracted = self._extract_phrase_with_forced_alignment(
                sentence_audio, target_phrase, sentence_text, voice_gender
            )
            if extracted is not None and len(extracted) > 0:
                return extracted

            print("Forced alignment failed, falling back to position-based estimation")

            # Fallback: Find exact word positions
            sentence_words = sentence_text.lower().replace(',', '').replace('.', '').split()
            target_words = target_phrase.lower().split()

            print(f"Sentence words: {sentence_words}")
            print(f"Target words: {target_words}")

            # Find the starting position of target phrase in sentence
            target_start_idx = None
            for i in range(len(sentence_words) - len(target_words) + 1):
                if sentence_words[i:i+len(target_words)] == target_words:
                    target_start_idx = i
                    break

            if target_start_idx is None:
                print(f"Could not find exact match for '{target_phrase}' in sentence")
                return self.synthesize_phrase(target_phrase, voice_gender)

            target_end_idx = target_start_idx + len(target_words)
            print(f"Target phrase found at word positions {target_start_idx}-{target_end_idx-1}")

            # Use precise timing estimation based on word positions
            total_words = len(sentence_words)
            total_duration = len(sentence_audio) / self.fs

            # Estimate timing (with some padding for natural speech boundaries)
            word_duration = total_duration / total_words

            # Add small padding before and after for natural word boundaries
            padding_ratio = 0.1  # 10% padding on each side

            start_time = max(0, (target_start_idx - padding_ratio) * word_duration)
            end_time = min(total_duration, (target_end_idx + padding_ratio) * word_duration)

            print(f"Estimated timing: {start_time:.3f}s - {end_time:.3f}s")

            # Convert to sample indices
            start_sample = int(start_time * self.fs)
            end_sample = int(end_time * self.fs)

            # Extract the segment
            extracted_audio = sentence_audio[start_sample:end_sample]

            # Apply basic cleanup
            extracted_audio = self._clean_extracted_segment(extracted_audio)

            print(f"Extracted segment: {len(extracted_audio)} samples ({len(extracted_audio)/self.fs:.3f}s)")

            return extracted_audio

        except Exception as e:
            print(f"Error extracting phrase '{target_phrase}' from sentence: {e}")
            print("Using fallback synthesis")
            return self.synthesize_phrase(target_phrase, voice_gender)
    
    def _clean_extracted_segment(self, audio: np.ndarray) -> np.ndarray:
        """Apply basic cleanup to extracted audio segment."""
        try:
            if len(audio) == 0:
                return audio
            
            # Remove DC offset
            audio = audio - np.mean(audio)
            
            # Apply gentle fade-in/out to avoid clicks
            fade_samples = min(int(0.005 * self.fs), len(audio) // 20)  # 5ms or 5% of segment
            
            if fade_samples > 0:
                # Fade in
                fade_in = np.linspace(0, 1, fade_samples)
                audio[:fade_samples] *= fade_in
                
                # Fade out
                fade_out = np.linspace(1, 0, fade_samples)
                audio[-fade_samples:] *= fade_out
            
            # Normalize
            max_val = np.max(np.abs(audio))
            if max_val > 0:
                audio = audio / max_val * 0.8  # Leave some headroom
            
            return audio
            
        except Exception as e:
            print(f"Audio cleanup failed: {e}")
            return audio
    
    def _create_hybrid_phrase(self, extracted_audio: np.ndarray, isolated_audio: np.ndarray, target_phrase: str) -> np.ndarray:
        """Create a hybrid phrase that combines the prosody of extracted audio with the completeness of isolated audio."""
        try:
            print("Creating hybrid phrase for better accuracy")
            
            # If extracted is too short, use isolated but try to match prosody
            if len(extracted_audio) < len(isolated_audio) * 0.4:
                print("Using isolated phrase with prosody matching")
                
                # Try to match the speaking rate of the extracted segment
                if len(extracted_audio) > 0:
                    # Calculate speaking rate ratio
                    rate_ratio = len(isolated_audio) / len(extracted_audio)
                    
                    # Limit rate adjustment to reasonable bounds
                    rate_ratio = max(0.7, min(rate_ratio, 1.5))
                    
                    # Time-stretch isolated audio to match extracted rate
                    adjusted_audio = librosa.effects.time_stretch(isolated_audio, rate=rate_ratio)
                    
                    # Apply some of the spectral characteristics from extracted audio
                    if len(extracted_audio) > 1000:  # Only if extracted has enough samples
                        adjusted_audio = self._apply_spectral_matching(adjusted_audio, extracted_audio)
                    
                    return self._enhance_extracted_segment(adjusted_audio)
                else:
                    return self._enhance_extracted_segment(isolated_audio)
            
            # If extracted is too long, try to trim it intelligently
            elif len(extracted_audio) > len(isolated_audio) * 2.5:
                print("Trimming overly long extracted phrase")
                
                # Use cross-correlation to find the best matching sub-segment
                best_segment = self._find_best_subsegment(extracted_audio, isolated_audio)
                
                if best_segment is not None:
                    return self._enhance_extracted_segment(best_segment)
                else:
                    # Fallback to center portion
                    center_start = len(extracted_audio) // 4
                    center_end = 3 * len(extracted_audio) // 4
                    return self._enhance_extracted_segment(extracted_audio[center_start:center_end])
            
            # Default case - use extracted audio as is
            return self._enhance_extracted_segment(extracted_audio)
            
        except Exception as e:
            print(f"Hybrid phrase creation failed: {e}")
            return self._enhance_extracted_segment(isolated_audio)
    
    def _apply_spectral_matching(self, target_audio: np.ndarray, reference_audio: np.ndarray) -> np.ndarray:
        """Apply spectral characteristics from reference to target audio."""
        try:
            # Get spectral envelopes
            target_stft = librosa.stft(target_audio)
            reference_stft = librosa.stft(reference_audio)
            
            # Calculate spectral envelope of reference
            ref_magnitude = np.abs(reference_stft)
            ref_envelope = np.mean(ref_magnitude, axis=1, keepdims=True)
            
            # Apply to target
            target_magnitude = np.abs(target_stft)
            target_phase = np.angle(target_stft)
            
            # Smooth spectral matching to avoid artifacts
            target_envelope = np.mean(target_magnitude, axis=1, keepdims=True)
            
            # Blend envelopes
            blend_factor = 0.3  # Conservative blending
            blended_envelope = (1 - blend_factor) * target_envelope + blend_factor * ref_envelope
            
            # Apply blended envelope
            if np.max(target_envelope) > 0:
                scaling = blended_envelope / (target_envelope + 1e-8)
                modified_magnitude = target_magnitude * scaling
                
                # Reconstruct audio
                modified_stft = modified_magnitude * np.exp(1j * target_phase)
                modified_audio = librosa.istft(modified_stft)
                
                return modified_audio
            
            return target_audio
            
        except Exception as e:
            print(f"Spectral matching failed: {e}")
            return target_audio
    
    def _find_best_subsegment(self, long_audio: np.ndarray, reference_audio: np.ndarray) -> np.ndarray:
        """Find the best matching subsegment in long audio."""
        try:
            ref_len = len(reference_audio)
            if len(long_audio) <= ref_len:
                return long_audio
            
            best_correlation = -1
            best_segment = None
            
            # Slide window across long audio
            step_size = max(1, ref_len // 10)  # 10% steps
            
            for start in range(0, len(long_audio) - ref_len + 1, step_size):
                segment = long_audio[start:start + ref_len]
                correlation = self._calculate_audio_similarity(segment, reference_audio)
                
                if correlation > best_correlation:
                    best_correlation = correlation
                    best_segment = segment
            
            return best_segment
            
        except Exception as e:
            print(f"Subsegment finding failed: {e}")
            return None
    
    def _extract_phrase_with_energy_analysis(self, sentence_audio: np.ndarray, target_phrase: str, sentence_text: str, voice_gender: str = "female") -> np.ndarray:
        """Extract phrase using improved multi-modal analysis with cross-correlation validation."""
        try:
            # Find the target phrase within the sentence
            sentence_lower = sentence_text.lower()
            target_phrase_lower = target_phrase.lower()
            
            # Find the position of the target phrase in the sentence
            phrase_start_char = sentence_lower.find(target_phrase_lower)
            if phrase_start_char == -1:
                print(f"Target phrase '{target_phrase}' not found in sentence '{sentence_text}'")
                return None
            
            # Convert character positions to word positions
            words_before = sentence_text[:phrase_start_char].split()
            words_in_phrase = target_phrase.split()
            total_words = len(sentence_text.split())
            
            target_start_position = len(words_before)
            target_end_position = target_start_position + len(words_in_phrase)
            
            print(f"Found phrase at word positions {target_start_position}-{target_end_position} out of {total_words} words")
            
            # Multi-modal analysis for better segmentation
            frame_length = int(0.025 * self.fs)  # 25ms frames
            hop_length = int(0.010 * self.fs)    # 10ms hop
            
            # 1. Energy-based analysis
            energy = librosa.feature.rms(y=sentence_audio, frame_length=frame_length, hop_length=hop_length)[0]
            times = librosa.frames_to_time(np.arange(len(energy)), sr=self.fs, hop_length=hop_length)
            
            # 2. Spectral centroid for speech quality
            spectral_centroid = librosa.feature.spectral_centroid(y=sentence_audio, sr=self.fs, hop_length=hop_length)[0]
            
            # 3. Zero crossing rate for speech detection
            zcr = librosa.feature.zero_crossing_rate(sentence_audio, frame_length=frame_length, hop_length=hop_length)[0]
            
            # 4. MFCC for phonetic content
            mfcc = librosa.feature.mfcc(y=sentence_audio, sr=self.fs, n_mfcc=13, hop_length=hop_length)
            mfcc_energy = np.mean(np.abs(mfcc), axis=0)
            
            # Combine features for better speech detection
            from scipy import ndimage
            energy_smooth = ndimage.gaussian_filter1d(energy, sigma=1.5)
            centroid_smooth = ndimage.gaussian_filter1d(spectral_centroid, sigma=1.5)
            zcr_smooth = ndimage.gaussian_filter1d(zcr, sigma=1.5)
            mfcc_smooth = ndimage.gaussian_filter1d(mfcc_energy, sigma=1.5)
            
            # Normalize features
            energy_norm = (energy_smooth - np.min(energy_smooth)) / (np.max(energy_smooth) - np.min(energy_smooth) + 1e-8)
            centroid_norm = (centroid_smooth - np.min(centroid_smooth)) / (np.max(centroid_smooth) - np.min(centroid_smooth) + 1e-8)
            zcr_norm = (zcr_smooth - np.min(zcr_smooth)) / (np.max(zcr_smooth) - np.min(zcr_smooth) + 1e-8)
            mfcc_norm = (mfcc_smooth - np.min(mfcc_smooth)) / (np.max(mfcc_smooth) - np.min(mfcc_smooth) + 1e-8)
            
            # Combined speech activity score
            speech_score = (energy_norm * 0.4 + centroid_norm * 0.2 + zcr_norm * 0.2 + mfcc_norm * 0.2)
            
            # Adaptive threshold
            score_mean = np.mean(speech_score)
            score_std = np.std(speech_score)
            threshold = score_mean + score_std * 0.3
            
            # Find speech segments
            speech_mask = speech_score > threshold
            
            # Find segment boundaries with intelligent gap bridging
            min_segment_duration = 0.08  # 80ms minimum (reduced for better detection)
            max_gap_to_bridge = 0.15     # Bridge gaps up to 150ms
            
            # First pass: find all potential segments
            raw_segments = []
            in_speech = False
            start_time = 0
            
            for i, is_speech in enumerate(speech_mask):
                if is_speech and not in_speech:
                    start_time = times[i]
                    in_speech = True
                elif not is_speech and in_speech:
                    duration = times[i] - start_time
                    if duration >= min_segment_duration:
                        raw_segments.append((start_time, times[i], duration))
                    in_speech = False
            
            if in_speech:
                duration = times[-1] - start_time
                if duration >= min_segment_duration:
                    raw_segments.append((start_time, times[-1], duration))
            
            # Second pass: merge segments that are close together (bridge small gaps)
            segments = self._merge_close_segments(raw_segments, max_gap_to_bridge)
            
            print(f"Found {len(segments)} speech segments with multi-modal analysis")
            
            if len(segments) == 0:
                print("No speech segments found, using fallback")
                return None
            
            # Now use cross-correlation to find the best matching segment
            # Generate reference phrase for comparison using the same voice
            reference_phrase = self.synthesize_phrase(target_phrase, voice_gender)
            
            best_segment = None
            best_correlation = -1
            
            for i, (start_time, end_time, duration) in enumerate(segments):
                start_sample = int(start_time * self.fs)
                end_sample = int(end_time * self.fs)
                segment_audio = sentence_audio[start_sample:end_sample]
                
                # Skip very short segments
                if len(segment_audio) < 0.2 * self.fs:  # Less than 200ms
                    continue
                
                # Calculate cross-correlation with reference
                correlation = self._calculate_audio_similarity(segment_audio, reference_phrase)
                
                print(f"Segment {i}: {start_time:.3f}s-{end_time:.3f}s, correlation: {correlation:.3f}")
                
                if correlation > best_correlation:
                    best_correlation = correlation
                    best_segment = (start_time, end_time, start_sample, end_sample)
            
            if best_segment is None:
                print("No suitable segment found, using improved position-based fallback")
                # Improved position-based selection with region expansion
                total_duration = times[-1]
                phrase_relative_start = target_start_position / total_words
                phrase_relative_end = target_end_position / total_words
                
                expected_start_time = phrase_relative_start * total_duration
                expected_end_time = phrase_relative_end * total_duration
                
                print(f"Expected phrase region: {expected_start_time:.3f}s - {expected_end_time:.3f}s")
                
                # Find all segments that overlap with expected region
                overlapping_segments = []
                for start_time, end_time, duration in segments:
                    # Check for overlap
                    overlap_start = max(expected_start_time, start_time)
                    overlap_end = min(expected_end_time, end_time)
                    overlap = max(0, overlap_end - overlap_start)
                    
                    if overlap > 0:
                        overlapping_segments.append((start_time, end_time, duration, overlap))
                
                if overlapping_segments:
                    # Merge all overlapping segments into one
                    overlapping_segments.sort(key=lambda x: x[0])  # Sort by start time
                    merged_start = overlapping_segments[0][0]
                    merged_end = overlapping_segments[-1][1]
                    
                    print(f"Merging {len(overlapping_segments)} overlapping segments: {merged_start:.3f}s - {merged_end:.3f}s")
                    best_segment = (merged_start, merged_end, int(merged_start * self.fs), int(merged_end * self.fs))
                else:
                    # No overlapping segments, find closest
                    best_distance = float('inf')
                    for start_time, end_time, duration in segments:
                        segment_center = (start_time + end_time) / 2
                        expected_center = (expected_start_time + expected_end_time) / 2
                        distance = abs(segment_center - expected_center)
                        
                        if distance < best_distance:
                            best_distance = distance
                            best_segment = (start_time, end_time, int(start_time * self.fs), int(end_time * self.fs))
            
            if best_segment is None:
                print("Could not find suitable segment")
                return None
            
            start_time, end_time, start_sample, end_sample = best_segment
            print(f"Selected best segment: {start_time:.3f}s - {end_time:.3f}s (correlation: {best_correlation:.3f})")
            
            # Fine-tune boundaries
            start_sample, end_sample = self._refine_segment_boundaries(
                sentence_audio, start_sample, end_sample, frame_length
            )
            
            # Extract and enhance the segment
            word_audio = sentence_audio[start_sample:end_sample]
            word_audio = self._enhance_extracted_segment(word_audio)
            
            return word_audio
            
        except Exception as e:
            print(f"Energy analysis failed: {e}")
            return None
    
    def _merge_close_segments(self, segments: list, max_gap: float) -> list:
        """Merge segments that are close together to handle fragmented speech."""
        if len(segments) <= 1:
            return segments
        
        # Sort segments by start time
        segments = sorted(segments, key=lambda x: x[0])
        
        merged = []
        current_start, current_end, _ = segments[0]
        
        for i in range(1, len(segments)):
            next_start, next_end, _ = segments[i]
            gap = next_start - current_end
            
            # If gap is small enough, merge the segments
            if gap <= max_gap:
                print(f"Merging segments: {current_start:.3f}-{current_end:.3f} + {next_start:.3f}-{next_end:.3f} (gap: {gap:.3f}s)")
                current_end = next_end  # Extend current segment
            else:
                # Gap too large, finalize current segment and start new one
                duration = current_end - current_start
                merged.append((current_start, current_end, duration))
                current_start, current_end = next_start, next_end
        
        # Add the last segment
        duration = current_end - current_start
        merged.append((current_start, current_end, duration))
        
        return merged
    
    def _calculate_audio_similarity(self, audio1: np.ndarray, audio2: np.ndarray) -> float:
        """Calculate similarity between two audio segments using multiple features."""
        try:
            if len(audio1) == 0 or len(audio2) == 0:
                return 0.0
            
            # Normalize lengths by resampling shorter audio to match longer one
            if len(audio1) != len(audio2):
                if len(audio1) > len(audio2):
                    audio2 = librosa.resample(audio2, orig_sr=self.fs, target_sr=self.fs * len(audio2) / len(audio1))
                    audio2 = librosa.util.fix_length(audio2, size=len(audio1))
                else:
                    audio1 = librosa.resample(audio1, orig_sr=self.fs, target_sr=self.fs * len(audio1) / len(audio2))
                    audio1 = librosa.util.fix_length(audio1, size=len(audio2))
            
            # Feature-based similarity
            # 1. MFCC similarity
            mfcc1 = librosa.feature.mfcc(y=audio1, sr=self.fs, n_mfcc=13)
            mfcc2 = librosa.feature.mfcc(y=audio2, sr=self.fs, n_mfcc=13)
            
            # DTW alignment for MFCC
            from scipy.spatial.distance import cosine
            mfcc_sim = 1 - cosine(mfcc1.flatten(), mfcc2.flatten())
            
            # 2. Spectral centroid similarity
            centroid1 = librosa.feature.spectral_centroid(y=audio1, sr=self.fs)[0]
            centroid2 = librosa.feature.spectral_centroid(y=audio2, sr=self.fs)[0]
            
            # Align lengths
            min_len = min(len(centroid1), len(centroid2))
            centroid1 = centroid1[:min_len]
            centroid2 = centroid2[:min_len]
            
            centroid_sim = 1 - cosine(centroid1, centroid2) if min_len > 0 else 0
            
            # 3. Energy envelope similarity
            energy1 = librosa.feature.rms(y=audio1)[0]
            energy2 = librosa.feature.rms(y=audio2)[0]
            
            min_len = min(len(energy1), len(energy2))
            energy1 = energy1[:min_len]
            energy2 = energy2[:min_len]
            
            energy_sim = 1 - cosine(energy1, energy2) if min_len > 0 else 0
            
            # Combined similarity score
            similarity = (mfcc_sim * 0.5 + centroid_sim * 0.3 + energy_sim * 0.2)
            
            return max(0, similarity)  # Ensure non-negative
            
        except Exception as e:
            print(f"Similarity calculation failed: {e}")
            return 0.0
    
    def _detect_voice_activity(self, audio: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
        """Detect voice activity using spectral energy and zero-crossing rate.
        Optimized with Numba JIT compilation.
        """
        try:
            # Use Numba-optimized function for energy and ZCR
            audio_f64 = audio.astype(np.float64)
            energy, zcr = _compute_energy_zcr_numba(audio_f64, frame_length, hop_length)
            
            # Normalize features
            energy_norm = (energy - np.mean(energy)) / (np.std(energy) + 1e-8)
            zcr_norm = (zcr - np.mean(zcr)) / (np.std(zcr) + 1e-8)
            
            # Voice activity detection using combined features
            # High energy + moderate ZCR = speech
            # Low energy + any ZCR = silence
            # High ZCR + low energy = noise
            
            energy_threshold = np.percentile(energy, 30)
            zcr_threshold_low = np.percentile(zcr, 20)
            zcr_threshold_high = np.percentile(zcr, 80)
            
            voice_activity = (energy > energy_threshold) & (zcr > zcr_threshold_low) & (zcr < zcr_threshold_high)
            
            # Smooth VAD decisions
            from scipy import ndimage
            voice_activity_smooth = ndimage.binary_opening(voice_activity, structure=np.ones(3))
            voice_activity_smooth = ndimage.binary_closing(voice_activity_smooth, structure=np.ones(5))
            
            return voice_activity_smooth
            
        except Exception as e:
            print(f"VAD failed: {e}")
            return np.ones(len(audio) // hop_length, dtype=bool)
    
    def _compute_spectral_features(self, audio: np.ndarray, frame_length: int, hop_length: int) -> dict:
        """Compute spectral features for speech analysis.
        Optimized using librosa's built-in spectral feature functions.
        """
        try:
            # Use librosa's optimized spectral feature computation
            spectral_centroids = librosa.feature.spectral_centroid(
                y=audio, sr=self.fs, n_fft=frame_length, hop_length=hop_length
            )[0]

            spectral_rolloffs = librosa.feature.spectral_rolloff(
                y=audio, sr=self.fs, n_fft=frame_length, hop_length=hop_length, roll_percent=0.85
            )[0]

            spectral_bandwidths = librosa.feature.spectral_bandwidth(
                y=audio, sr=self.fs, n_fft=frame_length, hop_length=hop_length
            )[0]

            return {
                'centroids': spectral_centroids,
                'rolloffs': spectral_rolloffs,
                'bandwidths': spectral_bandwidths
            }
            
        except Exception as e:
            print(f"Spectral features failed: {e}")
            return {'centroids': np.array([]), 'rolloffs': np.array([]), 'bandwidths': np.array([])}
    
    def _detect_prosodic_boundaries(self, audio: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
        """Detect prosodic boundaries using pitch analysis.
        Optimized with librosa's pyin for better accuracy and speed.
        """
        try:
            # Use librosa's pyin for pitch tracking (optimized C implementation)
            f0, voiced_flag, voiced_probs = librosa.pyin(
                audio,
                fmin=80,
                fmax=400,
                sr=self.fs,
                frame_length=frame_length,
                hop_length=hop_length
            )
            # Replace NaN with 0
            pitch_values = np.nan_to_num(f0, nan=0.0)
            
            # Detect pitch boundaries (sudden changes in pitch)
            pitch_diff = np.abs(np.diff(pitch_values))
            pitch_threshold = np.percentile(pitch_diff, 75)  # Top 25% of changes
            
            prosodic_boundaries = np.zeros(len(pitch_values), dtype=bool)
            prosodic_boundaries[1:] = pitch_diff > pitch_threshold
            
            return prosodic_boundaries
            
        except Exception as e:
            print(f"Prosodic boundary detection failed: {e}")
            return np.zeros(len(audio) // hop_length, dtype=bool)
    
    def _detect_mfcc_boundaries(self, audio: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
        """Detect phonetic boundaries using MFCC features.
        Optimized using librosa's built-in MFCC computation.
        """
        try:
            # Use librosa's optimized MFCC computation
            mfcc_features = librosa.feature.mfcc(
                y=audio,
                sr=self.fs,
                n_mfcc=13,
                n_fft=frame_length,
                hop_length=hop_length
            ).T  # Transpose to (n_frames, n_mfcc)
            
            # Detect boundaries using MFCC distance
            if len(mfcc_features) > 1:
                mfcc_distances = []
                for i in range(1, len(mfcc_features)):
                    dist = np.linalg.norm(mfcc_features[i] - mfcc_features[i-1])
                    mfcc_distances.append(dist)
                
                mfcc_distances = np.array(mfcc_distances)
                mfcc_threshold = np.percentile(mfcc_distances, 70)  # Top 30% of changes
                
                mfcc_boundaries = np.zeros(len(mfcc_features), dtype=bool)
                mfcc_boundaries[1:] = mfcc_distances > mfcc_threshold
            else:
                mfcc_boundaries = np.zeros(len(mfcc_features), dtype=bool)
            
            return mfcc_boundaries
            
        except Exception as e:
            print(f"MFCC boundary detection failed: {e}")
            return np.zeros(len(audio) // hop_length, dtype=bool)
    
    def _create_mel_filters(self, n_fft: int, n_mels: int) -> np.ndarray:
        """Create mel filter bank."""
        # Simplified mel filter bank creation
        mel_filters = np.zeros((n_mels, n_fft))
        
        # Mel scale conversion
        def hz_to_mel(hz):
            return 2595 * np.log10(1 + hz / 700)
        
        def mel_to_hz(mel):
            return 700 * (10**(mel / 2595) - 1)
        
        # Create mel-spaced frequency points
        mel_min = hz_to_mel(0)
        mel_max = hz_to_mel(self.fs / 2)
        mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
        hz_points = [mel_to_hz(m) for m in mel_points]
        
        # Convert to FFT bin indices
        bin_points = [min(n_fft - 1, int(np.floor((n_fft + 1) * hz / (self.fs / 2)))) for hz in hz_points]
        
        # Create triangular filters
        for i in range(n_mels):
            left = bin_points[i]
            center = bin_points[i + 1]
            right = bin_points[i + 2]
            
            # Left slope
            for j in range(left, center):
                if center > left:
                    mel_filters[i, j] = (j - left) / (center - left)
            
            # Right slope
            for j in range(center, right):
                if right > center:
                    mel_filters[i, j] = (right - j) / (right - center)
        
        return mel_filters
    
    def _combine_boundary_detections(self, vad: np.ndarray, pitch_boundaries: np.ndarray, 
                                   mfcc_boundaries: np.ndarray, spectral_features: dict, 
                                   hop_length: int, audio_length: int) -> np.ndarray:
        """Combine multiple boundary detection methods."""
        try:
            # Ensure all arrays have the same length
            min_length = min(len(vad), len(pitch_boundaries), len(mfcc_boundaries))
            if min_length == 0:
                return np.zeros(audio_length // hop_length, dtype=bool)
            
            vad = vad[:min_length]
            pitch_boundaries = pitch_boundaries[:min_length]
            mfcc_boundaries = mfcc_boundaries[:min_length]
            
            # Weighted combination of boundary indicators
            combined_score = np.zeros(min_length)
            
            # Voice activity transitions (speech/silence boundaries)
            vad_transitions = np.abs(np.diff(vad.astype(int)))
            if len(vad_transitions) > 0:
                combined_score[1:min_length] += vad_transitions[:min_length-1] * 0.4
            
            # Prosodic boundaries
            combined_score += pitch_boundaries.astype(float) * 0.3
            
            # Phonetic boundaries
            combined_score += mfcc_boundaries.astype(float) * 0.3
            
            # Threshold for final boundary detection
            boundary_threshold = 0.3
            final_boundaries = combined_score > boundary_threshold
            
            # Post-process: remove boundaries too close together
            min_boundary_distance = int(0.1 * self.fs / hop_length)  # 100ms minimum
            filtered_boundaries = np.zeros_like(final_boundaries)
            
            last_boundary = -min_boundary_distance
            for i, is_boundary in enumerate(final_boundaries):
                if is_boundary and (i - last_boundary) >= min_boundary_distance:
                    filtered_boundaries[i] = True
                    last_boundary = i
            
            return filtered_boundaries
            
        except Exception as e:
            print(f"Boundary combination failed: {e}")
            return np.zeros(audio_length // hop_length, dtype=bool)
    
    def _estimate_word_boundaries(self, boundaries: np.ndarray, n_words: int, 
                                audio_length: int, fs: int) -> np.ndarray:
        """Estimate word boundaries from detected boundaries."""
        try:
            # Convert boundary indices to time
            hop_length = int(0.010 * fs)
            boundary_times = np.where(boundaries)[0] * hop_length / fs
            
            # Add start and end times
            all_times = np.concatenate([[0], boundary_times, [audio_length / fs]])
            all_times = np.unique(all_times)
            
            # If we have too many boundaries, select the most prominent ones
            if len(all_times) > n_words + 1:
                # Keep start and end, select n_words-1 intermediate boundaries
                if len(boundary_times) > 0:
                    # Use equal spacing as a guide to select best boundaries
                    target_positions = np.linspace(0, audio_length / fs, n_words + 1)
                    selected_boundaries = [0]
                    
                    for i in range(1, n_words):
                        target_time = target_positions[i]
                        closest_idx = np.argmin(np.abs(boundary_times - target_time))
                        selected_boundaries.append(boundary_times[closest_idx])
                    
                    selected_boundaries.append(audio_length / fs)
                    all_times = np.array(selected_boundaries)
                else:
                    # Fallback to equal spacing
                    all_times = np.linspace(0, audio_length / fs, n_words + 1)
            
            # If we have too few boundaries, add intermediate ones
            elif len(all_times) < n_words + 1:
                # Interpolate missing boundaries
                missing_boundaries = n_words + 1 - len(all_times)
                for i in range(missing_boundaries):
                    # Find the largest gap and split it
                    gaps = np.diff(all_times)
                    largest_gap_idx = np.argmax(gaps)
                    new_boundary = (all_times[largest_gap_idx] + all_times[largest_gap_idx + 1]) / 2
                    all_times = np.insert(all_times, largest_gap_idx + 1, new_boundary)
                    all_times = np.sort(all_times)
            
            return all_times
            
        except Exception as e:
            print(f"Word boundary estimation failed: {e}")
            # Fallback to equal spacing
            return np.linspace(0, audio_length / fs, n_words + 1)
    
    def _get_target_word_timing(self, word_boundaries: np.ndarray, target_position: int, 
                              n_words: int, audio_length: int, fs: int) -> tuple:
        """Get start and end times for target word."""
        try:
            if target_position < len(word_boundaries) - 1:
                start_time = word_boundaries[target_position]
                end_time = word_boundaries[target_position + 1]
            else:
                # Fallback for edge cases
                duration = audio_length / fs
                start_time = target_position * duration / n_words
                end_time = (target_position + 1) * duration / n_words
            
            return start_time, end_time
            
        except Exception as e:
            print(f"Target word timing failed: {e}")
            duration = audio_length / fs
            start_time = target_position * duration / n_words
            end_time = (target_position + 1) * duration / n_words
            return start_time, end_time
    
    def _get_target_phrase_timing(self, word_boundaries: np.ndarray, start_position: int, end_position: int,
                                n_words: int, audio_length: int, fs: int) -> tuple:
        """Get start and end times for target phrase spanning multiple words."""
        try:
            if start_position < len(word_boundaries) and end_position <= len(word_boundaries):
                start_time = word_boundaries[start_position]
                # For phrase end, use the boundary after the last word in the phrase
                if end_position < len(word_boundaries):
                    end_time = word_boundaries[end_position]
                else:
                    end_time = audio_length / fs
            else:
                # Fallback for edge cases
                duration = audio_length / fs
                start_time = start_position * duration / n_words
                end_time = end_position * duration / n_words
            
            return start_time, end_time
            
        except Exception as e:
            print(f"Target phrase timing failed: {e}")
            duration = audio_length / fs
            start_time = start_position * duration / n_words
            end_time = end_position * duration / n_words
            return start_time, end_time
    
    def _refine_word_boundaries(self, audio: np.ndarray, start_sample: int, 
                              end_sample: int, frame_length: int) -> tuple:
        """Refine word boundaries using local energy analysis."""
        try:
            # Expand search region
            search_margin = int(0.05 * self.fs)  # 50ms margin
            search_start = max(0, start_sample - search_margin)
            search_end = min(len(audio), end_sample + search_margin)
            
            # Compute local energy in search region
            local_audio = audio[search_start:search_end]
            
            # Frame-based energy analysis
            hop_length = frame_length // 4
            local_energy = []
            
            for i in range(0, len(local_audio) - frame_length, hop_length):
                frame = local_audio[i:i + frame_length]
                energy = np.sum(frame ** 2)
                local_energy.append(energy)
            
            if len(local_energy) == 0:
                return start_sample, end_sample
            
            local_energy = np.array(local_energy)
            
            # Find energy-based boundaries
            energy_threshold = np.percentile(local_energy, 25)
            above_threshold = local_energy > energy_threshold
            
            # Find first and last significant energy
            if np.any(above_threshold):
                first_energy = np.where(above_threshold)[0][0]
                last_energy = np.where(above_threshold)[0][-1]
                
                # Convert back to sample indices
                refined_start = search_start + first_energy * hop_length
                refined_end = search_start + (last_energy + 1) * hop_length + frame_length
                
                # Ensure we don't go outside original boundaries too much
                refined_start = max(start_sample - search_margin, refined_start)
                refined_end = min(end_sample + search_margin, refined_end)
                
                return int(refined_start), int(refined_end)
            
            return start_sample, end_sample
            
        except Exception as e:
            print(f"Boundary refinement failed: {e}")
            return start_sample, end_sample
    
    def _refine_segment_boundaries(self, audio: np.ndarray, start_sample: int, end_sample: int, frame_length: int) -> tuple:
        """Refine segment boundaries to avoid cutting in middle of phonemes."""
        try:
            # Ensure boundaries are within audio bounds
            start_sample = max(0, start_sample)
            end_sample = min(len(audio), end_sample)
            
            # Look for zero crossings near the boundaries to find better cut points
            search_window = min(frame_length // 4, 200)  # Small search window
            
            # Refine start boundary
            start_search_begin = max(0, start_sample - search_window)
            start_search_end = min(len(audio), start_sample + search_window)
            start_segment = audio[start_search_begin:start_search_end]
            
            if len(start_segment) > 0:
                # Find zero crossings
                zero_crossings = np.where(np.diff(np.signbit(start_segment)))[0]
                if len(zero_crossings) > 0:
                    # Choose zero crossing closest to original boundary
                    target_pos = start_sample - start_search_begin
                    closest_zc = zero_crossings[np.argmin(np.abs(zero_crossings - target_pos))]
                    start_sample = start_search_begin + closest_zc
            
            # Refine end boundary
            end_search_begin = max(0, end_sample - search_window)
            end_search_end = min(len(audio), end_sample + search_window)
            end_segment = audio[end_search_begin:end_search_end]
            
            if len(end_segment) > 0:
                zero_crossings = np.where(np.diff(np.signbit(end_segment)))[0]
                if len(zero_crossings) > 0:
                    target_pos = end_sample - end_search_begin
                    closest_zc = zero_crossings[np.argmin(np.abs(zero_crossings - target_pos))]
                    end_sample = end_search_begin + closest_zc
            
            return start_sample, end_sample
            
        except Exception as e:
            print(f"Boundary refinement failed: {e}")
            return start_sample, end_sample
    
    def _enhance_extracted_segment(self, audio: np.ndarray) -> np.ndarray:
        """Apply noise reduction and enhancement to extracted audio segment."""
        try:
            if len(audio) == 0:
                return audio
            
            # Apply gentle fade-in and fade-out to avoid clicks
            fade_samples = min(int(0.005 * self.fs), len(audio) // 10)  # 5ms or 10% of segment
            
            if fade_samples > 0:
                # Fade in
                fade_in = np.linspace(0, 1, fade_samples)
                audio[:fade_samples] *= fade_in
                
                # Fade out
                fade_out = np.linspace(1, 0, fade_samples)
                audio[-fade_samples:] *= fade_out
            
            # Apply gentle high-pass filter to reduce low-frequency noise
            from scipy import signal as sp_signal
            nyquist = self.fs / 2
            low_cutoff = 80 / nyquist  # 80 Hz high-pass
            
            if low_cutoff < 1.0:
                b, a = sp_signal.butter(2, low_cutoff, btype='high')
                audio = sp_signal.filtfilt(b, a, audio)
            
            # Normalize with gentle compression
            max_val = np.max(np.abs(audio))
            if max_val > 0:
                # Gentle compression to avoid harsh normalization
                audio = audio / max_val
                # Apply soft limiting
                audio = np.tanh(audio * 0.8) * 0.7
            
            return audio
            
        except Exception as e:
            print(f"Audio enhancement failed: {e}")
            return audio
    
    def _process_extracted_word(self, word_audio: np.ndarray) -> np.ndarray:
        """Apply advanced processing to extracted word."""
        try:
            if len(word_audio) == 0:
                return word_audio
            
            # 1. Noise reduction using spectral subtraction
            word_audio = self._reduce_noise(word_audio)
            
            # 2. Apply adaptive fade in/out based on energy
            word_audio = self._apply_adaptive_fades(word_audio)
            
            # 3. Normalize with dynamic range compression
            word_audio = self._normalize_with_compression(word_audio)
            
            return word_audio
            
        except Exception as e:
            print(f"Word processing failed: {e}")
            return word_audio
    
    def _reduce_noise(self, audio: np.ndarray) -> np.ndarray:
        """Simple noise reduction using spectral subtraction."""
        try:
            # Estimate noise from first and last 10% of signal
            noise_samples = int(0.1 * len(audio))
            if noise_samples > 0:
                noise_start = audio[:noise_samples]
                noise_end = audio[-noise_samples:]
                noise_estimate = np.concatenate([noise_start, noise_end])
                noise_power = np.mean(noise_estimate ** 2)
                
                # Simple noise gate
                noise_threshold = noise_power * 3
                signal_power = audio ** 2
                
                # Apply soft noise gate
                gate_factor = np.minimum(1.0, signal_power / (noise_threshold + 1e-8))
                gate_factor = np.sqrt(gate_factor)  # Soften the gating
                
                return audio * gate_factor
            
            return audio
            
        except Exception as e:
            print(f"Noise reduction failed: {e}")
            return audio
    
    def _apply_adaptive_fades(self, audio: np.ndarray) -> np.ndarray:
        """Apply adaptive fade in/out based on signal energy."""
        try:
            if len(audio) < 100:
                return audio
            
            # Analyze energy at start and end
            fade_length = min(int(0.02 * self.fs), len(audio) // 8)  # 20ms or 1/8 of signal
            
            start_energy = np.mean(audio[:fade_length] ** 2)
            end_energy = np.mean(audio[-fade_length:] ** 2)
            total_energy = np.mean(audio ** 2)
            
            # Adaptive fade lengths based on energy ratios
            start_fade_ratio = min(1.0, start_energy / (total_energy + 1e-8))
            end_fade_ratio = min(1.0, end_energy / (total_energy + 1e-8))
            
            # Longer fades for abrupt starts/ends
            start_fade_len = int(fade_length * (2 - start_fade_ratio))
            end_fade_len = int(fade_length * (2 - end_fade_ratio))
            
            start_fade_len = min(start_fade_len, len(audio) // 4)
            end_fade_len = min(end_fade_len, len(audio) // 4)
            
            # Apply fades
            if start_fade_len > 0:
                fade_in = np.linspace(0, 1, start_fade_len)
                audio[:start_fade_len] *= fade_in
            
            if end_fade_len > 0:
                fade_out = np.linspace(1, 0, end_fade_len)
                audio[-end_fade_len:] *= fade_out
            
            return audio
            
        except Exception as e:
            print(f"Adaptive fades failed: {e}")
            return audio
    
    def _normalize_with_compression(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio with dynamic range compression."""
        try:
            if len(audio) == 0 or np.max(np.abs(audio)) == 0:
                return audio
            
            # Dynamic range compression
            threshold = 0.5
            ratio = 4.0
            
            # Convert to dB
            audio_abs = np.abs(audio)
            audio_db = 20 * np.log10(audio_abs + 1e-8)
            
            # Apply compression above threshold
            threshold_db = 20 * np.log10(threshold)
            compressed_db = np.where(
                audio_db > threshold_db,
                threshold_db + (audio_db - threshold_db) / ratio,
                audio_db
            )
            
            # Convert back to linear
            compressed_abs = 10 ** (compressed_db / 20)
            compressed_audio = compressed_abs * np.sign(audio)
            
            # Normalize to target level
            target_level = 0.7
            max_val = np.max(np.abs(compressed_audio))
            if max_val > 0:
                compressed_audio = compressed_audio / max_val * target_level
            
            return compressed_audio
            
        except Exception as e:
            print(f"Normalization failed: {e}")
            # Fallback to simple normalization
            max_val = np.max(np.abs(audio))
            if max_val > 0:
                return audio / max_val * 0.7
            return audio
    
    def _extract_phrase_with_correlation(self, sentence_audio: np.ndarray, target_phrase: str, sentence_text: str) -> np.ndarray:
        """Extract phrase using cross-correlation with isolated phrase synthesis."""
        try:
            print(f"Using cross-correlation to extract phrase '{target_phrase}'")
            # Generate isolated phrase for reference
            isolated_phrase = self.synthesize_phrase(target_phrase, "female")
            
            # Normalize both signals
            sentence_norm = sentence_audio / (np.max(np.abs(sentence_audio)) + 1e-8)
            phrase_norm = isolated_phrase / (np.max(np.abs(isolated_phrase)) + 1e-8)
            
            # Compute cross-correlation
            correlation = np.correlate(sentence_norm, phrase_norm, mode='valid')
            
            # Find the best match
            best_match_idx = np.argmax(np.abs(correlation))
            correlation_value = correlation[best_match_idx]
            
            print(f"Best correlation match at index {best_match_idx} with value {correlation_value:.3f}")
            
            # Extract phrase segment with some padding
            phrase_length = len(isolated_phrase)
            padding = int(0.1 * phrase_length)  # 10% padding
            
            start_sample = max(0, best_match_idx - padding)
            end_sample = min(len(sentence_audio), best_match_idx + phrase_length + padding)
            
            phrase_audio = sentence_audio[start_sample:end_sample]
            print(f"Extracted phrase: {len(phrase_audio)} samples from position {start_sample}-{end_sample}")
            
            # Apply fade in/out
            fade_samples = min(int(0.01 * self.fs), len(phrase_audio) // 10)
            if len(phrase_audio) > 2 * fade_samples:
                fade_in = np.linspace(0, 1, fade_samples)
                phrase_audio[:fade_samples] *= fade_in
                fade_out = np.linspace(1, 0, fade_samples)
                phrase_audio[-fade_samples:] *= fade_out
            
            # Normalize
            if np.max(np.abs(phrase_audio)) > 0:
                phrase_audio = phrase_audio / np.max(np.abs(phrase_audio)) * 0.7
            
            return phrase_audio
            
        except Exception as e:
            print(f"Correlation method failed: {e}")
            # Final fallback
            return self.synthesize_phrase(target_phrase, "female")
        
    def generate_repeated_phrases(self, phrase_id: str, repetition_count: int, gap_duration: float) -> str:
        """Generate repeated phrases based on the phrase template."""
        if phrase_id not in self.phrase_templates:
            repeated_phrase = f"This is a phrase with {phrase_id}"
        else:
            template_info = self.phrase_templates[phrase_id]
            repeated_phrase = template_info["repeated_phrase"]
        
        # Create repeated phrases with pauses
        repeated_phrases = []
        for i in range(repetition_count):
            repeated_phrases.append(repeated_phrase)
        
        # Join phrases with pause markers (using commas for natural pauses in TTS)
        gap_marker = ", " if gap_duration <= 0.5 else ". "
        return gap_marker.join(repeated_phrases)

    def _get_extracted_phrase(self, context_audio: np.ndarray, repeated_phrase: str,
                              context_text: str, voice_gender: str) -> np.ndarray:
        """Cut the phrase out of its carrier sentence, with caching.

        Cached separately from musicalization because the cut does not depend on
        musicalization strength, and forced alignment is the slowest step in the
        pipeline.
        """
        key = hashlib.md5(
            f"{repeated_phrase}|{context_text}|{voice_gender}|{SPEECH_RATE}|{self.fs}".encode("utf-8")
        ).hexdigest()
        cache_dir = self.tts_cache_dir / "extracted"
        cache_dir.mkdir(parents=True, exist_ok=True)
        wav_path = cache_dir / f"{key}.wav"

        if wav_path.exists():
            try:
                audio, _ = librosa.load(str(wav_path), sr=self.fs)
                if len(audio) > 0:
                    return np.asarray(audio, dtype=np.float64)
            except Exception:
                pass

        phrase_audio = self._extract_word_from_sentence(
            context_audio, repeated_phrase, context_text, voice_gender
        )
        if len(phrase_audio) == 0:
            phrase_audio = self.synthesize_phrase(repeated_phrase, voice_gender)

        try:
            tmp = wav_path.with_suffix(f".{os.getpid()}.tmp")
            sf.write(str(tmp), phrase_audio, self.fs, format="WAV")
            os.replace(str(tmp), str(wav_path))
        except Exception:
            pass

        return np.asarray(phrase_audio, dtype=np.float64)

    def _get_musicalized_phrase(self, context_audio: np.ndarray, repeated_phrase: str,
                                context_text: str, voice_gender: str,
                                strength: float, mt_kwargs: Dict[str, Any]) -> tuple:
        """Extract the phrase from its carrier sentence and musicalize it, with caching.

        Thousands of stimuli differ only in repetition count and gap, so they
        share a handful of distinct excerpts. Extraction (forced alignment) and
        WORLD resynthesis are by far the costliest steps, so their result is
        cached on disk keyed by everything that affects it.
        """
        key_src = "|".join([
            repeated_phrase, context_text, voice_gender, SPEECH_RATE,
            f"{strength:.3f}", str(self.fs), repr(sorted(mt_kwargs.items())),
        ])
        key = hashlib.md5(key_src.encode("utf-8")).hexdigest()
        cache_dir = self.tts_cache_dir / "phrases"
        cache_dir.mkdir(parents=True, exist_ok=True)
        wav_path = cache_dir / f"{key}.wav"
        info_path = cache_dir / f"{key}.json"

        if wav_path.exists() and info_path.exists():
            try:
                audio, _ = librosa.load(str(wav_path), sr=self.fs)
                with open(info_path, "r", encoding="utf-8") as f:
                    info = json.load(f)
                if len(audio) > 0:
                    return np.asarray(audio, dtype=np.float64), info
            except Exception:
                pass  # fall through and recompute

        phrase_audio = self._get_extracted_phrase(
            context_audio, repeated_phrase, context_text, voice_gender
        )

        # Musicalize once, before repetition, so every repetition is identical.
        phrase_audio, info = musicalize(
            phrase_audio, self.fs, strength=strength, return_info=True, **mt_kwargs
        )
        phrase_audio = np.asarray(phrase_audio, dtype=np.float64)

        try:
            tmp = wav_path.with_suffix(f".{os.getpid()}.tmp")
            sf.write(str(tmp), phrase_audio, self.fs, format="WAV")
            os.replace(str(tmp), str(wav_path))
            tmp_i = info_path.with_suffix(f".{os.getpid()}.tmp")
            with open(tmp_i, "w", encoding="utf-8") as f:
                json.dump(info, f)
            os.replace(str(tmp_i), str(info_path))
        except Exception:
            pass

        return phrase_audio, info

    def _resolve_musicalization(self, params: Dict[str, Any]) -> tuple:
        """Return (strength, melodic_transform_kwargs) for this stimulus.

        `musicalization_strength` sweeps the speech->song continuum. When the
        CSV omits it, fall back to the condition's implied strength so older
        metadata still renders.
        """
        mt = params.get("melodic_transform") or {}
        if not isinstance(mt, dict):
            mt = {}

        strength = params.get("musicalization_strength")
        if strength is None:
            # Legacy metadata: song_phrase controls were fully musicalized,
            # everything else was raw speech.
            strength = 1.0 if params.get("control_type") == "song_phrase" else 0.0

        kwargs = dict(
            scale=mt.get("pitch_quantize_to_scale", "major"),
            add_vibrato=mt.get("add_vibrato", True),
            vibrato_rate_hz=mt.get("vibrato_rate_hz", 5.5),
            vibrato_depth_cents=mt.get("vibrato_depth_cents", 30.0),
            tempo_regularize=mt.get("tempo_regularize", True),
        )
        return float(strength), kwargs

    def generate_stimulus(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate a speech-to-song stimulus: repeated phrase + context sentence.

        The phrase is cut from the carrier sentence, optionally moved along the
        speech->song continuum by `musicalization_strength`, then repeated
        *verbatim* -- byte-identical repetitions are what drive the illusion, so
        no per-repetition variation is applied.
        """
        phrase_id = params["phrase_id"]
        repetition_count = params["repetition_count"]
        gap_duration = params["gap_duration"]
        voice_gender = params["voice_gender"]
        is_control = params.get("is_control", False)
        control_type = params.get("control_type", None)

        # Prefer the carrier the meta CSV supplies. Four phrase_ids in the meta are
        # absent from phrase_templates, and the synthetic fallback below renders a
        # nonsense carrier ("The context sentence contains This is a phrase with
        # Music sounds amazing") -- that affected 1006 of 4070 stimuli. The meta
        # already carries a proper repeated_phrase/context_sentence for every row,
        # so use it and treat phrase_templates as the fallback, not the source.
        repeated_phrase = params.get("repeated_phrase")
        context_text = params.get("context_sentence")
        if not repeated_phrase or not context_text:
            if phrase_id in self.phrase_templates:
                template_info = self.phrase_templates[phrase_id]
                repeated_phrase = template_info["repeated_phrase"]
                context_text = template_info["context_sentence"]
            else:
                repeated_phrase = f"This is a phrase with {phrase_id}"
                context_text = f"The context sentence contains {repeated_phrase}"

        strength, mt_kwargs = self._resolve_musicalization(params)

        # The carrier sentence is always plain speech; the illusion concerns the
        # excerpt taken from it.
        context_audio = self.synthesize_phrase(context_text, voice_gender)
        phrase_audio, mus_info = self._get_musicalized_phrase(
            context_audio, repeated_phrase, context_text, voice_gender,
            strength, mt_kwargs
        )

        if control_type == "speech_once":
            repetition_count = 1

        gap_duration = self._quantize_gap(
            gap_duration, len(phrase_audio), mus_info.get("beat_s"), strength
        )

        repeated_audio = self._create_repeated_section(
            phrase_audio, repetition_count, gap_duration
        )

        # 1 s of silence separates the repeated excerpt from the carrier sentence.
        gap_samples = int(1.0 * self.fs)
        complete_audio = np.concatenate([
            repeated_audio,
            np.zeros(gap_samples),
            context_audio,
        ])

        if np.max(np.abs(complete_audio)) > 0:
            complete_audio = complete_audio / np.max(np.abs(complete_audio)) * 0.95

        return complete_audio

    def _quantize_gap(self, gap_duration: float, phrase_samples: int,
                      beat_s: float, strength: float) -> float:
        """Snap the inter-repetition gap so the loop period is a whole number of beats.

        A repetition loop only entrains as rhythm if its period is regular with
        respect to the phrase's own syllable rate, so the requested gap is
        rounded to whatever makes (phrase + gap) span an integer number of
        beats. Blended by `strength` so unmusicalized stimuli keep the gap the
        metadata asked for.
        """
        if not beat_s or beat_s <= 0 or strength <= 0:
            return gap_duration

        phrase_s = phrase_samples / self.fs
        period = phrase_s + gap_duration
        beats = max(1, int(round(period / beat_s)))
        quantized_gap = beats * beat_s - phrase_s

        # Never let quantization collapse or invert the gap.
        if quantized_gap < 0.02:
            quantized_gap = (beats + 1) * beat_s - phrase_s
        if quantized_gap < 0.02:
            return gap_duration

        return gap_duration + strength * (quantized_gap - gap_duration)

    def _create_repeated_section(self, word_audio: np.ndarray, repetition_count: int,
                                 gap_duration: float) -> np.ndarray:
        """Repeat the phrase verbatim, separated by a constant gap.

        Deutsch's illusion depends on the repetitions being *identical*: pitch,
        timing or amplitude jitter between repetitions prevents the percept from
        crystallizing into song, so none is applied here.
        """
        if len(word_audio) == 0:
            return np.array([])

        word_audio = self._normalize_segment_for_repetition(word_audio)
        gap = self._create_natural_gap(int(gap_duration * self.fs))

        segments = []
        for i in range(repetition_count):
            segments.append(word_audio)
            if i < repetition_count - 1:
                segments.append(gap)

        return np.concatenate(segments) if segments else np.array([])

    def _normalize_segment_for_repetition(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio segment for consistent repetition quality."""
        try:
            if len(audio) == 0:
                return audio
            
            # Remove DC offset
            audio = audio - np.mean(audio)
            
            # Apply gentle normalization
            max_val = np.max(np.abs(audio))
            if max_val > 0:
                audio = audio / max_val * 0.8  # Leave some headroom
            
            # Ensure clean start and end
            fade_samples = min(int(0.003 * self.fs), len(audio) // 20)  # 3ms fade
            if fade_samples > 0:
                # Gentle fade in/out
                audio[:fade_samples] *= np.linspace(0, 1, fade_samples)
                audio[-fade_samples:] *= np.linspace(1, 0, fade_samples)
            
            return audio
            
        except Exception as e:
            print(f"Segment normalization failed: {e}")
            return audio
    
    def _create_natural_gap(self, gap_samples: int) -> np.ndarray:
        """Create a more natural gap with gentle fade instead of pure silence."""
        if gap_samples <= 0:
            return np.array([])
        
        gap = np.zeros(gap_samples)
        
        # Add very subtle room tone/noise to make gaps less jarring
        if gap_samples > 100:
            # Very quiet pink noise
            noise_level = 0.001
            noise = np.random.randn(gap_samples) * noise_level
            # Shape noise spectrum (pink noise approximation)
            from scipy import signal as sp_signal
            b, a = sp_signal.butter(1, 0.1, btype='low')
            noise = sp_signal.filtfilt(b, a, noise)
            gap += noise
        
        return gap
    
    def save_stimulus(self, stimulus_id: str, audio_data: np.ndarray, params: Dict[str, Any], is_control: bool = False, is_miniset: bool = False):
        """Save stimulus audio and metadata."""
        # Create directory for this stimulus
        stimulus_dir = self.data_dir / stimulus_id
        stimulus_dir.mkdir(parents=True, exist_ok=True)
        
        # Save audio file
        audio_path = stimulus_dir / f"{stimulus_id}.wav"
        sf.write(audio_path, audio_data, self.fs)
        
        # Save parameters
        params_path = stimulus_dir / "parameters.json"
        with open(params_path, 'w', encoding='utf-8') as f:
            json.dump(params, f, indent=2, ensure_ascii=False)
            
        # Save info
        info = {
            "stimulus_id": stimulus_id,
            "duration_s": len(audio_data) / self.fs,
            "fs_hz": self.fs,
            "max_amplitude": float(np.max(np.abs(audio_data))),
            "rms_level": float(np.sqrt(np.mean(audio_data**2))),
            "is_control": is_control,
            "is_miniset": is_miniset
        }
        
        info_path = stimulus_dir / "info.json"
        with open(info_path, 'w', encoding='utf-8') as f:
            json.dump(info, f, indent=2, ensure_ascii=False)
            
    def generate_from_csv(self, csv_path: str, miniset_only: bool = False, n_workers: int = None):
        """Generate all stimuli from CSV file with optional multiprocessing.

        Args:
            csv_path: Path to CSV file
            miniset_only: Only generate miniset samples
            n_workers: Number of parallel workers. Default: cpu_count() - 1.
                       Set to 1 for sequential processing.
        """
        if not os.path.exists(csv_path):
            print(f"CSV file not found: {csv_path}")
            return

        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        # Filter for miniset if requested
        if miniset_only:
            rows = [r for r in rows if str(r.get('is_miniset', False)).lower() in ['true', '1']]

        if n_workers is None:
            n_workers = max(1, cpu_count() - 1)

        # Prepare arguments for parallel processing
        tasks = []
        for row in rows:
            tasks.append({
                'stimulus_id': row['stimulus_id'],
                'params_json': row['parameters'],
                'is_control': row.get('is_control', 'False').lower() == 'true',
                'is_miniset': str(row.get('is_miniset', False)).lower() in ['true', '1'],
                'data_dir': str(self.data_dir),
                'fs': self.fs,
                'use_gpu': False  # Disable GPU for workers to avoid CUDA fork issues
            })

        desc = "Speech-to-Song (miniset)" if miniset_only else "Speech-to-Song"

        if n_workers > 1 and len(tasks) > 1:
            # Parallel processing with spawn context to avoid CUDA issues
            print(f"Using {n_workers} workers for parallel generation (GPU disabled for workers)...")
            ctx = get_context('spawn')
            with ctx.Pool(n_workers) as pool:
                list(tqdm(
                    pool.imap(_process_single_speech_stimulus, tasks),
                    total=len(tasks),
                    desc=desc
                ))
        else:
            # Sequential processing (fallback)
            for row in tqdm(rows, desc=desc):
                try:
                    stimulus_id = row["stimulus_id"]
                    params = json.loads(row["parameters"])
                    audio = self.generate_stimulus(params)
                    is_control = row.get('is_control', 'False').lower() == 'true'
                    is_miniset = str(row.get('is_miniset', False)).lower() in ['true', '1']
                    self.save_stimulus(stimulus_id, audio, params, is_control, is_miniset)

                except Exception as e:
                    tqdm.write(f"Error generating {stimulus_id}: {e}")
                    continue

def main():
    """Main function to generate speech-to-song data."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Generate speech-to-song illusion data")
    parser.add_argument("--miniset", action="store_true",
                       help="Generate only miniset (reduced number of samples)")
    parser.add_argument("--no-gpu", action="store_true",
                       help="Disable GPU acceleration for Whisper alignment")
    args = parser.parse_args()

    # Look for CSV file
    csv_path = "meta/speech_to_song.csv"

    if not os.path.exists(csv_path):
        print(f"CSV file not found: {csv_path}")
        print("Please run meta/speech_to_song_meta.py first to generate the CSV file.")
        return

    generator = SpeechToSongGenerator(use_gpu=not args.no_gpu)
    generator.generate_from_csv(csv_path, miniset_only=args.miniset)

if __name__ == "__main__":
    main()
