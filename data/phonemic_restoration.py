#!/usr/bin/env python3
"""
Phonemic Restoration Illusion Generator

Uses pre-calculated segment information from meta CSV:
- Mask positions (start/end samples) are pre-computed in meta
- Simply applies masking at the specified positions
- No dynamic segment detection needed
"""

import os
import json
import numpy as np
import soundfile as sf
from pathlib import Path
import tempfile
import librosa
from scipy import signal as sp_signal
from typing import Dict, Any, List, Tuple, Optional
import csv
from gtts import gTTS
import pandas as pd
from tqdm import tqdm


# Repo root, resolved relative to this file so the code is machine-independent
REPO_ROOT = Path(__file__).resolve().parents[1]


class PhonemicRestorationGenerator:
    def __init__(self, data_dir: str = str(REPO_ROOT / "data" / "phonemic_restoration"),
                 fs: int = 48000, meta_csv: str = str(REPO_ROOT / "meta" / "phonemic_restoration.csv")):
        self.data_dir = Path(data_dir)
        self.fs = fs
        self.meta_csv_path = Path(meta_csv)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # Load meta data
        self.meta_df = pd.read_csv(self.meta_csv_path)
        print(f"Loaded {len(self.meta_df)} conditions from {self.meta_csv_path}")

    def synthesize_speech_gtts(self, text: str, output_path: str) -> bool:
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

    def load_and_process_audio(self, audio_path: str) -> np.ndarray:
        """Load audio file and resample to target sample rate."""
        try:
            audio, sr = librosa.load(audio_path, sr=self.fs)
            return audio
        except Exception as e:
            print(f"Error loading audio: {e}")
            return np.array([])

    def generate_masking_noise(self, duration_samples: int, snr_db: float,
                              reference_audio: np.ndarray) -> np.ndarray:
        """Generate band-limited noise with specified SNR."""
        # Generate white noise
        noise = np.random.randn(duration_samples)

        # Band-pass filter (speech-like: 300-3400 Hz)
        b, a = sp_signal.butter(4, [300, 3400], btype='band', fs=self.fs)
        noise = sp_signal.filtfilt(b, a, noise)

        # Set noise level based on SNR
        ref_rms = np.sqrt(np.mean(reference_audio**2)) + 1e-10
        noise_rms = np.sqrt(np.mean(noise**2)) + 1e-10

        snr_linear = 10**(snr_db / 20)
        noise_gain = ref_rms / (noise_rms * snr_linear)
        noise = noise * noise_gain

        return noise

    def apply_masking(self, audio: np.ndarray, mask_start: int, mask_end: int,
                     mask_type: str, snr_db: float = -6) -> Tuple[np.ndarray, Dict]:
        """
        Apply masking to audio at specified location.

        Args:
            audio: Input audio signal
            mask_start: Start sample of mask
            mask_end: End sample of mask
            mask_type: 'noise' or 'silence'
            snr_db: SNR for noise masking

        Returns:
            (masked_audio, mask_info)
        """
        masked_audio = audio.copy()

        # Ensure bounds
        mask_start = max(0, min(mask_start, len(audio) - 1))
        mask_end = max(mask_start + 1, min(mask_end, len(audio)))
        mask_duration = mask_end - mask_start

        if mask_type == "silence":
            masked_audio[mask_start:mask_end] = 0
        elif mask_type == "noise":
            noise = self.generate_masking_noise(mask_duration, snr_db, audio)
            masked_audio[mask_start:mask_end] = noise

        mask_info = {
            "mask_type": mask_type,
            "start_sample": int(mask_start),
            "end_sample": int(mask_end),
            "start_time_s": mask_start / self.fs,
            "end_time_s": mask_end / self.fs,
            "duration_ms": mask_duration / self.fs * 1000,
            "snr_db": snr_db if mask_type == "noise" else None
        }

        return masked_audio, mask_info

    def generate_stimulus_from_row(self, row: pd.Series) -> Optional[Dict]:
        """
        Generate stimulus from a meta CSV row.
        Uses pre-calculated mask positions from meta.
        """
        params = json.loads(row['parameters'])
        stimulus_id = row['stimulus_id']
        sentence = params['sentence_template']
        condition = row['condition']
        mask_type = params['mask_type']
        mask_position = params['mask_position']
        mask_start_sample = params.get('mask_start_sample', 0)
        mask_end_sample = params.get('mask_end_sample', 0)
        segment_index = params.get('segment_index')
        num_segments = params.get('num_segments', 0)
        snr_db = params.get('masking_SNR_dB', -6)

        # Synthesize speech
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
            temp_path = temp_file.name

        try:
            if not self.synthesize_speech_gtts(sentence, temp_path):
                print(f"Failed to synthesize: {sentence}")
                return None

            audio = self.load_and_process_audio(temp_path)
            if len(audio) == 0:
                return None

            # Handle control conditions
            if condition == "control_no_mask" or mask_type == "none":
                # Single clean stimulus
                padding = int(0.3 * self.fs)
                final_audio = np.concatenate([np.zeros(padding), audio, np.zeros(padding)])

                # Normalize
                max_val = np.max(np.abs(final_audio))
                if max_val > 0.95:
                    final_audio = final_audio / max_val * 0.95

                return {
                    "stimulus_id": stimulus_id,
                    "sentence": sentence,
                    "condition": condition,
                    "mask_type": "none",
                    "segment_index": None,
                    "mask_position": None,
                    "mask_info": {"mask_type": "none"},
                    "audio_data": final_audio,
                    "fs": self.fs,
                    "duration_s": len(final_audio) / self.fs,
                    "num_segments": num_segments,
                    "parameters": params
                }

            # Apply masking at pre-calculated position
            masked_audio, mask_info = self.apply_masking(
                audio, mask_start_sample, mask_end_sample, mask_type, snr_db
            )

            # Add segment info to mask_info
            mask_info["segment_index"] = segment_index
            mask_info["mask_position"] = mask_position

            # Add padding
            padding = int(0.3 * self.fs)
            final_audio = np.concatenate([np.zeros(padding), masked_audio, np.zeros(padding)])

            # mask_start_sample / mask_end_sample index the UNPADDED sentence, so on
            # their own they point into the leading pad of the delivered file. Record
            # the pad and the resulting absolute offsets so downstream analysis can
            # locate the masked region in the wav that is actually shipped.
            mask_info["lead_pad_samples"] = int(padding)
            mask_info["mask_start_sample_in_file"] = int(mask_start_sample + padding)
            mask_info["mask_end_sample_in_file"] = int(mask_end_sample + padding)

            # Normalize
            max_val = np.max(np.abs(final_audio))
            if max_val > 0.95:
                final_audio = final_audio / max_val * 0.95

            return {
                "stimulus_id": stimulus_id,
                "sentence": sentence,
                "condition": condition,
                "mask_type": mask_type,
                "segment_index": segment_index,
                "mask_position": mask_position,
                "mask_info": mask_info,
                "audio_data": final_audio,
                "fs": self.fs,
                "duration_s": len(final_audio) / self.fs,
                "num_segments": num_segments,
                "parameters": params
            }

        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def save_stimulus(self, stimulus_info: Dict, is_control: bool = False, is_miniset: bool = False):
        """Save stimulus audio and metadata."""
        stimulus_id = stimulus_info["stimulus_id"]

        stimulus_dir = self.data_dir / stimulus_id
        stimulus_dir.mkdir(parents=True, exist_ok=True)

        # Save audio
        audio_path = stimulus_dir / f"{stimulus_id}.wav"
        sf.write(audio_path, stimulus_info["audio_data"], self.fs)

        # Save parameters
        params = {
            "sentence": stimulus_info["sentence"],
            "condition": stimulus_info["condition"],
            "mask_type": stimulus_info["mask_type"],
            "segment_index": stimulus_info["segment_index"],
            "mask_position": stimulus_info["mask_position"],
            "mask_info": stimulus_info["mask_info"],
            "num_segments": stimulus_info["num_segments"],
            "fs_hz": stimulus_info["fs"],
            "parameters": stimulus_info.get("parameters", {})
        }

        params_path = stimulus_dir / "parameters.json"
        with open(params_path, 'w', encoding='utf-8') as f:
            json.dump(params, f, indent=2, ensure_ascii=False)

        # Save info
        info = {
            "stimulus_id": stimulus_id,
            "duration_s": stimulus_info["duration_s"],
            "fs_hz": stimulus_info["fs"],
            "max_amplitude": float(np.max(np.abs(stimulus_info["audio_data"]))),
            "rms_level": float(np.sqrt(np.mean(stimulus_info["audio_data"]**2))),
            "is_control": bool(is_control),
            "is_miniset": bool(is_miniset),
            "mask_info": stimulus_info.get("mask_info", {})
        }

        info_path = stimulus_dir / "info.json"
        with open(info_path, 'w', encoding='utf-8') as f:
            json.dump(info, f, indent=2)

        return stimulus_id

    def generate_all_stimuli(self):
        """Generate all phonemic restoration stimuli."""
        generated_count = 0

        for idx, row in tqdm(self.meta_df.iterrows(), total=len(self.meta_df), desc="Phonemic Restoration"):
            try:
                stimulus = self.generate_stimulus_from_row(row)

                if stimulus:
                    is_control = row['is_control']
                    is_miniset = str(row.get('is_miniset', False)).lower() in ['true', '1']
                    self.save_stimulus(stimulus, is_control, is_miniset)
                    generated_count += 1

            except Exception as e:
                import traceback
                tqdm.write(f"Error generating stimulus {row['stimulus_id']}: {e}")
                traceback.print_exc()
                continue

        # Generate summary CSV
        self.generate_summary_csv()

    def generate_summary_csv(self):
        """Generate a summary CSV of all generated stimuli."""
        csv_path = self.data_dir / "phonemic_restoration_summary.csv"

        stimuli_data = []

        for stimulus_dir in self.data_dir.iterdir():
            if stimulus_dir.is_dir() and stimulus_dir.name.startswith("PR_"):
                params_path = stimulus_dir / "parameters.json"
                info_path = stimulus_dir / "info.json"

                if params_path.exists() and info_path.exists():
                    with open(params_path, 'r', encoding='utf-8') as f:
                        params = json.load(f)

                    with open(info_path, 'r', encoding='utf-8') as f:
                        info = json.load(f)

                    stimuli_data.append({
                        "stimulus_id": stimulus_dir.name,
                        "sentence": params["sentence"],
                        "condition": params["condition"],
                        "mask_type": params.get("mask_type", "none"),
                        "segment_index": params.get("segment_index"),
                        "mask_position": params.get("mask_position"),
                        "num_segments": params.get("num_segments"),
                        "duration_s": info["duration_s"],
                        "rms_level": info["rms_level"],
                        "is_control": info["is_control"],
                        "is_miniset": info["is_miniset"],
                        "mask_start_s": params["mask_info"].get("start_time_s"),
                        "mask_end_s": params["mask_info"].get("end_time_s"),
                        "mask_duration_ms": params["mask_info"].get("duration_ms", 0),
                        "snr_db": params["mask_info"].get("snr_db", "N/A")
                    })

        if stimuli_data:
            # Sort by stimulus_id
            stimuli_data.sort(key=lambda x: x["stimulus_id"])

            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=stimuli_data[0].keys())
                writer.writeheader()
                writer.writerows(stimuli_data)

            print(f"Summary CSV saved: {csv_path}")


def main():
    """Main function."""
    print("Phonemic Restoration Generator")
    print("=" * 50)

    generator = PhonemicRestorationGenerator()
    generator.generate_all_stimuli()


if __name__ == "__main__":
    main()
