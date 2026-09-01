"""
Voxtral Mini 3B Inference using Transformers (Backup)

Model: mistralai/Voxtral-Mini-3B-2507
Framework: Transformers
Reference: https://huggingface.co/mistralai/Voxtral-Mini-3B-2507

Requirements:
- transformers >= 4.54.0: pip install -U transformers
- mistral_common >= 1.8.1 with audio: pip install --upgrade "mistral_common[audio]"
"""

import os
import sys
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from transformers import VoxtralForConditionalGeneration, AutoProcessor
import torch

# Model setup
model_name = "Voxtral-Mini-3B-2507-Transformers"
model_id = "mistralai/Voxtral-Mini-3B-2507"

print(f"Loading {model_name}...")
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load processor and model
processor = AutoProcessor.from_pretrained(model_id)
model = VoxtralForConditionalGeneration.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32
)

print("Model loaded successfully")
print(f"Device: {device}")

# Path setup
# Auto-detect base directory
import sys
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
meta_dir = os.environ.get("META_DIR", os.path.join(base_dir, "meta"))
data_root = os.environ.get("DATA_ROOT", str(Path(__file__).resolve().parents[1] / "data"))  # Use env var or default
output_root = os.path.join(os.environ.get("RESULTS_ROOT", os.path.join(base_dir, "final_results")), model_name)

print(f"Base directory: {base_dir}")
print(f"Meta directory: {meta_dir}")
print(f"Data root: {data_root}")
print(f"Output directory: {output_root}")

os.makedirs(output_root, exist_ok=True)


def process_audio_understanding(audio_path: str, question: str) -> str:
    """
    Process audio with Voxtral Mini for audio understanding.

    Args:
        audio_path: Path to audio file
        question: Question to ask about the audio

    Returns:
        Model response
    """
    try:
        # Prepare conversation with audio and text
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "path": audio_path},
                    {"type": "text", "text": question}
                ]
            }
        ]

        # Apply chat template
        inputs = processor.apply_chat_template(conversation)

        # Move inputs to device
        inputs = inputs.to(device, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)

        # Generate response
        # Use temperature=0.2, top_p=0.95 for audio understanding
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.2,
                top_p=0.95,
                do_sample=True
            )

        # Decode response (skip input tokens)
        decoded_outputs = processor.batch_decode(
            outputs[:, inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )
        response = decoded_outputs[0]

        return response.strip()

    except Exception as e:
        raise Exception(f"Error in audio understanding: {str(e)}")


def process_transcription(audio_path: str, language: str = "en") -> str:
    """
    Process audio with Voxtral Mini for transcription.

    Args:
        audio_path: Path to audio file
        language: Language code (default: "en" for automatic detection)

    Returns:
        Transcribed text
    """
    try:
        # Apply transcription request
        inputs = processor.apply_transcription_request(
            language=language,
            audio=audio_path,
            model_id=model_id
        )

        # Move inputs to device
        inputs = inputs.to(device, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)

        # Generate response
        # Use temperature=0.0 for transcription
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.0,
                do_sample=False
            )

        # Decode response (skip input tokens)
        decoded_outputs = processor.batch_decode(
            outputs[:, inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )
        response = decoded_outputs[0]

        return response.strip()

    except Exception as e:
        raise Exception(f"Error in transcription: {str(e)}")


# Process meta files
meta_files = [f for f in os.listdir(meta_dir) if f.endswith('.csv') and not f.endswith('_qwen2.csv')]
# Optional filter: ILLUSION env var selects a single illusion (used by run_all_lalms.sh)
_only = os.environ.get("ILLUSION")
if _only and _only != "all":
    meta_files = [f for f in meta_files if f == f"{_only}.csv"]

for meta_file in meta_files:
    illusion_name = meta_file.replace('.csv', '')
    print(f"\n>>> Processing Illusion: {illusion_name}")

    meta_path = os.path.join(meta_dir, meta_file)
    df = pd.read_csv(meta_path)

    output_path = os.path.join(output_root, f"{illusion_name}.csv")

    # Load existing results
    if os.path.exists(output_path):
        existing_df = pd.read_csv(output_path)
        processed_ids = set(existing_df['stimulus_id'].tolist())
        print(f"Found existing results with {len(processed_ids)} processed stimuli")
    else:
        processed_ids = set()

    # Process each stimulus
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"{illusion_name}"):
        stimulus_id = row['stimulus_id']

        if stimulus_id in processed_ids:
            continue

        question = row['question']
        audio_path = os.path.join(data_root, illusion_name, stimulus_id, f"{stimulus_id}.wav")

        result = {'stimulus_id': stimulus_id}

        if not os.path.exists(audio_path):
            print(f"Warning: Audio not found at {audio_path}")
            result['model_answer'] = "ERROR: FILE_NOT_FOUND"
        else:
            try:
                # Voxtral Mini Audio Understanding inference
                response = process_audio_understanding(audio_path, question)
                result['model_answer'] = response.replace('\n', ' ').strip()

            except Exception as e:
                print(f"Error processing {stimulus_id}: {e}")
                result['model_answer'] = f"ERROR: {str(e)}"

        # Save result
        result_df = pd.DataFrame([result])
        if os.path.exists(output_path):
            result_df.to_csv(output_path, mode='a', header=False, index=False)
        else:
            result_df.to_csv(output_path, mode='w', header=True, index=False)

        processed_ids.add(stimulus_id)

    print(f"Saved results to {output_path}")

print("\nAll processes completed.")
