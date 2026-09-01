import os
import sys
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor
import torch
import librosa

# 1. Model setup
model_name = "Qwen2-Audio-7B-Instruct"
model_id = "Qwen/Qwen2-Audio-7B-Instruct"

print(f"Loading {model_name}...")
device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoProcessor.from_pretrained(model_id)
model = Qwen2AudioForConditionalGeneration.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
)
print("Model loaded successfully")

# 2. Path setup
meta_dir = os.environ.get("META_DIR", str(Path(__file__).resolve().parents[1] / "meta"))
data_root = os.environ.get("DATA_ROOT", str(Path(__file__).resolve().parents[1] / "data"))
output_root = os.path.join(os.environ.get("RESULTS_ROOT", str(Path(__file__).resolve().parents[1] / "final_results")), model_name)

os.makedirs(output_root, exist_ok=True)

# 3. Process meta files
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
                # Qwen2-Audio inference
                conversation = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio", "audio_url": audio_path},
                            {"type": "text", "text": question}
                        ]
                    }
                ]

                text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
                # transformers>=5 needs decoded waveforms (not paths) via the `audio=` kwarg
                _sr = processor.feature_extractor.sampling_rate
                audios = []
                for message in conversation:
                    if isinstance(message["content"], list):
                        for ele in message["content"]:
                            if ele["type"] == "audio":
                                audios.append(librosa.load(ele["audio_url"], sr=_sr)[0])
                try:
                    inputs = processor(text=text, audio=audios, return_tensors="pt", padding=True)
                except TypeError:
                    inputs = processor(text=text, audios=audios, return_tensors="pt", padding=True)
                inputs = inputs.to(model.device)

                generate_ids = model.generate(**inputs, max_new_tokens=256)
                generate_ids = generate_ids[:, inputs.input_ids.size(1):]

                response = processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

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
