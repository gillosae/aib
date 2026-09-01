import os
import pandas as pd
from tqdm import tqdm
import torch
from transformers import AudioFlamingo3Processor, AudioFlamingo3ForConditionalGeneration
from pathlib import Path

# 1. Model setup
model_name = "audio-flamingo-3-hf"
model_id = "nvidia/audio-flamingo-3-hf"

print(f"Loading {model_name}...")
processor = AudioFlamingo3Processor.from_pretrained(model_id)
model = AudioFlamingo3ForConditionalGeneration.from_pretrained(model_id, device_map="auto", dtype=torch.bfloat16)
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

    if os.path.exists(output_path):
        existing_df = pd.read_csv(output_path)
        processed_ids = set(existing_df['stimulus_id'].tolist())
        print(f"Found existing results with {len(processed_ids)} processed stimuli")
    else:
        processed_ids = set()

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"{illusion_name}"):
        stimulus_id = row['stimulus_id']

        if stimulus_id in processed_ids:
            continue

        question = row['question']
        audio_path = os.path.join(data_root, illusion_name, stimulus_id, f"{stimulus_id}.wav")

        result = {'stimulus_id': stimulus_id}

        if not os.path.exists(audio_path):
            result['model_answer'] = "ERROR: FILE_NOT_FOUND"
        else:
            try:
                # Audio Flamingo inference
                # AF3 needs its ChatML chat template; a bare "<audio>" prefix makes it
                # echo the prompt. Float features must also be cast to the model dtype.
                conversation = [{"role": "user", "content": [
                    {"type": "audio", "audio": audio_path},
                    {"type": "text", "text": question},
                ]}]
                text = processor.apply_chat_template(
                    conversation, add_generation_prompt=True, tokenize=False)
                raw = processor(audio=[audio_path], text=text, return_tensors="pt")
                inputs = {}
                for k, v in raw.items():
                    if hasattr(v, "to"):
                        v = v.to(model.device)
                        if v.dtype.is_floating_point:
                            v = v.to(model.dtype)
                    inputs[k] = v

                generated_ids = model.generate(**inputs, max_new_tokens=256)
                generated_ids = generated_ids[:, inputs["input_ids"].shape[1]:]
                response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

                result['model_answer'] = response.replace('\n', ' ').strip()

            except Exception as e:
                print(f"Error processing {stimulus_id}: {e}")
                result['model_answer'] = f"ERROR: {str(e)}"

        result_df = pd.DataFrame([result])
        if os.path.exists(output_path):
            result_df.to_csv(output_path, mode='a', header=False, index=False)
        else:
            result_df.to_csv(output_path, mode='w', header=True, index=False)

        processed_ids.add(stimulus_id)

    print(f"Saved results to {output_path}")

print("\nAll processes completed.")
