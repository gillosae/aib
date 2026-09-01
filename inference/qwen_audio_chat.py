import os
import pandas as pd
from tqdm import tqdm
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path

# 1. Model setup
model_name = "Qwen-Audio-Chat"
model_id = "Qwen/Qwen-Audio-Chat"

print(f"Loading {model_name}...")
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
# tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", trust_remote_code=True).eval()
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
                query = tokenizer.from_list_format([
                    {'audio': audio_path},
                    {'text': question},
                ])
                response, history = model.chat(tokenizer, query=query, history=None)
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
