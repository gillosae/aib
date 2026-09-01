import os
import sys
import random
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Add Pengi directory to path for imports
pengi_dir = Path((Path(__file__).resolve().parents[1] / "lalms" / "Pengi"))
sys.path.insert(0, str(pengi_dir))

from wrapper import PengiWrapper

# 0. Determinism.
# Pengi's wrapper crops clips longer than 7 s with random.randrange(), so the RNG
# is reseeded to a fixed value before every generate() call. That makes each row
# reproducible and independent of the order rows are processed in (resume-safe).
SEED = int(os.environ.get("PENGI_SEED", "0"))


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


seed_everything()

# 1. Model setup
model_name = "Pengi-refined"
config = os.environ.get("PENGI_CONFIG", "base")  # or "base_no_text_enc"
use_cuda = os.environ.get("PENGI_USE_CUDA", "1").lower() not in ("0", "false", "no")
use_cuda = use_cuda and torch.cuda.is_available()

print(f"Loading {model_name} with config: {config} (use_cuda={use_cuda})...")
pengi = PengiWrapper(config=config, use_cuda=use_cuda)
print("Model loaded successfully")

MAX_LEN = int(os.environ.get("PENGI_MAX_LEN", "50"))
BEAM_SIZE = int(os.environ.get("PENGI_BEAM_SIZE", "3"))
TEMPERATURE = float(os.environ.get("PENGI_TEMPERATURE", "1.0"))
STOP_TOKEN = ' <|endoftext|>'

# 2. Path setup
meta_dir = os.environ.get("META_DIR", str(Path(__file__).resolve().parents[1] / "meta"))
data_root = os.environ.get("DATA_ROOT", str(Path(__file__).resolve().parents[1] / "data"))
output_root = os.path.join(os.environ.get("RESULTS_ROOT", str(Path(__file__).resolve().parents[1] / "final_results")), model_name)

os.makedirs(output_root, exist_ok=True)


def clean_response(generated_response):
    """Pengi.generate() returns [ (list_of_beam_texts, scores), ... ]."""
    if not generated_response:
        return ""
    response = generated_response[0]
    if isinstance(response, tuple) and len(response) > 0:
        response = response[0]
        if isinstance(response, list) and len(response) > 0:
            response = response[0]
    response = str(response)
    response = response.replace('<|endoftext|>', ' ')
    return ' '.join(response.replace('\n', ' ').split())


# 3. Pick one meta file per illusion, preferring the refined "<illusion>_qwen2.csv"
#    prompts when they exist. The output CSV is always named "<illusion>.csv".
all_meta_files = sorted(f for f in os.listdir(meta_dir) if f.endswith('.csv'))

illusions_to_process = {}
for meta_file in all_meta_files:
    if meta_file.endswith('_qwen2.csv'):
        # refined prompt file always wins
        illusions_to_process[meta_file[:-len('_qwen2.csv')]] = meta_file
    else:
        illusion_name = meta_file[:-len('.csv')]
        # only add if a _qwen2 version has not already claimed this illusion
        if illusion_name not in illusions_to_process:
            illusions_to_process[illusion_name] = meta_file

# Optional filter: ILLUSION env var selects a single illusion (used by run_all_lalms.sh).
# Applied to the resolved illusion -> meta-file mapping, not to the raw file list, so
# that the "_qwen2" preference above is preserved.
_only = os.environ.get("ILLUSION")
if _only and _only != "all":
    illusions_to_process = {k: v for k, v in illusions_to_process.items() if k == _only}

print(f"Found {len(illusions_to_process)} illusions to process")

for illusion_name, meta_file in illusions_to_process.items():
    print(f"\n>>> Processing Illusion: {illusion_name} (meta: {meta_file})")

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
            print(f"Warning: Audio not found at {audio_path}")
            result['model_answer'] = "ERROR: FILE_NOT_FOUND"
        else:
            try:
                seed_everything()
                generated_response = pengi.generate(
                    audio_paths=[audio_path],
                    text_prompts=[question],
                    add_texts=[""],
                    max_len=MAX_LEN,
                    beam_size=BEAM_SIZE,
                    temperature=TEMPERATURE,
                    stop_token=STOP_TOKEN,
                )
                result['model_answer'] = clean_response(generated_response)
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
