import os
import sys
import warnings
import pandas as pd
from tqdm import tqdm
from pathlib import Path

warnings.filterwarnings("ignore")

import torch
import torchaudio

# ---------------------------------------------------------------------------
# 0. MU-LLaMA repo / checkpoint locations (all overridable via env)
# ---------------------------------------------------------------------------
_repo_root = Path(__file__).resolve().parents[1]
MULLAMA_DIR = Path(os.environ.get(
    "MULLAMA_DIR", _repo_root / "lalms" / "MU-LLaMA-fresh" / "MU-LLaMA")).resolve()
MULLAMA_CKPT = Path(os.environ.get("MULLAMA_CKPT", MULLAMA_DIR / "ckpts" / "checkpoint.pth"))
MULLAMA_LLAMA_DIR = Path(os.environ.get("MULLAMA_LLAMA_DIR", MULLAMA_DIR / "ckpts" / "LLaMA"))
MERT_PATH = os.environ.get("MULLAMA_MERT_PATH", "m-a-p/MERT-v1-330M")

# generation hyper-parameters (defaults follow upstream MU-LLaMA/inference.py)
MAX_GEN_LEN = int(os.environ.get("MULLAMA_MAX_GEN_LEN", 256))
GEN_TEMP = float(os.environ.get("MULLAMA_TEMPERATURE", 0.6))
GEN_TOP_P = float(os.environ.get("MULLAMA_TOP_P", 0.8))
SEED = int(os.environ.get("MULLAMA_SEED", 42))

# The upstream package is imported as top-level `llama` / `util`, so the
# MU-LLaMA source directory has to be on sys.path.
sys.path.insert(0, str(MULLAMA_DIR))

import llama  # noqa: E402  (llama.load / llama.format_prompt)


def load_and_transform_audio_data(audio_paths, sample_rate=24000):
    """Local copy of MU-LLaMA/data/utils.py:load_and_transform_audio_data.

    Reimplemented here so we do not have to import the upstream `data`
    package, which drags in pytorchvideo / torchvision for the (unused)
    video branch.
    """
    audios = []
    for path in audio_paths:
        waveform, sr = torchaudio.load(path)
        if sample_rate != sr:
            waveform = torchaudio.functional.resample(
                waveform, orig_freq=sr, new_freq=sample_rate)
        waveform = torch.mean(waveform, 0)
        audios.append(waveform)
    return torch.stack(audios, dim=0)


# ---------------------------------------------------------------------------
# 1. Model setup
# ---------------------------------------------------------------------------
model_name = "MU-LLaMA"

print(f"Loading {model_name}...")
print(f"  adapter checkpoint : {MULLAMA_CKPT}")
print(f"  LLaMA weights dir  : {MULLAMA_LLAMA_DIR}")
print(f"  MERT encoder       : {MERT_PATH}")

for _p in (MULLAMA_CKPT, MULLAMA_LLAMA_DIR / "tokenizer.model",
           MULLAMA_LLAMA_DIR / "7B" / "consolidated.00.pth",
           MULLAMA_LLAMA_DIR / "7B" / "params.json"):
    if not Path(_p).exists():
        raise FileNotFoundError(f"MU-LLaMA weight file missing: {_p}")

torch.manual_seed(SEED)

# knn=False: the upstream CLI runs with cache_weight=0.0, which makes the kNN
# retrieval a mathematical no-op, so we skip the faiss index entirely.
model = llama.load(
    str(MULLAMA_CKPT),
    str(MULLAMA_LLAMA_DIR),
    mert_path=MERT_PATH,
    knn=False,
    llama_type="7B",
)
model.eval()
print("Model loaded successfully")


def mullama_generate(audio_path, prompt, max_gen_len=MAX_GEN_LEN):
    inputs = {}
    audio = load_and_transform_audio_data([audio_path])
    inputs['Audio'] = [audio, 1]
    prompts = [llama.format_prompt(prompt)]
    with torch.amp.autocast("cuda"):
        results = model.generate(
            inputs, prompts,
            max_gen_len=max_gen_len,
            temperature=GEN_TEMP,
            top_p=GEN_TOP_P,
            cache_size=100, cache_t=20.0, cache_weight=0.0,
        )
    return results[0].strip()


# ---------------------------------------------------------------------------
# 2. Path setup
# ---------------------------------------------------------------------------
meta_dir = os.environ.get("META_DIR", str(_repo_root / "meta"))
data_root = os.environ.get("DATA_ROOT", str(_repo_root / "data"))
output_root = os.path.join(
    os.environ.get("RESULTS_ROOT", str(_repo_root / "final_results")), model_name)

os.makedirs(output_root, exist_ok=True)

# ---------------------------------------------------------------------------
# 3. Process meta files
# ---------------------------------------------------------------------------
meta_files = [f for f in os.listdir(meta_dir) if f.endswith('.csv') and not f.endswith('_qwen2.csv')]
# Optional filter: ILLUSION env var selects a single illusion (used by run_all_lalms.sh)
_only = os.environ.get("ILLUSION")
if _only and _only != "all":
    meta_files = [f for f in meta_files if f == f"{_only}.csv"]

for meta_file in sorted(meta_files):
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
            print(f"Warning: Audio not found at {audio_path}")
            result['model_answer'] = "ERROR: FILE_NOT_FOUND"
        else:
            try:
                response = mullama_generate(audio_path, question, max_gen_len=MAX_GEN_LEN)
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
