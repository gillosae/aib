import os
import sys
import glob
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import torch

# 1. Model setup
model_name = "Kimi-Audio-7B-Instruct"
model_id = "moonshotai/Kimi-Audio-7B-Instruct"

print(f"Loading {model_name}...")

# Set GPU device
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

# The `kimia_infer` package lives in the vendored Kimi-Audio checkout, not on
# site-packages. Put it on sys.path before importing.
_repo_root = Path(__file__).resolve().parents[1]
_kimi_repo = os.environ.get("KIMI_AUDIO_REPO", str(_repo_root / "lalms" / "Kimi-Audio"))
if _kimi_repo not in sys.path:
    sys.path.insert(0, _kimi_repo)

# The GLM4 speech tokenizer repo `THUDM/glm-4-voice-tokenizer` was renamed to
# `zai-org/glm-4-voice-tokenizer`; prompt_manager.py honours this env var.
os.environ.setdefault("KIMIA_GLM4_TOKENIZER_PATH", "zai-org/glm-4-voice-tokenizer")


def _resolve_model_path():
    """Prefer a local snapshot so nothing is re-downloaded."""
    explicit = os.environ.get("KIMI_AUDIO_MODEL_PATH")
    if explicit:
        return explicit
    models_root = os.environ.get("MODELS_ROOT")
    if models_root:
        local = os.path.join(models_root, model_name)
        if os.path.isdir(local) and os.path.exists(os.path.join(local, "config.json")):
            return local
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        snaps = sorted(
            glob.glob(
                os.path.join(
                    hf_home, "hub",
                    "models--moonshotai--Kimi-Audio-7B-Instruct",
                    "snapshots", "*",
                )
            )
        )
        for s in snaps:
            if os.path.exists(os.path.join(s, "config.json")):
                return s
    return model_id


# Import KimiAudio
try:
    from kimia_infer.api.kimia import KimiAudio

    resolved_path = _resolve_model_path()
    print(f"Using model path: {resolved_path}")
    # load_detokenizer=False: the detokenizer is the BigVGAN vocoder stack, only
    # needed to synthesise *speech* output. This benchmark only reads text, and
    # skipping it avoids compiling the CUDA extensions it needs.
    model = KimiAudio(model_path=resolved_path, load_detokenizer=False)
    print("Model loaded successfully")

except ImportError as e:
    print(f"Error: kimia_infer package not found ({e}).")
    print(f"Expected the Kimi-Audio checkout at {_kimi_repo} (override with KIMI_AUDIO_REPO).")
    sys.exit(1)
except Exception as e:
    print(f"Error loading model: {e}")
    print(f"If loading from HF Hub fails, you may need to download the model locally.")
    sys.exit(1)

# 2. Sampling parameters (greedy text decoding; audio params are unused for text output)
sampling_params = {
    "audio_temperature": 0.8,
    "audio_top_k": 10,
    "text_temperature": 0.0,
    "text_top_k": 5,
    "audio_repetition_penalty": 1.0,
    "audio_repetition_window_size": 64,
    "text_repetition_penalty": 1.0,
    "text_repetition_window_size": 16,
}
max_new_tokens = int(os.environ.get("KIMI_AUDIO_MAX_NEW_TOKENS", "256"))

# 3. Path setup
meta_dir = os.environ.get("META_DIR", str(_repo_root / "meta"))
data_root = os.environ.get("DATA_ROOT", str(_repo_root / "data"))
output_root = os.path.join(os.environ.get("RESULTS_ROOT", str(_repo_root / "final_results")), model_name)

os.makedirs(output_root, exist_ok=True)

# 4. Process meta files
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
                # Kimi-Audio inference
                # Format: text instruction followed by the audio content
                messages = [
                    {"role": "user", "message_type": "text", "content": question},
                    {"role": "user", "message_type": "audio", "content": audio_path}
                ]

                # Generate text output only
                _, text_output = model.generate(
                    messages,
                    **sampling_params,
                    output_type="text",
                    max_new_tokens=max_new_tokens,
                )

                result['model_answer'] = text_output.replace('\n', ' ').strip()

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
