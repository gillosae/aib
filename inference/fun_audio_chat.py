import os
import sys
import pandas as pd
from tqdm import tqdm
import torch
from pathlib import Path

# CUDA setup - respect environment variable if already set
if 'CUDA_VISIBLE_DEVICES' not in os.environ:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
print(f"[INFO] CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")

# Add Fun-Audio-Chat to path
fun_audio_chat_path = Path(__file__).parent.parent / "lalms" / "Fun-Audio-Chat"
if fun_audio_chat_path.exists():
    sys.path.insert(0, str(fun_audio_chat_path))
    print(f"[INFO] Added Fun-Audio-Chat to path: {fun_audio_chat_path}")
else:
    print(f"[ERROR] Fun-Audio-Chat not found at {fun_audio_chat_path}")
    sys.exit(1)

import librosa
from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoProcessor
from funaudiochat.register import register_funaudiochat
register_funaudiochat()

# 1. Model setup
model_name = "Fun-Audio-Chat"
print(f"[INFO] Loading {model_name}...")

model_path = str(Path(os.environ.get("MODELS_ROOT", str(Path(__file__).resolve().parents[1] / "models"))) / "Fun-Audio-Chat-8B")
if not os.path.exists(model_path):
    print(f"[ERROR] Model not found at {model_path}")
    sys.exit(1)

device = "cuda:0" if torch.cuda.is_available() else "cpu"

config = AutoConfig.from_pretrained(model_path)
processor = AutoProcessor.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(
    model_path, config=config, torch_dtype=torch.bfloat16, device_map=device
)

# Text-only output mode
model.sp_gen_kwargs.update({
    'text_greedy': True,
    'disable_speech': True,
})

model.eval()
print("[INFO] Model loaded successfully!")

try:
    from utils.constant import AUDIO_TEMPLATE, DEFAULT_S2T_PROMPT
except Exception:
    AUDIO_TEMPLATE = '<|audio_bos|><|AUDIO|><|audio_eos|>'
    DEFAULT_S2T_PROMPT = "You are asked to generate text tokens."


def predict(audio_path, question):
    """Generate prediction for a single audio file and question."""
    audio = [librosa.load(audio_path, sr=16000)[0]]

    conversation = [
        {"role": "system", "content": DEFAULT_S2T_PROMPT},
        {"role": "user", "content": AUDIO_TEMPLATE + "\n" + question},
    ]

    text = processor.apply_chat_template(
        conversation, add_generation_prompt=True, tokenize=False
    )
    inputs = processor(
        text=text, audio=audio, return_tensors="pt", return_token_type_ids=False
    ).to(model.device)

    with torch.no_grad():
        generate_ids, _ = model.generate(**inputs)

    generate_ids = generate_ids[:, inputs.input_ids.size(1):]
    response = processor.decode(generate_ids[0], skip_special_tokens=True)
    return response.strip()


# 2. Path setup
meta_dir = os.environ.get("META_DIR", str(Path(__file__).resolve().parents[1] / "meta"))
data_root = os.environ.get("DATA_ROOT", str(Path(__file__).resolve().parents[1] / "data"))
output_root = os.path.join(os.environ.get("RESULTS_ROOT", str(Path(__file__).resolve().parents[1] / "final_results")), model_name)

os.makedirs(output_root, exist_ok=True)

# 3. Process all illusions
all_meta_files = [f for f in os.listdir(meta_dir) if f.endswith('.csv') and not f.endswith('_qwen2.csv')]
# Optional filter: ILLUSION env var selects a single illusion (used by run_all_lalms.sh)
_only = os.environ.get("ILLUSION")
if _only and _only != "all":
    all_meta_files = [f for f in all_meta_files if f == f"{_only}.csv"]
    if not all_meta_files:
        print(f"[ERROR] No meta CSV named '{_only}.csv' found in {meta_dir}")
        sys.exit(1)

# Prioritize _qwen2 versions if they exist
illusions_to_process = {}
for meta_file in all_meta_files:
    if '_qwen2.csv' in meta_file:
        illusion_name = meta_file.replace('_qwen2.csv', '')
        illusions_to_process[illusion_name] = meta_file
    else:
        illusion_name = meta_file.replace('.csv', '')
        if illusion_name not in illusions_to_process:
            illusions_to_process[illusion_name] = meta_file

print(f"[INFO] Found {len(illusions_to_process)} illusions to process")

for illusion_name, meta_file in illusions_to_process.items():
    print(f"\n>>> Processing Illusion: {illusion_name}")

    meta_path = os.path.join(meta_dir, meta_file)
    df = pd.read_csv(meta_path)

    output_path = os.path.join(output_root, f"{illusion_name}.csv")

    if os.path.exists(output_path):
        existing_df = pd.read_csv(output_path)
        processed_ids = set(existing_df['stimulus_id'].tolist())
        print(f"[INFO] Found existing results with {len(processed_ids)} processed stimuli")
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
                response = predict(audio_path, question)
                result['model_answer'] = response.replace('\n', ' ').strip()
            except Exception as e:
                print(f"[ERROR] Error processing {stimulus_id}: {e}")
                import traceback
                traceback.print_exc()
                result['model_answer'] = f"ERROR: {str(e)}"

        # Save result incrementally
        result_df = pd.DataFrame([result])
        if os.path.exists(output_path):
            result_df.to_csv(output_path, mode='a', header=False, index=False)
        else:
            result_df.to_csv(output_path, mode='w', header=True, index=False)

        processed_ids.add(stimulus_id)

    print(f"[INFO] Saved results to {output_path}")

print("\n[INFO] All processes completed.")
