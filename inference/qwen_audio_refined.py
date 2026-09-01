"""Qwen-Audio with REFINED prompts, on the Auditory Illusion Benchmark.

MODEL CHOICE -- please read.
This uses Qwen/Qwen-Audio-CHAT, not the pretrained Qwen/Qwen-Audio, mirroring the
Qwen2-Audio-7B-Instruct / -refined pair: same checkpoint, refined prompt wording.
The previous version pointed at the pretrained Qwen/Qwen-Audio, which cannot do
question answering at all -- measured over 12 stimuli x 6 decoding variants (greedy,
sampled, with/without an <|answer|> primer, min_new_tokens), it returns an EMPTY
string for 3-10 of 12 and otherwise off-task AudioSet tags ("Electronic instrument")
or degenerate text ("VirtuaGirl |||software"). Its audio path is provably fine -- the
native <|caption|> task returns "A sound is being made." -- it simply was never
instruction-tuned. Set QWEN_AUDIO_REFINED_MODEL_ID=Qwen/Qwen-Audio to go back.

PROMPTS: uses meta/<illusion>_qwen2.csv (the refined wording) when present, else
meta/<illusion>.csv. Output is always <illusion>.csv so it lines up with every other
model. The previous version filtered "_qwen2.csv" out of its candidate list and then
looked for it, so the refined prompts were never actually used; its ILLUSION filter
also referenced an undefined `meta_files` and raised NameError on every filtered run.
"""
import os
import pandas as pd
from tqdm import tqdm
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path

model_name = "Qwen-Audio-refined"
model_id = os.environ.get("QWEN_AUDIO_REFINED_MODEL_ID", "Qwen/Qwen-Audio-Chat")
_is_chat = model_id.endswith("-Chat")

print(f"Loading {model_name} from {model_id} (chat API: {_is_chat})...")
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.pad_token_id = tokenizer.eos_token_id
model = AutoModelForCausalLM.from_pretrained(
    model_id, device_map="auto", trust_remote_code=True
).eval()
print("Model loaded successfully")

meta_dir = os.environ.get("META_DIR", str(Path(__file__).resolve().parents[1] / "meta"))
data_root = os.environ.get("DATA_ROOT", str(Path(__file__).resolve().parents[1] / "data"))
output_root = os.path.join(os.environ.get("RESULTS_ROOT", str(Path(__file__).resolve().parents[1] / "final_results")), model_name)
os.makedirs(output_root, exist_ok=True)

# Prefer the refined "_qwen2" wording, fall back to the plain meta file.
illusions_to_process = {}
for f in os.listdir(meta_dir):
    if not f.endswith('.csv'):
        continue
    if f.endswith('_qwen2.csv'):
        illusions_to_process[f[:-len('_qwen2.csv')]] = f
    else:
        illusions_to_process.setdefault(f[:-len('.csv')], f)

_only = os.environ.get("ILLUSION")
if _only and _only != "all":
    illusions_to_process = {k: v for k, v in illusions_to_process.items() if k == _only}

print(f"Found {len(illusions_to_process)} illusion(s) to process")

for illusion_name, meta_file in sorted(illusions_to_process.items()):
    print(f"\n>>> Processing Illusion: {illusion_name}  (prompts from {meta_file})")
    df = pd.read_csv(os.path.join(meta_dir, meta_file))
    output_path = os.path.join(output_root, f"{illusion_name}.csv")

    if os.path.exists(output_path):
        processed_ids = set(pd.read_csv(output_path)['stimulus_id'].tolist())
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
                query = tokenizer.from_list_format([
                    {'audio': audio_path},
                    {'text': question},
                ])
                if _is_chat:
                    response, _ = model.chat(tokenizer, query=query, history=None)
                else:
                    # Pretrained checkpoint: audio_info must reach BOTH the tokenizer
                    # and generate(), or the remote code raises
                    # "TypeError: 'NoneType' object is not subscriptable".
                    audio_info = tokenizer.process_audio(query)
                    inputs = tokenizer(query, return_tensors='pt', audio_info=audio_info).to(model.device)
                    with torch.no_grad():
                        out = model.generate(**inputs, max_new_tokens=256, do_sample=False,
                                             audio_info=audio_info)
                    response = tokenizer.decode(out[0][inputs['input_ids'].shape[1]:],
                                                skip_special_tokens=True)
                result['model_answer'] = response.replace('\n', ' ').strip()
            except Exception as e:
                print(f"Error processing {stimulus_id}: {e}")
                result['model_answer'] = f"ERROR: {str(e)}"

        pd.DataFrame([result]).to_csv(
            output_path, mode='a' if os.path.exists(output_path) else 'w',
            header=not os.path.exists(output_path), index=False)
        processed_ids.add(stimulus_id)

    print(f"Saved results to {output_path}")

print("\nAll processes completed.")
