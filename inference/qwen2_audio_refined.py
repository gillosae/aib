import os
import pandas as pd
import librosa
from tqdm import tqdm
from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor
from pathlib import Path

# 1. Model setup
model_name = "Qwen2-Audio-7B-Instruct-refined"
model_id = "Qwen/Qwen2-Audio-7B-Instruct"

print(f"Loading {model_id}...")
processor = AutoProcessor.from_pretrained(model_id)
model = Qwen2AudioForConditionalGeneration.from_pretrained(
    model_id,
    device_map="auto"
).eval()
print("Model loaded successfully")

# 2. Path setup
meta_dir = os.environ.get("META_DIR", str(Path(__file__).resolve().parents[1] / "meta"))
data_root = os.environ.get("DATA_ROOT", str(Path(__file__).resolve().parents[1] / "data"))
output_root = os.path.join(os.environ.get("RESULTS_ROOT", str(Path(__file__).resolve().parents[1] / "final_results")), model_name)

os.makedirs(output_root, exist_ok=True)

# 3. Process only specified illusions with refined prompts
target_illusions = [
    'zwicker_tone_qwen2',
    'tempo_change_illusion_qwen2',
    'shepard_tone_qwen2'
]
_only = os.environ.get("ILLUSION")
if _only and _only != "all":
    target_illusions = [t for t in target_illusions if t.replace("_qwen2", "") == _only]

for illusion_file in target_illusions:
    illusion_name = illusion_file.replace('_qwen2', '')
    print(f"\n>>> Processing Illusion: {illusion_name}")

    meta_path = os.path.join(meta_dir, f"{illusion_file}.csv")
    if not os.path.exists(meta_path):
        print(f"Meta file not found: {meta_path}")
        continue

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
                conversation = [
                    {"role": "user", "content": [
                        {"type": "audio", "audio_url": audio_path},
                        {"type": "text", "text": question}
                    ]}
                ]

                text = processor.apply_chat_template(
                    conversation,
                    add_generation_prompt=True,
                    tokenize=False
                )

                # transformers>=5 needs decoded waveforms (not paths)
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

                generated_ids = model.generate(**inputs, max_new_tokens=256)
                generated_ids = generated_ids[:, inputs.input_ids.size(1):]
                response = processor.batch_decode(
                    generated_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False
                )[0]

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
