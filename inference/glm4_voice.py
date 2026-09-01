import os
import re
import sys
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import torch

# ---------------------------------------------------------------------------
# 0. Make the vendored GLM-4-Voice repo importable (speech_tokenizer/, cosyvoice/,
#    third_party/Matcha-TTS).  Self-contained: no PYTHONPATH needed from outside.
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[1]
_GLM_DIR = _REPO_ROOT / "lalms" / "GLM-4-Voice"
for _p in (_GLM_DIR, _GLM_DIR / "third_party" / "Matcha-TTS", _GLM_DIR / "cosyvoice"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from transformers import AutoModel, AutoTokenizer, WhisperFeatureExtractor  # noqa: E402
from speech_tokenizer.modeling_whisper import WhisperVQEncoder  # noqa: E402
from speech_tokenizer.utils import extract_speech_token  # noqa: E402

# 1. Model setup
model_name = "GLM-4-Voice"
print(f"[INFO] Loading {model_name}...", flush=True)

_models_root = Path(os.environ.get("MODELS_ROOT", str(_REPO_ROOT / "models")))
model_path = str(_models_root / "glm-4-voice-9b")
speech_tokenizer_path = str(_models_root / "glm-4-voice-tokenizer")

if not os.path.exists(model_path):
    print(f"[INFO] Local model path not found ({model_path}); using HuggingFace hub ids.", flush=True)
    model_path = "zai-org/glm-4-voice-9b"
    speech_tokenizer_path = "zai-org/glm-4-voice-tokenizer"

print(f"[INFO] Loading tokenizer from: {model_path}", flush=True)
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

print(f"[INFO] Loading model from: {model_path}", flush=True)
model = AutoModel.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map={"": 0},
    trust_remote_code=True,
).eval()

# transformers >= 4.50 dropped `_extract_past_from_model_output`, which the
# trust_remote_code ChatGLM `_update_model_kwargs_for_generation` still calls.
if not hasattr(type(model), "_extract_past_from_model_output"):
    def _extract_past_from_model_output(self, outputs, standardize_cache_format=False):
        past_key_values = getattr(outputs, "past_key_values", None)
        if past_key_values is None and hasattr(outputs, "get"):
            past_key_values = outputs.get("past_key_values", None) or outputs.get("past", None)
        return "past_key_values", past_key_values

    type(model)._extract_past_from_model_output = _extract_past_from_model_output
    print("[INFO] Applied past_key_values compatibility patch for transformers 4.51.x", flush=True)

print(f"[INFO] Loading speech tokenizer from: {speech_tokenizer_path}", flush=True)
whisper_model = WhisperVQEncoder.from_pretrained(speech_tokenizer_path).eval().cuda()
feature_extractor = WhisperFeatureExtractor.from_pretrained(speech_tokenizer_path)

# GLM-4-Voice emits an interleaved text/audio token stream.  We only need the
# text channel, so we drop every token id >= the id of <|audio_0|> and never
# touch the flow-matching / HiFi-GAN decoder.
AUDIO_OFFSET = tokenizer.convert_tokens_to_ids("<|audio_0|>")

SYSTEM_PROMPT = (
    "User will provide you with a speech instruction. Do it step by step. First, "
    "think about the instruction and respond in a interleaved manner, with 13 text "
    "token followed by 26 audio tokens. Always reply in English. "
)

print("[INFO] All models loaded successfully!", flush=True)

# 2. Path setup
meta_dir = os.environ.get("META_DIR", str(_REPO_ROOT / "meta"))
data_root = os.environ.get("DATA_ROOT", str(_REPO_ROOT / "data"))
output_root = os.path.join(
    os.environ.get("RESULTS_ROOT", str(_REPO_ROOT / "final_results")), model_name
)
os.makedirs(output_root, exist_ok=True)

# 3. Meta file selection
meta_files = [f for f in os.listdir(meta_dir) if f.endswith(".csv") and not f.endswith("_qwen2.csv")]
_only = os.environ.get("ILLUSION")
if _only and _only != "all":
    meta_files = [f for f in meta_files if f == f"{_only}.csv"]
meta_files.sort()
print(f"[INFO] Found {len(meta_files)} illusion(s) to process", flush=True)


def answer(audio_path: str, question: str) -> str:
    with torch.no_grad():
        audio_tokens = extract_speech_token(whisper_model, feature_extractor, [audio_path])[0]
        if len(audio_tokens) == 0:
            return "ERROR: NO_AUDIO_TOKENS_EXTRACTED"

        audio_str = "".join(f"<|audio_{x}|>" for x in audio_tokens)
        audio_str = "<|begin_of_audio|>" + audio_str + "<|end_of_audio|>"

        prompt = (
            f"<|system|>\n{SYSTEM_PROMPT}"
            f"<|user|>\n{audio_str}\n{question}"
            f"<|assistant|>streaming_transcription\n"
        )

        inputs = tokenizer([prompt], return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            temperature=None,
            top_p=None,
            use_cache=True,
        )

        new_ids = outputs[0][inputs["input_ids"].shape[1]:].tolist()
        text_ids = [t for t in new_ids if t < AUDIO_OFFSET]
        response = tokenizer.decode(text_ids, skip_special_tokens=True)

    response = response.split("<|user|>")[0]
    response = re.sub(r"<\|[^|]*\|>", "", response)
    return " ".join(response.split()).strip()


for meta_file in meta_files:
    illusion_name = meta_file[: -len(".csv")]
    print(f"\n>>> Processing Illusion: {illusion_name}", flush=True)

    df = pd.read_csv(os.path.join(meta_dir, meta_file))
    output_path = os.path.join(output_root, f"{illusion_name}.csv")

    if os.path.exists(output_path):
        processed_ids = set(pd.read_csv(output_path)["stimulus_id"].tolist())
        print(f"[INFO] Found existing results with {len(processed_ids)} processed stimuli", flush=True)
    else:
        processed_ids = set()

    for _, row in tqdm(df.iterrows(), total=len(df), desc=illusion_name):
        stimulus_id = row["stimulus_id"]
        if stimulus_id in processed_ids:
            continue

        question = row["question"]
        audio_path = os.path.join(data_root, illusion_name, stimulus_id, f"{stimulus_id}.wav")
        result = {"stimulus_id": stimulus_id}

        if not os.path.exists(audio_path):
            print(f"[WARN] Audio not found at {audio_path}", flush=True)
            result["model_answer"] = "ERROR: FILE_NOT_FOUND"
        else:
            try:
                result["model_answer"] = answer(audio_path, question)
            except Exception as e:  # noqa: BLE001
                print(f"[ERROR] Error processing {stimulus_id}: {e}", flush=True)
                import traceback

                traceback.print_exc()
                result["model_answer"] = f"ERROR: {str(e)}"

        result_df = pd.DataFrame([result])
        header = not os.path.exists(output_path)
        result_df.to_csv(output_path, mode="a" if not header else "w", header=header, index=False)
        processed_ids.add(stimulus_id)

    print(f"[INFO] Saved results to {output_path}", flush=True)

print("\n[INFO] All processes completed.", flush=True)
