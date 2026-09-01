#!/usr/bin/env python3
"""Gemini inference for the auditory-illusion benchmark.

Follows the same contract as the local model scripts: reads ILLUSION, META_DIR,
DATA_ROOT and RESULTS_ROOT from the environment and writes
<RESULTS_ROOT>/<MODEL_DIR>/<illusion>.csv with columns stimulus_id,model_answer.

Note on model choice: gemini-1.5-pro, used in the earlier draft, has been retired
and is no longer served by the API. GEMINI_MODEL defaults to gemini-2.5-flash;
set it explicitly to pick another.

The API key is read from GOOGLE_API_KEY and is never written to disk or logged.
"""
import os, csv, sys, time, random, mimetypes, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

MODEL      = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
ILLUSION   = os.environ.get("ILLUSION")
META_DIR   = Path(os.environ.get("META_DIR", "meta"))
DATA_ROOT  = Path(os.environ.get("DATA_ROOT", "data"))
RESULTS    = Path(os.environ.get("RESULTS_ROOT", "final_results"))
MODEL_DIR  = os.environ.get("GEMINI_RESULT_DIR", MODEL)
MAX_RETRY  = int(os.environ.get("GEMINI_MAX_RETRY", "6"))
SLEEP      = float(os.environ.get("GEMINI_SLEEP", "0"))
# Calls are network-bound, so throughput is set by concurrency, not CPU.
WORKERS    = int(os.environ.get("GEMINI_WORKERS", "32"))

key = os.environ.get("GOOGLE_API_KEY")
if not key:
    sys.exit("GOOGLE_API_KEY is not set")

from google import genai
from google.genai import types
client = genai.Client(api_key=key)

def ask(wav: Path, question: str, labels: str) -> str:
    prompt = (f"{question}\n\n"
              f"Answer with exactly one of: {labels}. "
              f"Reply with only that word, nothing else.")
    data = wav.read_bytes()
    mime = mimetypes.guess_type(str(wav))[0] or "audio/wav"
    delay = 2.0
    for attempt in range(MAX_RETRY):
        try:
            r = client.models.generate_content(
                model=MODEL,
                contents=[types.Part.from_bytes(data=data, mime_type=mime), prompt],
                config=types.GenerateContentConfig(
                    temperature=0.0, max_output_tokens=2048,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
            return (r.text or "").strip().replace("\n", " ")
        except Exception as e:
            msg = str(e)
            transient = any(t in msg for t in ("429", "RESOURCE_EXHAUSTED", "503",
                                               "500", "UNAVAILABLE", "deadline"))
            if attempt == MAX_RETRY - 1 or not transient:
                return f"ERROR: {type(e).__name__}: {msg[:150]}"
            time.sleep(delay + random.uniform(0, 1)); delay *= 2
    return "ERROR: retries exhausted"

def main():
    if not ILLUSION:
        sys.exit("ILLUSION is not set")
    meta_path = META_DIR / f"{ILLUSION}.csv"
    rows = list(csv.DictReader(open(meta_path)))
    out_dir = RESULTS / MODEL_DIR; out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{ILLUSION}.csv"

    done = {}
    if out_path.exists():
        for r in csv.DictReader(open(out_path)):
            if r.get("stimulus_id"):
                done[r["stimulus_id"]] = r.get("model_answer", "")
    todo = [r for r in rows if r["stimulus_id"] not in done
            or str(done[r["stimulus_id"]]).startswith("ERROR")]
    print(f"[{MODEL}] {ILLUSION}: {len(rows)} stimuli, {len(rows)-len(todo)} cached, {len(todo)} to run",
          flush=True)

    t0 = time.time()
    lock = threading.Lock()
    n_done = [0]

    def flush():
        with open(out_path, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["stimulus_id", "model_answer"])
            for x in rows:
                if x["stimulus_id"] in done: w.writerow([x["stimulus_id"], done[x["stimulus_id"]]])

    def work(r):
        sid = r["stimulus_id"]
        wav = DATA_ROOT / ILLUSION / sid / f"{sid}.wav"
        ans = "ERROR: FILE_NOT_FOUND" if not wav.exists() else ask(wav, r.get("question", ""), r.get("label_set", ""))
        if SLEEP: time.sleep(SLEEP)
        with lock:
            done[sid] = ans
            n_done[0] += 1
            i = n_done[0]
            if i % 100 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  {i}/{len(todo)}  {i/el:.1f} items/s  eta {(len(todo)-i)/(i/el)/60:.1f}min", flush=True)
                flush()

    if todo:
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            list(as_completed([ex.submit(work, r) for r in todo]))
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["stimulus_id", "model_answer"])
        for x in rows:
            if x["stimulus_id"] in done: w.writerow([x["stimulus_id"], done[x["stimulus_id"]]])
    bad = sum(1 for v in done.values() if str(v).startswith("ERROR"))
    print(f"[{MODEL}] {ILLUSION}: wrote {len(done)} rows, {bad} errors", flush=True)

if __name__ == "__main__":
    main()
