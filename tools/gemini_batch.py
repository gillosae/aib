#!/usr/bin/env python3
"""Run the whole benchmark through the Gemini Batch API.

Direct generate_content is capped at 25 requests/minute/model on this key, which
would take ~10 h for one model over 14,829 stimuli, and concurrency does not help
(48 workers returned 100% 429). The Batch API has separate, far larger quotas.

Audio is sent as inline base64 FLAC at the NATIVE sample rate: lossless, so the
psychoacoustic content is bit-exact. A lossy codec is not acceptable here -- it
could fill the Zwicker notch or synthesise a Tartini difference tone that the
stimulus is specifically built not to contain.

Requests are sharded to stay under the Files API per-file limit.
"""
import os, csv, json, base64, time, sys, argparse
from pathlib import Path
from google import genai

REPO = Path(__file__).resolve().parents[1]
FLAC = REPO / "data" / ".flac_cache"
SHARD_BYTES = int(os.environ.get("GEMINI_SHARD_BYTES", str(1_100_000_000)))

def flac_for(ill, sid):
    return FLAC / f"{ill}__{sid}__{sid}.flac"

def build_shards(ill, meta_dir, todo_ids, workdir):
    rows = [r for r in csv.DictReader(open(meta_dir / f"{ill}.csv"))
            if r["stimulus_id"] in todo_ids]
    shards, cur, size, idx = [], None, 0, 0
    def new():
        nonlocal cur, size, idx
        p = workdir / f"{ill}.{idx:02d}.jsonl"; idx += 1
        cur = open(p, "w"); size = 0; shards.append(p)
    new()
    for r in rows:
        sid = r["stimulus_id"]; f = flac_for(ill, sid)
        if not f.exists(): continue
        b64 = base64.b64encode(f.read_bytes()).decode()
        req = {"key": sid, "request": {"contents": [{"parts": [
                 {"inline_data": {"mime_type": "audio/flac", "data": b64}},
                 {"text": f"{r.get('question','')}\n\nAnswer with exactly one of: "
                          f"{r.get('label_set','')}. Reply with only that word, nothing else."}]}],
               "generation_config": {"temperature": 0.0, "max_output_tokens": 2048}}}
        line = json.dumps(req) + "\n"
        if size + len(line) > SHARD_BYTES and size > 0:
            cur.close(); new()
        cur.write(line); size += len(line)
    cur.close()
    return [p for p in shards if p.stat().st_size > 0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-pro-latest")
    ap.add_argument("--result-dir", default=None)
    ap.add_argument("--illusions", default="all")
    ap.add_argument("--meta", default=str(REPO / "meta"))
    ap.add_argument("--results", default=str(REPO / "final_results"))
    a = ap.parse_args()
    meta_dir = Path(a.meta); results = Path(a.results)
    rdir = results / (a.result_dir or a.model); rdir.mkdir(parents=True, exist_ok=True)
    work = REPO / "data" / ".gemini_batch"; work.mkdir(exist_ok=True)

    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    ills = ([p.stem for p in sorted(meta_dir.glob("*.csv")) if not p.stem.endswith("_qwen2")]
            if a.illusions == "all" else a.illusions.split(","))

    jobs = []   # (illusion, shard_path, job_name)
    for ill in ills:
        allrows = list(csv.DictReader(open(meta_dir / f"{ill}.csv")))
        out = rdir / f"{ill}.csv"
        have = {}
        if out.exists():
            for r in csv.DictReader(open(out)):
                if r.get("stimulus_id") and not str(r.get("model_answer","")).startswith("ERROR"):
                    have[r["stimulus_id"]] = r["model_answer"]
        todo = {r["stimulus_id"] for r in allrows} - set(have)
        if not todo:
            print(f"[{ill}] complete ({len(have)})", flush=True); continue
        shards = build_shards(ill, meta_dir, todo, work)
        print(f"[{ill}] {len(todo)} to run in {len(shards)} shard(s)", flush=True)
        for sp in shards:
            up = client.files.upload(file=str(sp), config={"mime_type": "application/jsonl"})
            job = client.batches.create(model=a.model, src=up.name,
                                        config={"display_name": f"aib-{ill}-{sp.stem}"})
            jobs.append((ill, sp, job.name))
            print(f"    submitted {sp.name} ({sp.stat().st_size/1e9:.2f} GB) -> {job.name.split('/')[-1]}", flush=True)
            sp.unlink()

    print(f"\n{len(jobs)} batch job(s) submitted; polling", flush=True)
    pending = list(jobs); t0 = time.time()
    while pending:
        time.sleep(30)
        still = []
        for ill, sp, name in pending:
            try: j = client.batches.get(name=name)
            except Exception: still.append((ill, sp, name)); continue
            st = getattr(j.state, "name", str(j.state))
            if st == "JOB_STATE_SUCCEEDED":
                rf = j.dest.file_name
                txt = client.files.download(file=rf).decode()
                out = rdir / f"{ill}.csv"
                have = {}
                if out.exists():
                    for r in csv.DictReader(open(out)):
                        if r.get("stimulus_id"): have[r["stimulus_id"]] = r["model_answer"]
                n_new = 0
                for line in txt.strip().split("\n"):
                    if not line.strip(): continue
                    d = json.loads(line); k = d.get("key")
                    try: t = d["response"]["candidates"][0]["content"]["parts"][0]["text"].strip().replace("\n"," ")
                    except Exception: t = "ERROR: " + str(d.get("error") or d)[:120]
                    if k: have[k] = t; n_new += 1
                allrows = list(csv.DictReader(open(meta_dir / f"{ill}.csv")))
                with open(out, "w", newline="") as f:
                    w = csv.writer(f); w.writerow(["stimulus_id","model_answer"])
                    for r in allrows:
                        if r["stimulus_id"] in have: w.writerow([r["stimulus_id"], have[r["stimulus_id"]]])
                print(f"  [{int(time.time()-t0)}s] {ill}/{sp.name}: +{n_new} rows (total {len(have)})", flush=True)
            elif st in ("JOB_STATE_FAILED","JOB_STATE_CANCELLED","JOB_STATE_EXPIRED"):
                print(f"  [{int(time.time()-t0)}s] {ill}/{sp.name}: {st} {getattr(j,'error',None)}", flush=True)
            else:
                still.append((ill, sp, name))
        if len(still) != len(pending):
            print(f"  {len(still)} job(s) still running", flush=True)
        pending = still
    print("ALL BATCHES DONE", flush=True)

if __name__ == "__main__":
    main()
