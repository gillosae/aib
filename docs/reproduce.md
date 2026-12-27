# Reproducing the benchmark

## Metrics

Every stimulus has a `gt_label` (what is physically present) and an `illusion_label` (what a listener reports). They differ on
illusion trials and agree on control trials.

| metric | definition |
|---|---|
| HLA | agreement with `illusion_label` on illusion trials |
| RA | agreement with `gt_label` on illusion trials |
| ISI | HLA − RA; positive is human-like, negative follows the physical signal |
| Control | accuracy on control trials |

## Results

All 14,829 stimuli, sorted by ISI. P: physics-based illusions. K: physics and knowledge.

| model | P-ISI | K-ISI | ISI | control | unparsed |
|---|---|---|---|---|---|
| Audio Flamingo 3 | 0.271 | 0.505 | 0.455 | 0.574 | 18% |
| MU-LLaMA | 0.319 | 0.207 | 0.231 | 0.426 | 9% |
| Gemini 3.1 Pro | −0.478 | 0.385 | 0.200 | 0.554 | 0% |
| Pengi | −0.014 | 0.101 | 0.076 | 0.140 | 64% |
| Kimi-Audio-7B-Instruct | −0.752 | 0.262 | 0.044 | 0.636 | 3% |
| Qwen-Audio-Chat | −0.146 | −0.037 | −0.060 | 0.516 | 17% |
| Fun-Audio-Chat | −0.668 | 0.039 | −0.112 | 0.585 | 7% |
| Voxtral-Mini-3B | −0.015 | −0.152 | −0.123 | 0.595 | 1% |
| GLM-4-Voice | −0.164 | −0.184 | −0.179 | 0.251 | 4% |
| Qwen2-Audio-7B-Instruct | −0.541 | −0.230 | −0.297 | 0.650 | 1% |

Rows above roughly 20% unparsed are not interpretable. Pengi mostly replies with audio tags instead of the requested label.

## Stimuli

```bash
./scripts/generate_data.sh                             # all ten illusions
./scripts/generate_data.sh zwicker_tone shepard_tone   # a subset
```

Audio is written to `data/<illusion>/<STIMULUS_ID>/<STIMULUS_ID>.wav`. Each generator seeds its RNG from the stimulus id
(`data/_common/seeding.py`), so a row renders the same way in any order. `speech_to_song` and `phonemic_restoration` use online
text-to-speech (`edge-tts`, `gTTS`), which changes over time, so their audio is not reproducible sample for sample.

## Models

The models pin conflicting `transformers` versions, so each needs its own environment, built from `env_specs/`
(see [env_specs/README.md](../env_specs/README.md)).

```bash
export AIB_VENVS=/path/to/your/venvs
export AIB_HF_HOME=/path/to/hf-cache      # optional
./scripts/run_models.sh all --gpus 0,1,2,3
./scripts/run_models.sh zwicker_tone --models Qwen2-Audio-7B-Instruct
```

Gemini runs through its batch API and resumes from the answers already on disk:

```bash
export GOOGLE_API_KEY=...
python tools/gemini_batch.py --model gemini-pro-latest --result-dir Gemini-3.1-Pro --illusions all
```

To add a model, write a runner in `inference/` and add a row to `lalms_registry.tsv`. A runner reads `ILLUSION`, `META_DIR`,
`DATA_ROOT`, `RESULTS_ROOT` and `CUDA_VISIBLE_DEVICES` and writes `RESULTS_ROOT/<model>/<illusion>.csv` with the columns
`stimulus_id,model_answer`.

## Prompt variants

`meta/<illusion>_qwen2.csv` holds the same stimuli and labels with a reworded question; the suffix is historical and not specific
to Qwen. Models ending in `-refined` are the same checkpoints run on the reworded question and are reported separately.
