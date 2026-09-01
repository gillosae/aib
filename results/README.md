# Model answers

One CSV per model and illusion, with two columns:

```
stimulus_id,model_answer
ZW_0001,no
```

`model_answer` is the model's raw reply, unedited. Mapping free text onto the
stimulus's `label_set` happens at scoring time in `tools/compute_metrics.py`,
so the mapping can be inspected and changed without re-running any model.

Score everything with:

```bash
python tools/compute_metrics.py --results results --meta meta
```

## What is here, and what is not

These are the models evaluated against the **current** stimuli. Earlier runs
against superseded audio are deliberately not shipped: a CSV with the right row
count, scored on audio that no longer exists, is harder to catch than a missing
file.

## Two things that look like gaps but are not

**`Qwen2-Audio-7B-Instruct-refined` has 3 files, not 10.** Its runner targets
only `shepard_tone`, `tempo_change_illusion` and `zwicker_tone`. That is its full
intended scope, not a partial run.

**A few files contain `ERROR:` rows.** These are per-stimulus failures during
inference, in the single digits per model except `audio-flamingo-3-hf` (35 of
14,829). They are kept rather than dropped so the denominator stays honest;
`compute_metrics.py` counts them as unmappable rather than as wrong answers.

## Reading the numbers

A model that never attempts the task scores near zero on HLA, RA and ISI alike,
which can read as calibrated scepticism rather than failure. `compute_metrics.py`
therefore reports an `unparsed` fraction alongside the metrics. Treat any row
above roughly 20% as uninterpretable: `Pengi` sits near 64% because it answers
with audio tags such as "clicking" rather than the requested label.
