# Auditory Illusion Benchmark for Large Audio Language Models

Hayoon Kim, Eunice Hong, Kyogu Lee. ICASSP 2026.

[Project page](https://gillosae.github.io/aib) · [Paper](https://arxiv.org/abs/2609.02277)

Ten auditory illusions as 14,829 forced-choice trials. Each trial has a label for what is physically in the signal and a label
for what people hear, so a model is scored on which of the two it reports.

## Layout

```
meta/         stimulus definitions, one CSV per illusion
data/         stimulus generators
inference/    one runner per model
results/      model answers
tools/        scoring, result tables, Gemini batch driver
scripts/      render the stimuli, run the models
env_specs/    pinned environment of each model
docs/         metrics, results and how to run each step
```

## Reproduce

```bash
pip install -r requirements.txt
python tools/compute_metrics.py --results results --meta meta    # score the included answers, no audio needed
./scripts/generate_data.sh                                       # render the stimuli, about 15 GB
./scripts/run_models.sh all --gpus 0,1,2,3                       # run the models
```

Each model needs its own environment. See [docs/reproduce.md](docs/reproduce.md).

## Data

The audio is not included; the generators render it from `meta/`. The audio used in the paper was rendered before per-stimulus
seeding was added, so regenerated stimuli have the same parameters but not the same waveforms.

## Citation

```bibtex
@inproceedings{kim2026aib,
  title     = {Auditory Illusion Benchmark for Large Audio Language Models},
  author    = {Kim, Hayoon and Hong, Eunice and Lee, Kyogu},
  booktitle = {IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2026},
  eprint    = {2609.02277},
  archivePrefix = {arXiv}
}
```

## License

MIT, see [LICENSE](LICENSE).
