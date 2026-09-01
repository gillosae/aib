# Model environments

The models cannot share one environment: they pin conflicting `transformers`
majors, and two of them need Python 3.11 rather than 3.12. Each row of
`../lalms_registry.tsv` names the interpreter it expects, resolved from
`$AIB_VENVS`.

## Files

    venv_<name>.txt     pip freeze for that environment
    venv_<name>.pyver   the Python version it was built with
    hf_cached_models.txt  HuggingFace models the runners download

## Rebuilding one

    export AIB_VENVS=/path/to/venvs
    uv venv $AIB_VENVS/hf_fast --python "$(cat env_specs/venv_hf_fast.pyver)"
    uv pip install -p $AIB_VENVS/hf_fast/bin/python -r env_specs/venv_hf_fast.txt

`pip` works equally well. Which environment each model needs:

    hf_fast          Qwen2-Audio-7B-Instruct, Qwen2-Audio-7B-Instruct-refined,
                     audio-flamingo-3-hf, Voxtral-Mini-3B-2507-Transformers
    qwen_audio_chat  Qwen-Audio-Chat, Qwen-Audio-refined
    glm4_voice       GLM-4-Voice
    kimi_audio       Kimi-Audio-7B-Instruct
    mullama          MU-LLaMA
    pengi            Pengi, Pengi-refined
    funaudiochat     Fun-Audio-Chat

## A note on GPUs

The freezes pin CUDA-specific torch builds. On a newer architecture than the one
they were built for, a pinned wheel installs cleanly and then fails at the first
GPU operation with `no kernel image is available for execution on the device`.
Install a torch build matching your architecture rather than the pinned one, and
verify with a real matmul rather than `torch.cuda.is_available()`, which returns
True in exactly that failure case.

## Weights

Most runners pull from HuggingFace; `hf_cached_models.txt` lists those. Three
need checkpoints from their upstream projects instead, and are not downloadable
from HuggingFace:

    MU-LLaMA        https://github.com/shansongliu/MU-LLaMA
                    expects ckpts/checkpoint.pth and ckpts/LLaMA
    Pengi           https://github.com/microsoft/Pengi
    Fun-Audio-Chat  resolved under $MODELS_ROOT (defaults to ../models)

Point `MODELS_ROOT` at wherever you place them.
