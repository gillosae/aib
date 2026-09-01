#!/usr/bin/env bash
# =============================================================================
# scripts/run_models.sh -- run every READY LALM over the Auditory Illusion Benchmark
#
#   ./scripts/run_models.sh <illusion|all> [options]
#
# Examples:
#   ./scripts/run_models.sh all
#   ./scripts/run_models.sh shepard_tone
#   ./scripts/run_models.sh all --models Qwen2-Audio-7B-Instruct,audio-flamingo-3-hf
#   ./scripts/run_models.sh all --gpus 0,1 --jobs 2
#   ./scripts/run_models.sh shepard_tone --retry-errors
#   ./scripts/run_models.sh all --dry-run
#
# Behaviour
#   * Reads the job table from lalms_registry.tsv; runs only status==READY rows.
#   * Shards model jobs across the available GPUs via CUDA_VISIBLE_DEVICES,
#     one model per GPU, at most --jobs concurrent.
#   * Resumable: each inference script skips stimulus_ids already present in
#     final_results/<Model>/<illusion>.csv, so re-running continues where it
#     stopped. --retry-errors first strips rows whose answer starts with ERROR:.
#   * Degrades gracefully: a missing data/<illusion>/ is reported and skipped,
#     never a hard failure.
#   * Results land in final_results/<Model>/<illusion>.csv (stimulus_id,model_answer),
#     matching the existing layout.
#
# Logs: logs/run_all/<timestamp>/<Model>.<illusion>.log
# =============================================================================

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REGISTRY="${REGISTRY:-$REPO_ROOT/lalms_registry.tsv}"
META_DIR="${META_DIR:-$REPO_ROOT/meta}"
DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/data}"
MODELS_ROOT="${MODELS_ROOT:-$REPO_ROOT/models}"
RESULTS_ROOT="${RESULTS_ROOT:-$REPO_ROOT/results}"

# Point AIB_HF_HOME at your HuggingFace cache; otherwise the default is used.
[[ -n "${AIB_HF_HOME:-}" ]] && export HF_HOME="$AIB_HF_HOME"

GPUS="${GPUS:-0,1,2,3}"
JOBS=""
ONLY_MODELS=""
DRY_RUN=0
RETRY_ERRORS=0
LIST_ONLY=0

# ------------------------------- arg parsing --------------------------------
ILLUSION="${1:-}"
[[ $# -gt 0 ]] && shift

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models)       ONLY_MODELS="$2"; shift 2 ;;
    --gpus)         GPUS="$2"; shift 2 ;;
    --jobs)         JOBS="$2"; shift 2 ;;
    --data-root)    DATA_ROOT="$2"; shift 2 ;;
    --registry)     REGISTRY="$2"; shift 2 ;;
    --dry-run)      DRY_RUN=1; shift ;;
    --retry-errors) RETRY_ERRORS=1; shift ;;
    --list)         LIST_ONLY=1; shift ;;
    -h|--help)      sed -n '2,30p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

IFS=',' read -r -a GPU_ARR <<< "$GPUS"
NGPU=${#GPU_ARR[@]}
JOBS="${JOBS:-$NGPU}"

if [[ ! -f "$REGISTRY" ]]; then
  echo "FATAL: registry not found: $REGISTRY" >&2; exit 1
fi

# ------------------------------- load registry ------------------------------
R_NAME=(); R_PY=(); R_SCRIPT=(); R_ENV=()
while IFS=$'\t' read -r status name py script extra || [[ -n "${status:-}" ]]; do
  [[ -z "${status:-}" || "$status" == \#* ]] && continue
  [[ "$status" != "READY" ]] && continue
  [[ -n "$ONLY_MODELS" && ",$ONLY_MODELS," != *",$name,"* ]] && continue
  py="${py//\$\{AIB_VENVS\}/${AIB_VENVS:-$REPO_ROOT/venvs}}"
  R_NAME+=("$name"); R_PY+=("$py"); R_SCRIPT+=("$script"); R_ENV+=("${extra:--}")
done < "$REGISTRY"

NMODEL=${#R_NAME[@]}
if [[ $NMODEL -eq 0 ]]; then
  echo "No READY models selected in $REGISTRY (check --models / statuses)." >&2
  exit 1
fi

if [[ $LIST_ONLY -eq 1 ]]; then
  printf '%-38s %s\n' "MODEL" "SCRIPT"
  for i in "${!R_NAME[@]}"; do printf '%-38s %s\n' "${R_NAME[$i]}" "${R_SCRIPT[$i]}"; done
  exit 0
fi

if [[ -z "$ILLUSION" ]]; then
  echo "Usage: $0 <illusion|all> [options]   ('$0 --help' for details)" >&2
  echo "Known illusions:" >&2
  ls "$META_DIR" 2>/dev/null | grep '\.csv$' | grep -v '_qwen2\.csv$' | sed 's/\.csv$//' | sed 's/^/  /' >&2
  exit 2
fi

# ------------------------------ illusion list -------------------------------
ILLUSIONS=()
if [[ "$ILLUSION" == "all" ]]; then
  while read -r f; do ILLUSIONS+=("$f"); done < <(
    ls "$META_DIR" 2>/dev/null | grep '\.csv$' | grep -v '_qwen2\.csv$' | sed 's/\.csv$//')
else
  ILLUSIONS=("$ILLUSION")
fi

if [[ ${#ILLUSIONS[@]} -eq 0 ]]; then
  echo "FATAL: no meta CSVs found in $META_DIR" >&2; exit 1
fi

# Keep only illusions that actually have stimuli rendered.
RUNNABLE=()
for il in "${ILLUSIONS[@]}"; do
  if [[ ! -f "$META_DIR/$il.csv" ]]; then
    echo "SKIP  $il -- no meta file $META_DIR/$il.csv"; continue
  fi
  if [[ ! -d "$DATA_ROOT/$il" ]]; then
    echo "SKIP  $il -- stimuli not rendered yet ($DATA_ROOT/$il missing)"; continue
  fi
  nwav=$(find "$DATA_ROOT/$il" -name '*.wav' 2>/dev/null | head -1 | wc -l)
  if [[ "$nwav" -eq 0 ]]; then
    echo "SKIP  $il -- $DATA_ROOT/$il contains no .wav files yet"; continue
  fi
  RUNNABLE+=("$il")
done

if [[ ${#RUNNABLE[@]} -eq 0 ]]; then
  echo
  echo "Nothing to run: no illusion under $DATA_ROOT has rendered stimuli yet."
  echo "Re-run this script once the data generation finishes."
  exit 0
fi

STAMP=$(date +%Y%m%d_%H%M%S)
LOGDIR="$REPO_ROOT/logs/run_all/$STAMP"
mkdir -p "$LOGDIR"

echo "==============================================================="
echo " Auditory Illusion Benchmark -- LALM sweep"
echo "   models    : ${R_NAME[*]}"
echo "   illusions : ${RUNNABLE[*]}"
echo "   GPUs      : $GPUS   (max $JOBS concurrent)"
echo "   data root : $DATA_ROOT"
echo "   results   : $RESULTS_ROOT"
echo "   logs      : $LOGDIR"
echo "==============================================================="

# --------------------------- error-row scrubbing ----------------------------
scrub_errors() {  # $1=model $2=illusion
  local out="$RESULTS_ROOT/$1/$2.csv"
  [[ -f "$out" ]] || return 0
  python3 - "$out" <<'PY'
import sys, pandas as pd
p = sys.argv[1]
try:
    df = pd.read_csv(p)
except Exception:
    sys.exit(0)
if "model_answer" not in df.columns:
    sys.exit(0)
keep = ~df["model_answer"].astype(str).str.startswith("ERROR:")
if (~keep).any():
    df[keep].to_csv(p, index=False)
    print(f"  scrubbed {int((~keep).sum())} ERROR rows from {p}")
PY
}

# ------------------------------- job runner ---------------------------------
run_job() {  # $1=idx $2=illusion $3=gpu
  local i="$1" il="$2" gpu="$3"
  local name="${R_NAME[$i]}" py="${R_PY[$i]}" script="${R_SCRIPT[$i]}" extra="${R_ENV[$i]}"
  local log="$LOGDIR/${name}.${il}.log"

  [[ "$py"     != /* ]] && py="$REPO_ROOT/$py"
  [[ "$script" != /* ]] && script="$REPO_ROOT/$script"

  if [[ ! -x "$py" ]];      then echo "FAIL  $name/$il -- interpreter missing: $py"      | tee -a "$log"; return 1; fi
  if [[ ! -f "$script" ]];  then echo "FAIL  $name/$il -- script missing: $script"       | tee -a "$log"; return 1; fi

  mkdir -p "$RESULTS_ROOT/$name"
  [[ $RETRY_ERRORS -eq 1 ]] && scrub_errors "$name" "$il"

  local -a envs=(
    "CUDA_VISIBLE_DEVICES=$gpu"
    "ILLUSION=$il"
    "META_DIR=$META_DIR"
    "DATA_ROOT=$DATA_ROOT"
    "MODELS_ROOT=$MODELS_ROOT"
    "RESULTS_ROOT=$RESULTS_ROOT"
    "HF_HOME=$HF_HOME"
    "PYTHONUNBUFFERED=1"
    "TOKENIZERS_PARALLELISM=false"
    # Cap CPU threads per job. torch/OMP otherwise size their pools from the full
    # core count (256 here), so a handful of concurrent model processes spawn
    # thousands of threads, drive load average into the thousands, and starve the
    # GPUs -- utilisation sat near 0% with jobs stuck in CPU contention.
    "OMP_NUM_THREADS=8"
    "MKL_NUM_THREADS=8"
    "OPENBLAS_NUM_THREADS=8"
    "NUMEXPR_NUM_THREADS=8"
    "VECLIB_MAXIMUM_THREADS=8"
    "TORCH_NUM_THREADS=8"
  )
  if [[ "$extra" != "-" && -n "$extra" ]]; then
    IFS=',' read -r -a xs <<< "$extra"
    for kv in "${xs[@]}"; do [[ -n "$kv" ]] && envs+=("$kv"); done
  fi

  if [[ $DRY_RUN -eq 1 ]]; then
    echo "DRY   [gpu $gpu] $name / $il -> ${envs[*]} $py $script"
    return 0
  fi

  echo "START [gpu $gpu] $name / $il  (log: $log)"
  local t0=$SECONDS
  if ( cd "$REPO_ROOT" && env "${envs[@]}" "$py" "$script" ) >"$log" 2>&1; then
    local n; n=$(tail -n +2 "$RESULTS_ROOT/$name/$il.csv" 2>/dev/null | wc -l)
    echo "DONE  [gpu $gpu] $name / $il  ($((SECONDS-t0))s, $n rows)"
  else
    echo "FAIL  [gpu $gpu] $name / $il  ($((SECONDS-t0))s) -- last lines:"
    tail -n 12 "$log" | sed 's/^/        /'
    return 1
  fi
}

# ---------------------------- schedule the sweep ----------------------------
# One (model, illusion) pair per job; pinned round-robin onto the GPU pool.
declare -a PIDS=() SLOT_GPU=()
fail=0; total=0

wait_for_slot() {
  while [[ ${#PIDS[@]} -ge $JOBS ]]; do
    local -a np=() ng=()
    for k in "${!PIDS[@]}"; do
      if kill -0 "${PIDS[$k]}" 2>/dev/null; then
        np+=("${PIDS[$k]}"); ng+=("${SLOT_GPU[$k]}")
      else
        wait "${PIDS[$k]}" || fail=$((fail+1))
      fi
    done
    PIDS=("${np[@]:-}"); SLOT_GPU=("${ng[@]:-}")
    [[ -z "${PIDS[0]:-}" ]] && PIDS=() && SLOT_GPU=()
    [[ ${#PIDS[@]} -ge $JOBS ]] && sleep 3
  done
}

# Pick a GPU that no live slot is currently holding. The previous code assigned
# GPUs by a counter (gpu_idx % NGPU) that advanced independently of which GPU had
# actually freed up, so a finishing job on one GPU could dispatch the next job
# onto a GPU that was still busy -- two 7B models on one card, then CUDA OOM.
pick_free_gpu() {
  local g k busy
  for g in "${GPU_ARR[@]}"; do
    busy=0
    for k in "${!SLOT_GPU[@]}"; do
      [[ "${SLOT_GPU[$k]:-}" == "$g" ]] && { busy=1; break; }
    done
    [[ $busy -eq 0 ]] && { printf '%s' "$g"; return; }
  done
  printf '%s' "${GPU_ARR[0]}"
}

for i in "${!R_NAME[@]}"; do
  for il in "${RUNNABLE[@]}"; do
    wait_for_slot
    gpu="$(pick_free_gpu)"
    total=$((total+1))
    run_job "$i" "$il" "$gpu" &
    PIDS+=("$!"); SLOT_GPU+=("$gpu")
  done
done

for k in "${!PIDS[@]}"; do wait "${PIDS[$k]}" || fail=$((fail+1)); done

echo "==============================================================="
echo " Sweep finished: $total job(s), $fail failure(s)."
echo " Logs: $LOGDIR"
echo "==============================================================="
[[ $fail -gt 0 ]] && exit 1 || exit 0
