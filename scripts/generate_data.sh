#!/usr/bin/env bash
# Render the stimulus audio from meta/*.csv.
#
# Nothing here downloads a dataset: every stimulus is synthesised from the
# parameters in meta/<illusion>.csv, so the CSVs are the dataset definition and
# the audio is build output.
#
#   ./scripts/generate_data.sh              # all ten illusions
#   ./scripts/generate_data.sh zwicker_tone shepard_tone
#
# PYTHON=/path/to/python overrides the interpreter.
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
PYTHON="${PYTHON:-python3}"

# Fail with a useful message rather than a raw ModuleNotFoundError from inside a
# generator, which is the first thing a reader hits if they skipped the install
# step or are in the wrong environment.
if ! "$PYTHON" -c "import numpy, scipy, librosa, soundfile" 2>/dev/null; then
  echo "error: '$PYTHON' is missing the generation dependencies." >&2
  echo "       pip install -r requirements.txt" >&2
  echo "       (or point PYTHON= at the interpreter that has them)" >&2
  exit 1
fi

ILLUSIONS=("$@")
if [[ ${#ILLUSIONS[@]} -eq 0 ]]; then
  while read -r f; do ILLUSIONS+=("$(basename "$f" .csv)"); done \
    < <(ls meta/*.csv | grep -v '_qwen2\.csv$')
fi

fail=0
for ill in "${ILLUSIONS[@]}"; do
  if [[ ! -f "data/${ill}.py" ]]; then
    echo "SKIP  ${ill}: no generator at data/${ill}.py" >&2; continue
  fi
  echo "==> ${ill}"
  "$PYTHON" "data/${ill}.py" || { echo "FAIL  ${ill}" >&2; fail=$((fail+1)); }
done
echo "done; ${fail} failure(s)"
exit $((fail > 0))
