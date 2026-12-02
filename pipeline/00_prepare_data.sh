#!/bin/bash
# Step 0: keep diagnosis, drug and procedure events from the Delphi-format MIMIC-IV files.
set -eo pipefail
source "$(dirname "$0")/env.sh"
cd "$PRIME_ROOT"
python -u scripts/prepare_mimic_data.py --mode clinical
