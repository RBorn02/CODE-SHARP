#!/usr/bin/env bash
# Train CODE-SHARP on Craftax (Extended) with config/extended.yaml and the given user config.
#
# Usage: scripts/train_extended.sh <user_config.yaml>
#        (create one with: cp config/user.example.yaml config/user.yaml)
set -euo pipefail

if [ $# -ne 1 ] || [ ! -f "$1" ]; then
    echo "Usage: $0 <user_config.yaml>   (copy config/user.example.yaml and edit it)" >&2
    exit 1
fi
USER_CONFIG="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"

# Prompts, the skill unit tests and experiments/ are resolved from the repository root.
cd "$(dirname "$0")/.."
exec python train.py --config config/extended.yaml --user_config "$USER_CONFIG"
