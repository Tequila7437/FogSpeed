#!/usr/bin/env bash
set -euo pipefail
exec "${FOGSPEED_PYTHON:?}" "$(dirname "$0")/client.py" "$2"
