#!/bin/bash
set -eu
dir=$(cd "$(dirname "$0")" && pwd)
exec "${NAV_PYTHON:-python}" -Bu "$dir/nav_client.py" --policy "${FOGSPEED_POLICY:?}" --navsim "${NAVSIM_ROOT:?}" --weights "${NAV_WEIGHTS:?}" --output "$2"
