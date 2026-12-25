#!/bin/sh
set -eu

mirrors=$(cd "${1:?Usage: pre_commit_offline.sh WHEELS_DIR [pre-commit run options]}" && pwd -P)
shift

# Resolve the pinned hooks through local mirrors without changing user Git settings.
export GIT_ALLOW_PROTOCOL=file
export GIT_CONFIG_COUNT=2
export GIT_CONFIG_KEY_0="url.file://$mirrors/.insteadOf"
export GIT_CONFIG_VALUE_0="https://github.com/astral-sh/"
export GIT_CONFIG_KEY_1="url.file://$mirrors/.insteadOf"
export GIT_CONFIG_VALUE_1="https://github.com/pre-commit/"
export PIP_NO_INDEX=1 PIP_FIND_LINKS="$mirrors/local"

exec pre-commit run "$@"
