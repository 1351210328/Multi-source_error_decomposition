#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
scripts/network_python evaluation/v007/locked_suite.py rehearse --run strict_growth_1200_v012_s17 --directory "$PWD/evaluation/v007/rehearsal_ordered_004" --matched-controls
scripts/network_python evaluation/v007/check_comparator_rehearsal.py
