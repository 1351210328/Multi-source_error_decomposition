#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
exec 9>experiments/public_feedback_v1/real_dev/operator.lock
flock -n 9
while [[ ! -s inference/runtime_feedback.py || ! -s inference/feedback_evidence.py || ! -s inference/support_dispersion.py ]]; do sleep 15; done
exec scripts/network_python experiments/public_feedback_v1/real_dev/verify_feedback.py
