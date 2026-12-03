#!/bin/bash
# Harbor copies this folder to /tests and runs this script after the agent stops.
set -u
mkdir -p /logs/verifier
python3 /tests/verify.py || echo '{"reward": 0.0}' > /logs/verifier/reward.json
