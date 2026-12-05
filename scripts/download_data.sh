#!/usr/bin/env bash
# Download the UCI "Robot Execution Failures" dataset (lp1..lp5) into data/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/data"
cd "$ROOT/data"
URL="https://archive.ics.uci.edu/static/public/138/robot+execution+failures.zip"
curl -sSL -o robot_execution_failures.zip "$URL"
rm -rf robot+execution+failures
mkdir -p robot+execution+failures
unzip -o -q robot_execution_failures.zip -d robot+execution+failures
rm robot_execution_failures.zip
echo "downloaded to $ROOT/data/robot+execution+failures:"
ls robot+execution+failures
