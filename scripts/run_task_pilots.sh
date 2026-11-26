#!/bin/sh
# The task-variant pilots recorded in results/pilot: the scripted expert and PPO on both variants.
# Each PPO run uses six simulator processes and takes about 12 minutes, so they run one at a time.
set -eu
cd "$(dirname "$0")/.."
mkdir -p runs/pilot

uv run --frozen simshift pilot-expert expert-b --variant b > runs/pilot/expert-b.log 2>&1 &
uv run --frozen simshift pilot-expert expert-standard --variant standard \
    > runs/pilot/expert-standard.log 2>&1 &
wait

uv run --frozen simshift pilot-ppo b1 --variant b > runs/pilot/b1.log 2>&1
uv run --frozen simshift pilot-ppo std1 --variant standard > runs/pilot/std1.log 2>&1
