#!/bin/sh
# The task pilots recorded in results/pilot: the scripted expert and PPO on both variants, and
# PPO trained with domain randomization (evaluated on nominal episodes only).
# Each PPO run uses six simulator processes and takes 12 to 25 minutes depending on the load,
# so they run one at a time.
set -eu
cd "$(dirname "$0")/.."
mkdir -p runs/pilot

uv run --frozen simshift pilot-expert expert-b --variant b > runs/pilot/expert-b.log 2>&1 &
uv run --frozen simshift pilot-expert expert-standard --variant standard \
    > runs/pilot/expert-standard.log 2>&1 &
wait

# Where the expert stops working: position noise on the observation, in meters.
for noise in 0.001 0.002 0.005; do
    uv run --frozen simshift pilot-expert "expert-b-noise-$noise" --variant b --obs-noise "$noise" \
        > "runs/pilot/expert-b-noise-$noise.log" 2>&1 &
done
wait

uv run --frozen simshift pilot-ppo b1 --variant b > runs/pilot/b1.log 2>&1
uv run --frozen simshift pilot-ppo std1 --variant standard > runs/pilot/std1.log 2>&1
# dr1, the first randomization pilot, used narrower ranges and stays in results/pilot. The ranges
# were widened after the range probe, so a run with today's defaults is dr2.
uv run --frozen simshift pilot-ppo dr2 --variant b --domain-randomization \
    > runs/pilot/dr2.log 2>&1
