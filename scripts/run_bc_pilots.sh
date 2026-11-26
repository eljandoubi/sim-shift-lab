#!/bin/sh
# Re-run the behavior cloning pilots recorded in results/pilot (variant b, seed 1, 50 evaluation
# episodes). Each pilot collects its own demonstrations, so they are independent; run them four
# or five at a time. Logs go to runs/pilot, which git ignores.
set -eu
cd "$(dirname "$0")/.."
mkdir -p runs/pilot

pilot() {
    name=$1
    shift
    uv run --frozen simshift pilot-bc "$name" "$@" > "runs/pilot/$name.log" 2>&1 &
}

# The four settings the campaign uses: two objectives, two demonstration counts.
pilot mse-n200 --kind mse --demos 200
pilot flow-n200 --kind flow --demos 200
pilot mse-n50 --kind mse --demos 50
pilot flow-n50 --kind flow --demos 50
wait

# One change at a time on the MSE policy with 200 demonstrations: how long it trains, whether it
# predicts chunks, whether the inputs are standardized.
pilot mse-n200-steps120 --kind mse --demos 200 --steps 120
pilot mse-n200-steps1000 --kind mse --demos 200 --steps 1000
pilot mse-n200-no-chunks --kind mse --demos 200 --horizon 1 --execute 1
pilot mse-n200-no-normalize --kind mse --demos 200 --no-normalize
pilot mse-n200-no-normalize-steps120 --kind mse --demos 200 --steps 120 --no-normalize
wait
