# sim-shift-lab

A sim-to-sim robustness study on the Robosuite Lift task. A Panda arm lifts a cube, and policies trained on nominal physics are tested when sliding friction, cube mass, action delay, action noise and observation noise change.

It compares PPO (with and without domain randomization), behavior cloning with an MSE loss and behavior cloning with conditional flow matching, states what would show each claim false before the results exist, and sorts every failed episode by cause.

## Results

Falsifiers, written before the results:

1. If PPO trained with domain randomization does not keep more success than nominal PPO under at least two of the five shift families (the paired bootstrap interval of the difference excludes zero at some level of each), the domain randomization claim fails.
2. If the flow-matching and MSE intervals overlap under all shifts, flow matching does not matter for this task.
3. If a policy family cannot reach 90 percent nominal success, that is reported and nothing is tuned on the shifted conditions.

A family where nominal PPO already succeeds almost everywhere leaves no room for domain randomization to show a gain, and the first falsifier then fails for lack of room. The tables show which families that applies to.

### Pilots

Short runs on nominal physics, used to choose the task variant and to check that every learner can solve it. Failures and ablations are kept. PPO trained with domain randomization (`dr1`, `dr2`) is evaluated on nominal episodes too, like every other row. `scripts/run_bc_pilots.sh` and `scripts/run_task_pilots.sh` re-run them.

<!-- pilots:start -->
| Pilot | Policy | Variant | Setting | Nominal success | Expert on the same episodes |
|---|---|---|---|---|---|
| b1 | PPO | b | 600k steps, 6 workers, initial std 0.37 | 1.00 (1.00, 1.00) |  |
| dr1 | PPO | b | 600k steps, 6 workers, initial std 0.37, domain randomization (friction 0.3 to 3, mass 0.5 to 4, delay up to 2, action noise up to 0.2, observation noise up to 0.01 m) | 1.00 (1.00, 1.00) |  |
| dr2 | PPO | b | 600k steps, 6 workers, initial std 0.37, domain randomization (friction 0.1 to 10, mass 0.5 to 32, delay up to 4, action noise up to 0.5, observation noise up to 0.03 m) | 0.92 (0.84, 0.98) |  |
| std1 | PPO | standard | 600k steps, 6 workers, initial std 0.37 | 0.98 (0.94, 1.00) |  |
| expert-b | Scripted expert | b | no training | 1.00 (1.00, 1.00) |  |
| expert-b-noise-0.001 | Scripted expert | b | no training, observation noise 0.001 m | 1.00 (1.00, 1.00) |  |
| expert-b-noise-0.002 | Scripted expert | b | no training, observation noise 0.002 m | 0.98 (0.94, 1.00) |  |
| expert-b-noise-0.005 | Scripted expert | b | no training, observation noise 0.005 m | 0.00 (0.00, 0.00) |  |
| expert-standard | Scripted expert | standard | no training | 0.76 (0.64, 0.88) |  |
| flow-n200 | BC-FM | b | 200 demos, 8000 steps | 0.98 (0.94, 1.00) | 1.00 |
| flow-n50 | BC-FM | b | 50 demos, 8000 steps | 0.92 (0.84, 0.98) | 1.00 |
| mse-n200 | BC-MSE | b | 200 demos, 8000 steps | 0.98 (0.94, 1.00) | 1.00 |
| mse-n200-no-chunks | BC-MSE | b | 200 demos, 8000 steps, chunk 1/1 | 1.00 (1.00, 1.00) | 1.00 |
| mse-n200-no-normalize | BC-MSE | b | 200 demos, 8000 steps, raw inputs | 0.88 (0.78, 0.96) | 1.00 |
| mse-n200-no-normalize-steps120 | BC-MSE | b | 200 demos, 120 steps, raw inputs | 0.00 (0.00, 0.00) | 1.00 |
| mse-n200-steps1000 | BC-MSE | b | 200 demos, 1000 steps | 1.00 (1.00, 1.00) | 1.00 |
| mse-n200-steps120 | BC-MSE | b | 200 demos, 120 steps | 1.00 (1.00, 1.00) | 1.00 |
| mse-n50 | BC-MSE | b | 50 demos, 8000 steps | 0.80 (0.70, 0.90) | 1.00 |

Training seed 1; 50 nominal evaluation episodes each; the interval resamples episodes only.
<!-- pilots:end -->

### Full campaign

<!-- campaign:start -->
**Friction scale**

| Policy | 0.05* | 0.25 | 1 | 4 | 16* |
|---|---|---|---|---|---|
| PPO | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 0.99 (0.96, 1.00) | 0.99 (0.96, 1.00) |
| PPO + domain randomization | 0.75 (0.56, 0.96) | 0.73 (0.55, 0.94) | 0.70 (0.51, 0.92) | 0.46 (0.10, 0.82) | 0.49 (0.10, 0.86) |
| BC-MSE, 50 demos | 0.86 (0.77, 0.94) | 0.86 (0.76, 0.95) | 0.85 (0.74, 0.96) | 0.85 (0.72, 0.96) | 0.86 (0.75, 0.96) |
| BC-MSE, 200 demos | 0.95 (0.86, 1.00) | 0.95 (0.87, 1.00) | 0.91 (0.80, 0.99) | 0.91 (0.75, 1.00) | 0.90 (0.74, 1.00) |
| BC-FM, 50 demos | 0.99 (0.96, 1.00) | 0.99 (0.95, 1.00) | 0.97 (0.90, 1.00) | 0.95 (0.88, 1.00) | 0.94 (0.87, 0.99) |
| BC-FM, 200 demos | 1.00 (1.00, 1.00) | 0.99 (0.97, 1.00) | 0.99 (0.96, 1.00) | 0.97 (0.91, 1.00) | 0.99 (0.94, 1.00) |
| Scripted expert (reference) | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) |

**Cube mass scale**

| Policy | 0.5 | 1 | 8 | 32 | 64* |
|---|---|---|---|---|---|
| PPO | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 0.83 (0.57, 0.99) | 0.44 (0.14, 0.74) |
| PPO + domain randomization | 0.66 (0.44, 0.94) | 0.70 (0.51, 0.92) | 0.61 (0.33, 0.87) | 0.50 (0.00, 0.90) | 0.22 (0.00, 0.41) |
| BC-MSE, 50 demos | 0.77 (0.62, 0.92) | 0.85 (0.74, 0.96) | 0.93 (0.85, 0.99) | 0.81 (0.71, 0.92) | 0.57 (0.45, 0.68) |
| BC-MSE, 200 demos | 0.72 (0.42, 0.94) | 0.91 (0.80, 0.99) | 0.99 (0.97, 1.00) | 0.79 (0.48, 1.00) | 0.51 (0.18, 0.78) |
| BC-FM, 50 demos | 0.86 (0.68, 0.98) | 0.97 (0.90, 1.00) | 0.99 (0.96, 1.00) | 0.95 (0.87, 1.00) | 0.77 (0.54, 0.93) |
| BC-FM, 200 demos | 0.95 (0.87, 1.00) | 0.99 (0.96, 1.00) | 1.00 (1.00, 1.00) | 0.98 (0.92, 1.00) | 0.90 (0.77, 0.99) |
| Scripted expert (reference) | 0.92 (0.84, 0.98) | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 0.80 (0.68, 0.90) |

**Action delay (control steps)**

| Policy | 0 | 1 | 3 | 5* | 8* |
|---|---|---|---|---|---|
| PPO | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 0.74 (0.55, 0.91) | 0.41 (0.22, 0.60) | 0.12 (0.03, 0.24) |
| PPO + domain randomization | 0.70 (0.51, 0.92) | 0.83 (0.58, 0.99) | 0.67 (0.22, 0.94) | 0.47 (0.19, 0.90) | 0.29 (0.04, 0.64) |
| BC-MSE, 50 demos | 0.85 (0.74, 0.96) | 0.91 (0.81, 0.99) | 0.85 (0.74, 0.94) | 0.72 (0.61, 0.83) | 0.36 (0.25, 0.48) |
| BC-MSE, 200 demos | 0.91 (0.80, 0.99) | 0.98 (0.92, 1.00) | 0.96 (0.90, 1.00) | 0.73 (0.58, 0.86) | 0.34 (0.00, 0.60) |
| BC-FM, 50 demos | 0.97 (0.90, 1.00) | 0.99 (0.96, 1.00) | 1.00 (1.00, 1.00) | 0.66 (0.51, 0.80) | 0.31 (0.00, 0.70) |
| BC-FM, 200 demos | 0.99 (0.96, 1.00) | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 0.75 (0.48, 0.98) | 0.67 (0.14, 0.99) |
| Scripted expert (reference) | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 0.50 (0.36, 0.64) |

**Action noise (std)**

| Policy | 0 | 0.1 | 0.5 | 1* | 1.5* |
|---|---|---|---|---|---|
| PPO | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 0.90 (0.82, 0.97) | 0.83 (0.75, 0.91) |
| PPO + domain randomization | 0.70 (0.51, 0.92) | 0.76 (0.58, 0.94) | 0.78 (0.67, 0.87) | 0.48 (0.35, 0.61) | 0.28 (0.17, 0.40) |
| BC-MSE, 50 demos | 0.85 (0.74, 0.96) | 0.85 (0.70, 0.98) | 0.47 (0.33, 0.61) | 0.22 (0.11, 0.33) | 0.10 (0.04, 0.17) |
| BC-MSE, 200 demos | 0.91 (0.80, 0.99) | 0.86 (0.74, 0.96) | 0.56 (0.28, 0.79) | 0.21 (0.08, 0.36) | 0.09 (0.02, 0.18) |
| BC-FM, 50 demos | 0.97 (0.90, 1.00) | 0.88 (0.74, 0.99) | 0.59 (0.45, 0.73) | 0.24 (0.13, 0.36) | 0.09 (0.04, 0.16) |
| BC-FM, 200 demos | 0.99 (0.96, 1.00) | 0.97 (0.93, 1.00) | 0.71 (0.58, 0.83) | 0.36 (0.25, 0.49) | 0.16 (0.07, 0.26) |
| Scripted expert (reference) | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 0.20 (0.10, 0.32) | 0.06 (0.00, 0.12) | 0.12 (0.04, 0.22) |

**Observation noise (std, m)**

| Policy | 0 | 0.002 | 0.005 | 0.03 | 0.1* |
|---|---|---|---|---|---|
| PPO | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 0.73 (0.62, 0.84) | 0.32 (0.22, 0.43) |
| PPO + domain randomization | 0.70 (0.51, 0.92) | 0.72 (0.53, 0.94) | 0.77 (0.56, 1.00) | 0.73 (0.59, 0.87) | 0.19 (0.04, 0.33) |
| BC-MSE, 50 demos | 0.85 (0.74, 0.96) | 0.85 (0.72, 0.98) | 0.67 (0.46, 0.88) | 0.42 (0.14, 0.67) | 0.07 (0.00, 0.15) |
| BC-MSE, 200 demos | 0.91 (0.80, 0.99) | 0.86 (0.67, 0.99) | 0.83 (0.68, 0.98) | 0.48 (0.20, 0.72) | 0.08 (0.00, 0.20) |
| BC-FM, 50 demos | 0.97 (0.90, 1.00) | 0.87 (0.73, 0.97) | 0.83 (0.64, 0.97) | 0.19 (0.03, 0.40) | 0.03 (0.00, 0.09) |
| BC-FM, 200 demos | 0.99 (0.96, 1.00) | 0.99 (0.95, 1.00) | 0.93 (0.86, 0.99) | 0.27 (0.16, 0.40) | 0.02 (0.00, 0.05) |
| Scripted expert (reference) | 1.00 (1.00, 1.00) | 0.98 (0.94, 1.00) | 0.00 (0.00, 0.00) | 0.00 (0.00, 0.00) | 0.00 (0.00, 0.00) |

Success rate: mean over training seeds, with a 95% bootstrap interval that resamples seeds and episodes. The level equal to nominal is the nominal cell. A star marks a level outside the range domain randomization trained on.

![success against shift level](results/figures/success_vs_shift.png)

Paired differences:

| Cell | DR minus nominal PPO | BC-FM minus BC-MSE, 200 demos | BC-FM minus BC-MSE, 50 demos | PPO minus BC-MSE, 200 demos | PPO minus BC-FM, 200 demos |
|---|---|---|---|---|---|
| nominal | **-0.30 (-0.49, -0.08)** | +0.08 (+0.00, +0.19) | +0.11 (-0.01, +0.24) | **+0.09 (+0.01, +0.21)** | +0.01 (+0.00, +0.04) |
| friction_0.05 | **-0.25 (-0.44, -0.04)** | +0.05 (+0.00, +0.13) | **+0.13 (+0.05, +0.23)** | +0.05 (+0.00, +0.14) | +0.00 (+0.00, +0.00) |
| friction_0.25 | **-0.27 (-0.44, -0.07)** | +0.04 (-0.02, +0.13) | **+0.13 (+0.03, +0.24)** | +0.05 (+0.00, +0.13) | +0.01 (+0.00, +0.04) |
| friction_4 | **-0.53 (-0.89, -0.15)** | +0.07 (-0.05, +0.23) | +0.10 (-0.03, +0.23) | +0.09 (+0.00, +0.23) | +0.02 (-0.03, +0.07) |
| friction_16 | **-0.51 (-0.90, -0.15)** | +0.09 (-0.02, +0.25) | +0.08 (-0.04, +0.21) | +0.09 (-0.01, +0.26) | +0.01 (-0.03, +0.04) |
| mass_0.5 | **-0.34 (-0.58, -0.08)** | **+0.23 (+0.01, +0.52)** | +0.09 (-0.16, +0.29) | **+0.28 (+0.07, +0.56)** | +0.05 (+0.00, +0.12) |
| mass_8 | **-0.39 (-0.66, -0.10)** | +0.01 (+0.00, +0.04) | +0.06 (+0.00, +0.14) | +0.01 (+0.00, +0.04) | +0.00 (+0.00, +0.00) |
| mass_32 | -0.33 (-0.81, +0.13) | +0.19 (-0.03, +0.50) | **+0.14 (+0.01, +0.27)** | +0.03 (-0.33, +0.41) | -0.15 (-0.42, +0.02) |
| mass_64 | -0.22 (-0.59, +0.13) | **+0.39 (+0.08, +0.73)** | +0.20 (-0.05, +0.41) | -0.07 (-0.49, +0.39) | **-0.46 (-0.78, -0.12)** |
| delay_1 | **-0.17 (-0.42, -0.01)** | +0.02 (+0.00, +0.08) | +0.08 (+0.00, +0.18) | +0.02 (+0.00, +0.08) | +0.00 (+0.00, +0.00) |
| delay_3 | -0.07 (-0.52, +0.33) | +0.04 (+0.00, +0.10) | **+0.15 (+0.05, +0.27)** | **-0.22 (-0.44, -0.03)** | **-0.26 (-0.47, -0.08)** |
| delay_5 | +0.07 (-0.30, +0.49) | +0.03 (-0.27, +0.30) | -0.06 (-0.22, +0.10) | **-0.32 (-0.57, -0.10)** | **-0.35 (-0.65, -0.03)** |
| delay_8 | +0.17 (-0.12, +0.53) | +0.33 (-0.20, +0.81) | -0.05 (-0.38, +0.39) | -0.22 (-0.49, +0.10) | **-0.55 (-0.92, -0.02)** |
| action_noise_0.1 | **-0.24 (-0.42, -0.06)** | **+0.11 (+0.01, +0.25)** | +0.03 (-0.15, +0.21) | **+0.14 (+0.04, +0.28)** | +0.03 (+0.00, +0.07) |
| action_noise_0.5 | **-0.22 (-0.32, -0.12)** | +0.15 (-0.11, +0.45) | +0.11 (-0.08, +0.29) | **+0.44 (+0.20, +0.72)** | **+0.29 (+0.18, +0.44)** |
| action_noise_1 | **-0.42 (-0.56, -0.28)** | +0.15 (-0.03, +0.33) | +0.02 (-0.11, +0.16) | **+0.69 (+0.53, +0.84)** | **+0.54 (+0.39, +0.68)** |
| action_noise_1.5 | **-0.55 (-0.69, -0.42)** | +0.07 (-0.05, +0.19) | -0.01 (-0.09, +0.09) | **+0.74 (+0.62, +0.84)** | **+0.67 (+0.55, +0.79)** |
| obs_noise_0.002 | **-0.28 (-0.47, -0.06)** | +0.13 (-0.01, +0.31) | +0.01 (-0.16, +0.18) | **+0.14 (+0.01, +0.32)** | +0.01 (+0.00, +0.06) |
| obs_noise_0.005 | -0.23 (-0.42, +0.00) | +0.11 (-0.05, +0.27) | +0.17 (-0.13, +0.44) | **+0.17 (+0.02, +0.32)** | **+0.07 (+0.01, +0.15)** |
| obs_noise_0.03 | +0.00 (-0.17, +0.17) | -0.21 (-0.47, +0.09) | -0.23 (-0.56, +0.11) | +0.25 (-0.03, +0.54) | **+0.46 (+0.30, +0.61)** |
| obs_noise_0.1 | -0.13 (-0.30, +0.04) | -0.06 (-0.17, +0.03) | -0.03 (-0.12, +0.05) | **+0.24 (+0.09, +0.38)** | **+0.30 (+0.19, +0.41)** |

Paired differences in success rate on the same episodes. Bold: the interval excludes zero. The intervals are uncorrected for the number of comparisons.

Failure causes in the shifted cells:

| Policy | Failed episodes | never_touched | pushed_away | touched_not_lifted | lifted_then_dropped | timeout_with_cube_low |
|---|---|---|---|---|---|---|
| PPO | 554 | 7 | 14 | 42 | 398 | 93 |
| PPO + domain randomization | 1293 | 47 | 68 | 412 | 617 | 149 |
| BC-MSE, 50 demos | 1049 | 176 | 19 | 373 | 471 | 10 |
| BC-MSE, 200 demos | 944 | 128 | 7 | 311 | 489 | 9 |
| BC-FM, 50 demos | 881 | 147 | 0 | 321 | 403 | 10 |
| BC-FM, 200 demos | 656 | 69 | 1 | 224 | 348 | 14 |
| Scripted expert (reference) | 321 | 258 | 0 | 37 | 25 | 1 |

![failure modes](results/figures/failure_modes.png)

Falsifiers, as stated above:

- Domain randomization: the paired difference to nominal PPO excludes zero in 0 of 5 shift families (none); the claim needs two, so it fails.
- Flow matching against MSE with 50 demonstrations: the paired interval excludes zero in 4 of 21 cells, so the objective matters here.
- Flow matching against MSE with 200 demonstrations: the paired interval excludes zero in 3 of 21 cells, so the objective matters here.
- Families below 0.90 at nominal: PPO + domain randomization, BC-MSE, 50 demos

Flow-matching Euler steps (nominal, mean over seeds):

| Demonstrations | K=1 | K=2 | K=4 | K=8 | K=16 |
|---|---|---|---|---|---|
| 200 | 0.99 (0.96, 1.00) | 0.99 (0.97, 1.00) | 1.00 (1.00, 1.00) | 0.99 (0.96, 1.00) | 0.99 (0.95, 1.00) |
| 50 | 0.87 (0.80, 0.94) | 0.98 (0.94, 1.00) | 0.97 (0.92, 1.00) | 0.97 (0.90, 1.00) | 0.93 (0.85, 1.00) |

![success against Euler steps](results/figures/flow_steps.png)
<!-- campaign:end -->

Both blocks and the figures in `results/figures/` are written by `uv run python scripts/make_tables.py` from the JSON files in `results/pilot/` and `results/full/`.

### What the numbers show

One simulator, Lift with a fixed cube yaw, three training seeds per family and 50 evaluation episodes per cell and seed. Nothing was tuned after the campaign ran.

- PPO trained on nominal physics is nearly unaffected by friction (0.99 or more from 0.05 to 16 times nominal) and by a cube up to 8 times heavier (1.00), and keeps 0.83 under action noise of 1.5. It falls with action delay (0.74 at 3 steps, 0.12 at 8), with observation noise (0.73 at 0.03 m, 0.32 at 0.1 m) and with a cube 32 and 64 times heavier (0.83 and 0.44).
- The domain randomization claim fails its falsifier: wide randomization did not beat nominal PPO in any of the five families. At nominal physics it scored 0.30 less (interval -0.49 to -0.08), and its three seeds reached 0.92, 0.62 and 0.56. At delays of 5 and 8 steps it is ahead on average (+0.07 and +0.17), with intervals that include zero. Nominal PPO is at 0.99 or more for friction and for a cube up to 8 times heavier, so those cells left no room; the cells with room are the larger delays, the heaviest cubes, action noise of 1 and 1.5 and observation noise of 0.03 and 0.1. I did not try a longer training run or narrower ranges on the grid; the narrower pilot `dr1` reached 1.00 on nominal episodes with one seed.
- Flow matching against an MSE loss: at nominal physics 0.99 against 0.91 with 200 demonstrations (paired difference +0.08, interval +0.00 to +0.19) and 0.97 against 0.85 with 50 (+0.11, -0.01 to +0.24). The paired interval excludes zero in 4 of 21 cells with 50 demonstrations and in 3 of 21 with 200, always in favor of flow matching. With 21 uncorrected comparisons per pair, a few of those can be chance.
- Cloned policies lose to PPO under action noise: at a standard deviation of 1, PPO scores 0.90, BC-FM with 200 demonstrations 0.36 and BC-MSE 0.21 (PPO minus BC-FM +0.54, interval +0.39 to +0.68). Under delay it is the other way: at 3, 5 and 8 steps the interval of PPO minus BC-FM with 200 demonstrations lies below zero each time (0.75 against 0.41 at 5 steps). I did not look into why.
- Observation noise: the scripted expert scores 0.00 from 0.005 m. BC-FM with 200 demonstrations still scores 0.93 there, then 0.27 at 0.03 m and 0.02 at 0.1 m, against 0.73 and 0.32 for PPO.
- Failure causes in the shifted cells: PPO fails mostly by lifting the cube and dropping it (398 of 554 failed episodes). Cloned policies more often never touch it (69 to 176 failed episodes per policy). Randomized PPO touches the cube without lifting it in 412 of its 1,293 failures.
- One Euler step is enough for flow matching with 200 demonstrations (0.99) and not with 50 (0.87, against 0.98 with two steps).

## How to run

```
uv sync
uv run ruff check . && uv run ruff format --check . && uv run pytest
uv run pytest -m slow                          # simulator tests, a few minutes

sh scripts/run_bc_pilots.sh                    # behavior cloning pilots, 5 to 10 minutes
sh scripts/run_task_pilots.sh                  # expert, PPO on both variants and with randomization, about an hour

uv run python scripts/run_full_suite.py --list # jobs with estimated time, runs nothing
(nohup nice -n 10 uv run python scripts/run_full_suite.py > runs/full_suite.log 2>&1 &)
uv run python scripts/make_tables.py           # README tables and figures

uv run python scripts/mutate_check.py --output results/mutants.txt
```

The campaign is a list of jobs. Each writes one JSON file to `results/full/` and its checkpoint to `runs/full/` when it finishes. A job whose file carries the current key is skipped, so an interrupted run resumes where it stopped. `--max-workers` caps the simulator processes (at most 6), `--only` selects jobs by regular expression, `--max-jobs` stops after a number of jobs, and `--smoke` runs a tiny version of everything to check the plumbing.

Code map, all under `src/simshift/`: `shifts` (the shift levels and randomization ranges), `physics` (friction and mass edits), `envs` (the Lift wrapper), `obs` (observation vector and running normalization), `vec_env` (subprocess environments), `ppo`, `expert`, `imitation` (both behavior cloning objectives), `evaluation`, `failure_modes`, `stats`, `pilots`, `campaign`, `report`.

## Design choices

**Task variant.** The study uses variant b: the cube yaw is fixed and the arm takes position commands only (xyz and gripper, four numbers). Standard Lift (random yaw, six-degree-of-freedom delta pose) is implemented too. The scripted expert never rotates the gripper, which suffices on variant b and not on the standard one, and the pilot table shows PPO and the expert on both. Variant b was frozen before any shifted evaluation.

**Episodes are paired.** `reset(seed)` reseeds robosuite's own generator in place and gives the observation noise and the randomized shifts their own generators, so two policies evaluated with the same seeds see the same cube placements and the same noise draws. Evaluation seeds start at 100 000, demonstrations use lower ones. The cube size is drawn by robosuite when it builds the simulation, so it is fixed per environment by `env_seed`: training environments use 100 times the training seed (plus the worker index for PPO), evaluation always uses 7.

**Observation.** A 19-number vector: end-effector position and orientation, finger opening, cube position and orientation, and the cube position relative to the gripper. Observation noise goes on the two positions, and the relative vector is computed after that, so it stays consistent with them.

**Shifts.** Friction scale multiplies the sliding friction of the cube geoms and of the finger pads, found by name. Mass scale multiplies the cube mass and inertia together, and MuJoCo's derived constants are refreshed on a scratch copy of the data, so the simulation state does not move. Action delay is a first-in first-out buffer filled with zeros at reset. Action noise is Gaussian on the normalized action, then clipped. Applying a shift and restoring the nominal one is exact, and a test checks it.

| Shift | Levels |
|---|---|
| friction scale | 0.05, 0.25, 1, 4, 16 |
| cube mass scale | 0.5, 1, 8, 32, 64 |
| action delay (control steps) | 0, 1, 3, 5, 8 |
| action noise (std) | 0, 0.1, 0.5, 1, 1.5 |
| observation noise (std, m) | 0, 0.002, 0.005, 0.03, 0.1 |

A cell moves one family and leaves the others nominal, so the grid has 21 cells: nominal and 20 shifted ones. The nominal cube weighs 0.08 kg, so the 32 and 64 times levels (2.6 and 5.1 kg) are a stress test of the grasp, not a realistic payload. The levels come from a range probe, described under Status and limits.

**Domain randomization** draws a new shift per episode, all five parameters at once: friction log-uniform in [0.1, 10] and mass in [0.5, 32], delay in {0, 1, 2, 3, 4}, action noise uniform in [0, 0.5], observation noise uniform in [0, 0.03]. Test levels outside these ranges are starred in the tables.

**PPO** is written from scratch: Gaussian policy with a state-independent log-std that starts at -1, separate actor and critic networks with orthogonal initialization, generalized advantage estimation, the clipped objective, running observation normalization, return normalization, a linearly decayed learning rate and no entropy bonus. Six processes run 512 steps each per update, 10 epochs with minibatches of 512. Every Lift episode ends on the time limit, so the value of the last state is bootstrapped instead of treating the end as terminal.

**Scripted expert.** A function of the observation, plus a per-episode jitter of waypoints and gains and small action noise: move over the cube, descend through a funnel that narrows with the horizontal error, close, lift. It reads the cube pose, which a learner reads too, so a learner can in principle represent it exactly. Only successful episodes are kept as demonstrations, and an episode stops at its first success.

**Behavior cloning** predicts a chunk of 8 actions from the observation and runs the first 4 before predicting again. Both objectives share the network (three layers of 256, SiLU), the optimizer (AdamW, cosine schedule, 8000 steps of 256), the exponential moving average of the weights, and the standardization of observations and actions. The MSE policy regresses the chunk. Flow matching learns the velocity of the straight path from Gaussian noise to the normalized chunk (target x1 - x0, sinusoidal time embedding) and samples with K forward Euler steps at times k/K; K is 8 except in the ablation. Each 50-demonstration set is the first 50 of the 200. Standardization is what the pilot rows marked "raw inputs" isolate: without it the positions sit near one meter while the differences the expert acts on are millimeters, and the pilot table shows what that costs.

**Statistics.** A success rate is the mean over training seeds and evaluation episodes, with a 95 percent percentile bootstrap interval that resamples seeds and episodes. A paired difference draws one set of episodes for both families and the training seeds of each family separately. Intervals are uncorrected for the number of comparisons.

**Failure causes** come from three traces per episode: contact between the gripper and the cube, the cube's rise above its resting height, and its horizontal displacement. The classes are `never_touched`, `pushed_away`, `touched_not_lifted`, `lifted_then_dropped` and `timeout_with_cube_low`. The classifier is tested on synthetic traces.

## Status and limits

- The tests, the pilots, the campaign runner's smoke test and the full campaign ran. The campaign is 46 jobs (training of three seeds per family, evaluation on 21 cells, the Euler-step ablation): 1.8 hours of job time, about an hour and 50 minutes of wall time on one 10-core Mac with six simulator processes.
- Provenance: each file in `results/full/` records the commit it ran on. 17 record `83458b7` and 29 record `5e61fef`, which differ only in `results/mutants.txt`. The last 10 files (the flow-matching evaluations and ablations) also record `uncommitted_changes: true`: I regenerated the README tables from the partial results while they ran, and `README.md` was the only modified file. No source file changed during the campaign.
- Everything is sim-to-sim. The shifts change parameters of the same simulator, so nothing here says how a policy behaves on a real arm.
- Only variant b is evaluated. Lift with a fixed cube yaw is an easy task, so differences between policies can only show up under shifts, and a shift that does not change the physics enough shows no difference at all.
- Pilots use one training seed and 50 episodes. At that size an interval is about plus or minus 0.06 near 0.95 and plus or minus 0.14 near 0.5, so a pilot cannot separate policies that differ by a few points.
- The expert is privileged and behavior cloning imitates it, so on nominal physics a cloned policy is bounded by the expert (1.00). Under shifts it is not: at an observation noise of 0.005 m the expert scores 0.00 and BC-FM with 200 demonstrations 0.93, and at a delay of 8 steps the expert scores 0.50 and BC-FM 0.67 (interval 0.14 to 0.99). The 50-demonstration pilots show how far a small data set leaves each objective from the expert.
- The expert acts on millimeter differences: it reaches grasp height only when the horizontal error is under about 8 mm and closes the fingers only within 15 mm, and it scores 0.00 from an observation noise of 0.005 m. The clones do not stop there, so they do not copy its thresholds exactly; at 0.03 m and above they score 0.48 or less, while PPO scores 0.73 at 0.03 m.
- Hyperparameters of the learners were set on nominal physics only. Chunk length, network size and 8000 steps were not tuned; the pilots only checked them.
- The evaluation cube size is one value (environment seed 7) and is not among the training sizes.
- The test levels and the randomization ranges come from a range probe: the nominal PPO pilot `b1` was run on 39 shifted cells, 50 episodes each (`scripts/range_probe.py`, `results/range_probe.json`). Its success is 1.00 for friction from 0.02 to 2 times nominal and 0.98 up to 32 times, 1.00 for mass up to 16 times (0.96 at 32, 0.44 at 64, 0.00 at 128), 1.00 for action noise up to 0.8 (0.84 at 1.5), and it falls with delay (0.94 at 2 steps, 0.52 at 5, 0.18 at 8) and with observation noise (0.86 at 0.02 m, 0.32 at 0.1 m). The grid is therefore built around where that one policy breaks, which gives domain randomization room to show a gain on delay, mass and observation noise. The cube is light, so friction does not matter at all; it stays in the grid to show that. No other policy was probed. The first domain randomization pilot (`dr1`) used narrower ranges and reached 1.00 on nominal episodes. The ranges were widened after the probe and the pilot re-run as `dr2` (0.92 on nominal episodes, and it learns more slowly: about 70 percent of its training episodes succeed at the end, against 100 percent for nominal PPO), before any domain randomization policy was evaluated on a shifted cell. Both rows stay in the pilot table.
- Three training seeds per family: resampling seeds can only mix three values, so the intervals say little about seed-to-seed spread beyond what those three runs show.
- `results/mutants.txt` is the output of `scripts/mutate_check.py`: hand-made faults in the shifts, statistics, failure classifier, GAE, clipped loss, flow-matching sampler and loss, the PPO update loop (stored actions, advantage and return normalization, learning-rate decay, time-limit bootstrap), the campaign runner (job keys, resume, which PPO runs use domain randomization) and the report's verdicts, among others, are applied one at a time to a copy of the sources, and each must make a test fail. It says nothing about faults it does not contain.
- Dependencies are pinned: robosuite 1.5.2, MuJoCo 3.7 or 3.8, PyTorch 2.8, numpy 1.26.

## Licence

MIT, see `LICENSE`.
