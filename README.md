# marl-cluster

MAPPO runs for the shared exploration memory, packaged for the TikiLab cluster.

Three scenarios (`3m`, `5m_vs_6m`, `3s_vs_5z`) times three arms (baseline, all
features, chosen features), submitted as one Slurm array job.

---

## Run it: five commands

Everything below is run **on krull**, after `ssh YOUR_USERNAME@krull`.

### 1. Get the project onto krull

```bash
cd "/projects/users/$USER"
git clone https://github.com/JohnsonManuel/marl-cluster.git
cd marl-cluster
mkdir -p logs
```

### 2. One-time setup (no GPU, about 20-40 minutes)

Clones EPyMARL at the pinned commit, copies the mechanism over it, builds a
venv, clones and installs SMAC, downloads StarCraft II, and installs the SMAC
map pack.

Note: SMAC is cloned and installed **editable** rather than with
`pip install git+...`. The latter installs the Python modules but silently drops
the `.SC2Map` files, because they are data rather than modules and are not
declared as package data -- which leaves SMAC unable to load any map. The job
now verifies that at least 20 maps and all three scenarios used here are present
before it reports success.

```bash
setup_id=$(sbatch --parsable "/projects/users/$USER/marl-cluster/setup/01_setup_env.slurm")
echo "setup job $setup_id"
squeue --job "$setup_id"
```

Wait for it to leave `squeue`, then confirm it succeeded:

```bash
sacct --jobs "$setup_id" --format=JobID,JobName,State,ExitCode,Elapsed
tail -20 "/projects/users/$USER/marl-cluster/logs/marl-setup-$setup_id.out"
```

### 3. Smoke test (1 GPU, a few minutes)

**Do not skip this.** It proves CUDA, StarCraft II, SMAC, EPyMARL and the
mechanism all work together before 9 long jobs are queued.

```bash
smoke_id=$(sbatch --parsable "/projects/users/$USER/marl-cluster/setup/02_smoke_test.slurm")
echo "smoke job $smoke_id"
squeue --job "$smoke_id"
```

When it finishes, the log must contain `cuda_available = True` and a line
beginning `Shared exploration memory ENABLED`:

```bash
grep -E "cuda_available|Shared exploration memory ENABLED|t_env" \
    "/projects/users/$USER/marl-cluster/logs/marl-smoke-$smoke_id.out"
```

### 4. Submit the 9 runs

```bash
array_id=$(sbatch --parsable "/projects/users/$USER/marl-cluster/slurm/mappo_array.slurm")
echo "array job $array_id"
squeue --job "$array_id"
```

### 5. Check progress and collect results

```bash
squeue --me
sacct --jobs "$array_id" --format=JobID,JobName,State,ExitCode,Elapsed,AllocTRES
bash "/projects/users/$USER/marl-cluster/scripts/collect_results.sh"
```

---

## What gets run

| Array task | Arm | Map | Hashed features |
|---|---|---|---|
| 1 | baseline | `3m` | mechanism off |
| 2 | all features | `3m` | whole observation (30) |
| 3 | chosen features | `3m` | enemy block `4:19` (15) |
| 4 | baseline | `5m_vs_6m` | mechanism off |
| 5 | all features | `5m_vs_6m` | whole observation (55) |
| 6 | chosen features | `5m_vs_6m` | enemy block `4:34` (30) |
| 7 | baseline | `3s_vs_5z` | mechanism off |
| 8 | all features | `3s_vs_5z` | whole observation (48) |
| 9 | chosen features | `3s_vs_5z` | enemy block `4:34` (30) |

Every arm within a scenario is identical except for the mechanism: same
algorithm, network, schedule, budget, seed and evaluation protocol. The baseline
receives no `sm_*` flags at all.

Common settings: `sm_count_mode=per_agent`, `sm_combine=minimum`,
`sm_select_beta=0.1`, `sm_hash_dim=16`, `sm_bonus_scaling=relative`, annealing
over the full run, 32 evaluation episodes every 20,000 steps, dense reward,
seed 1. `standardise_returns=True` is applied to **every** arm, baseline
included.

## Corrections after the 2026-11-26 runs (array 337)

Array 337 lost 5 of 9 runs, baselines included, and the 4 that completed scored
0.0--0.66 against published figures of 89--100. Two separate causes, both found
by reading the learner trajectories rather than guessing.

### Upstream bug: running statistics updated over unmasked batches

`ppo_learner.py` and `q_learner.py` called `rew_ms.update()` and
`ret_ms.update()` on the full batch, including padded timesteps. SMAC episodes
end at different times, so a large share of every batch is padding flagged by
`batch["filled"]`, and padded entries hold zeros or stale bootstrap values -- a
mass of near-identical numbers. That collapses the variance and biases the mean.
At a measured variance of 6.6e-08 an ordinary target is amplified to about 3900,
which destroys the network in one update and leaves NaN in the policy, where
`Categorical` raises `ValueError: ... to satisfy the constraint Simplex()`.

Every other use of the batch in those functions is masked -- the loss and both
diagnostics -- and only the statistics updates were not. Evidence: `q_taken_mean`
drifted monotonically 0.18 -> -15.3 on `5m_vs_6m` with `critic_grad_norm`
reaching 106, while `337_1` crashed with a completely healthy critic, which is
the one-bad-batch version of the same cause. Reproduced locally on CPU, so it is
not a GPU artefact. **Still unfixed in upstream `main`.**

Fixed by masking both updates in both learners. The patched files are vendored
under `mechanism/src/learners/` and copied over upstream by the setup job.

Note for the QMIX record: `standardise_rewards` defaults to `True`, so every
QMIX run before this fix carried the reward-statistics bias. It applied
identically to all arms, so within-set comparisons remain valid, but absolute
values shift.

### Statistics re-estimated every epoch

`train_critic_sequential` is called inside `for k in range(self.args.epochs)`,
so the statistics were re-estimated once per epoch rather than once per batch,
compounding the drift. Algorithm 1 of Yu et al. (2022) computes the normalised
reward-to-go once per rollout, before the update loop. Fixed with an
`update_stats` flag set only on the first epoch.

This also matters for the hyperparameters below: at the paper's recommended
10--15 epochs, per-epoch updates would have compounded the drift 10--15x per
batch, so adopting their settings without this fix would have made things worse.

### Hyperparameters now follow Table 17

| Map | epochs | clip | lr |
|---|---|---|---|
| `3m` | 15 | 0.2 | 5e-4 |
| `5m_vs_6m` | 10 | 0.05 | 5e-4 |
| `3s_vs_5z` | 15 | 0.05 | 5e-4 |

EPyMARL defaults to epochs 4 and clip 0.2 everywhere, which is below the paper's
own Suggestion 3 (10--15 epochs) and four times their trust region on both hard
maps. Suggestion 4 is explicit that the clipping ratio should stay under 0.2.

### Deviations knowingly retained

Documented rather than changed, because changing them would mean the thesis is
no longer running EPyMARL's MAPPO:

- **n-step returns instead of GAE.** `ppo_learner` uses `nstep_returns` with
  `q_nstep: 5`; the paper uses GAE.
- **Advantages recomputed every epoch.** PPO requires advantages fixed with
  respect to the behaviour policy during the epoch loop; EPyMARL recomputes them
  from a freshly updated critic.
- **No frame stacking.** Table 17 uses an MLP with 4 stacked frames on
  `3s_vs_5z`; EPyMARL has no equivalent.

## Corrections after the 2026-11-19 runs

The first full set (array 321) was invalid. Both faults are recorded here so the
configuration is not silently reverted.

**MAPPO diverged.** `standardise_returns` defaults to `False` in EPyMARL, so
value normalisation was off. The critic grew across seven orders of magnitude
(`critic_loss` 4.3 to 7.8e7, final `q_taken_mean` -45,574 where SMAC scales the
maximum return to about 20), and every arm including the untouched baselines
scored 0.0 on both hard scenarios. The `3m` runs never stabilised at any point,
oscillating between 0.00 and 0.91 for the whole 10M steps. Value normalisation
is one of the five implementation factors MAPPO's own paper identifies as
critical. Fixed by `standardise_returns=True` on every arm.

**The mechanism was inert.** With an absolute `beta`, the bonus decayed to about
0.004% of the value scale once counts reached the hundreds, and `beta=0.1` meant
a 9x different perturbation per scenario because `q_taken_mean` ranged from 0.87
to 8.05. `sm_redundancy_ratio` was identical across arms (0.7673 against
0.7714), so the diagnostic built to measure the thesis's own claim showed no
effect. Fixed by `sm_bonus_scaling=relative`, which measures the bonus against
the spread of whatever the action selector adds it to and rescales novelty
across the available actions. Measured after the change: the bonus is about 5%
of the value spread and grows with it, rather than vanishing.

## QMIX against the published PyMARL configuration (current)

Two jobs, 45 runs, five seeds, three maps. **This supersedes the earlier
`qmix_seeds` campaign (job 376).**

```bash
sbatch slurm/qmix_published_hard.slurm   # 30 runs, 5m_vs_6m + 3s_vs_5z, ~20 h
# wait for it (QOS allows one job per user), then
sbatch slurm/qmix_published_3m.slurm     # 15 runs, 3m, ~8 h

bash scripts/collect_qmix_published_hard.sh
bash scripts/collect_qmix_published_3m.sh
```

### Why

Job 376 ran with `standardise_rewards=True` and all 15 `3s_vs_5z` runs scored
**0.0000** across 200 evaluation points: zero wins, zero enemies killed, all
allies dead within 33 steps.

Original PyMARL -- the implementation behind the SMAC paper's QMIX figures --
applies **no reward standardisation**. Rewards enter the Q-learning target
unmodified and the episode mask is used only to exclude padded transitions from
the loss. EPyMARL added the option and enables it by default. Since SMAC rewards
are strictly non-negative, subtracting a running mean turns ordinary timesteps
into artificial penalties and the agent learns to die quickly.

Validated in job 377 on `3s_vs_5z` at 600k steps:

| | `dead_enemies_mean` | `ep_length_mean` |
|---|---|---|
| `standardise_rewards=True` | 0.0000 | 35.0 |
| `standardise_rewards=False` | **0.4437** | **64.5** |

The `False` arm matches the trajectory of the 2026-11-24 run that reached 0.9450
on this map (0.42 enemies, 56.7 steps at 450k).

### Configuration

`use_rnn=True` and `standardise_rewards=False` on **every** arm, both validated.
All other hyperparameters already match PyMARL: lr 5e-4, batch 32, buffer 5000,
target update 200, epsilon anneal 50k, hidden 64, mixing embed 32, RMSProp
0.99/1e-5, grad clip 10, gamma 0.99, `double_q`, `obs_agent_id`.

**Retained deviation:** `obs_last_action` stays at EPyMARL's default `False`
against PyMARL's `True`. Unvalidated, and the present configuration is
demonstrated to work, so it is documented rather than changed.

### Comparators

| Map | Published QMIX |
|---|---|
| `3m` | 97.9 +/- 3.6 (CMAE, dense) |
| `5m_vs_6m` | 70 (SMAC Table 2), 75.8 +/- 3.7 (MAPPO paper) |
| `3s_vs_5z` | 87 (SMAC Table 2), 98.4 +/- 2.4 (MAPPO paper) |

Read the baseline arms against these before the mechanism arms.

## QMIX seed runs (superseded, job 376)

`slurm/qmix_seeds.slurm` runs the comparison that turns the single-seed result of
2026-11-24 into a defensible one: **5 seeds x 3 arms x 2 scenarios = 30 runs.**

```bash
sbatch slurm/qmix_seeds.slurm
bash scripts/collect_qmix_seeds.sh      # mean and std across seeds
```

`3m` is excluded. Every arm is at the ceiling there (0.9944 / 0.9919 / 0.9981 on
seed 1), so seeds add nothing.

**All five seeds are run fresh** rather than reusing the local seed-1 set. Those
predate the `q_learner` fix for the unmasked `rew_ms` update, so mixing them with
post-fix seeds would compare across two code versions.

### Why one job across both nodes

The QOS permits one job per user, so 30 separate jobs would run strictly
sequentially -- more than ten days. This is a single job holding both nodes with
15 concurrent runs each: 24 CPUs and 62 GB per node gives ~1.6 cores and ~2.5 GB
per run, matching what ran comfortably locally (9 runs on 16 cores, 23 GB peak).
Each node takes one scenario, so contention is identical across arms and seeds
within a map.

No GPU is requested: QMIX measured 213 steps/s on CPU against 161 on GPU, every
step returns to the CPU for the StarCraft engine regardless, and skipping
`--gres` leaves the GPUs free and schedules sooner.

Expect 24-30 h. `--time` is 2 days against a 5-day partition limit.

## IQL seed runs

`slurm/iql_seeds.slurm` runs the same comparison with IQL: **5 seeds x 3 arms x
2 scenarios = 30 runs.**

```bash
sbatch slurm/iql_seeds.slurm
bash scripts/collect_iql_seeds.sh
```

### Why IQL as the second algorithm

The task description asks for "a state-of-the-art reinforcement learning method"
(singular) and names the comparison as coordinated shared-memory exploration
"compared to **independent active learning**". IQL is literally that: no mixer,
no centralised critic, so the shared memory is the only coordination present.
That is a cleaner test of the thesis claim than a second CTDE method.

It also reuses `q_learner`, the learner that works. MAPPO's `ppo_learner`
failed three campaigns; see [EPyMARL issue #61](https://github.com/uoe-agents/epymarl/issues/61),
open and unresolved since January 2024.

**No mechanism code was needed.** IQL uses `epsilon_greedy` and
`agent_output_type=q`, the same paths as QMIX. Verified locally on 2026-11-26
across 6 runs of 1.5M steps: zero NaN, `q_taken_mean` bounded 0.77--1.62 with no
drift, all six completed.

### Comparators and configuration

Published IQL figures, SMAC Table 2 (test win rate %):

| Scenario | IQL | QMIX |
|---|---|---|
| `5m_vs_6m` | **49** | 70 |
| `3s_vs_5z` | **45** | 87 |

Check the baseline arms against 49 and 45 before reading the mechanism arms.

`iql.yaml` is left at its defaults: `epsilon_anneal_time` 200000 (QMIX uses
50000), `lr` 3e-4, `hidden_dim` 128, `mixer` None, `use_rnn` True. Each
algorithm should use its own published configuration rather than being matched
to the other -- but note IQL therefore explores via epsilon four times longer
than QMIX, which matters when comparing how much the mechanism adds.

Measured locally at 6 concurrent: ~91 steps/s, 1.476M steps in 4h30. At the
cluster's 1.6 cores per run expect 10.05M near 37--45 h. `--time` is the full
5-day partition limit, since all 30 runs share one job.

## Monitoring from outside the university network

krull has a private university IP and cannot be reached from home, so logs
cannot be pulled while a multi-day array runs. [Trackio](https://huggingface.co/docs/trackio/index)
pushes metrics out to a Hugging Face Space instead, readable from anywhere
including a phone. Compute nodes do have outbound internet -- the setup job
itself downloads StarCraft II and installs from PyPI.

Trackio is API-compatible with `wandb.init/log/finish` but logs to your own HF
Space, so it needs a **Hugging Face** token, not a wandb account. It is free,
including the hosting.

Create the credentials file once, on the cluster:

```bash
cat > /projects/users/$USER/marl-cluster/.hf_env <<'EOF'
export HF_TOKEN=<write-scoped token from huggingface.co/settings/tokens>
export TRACKIO_SPACE_ID=<your-hf-username>/marl-shared-memory
export TRACKIO_PROJECT=marl-shared-memory
EOF
chmod 600 /projects/users/$USER/marl-cluster/.hf_env
```

The token must have **write** permission, since Trackio creates the Space on the
first run. `.hf_env` is gitignored -- **never commit it, this repository is
public.**

With the file present, every array task streams `test_battle_won_mean`,
`critic_loss`, `q_taken_mean`, `sm_bonus_max` and the rest to the Space, with
runs grouped by algorithm, scenario and config hash. Without it the runs proceed
exactly as before, just unmonitored, so the file is optional.

Trackio is enabled at submission time; a run already in the queue cannot be
retrofitted.

### How it is wired

`src/utils/logging.py` gains a `setup_trackio` method. It cannot reuse
`setup_wandb`, because Trackio's `init()` accepts neither `entity` nor `mode`.
The per-timestep batching in `log_stat` is shared rather than duplicated, so
`use_wandb` doubles as the "stream to a tracker" flag.

Verified against Trackio 0.45.1 on Python 3.12: `Run.log(metrics, step=)` matches
EPyMARL's call exactly, and `run.id` exists for the console line. Trackio needs
Python >= 3.10; the managed container is 3.12, while the local conda env is 3.8
and cannot run it.

## Two budgets## Two budgets

| Config | Steps | Rationale |
|---|---|---|
| `configs/mappo_runs.txt` | 10.05M | the budget the MAPPO paper reports its own SMAC figures at (100.0 on `3m`, 89.1 on `5m_vs_6m`, 100.0 on `3s_vs_5z`) |
| `configs/mappo_runs_40m.txt` | 40.05M | EPyMARL's own protocol: "in SMAC and RWARE, we train on-policy and off-policy algorithms for 40 and four million timesteps, respectively" |

Select the set at submission time:

```bash
sbatch slurm/mappo_array.slurm                                               # 10.05M
sbatch --export=ALL,RUNS_CONFIG=configs/mappo_runs_40m.txt slurm/mappo_array.slurm   # 40.05M
```

Run the 10.05M set first. It is the one with published figures to check the
baseline against, and at roughly 2.5 h per task it reports back in about a day,
whereas the 40.05M set is around 9 h per task.

### Remaining deviations from the MAPPO paper

`standardise_returns=True` supplies value normalisation, the factor their paper
weights most heavily and the one EPyMARL disables. Two of their other five
factors still differ: EPyMARL uses 4 training epochs where the paper suggests 15
for easy and 5 for hard scenarios, and it clips gradients (`grad_norm_clip: 10`)
but does not clip the value loss itself. These are left alone deliberately, so
that one change is being tested rather than four at once.

## The training budget (historical note)

The configuration uses **10,050,000 steps**, matching the MAPPO paper's "at most
10M training timesteps", at which it reports 100.0 on `3m`, 89.1 on `5m_vs_6m`
and 100.0 on `3s_vs_5z`.

EPyMARL's own protocol is stricter: it trains **on-policy** algorithms for
**40M** steps against **4M** for off-policy ones, stating that on-policy methods
need ten times the samples for a fair comparison. Earlier local runs gave MAPPO
only 1-2M, which is why they produced zeros on `5m_vs_6m`.

For the full 40M protocol, edit `configs/mappo_runs.txt` (change `10050000` to
`40050000`) and raise `--time` in `slurm/mappo_array.slurm` above `24:00:00`.

## Changing what runs

Add or remove lines in `configs/mappo_runs.txt`, then set `--array` in
`slurm/mappo_array.slurm` to match the number of non-comment lines. Adding a
second seed means duplicating the nine lines with a different final column and
setting `--array=1-18`.

## Layout

```
configs/mappo_runs.txt        one line per run
slurm/mappo_array.slurm       the array job
setup/01_setup_env.slurm      one-time: EPyMARL + mechanism + SMAC + SC2
setup/02_smoke_test.slurm     short GPU run that verifies the whole chain
scripts/collect_results.sh    summarise finished runs
mechanism/                    our modified EPyMARL files (copied over upstream)
```

`epymarl/`, `smac/`, `.venv-cluster/`, `StarCraftII/`, `logs/` and `results/` are
created on the cluster and are deliberately not tracked.

## The mechanism

Seven files on top of upstream EPyMARL at commit
`cbc38c09588064eab978501d0f12c2cf58fa7fc2`:

| File | Role |
|---|---|
| `src/components/shared_memory.py` | **new** - the memory, SimHash, per-agent tables, redundancy |
| `src/controllers/basic_controller.py` | reads the counts at action selection, writes the chosen action, applies the anneal |
| `src/components/action_selectors.py` | applies the bonus to Q-values (QMIX) or logits (MAPPO) |
| `src/config/default.yaml` | the `sm_*` flags, all defaulting to off |
| `src/run.py` | creates the memory and injects it into the runner and controller |
| `src/runners/episode_runner.py` | diagnostics on the QMIX path |
| `src/runners/parallel_runner.py` | diagnostics on the MAPPO path |

## Known risk

The managed container `/datasets/containers/ml-workspace.sif` provides torch and
CUDA but **not** StarCraft II, so the setup job installs the game under
`/projects/users/$USER/marl-cluster/StarCraftII` and installs SMAC into a venv
that inherits the container's torch.

If the setup or smoke job fails on a missing system library that StarCraft II
needs, that cannot be fixed from inside the project and the cluster
administrators should be asked for a project-specific Apptainer image. The smoke
test exists to surface this in minutes rather than after a day of queued jobs.
