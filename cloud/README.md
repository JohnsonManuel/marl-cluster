# Backup QMIX campaign on a cloud VM

A standalone copy of cluster jobs 378 and 379, for use if the university cluster
becomes unavailable. Reads the **same config files** as the Slurm jobs, so the
two cannot drift apart.

## What to rent

**CPU, not GPU.** QMIX measured **213 steps/s on CPU against 161 on GPU**: the
StarCraft II engine is CPU-only and single-threaded per instance, and a 64-unit
GRU is far too small to amortise kernel launches. A GPU instance costs several
times more and runs slower.

| Per run | |
|---|---|
| Cores | ~2 (one SC2 instance, one torch thread at `OMP_NUM_THREADS=1`) |
| RAM | ~2.5 GB |

| Phase | Runs | Cores wanted | RAM | Time |
|---|---|---|---|---|
| `single` | 9 | **~16 (CCX43)** | ~36 GB | ~20 h |
| `hard` | 30 | ~48 | ~80 GB | ~20 h |
| `3m` | 15 | ~32 | ~40 GB | ~6 h |

Plus about 20 GB of disk for StarCraft II, the venv and results.

**Suggested instance:** Hetzner `CCX63` -- 48 **dedicated** vCPU, 192 GB. Must be
the `CCX` line: `CPX` and `CX` are shared vCPU and throttle under the sustained
100% load that 30 concurrent SC2 instances produce. Equivalents elsewhere are AWS
`c7i.16xlarge` or GCP `c3-highcpu-88`, both several times the price for the same
cores.

**Use on-demand, not spot or preemptible.** The runs have no checkpoint-resume
wiring: `save_model=True` writes checkpoints but nothing restarts from them, so a
preemption at hour 18 loses the run outright.

## Steps

```bash
# 1. on a fresh Ubuntu 24.04 VM
git clone https://github.com/JohnsonManuel/marl-cluster.git
cd marl-cluster
bash cloud/setup_vm.sh                 # 15-25 min, mostly the 4.7 GB SC2 download
```

`setup_vm.sh` ends with `imports ok` and the list of registered environments. If
it stops earlier, nothing has been launched and it is safe to rerun -- every step
is guarded by an existence check.

```bash
# 2. smoke test: 30k steps, one run, a couple of minutes
cd epymarl && SC2PATH=$PWD/../StarCraftII OMP_NUM_THREADS=1 \
  ../.venv/bin/python src/main.py --config=qmix --env-config=sc2 \
  with env_args.map_name=3m t_max=30000 test_nepisode=8 test_interval=100000 \
       log_interval=10000 use_cuda=False use_rnn=True standardise_rewards=False \
       seed=1 save_model=False \
       sm_active_selection=True sm_count_mode=per_agent sm_combine=minimum \
       sm_obs_slice=4:19 sm_select_beta=0.1 sm_hash_dim=16 \
       sm_beta_anneal_time=30000 sm_bonus_scaling=relative \
  2>&1 | grep -E "ENABLED|sm_bonus_max|q_taken_mean|Traceback"
cd ..
```

Wants the `ENABLED` line with **15** features `[4:19]`, a **non-zero**
`sm_bonus_max`, and no traceback. If `sm_bonus_max` is 0.0000 the mechanism is
inert and the campaign would be worthless -- stop and investigate.

```bash
# 3. the campaign, detached. Pick ONE of these.

# single seed, all three maps, 9 runs -- fits a 16-vCPU CCX43, ~20 h, ~EUR 9
nohup bash cloud/run_qmix_backup.sh single > logs/backup_single_driver.log 2>&1 &

# or the full five-seed campaign -- needs ~48 vCPU
nohup bash cloud/run_qmix_backup.sh hard   > logs/backup_hard_driver.log 2>&1 &
nohup bash cloud/run_qmix_backup.sh 3m     > logs/backup_3m_driver.log 2>&1 &
```

`single` is the backup sized for one CCX43: three maps, three arms, one seed. It
exists so a cluster failure does not leave the thesis with no QMIX results at
all. It is **not** a substitute for the five-seed campaign, which is what the
results chapter should report -- one seed carries no error bars, and SMAC seed
spread on these maps is wide enough that a single draw can reverse an ordering.

Override concurrency for a smaller box:

```bash
MAXPAR=16 nohup bash cloud/run_qmix_backup.sh hard > logs/backup_hard_driver.log 2>&1 &
```

## Monitoring

```bash
bash cloud/collect_backup.sh single
```

```bash
# progress and health
cd logs/qmix_backup_single && for f in *.log; do printf "%-28s %-22s nan=%-3s\n" \
  "${f%.log}" "$(grep -a -oE 't_env: *[0-9]+ / [0-9]+' $f | tail -1 | tr -d ' ')" \
  "$(grep -ac nan $f)"; done
```

```bash
free -g | sed -n '2,3p'; uptime
```

Swap must stay at 0. If it starts being used, reduce `MAXPAR` and restart the
phase.

## Getting the results back

```bash
# from your laptop
scp -r root@<vm-ip>:~/marl-cluster/logs/qmix_backup_single ~/Master_Thesis_John/experiments/
```

## Configuration, and why

Applied to **every** arm:

| Flag | Reason |
|---|---|
| `standardise_rewards=False` | PyMARL, behind the published QMIX figures, has no such option. SMAC rewards are strictly non-negative, so subtracting a running mean turns ordinary timesteps into artificial penalties. Measured on `3s_vs_5z` at 600k steps: ON gives 0.0000 enemies killed and 35-step episodes, OFF gives 0.4437 and 64.5. |
| `use_rnn=True` | EPyMARL's `qmix.yaml` ships `False`; PyMARL is always recurrent and SMAC is a Dec-POMDP. |
| `use_cuda=False` | 213 steps/s on CPU against 161 on GPU. |

Baselines receive **no** `sm_*` flags. Mechanism arms add
`sm_count_mode=per_agent`, `sm_combine=minimum`, `sm_select_beta=0.1`,
`sm_hash_dim=16`, `sm_bonus_scaling=relative`, annealed over the full budget.

**Retained deviation:** `obs_last_action` stays at EPyMARL's default `False`
against PyMARL's `True`. Identified but unvalidated, so documented rather than
changed.

## Check the baselines first

| Map | Published QMIX |
|---|---|
| `3m` | 97.9 +/- 3.6 (CMAE, dense) |
| `5m_vs_6m` | 70 (SMAC Table 2), 75.8 +/- 3.7 (MAPPO paper) |
| `3s_vs_5z` | 87 (SMAC Table 2), 98.4 +/- 2.4 (MAPPO paper) |

If the baseline arms land near these, the mechanism arms are interpretable. If
`3s_vs_5z` baselines sit at zero, something is wrong with the configuration and
the mechanism numbers mean nothing.

## Differences from the cluster version

Same code, same configs, same flags. Only the surrounding machinery differs:

- no Slurm; `run_qmix_backup.sh` does the concurrency with background jobs
- no Apptainer; torch is installed directly, CPU-only
- Python comes from the VM rather than the managed container, so Ubuntu 24.04
  (Python 3.12) is assumed -- earlier versions will fail dependency resolution
