#!/bin/bash
#SBATCH --job-name=qmix-rawrew
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24000M
#SBATCH --time=03:00:00
#SBATCH --output=/projects/users/%u/marl-cluster/logs/%x-%j.out
#SBATCH --error=/projects/users/%u/marl-cluster/logs/%x-%j.err
set -uo pipefail

# ==============================================================================
# Does standardise_rewards=False rescue 3s_vs_5z?  ~1-1.5 h.
#
# WHY
#
# All 15 3s_vs_5z runs in job 376 scored 0.0000 across 200 evaluation points --
# zero wins, zero enemies killed, all three allies dead in 33 steps. The only
# code change from the 2026-11-24 set, which reached 0.9450, was masking the
# rew_ms update.
#
# Mechanism: 3s_vs_5z episodes are short relative to the buffer, so the unmasked
# statistics were dominated by padding zeros -- mean near 0, tiny std -- which
# AMPLIFIED rewards and gave QMIX a strong signal. Masking standardises them
# correctly to unit variance, and the signal is then too weak to crack the map.
#
# SMAC already scales rewards so the maximum return is about 20
# (reward_scale=True, reward_scale_rate=20), and original PyMARL -- the published
# QMIX -- does not standardise rewards at all. EPyMARL added it. So
# standardise_rewards=False is both the published configuration and the fix.
#
# This runs the candidate AND the known-failing control at matched step counts,
# so the comparison is direct rather than against a different campaign.
#
# READ IT ON dead_enemies_mean, NOT win rate. The failure signature is
# unmistakable well before any wins appear:
#
#                      job 376 (failing)   2026-11-24 (working)
#   dead_enemies_mean        0.00                 4.85
#   ep_length_mean             33                  121-144
#   q_taken_mean             0.27                 7.96
# ==============================================================================

project="/projects/users/${USER}/marl-cluster"
image="/datasets/containers/ml-workspace.sif"
epymarl="${project}/epymarl"
venv="${project}/.venv-cluster"
logs="${project}/logs/rawrew_${SLURM_JOB_ID}"

export SC2PATH="${project}/StarCraftII"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "${logs}"
cd "${epymarl}" || exit 1

STEPS=600000

for cfg in "candidate False" "control True"; do
    read -r name srew <<< "${cfg}"
    echo "[check] launching ${name}: standardise_rewards=${srew}"
    apptainer exec \
        --env SC2PATH="${SC2PATH}" \
        --env OMP_NUM_THREADS=1 \
        --env MKL_NUM_THREADS=1 \
        --bind /projects:/projects,/datasets:/datasets,/scratch:/scratch \
        "${image}" \
        "${venv}/bin/python" "${epymarl}/src/main.py" \
            --config=qmix --env-config=sc2 \
            with env_args.map_name=3s_vs_5z \
                 "t_max=${STEPS}" \
                 test_nepisode=32 \
                 test_interval=50000 \
                 log_interval=50000 \
                 runner_log_interval=50000 \
                 learner_log_interval=50000 \
                 use_cuda=False \
                 use_rnn=True \
                 "standardise_rewards=${srew}" \
                 seed=1 \
                 save_model=False > "${logs}/${name}.log" 2>&1 &
    sleep 10
done

wait

echo
echo "================================ RESULT ================================"
printf "%-12s %-20s %-18s %-16s %s\n" CONFIG dead_enemies ep_length q_taken win
for name in candidate control; do
    f="${logs}/${name}.log"
    printf "%-12s %-20s %-18s %-16s %s\n" "${name}" \
      "$(grep -oE 'dead_enemies_mean: *[0-9.]+' "$f" | grep -oE '[0-9.]+$' | tail -1)" \
      "$(grep -oE 'ep_length_mean: *[0-9.]+'    "$f" | grep -oE '[0-9.]+$' | tail -1)" \
      "$(grep -oE 'q_taken_mean: *[0-9.e+-]+'   "$f" | grep -oE '[0-9.e+-]+$' | tail -1)" \
      "$(grep -oE 'test_battle_won_mean: *[0-9.]+' "$f" | grep -oE '[0-9.]+$' | tail -1)"
done
echo
echo "GO    if candidate has dead_enemies_mean > 0 and q_taken_mean order 1-10"
echo "STOP  if candidate still shows dead_enemies_mean 0.00 like the control"
echo "logs: ${logs}"
