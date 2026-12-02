#!/bin/bash
#SBATCH --job-name=qmix-pymarl
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=30000M
#SBATCH --time=03:00:00
#SBATCH --output=/projects/users/%u/marl-cluster/logs/%x-%j.out
#SBATCH --error=/projects/users/%u/marl-cluster/logs/%x-%j.err
set -uo pipefail

# ==============================================================================
# Does matching the published PyMARL configuration rescue 3s_vs_5z?  ~1-1.5 h.
#
# EPyMARL's QMIX deviates from PyMARL -- the implementation behind the SMAC
# paper's figures (QMIX 87 on 3s_vs_5z, 70 on 5m_vs_6m) -- in exactly three
# respects. Every other hyperparameter is identical: lr 5e-4, batch 32,
# buffer 5000, target update 200, epsilon anneal 50k, hidden 64, mixing embed 32,
# RMSProp alpha 0.99 / eps 1e-5, grad clip 10, gamma 0.99, double_q, obs_agent_id.
#
#   use_rnn               EPyMARL: False. PyMARL is always recurrent. SMAC is a
#                         Dec-POMDP. (Already corrected in earlier runs.)
#
#   standardise_rewards   EPyMARL: True. PyMARL has no such key -- rewards enter
#                         the Q-target unmodified and the mask is used only to
#                         exclude padding from the loss. SMAC already scales
#                         rewards so the maximum return is ~20, so this is a
#                         transformation the published results never applied.
#
#   obs_last_action       EPyMARL qmix.yaml: False. PyMARL default: True. Each
#                         agent is fed its own previous action, which matters for
#                         a recurrent policy under partial observability.
#
# THREE ARMS, matched step counts, run concurrently so the comparison is direct:
#
#   control    as job 376 ran (standardise_rewards=True, obs_last_action=False)
#   fix2       standardise_rewards=False
#   fix3       standardise_rewards=False AND obs_last_action=True   <- published
#
# All are PURE BASELINE, no mechanism, so nothing is confounded.
#
# NOTE obs_last_action affects the agent NETWORK INPUT, not ep_batch["obs"], and
# the mechanism hashes ep_batch["obs"]. The verified slice indices (4:34 here)
# are therefore unaffected.
#
# READ IT ON dead_enemies_mean, NOT win rate:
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
logs="${project}/logs/pymarlmatch_${SLURM_JOB_ID}"

export SC2PATH="${project}/StarCraftII"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "${logs}"
cd "${epymarl}" || exit 1

STEPS=600000

#        name      standardise_rewards  obs_last_action
ARMS=("control True False" "fix2 False False" "fix3 False True")

for a in "${ARMS[@]}"; do
    read -r name srew ola <<< "${a}"
    echo "[check] ${name}: standardise_rewards=${srew} obs_last_action=${ola}"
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
                 "obs_last_action=${ola}" \
                 seed=1 \
                 save_model=False > "${logs}/${name}.log" 2>&1 &
    sleep 10
done

wait

echo
echo "================================== RESULT =================================="
printf "%-9s %-8s %-8s %-14s %-12s %-12s %s\n" ARM srew ola dead_enemies ep_length q_taken win
for name in control fix2 fix3; do
    f="${logs}/${name}.log"
    case "$name" in
      control) srew=True;  ola=False ;;
      fix2)    srew=False; ola=False ;;
      fix3)    srew=False; ola=True  ;;
    esac
    printf "%-9s %-8s %-8s %-14s %-12s %-12s %s\n" "${name}" "${srew}" "${ola}" \
      "$(grep -oE 'dead_enemies_mean: *[0-9.]+' "$f" | grep -oE '[0-9.]+$' | tail -1)" \
      "$(grep -oE 'ep_length_mean: *[0-9.]+'    "$f" | grep -oE '[0-9.]+$' | tail -1)" \
      "$(grep -oE 'q_taken_mean: *[0-9.e+-]+'   "$f" | grep -oE '[0-9.e+-]+$' | tail -1)" \
      "$(grep -oE 'test_battle_won_mean: *[0-9.]+' "$f" | grep -oE '[0-9.]+$' | tail -1)"
done
echo
echo "GO with whichever arm kills enemies and has q_taken_mean order 1-10."
echo "If fix3 >= fix2, use all three flags (fully matches published PyMARL)."
echo "If both sit at 0.00 like the control, STOP -- the cause is elsewhere."
echo "logs: ${logs}"
