#!/bin/bash
#SBATCH --job-name=qmix-pub-hard
#SBATCH --partition=batch
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=60000M
#SBATCH --time=4-00:00:00
#SBATCH --output=/projects/users/%u/marl-cluster/logs/%x-%j.out
#SBATCH --error=/projects/users/%u/marl-cluster/logs/%x-%j.err
set -uo pipefail

# ==============================================================================
# QMIX against the PUBLISHED PyMARL configuration: 30 QMIX runs, hard maps, 5 seeds
#
# standardise_rewards=False is applied to EVERY arm. Original PyMARL, the
# implementation behind the SMAC paper's QMIX figures, applies no reward
# standardisation; EPyMARL added it and enables it by default. SMAC rewards are
# strictly non-negative, so subtracting a running mean turns ordinary timesteps
# into artificial penalties and the agent learns to die quickly.
#
# Validated in job 377 on 3s_vs_5z at 600k steps:
#     standardise_rewards=True  -> 0.0000 enemies killed, 35.0 step episodes
#     standardise_rewards=False -> 0.4437 enemies killed, 64.5 step episodes
# The False arm matches the trajectory of the 2026-11-24 run that reached 0.9450.
#
# Job 376, which used standardise_rewards=True, scored 0.0000 on all 15
# 3s_vs_5z runs and is superseded by this campaign.
#
# use_rnn=True likewise corrects an EPyMARL deviation (qmix.yaml ships False,
# PyMARL is always recurrent, SMAC is a Dec-POMDP).
#
# RETAINED DEVIATION: obs_last_action stays at EPyMARL's default False against
# PyMARL's True. Unvalidated, and the present configuration is demonstrated to
# work, so it is documented rather than changed.
#
# One job spans both nodes because the QOS allows one job per user; separate
# jobs would run strictly sequentially. Each node takes one scenario where
# possible, so contention is equal across arms and seeds within a map.
# No GPU: these are small networks and every step returns to the CPU for the
# StarCraft engine regardless.
# ================================================================================

project="/projects/users/${USER}/marl-cluster"
image="/datasets/containers/ml-workspace.sif"
epymarl="${project}/epymarl"
venv="${project}/.venv-cluster"
config="${project}/configs/qmix_published_hard.txt"
logs="${project}/logs/qmix_published_hard_${SLURM_JOB_ID}"

export SC2PATH="${project}/StarCraftII"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "${logs}"

PER_NODE=15

# --- the per-node worker -------------------------------------------------------
# Written to a file so srun can run it on each node.
cat > "${logs}/worker.sh" <<'WORKER'
#!/bin/bash
set -uo pipefail
project="/projects/users/${USER}/marl-cluster"
image="/datasets/containers/ml-workspace.sif"
epymarl="${project}/epymarl"
venv="${project}/.venv-cluster"
config="${project}/configs/qmix_published_hard.txt"
logs="$1"
per_node="$2"

export SC2PATH="${project}/StarCraftII"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

offset=$(( SLURM_PROCID * per_node ))
echo "[worker] node=$(hostname) procid=${SLURM_PROCID} handling runs $((offset+1))..$((offset+per_node))"

cd "${epymarl}" || exit 1

for i in $(seq 1 "${per_node}"); do
    idx=$(( offset + i ))
    line="$(grep -vE '^\s*(#|$)' "${config}" | sed -n "${idx}p")"
    [ -z "${line}" ] && continue
    read -r ARM MAP OBS_SLICE STEPS SEED TEST_INTERVAL <<< "${line}"
    tag="${MAP}_${ARM}_s${SEED}"

    MECH=()
    if [ "${ARM}" != "baseline" ]; then
        MECH=(sm_active_selection=True sm_count_mode=per_agent sm_combine=minimum
              "sm_obs_slice=${OBS_SLICE}" sm_select_beta=0.1 sm_hash_dim=16
              "sm_beta_anneal_time=${STEPS}" sm_bonus_scaling=relative)
    fi

    echo "[worker] launching ${tag}"
    apptainer exec \
        --env SC2PATH="${SC2PATH}" \
        --env OMP_NUM_THREADS=1 \
        --env MKL_NUM_THREADS=1 \
        --bind /projects:/projects,/datasets:/datasets,/scratch:/scratch \
        "${image}" \
        "${venv}/bin/python" "${epymarl}/src/main.py" \
            --config=qmix --env-config=sc2 \
            with "env_args.map_name=${MAP}" \
                 "t_max=${STEPS}" \
                 test_nepisode=32 \
                 "test_interval=${TEST_INTERVAL}" \
                 use_cuda=False \
                 use_rnn=True \
                 standardise_rewards=False \
                 save_model=True \
                 save_model_interval=2000000 \
                 "local_results_path=${project}/results/qmix_published_hard/${tag}" \
                 "seed=${SEED}" \
                 "${MECH[@]}" > "${logs}/${tag}.log" 2>&1 &
    sleep 10   # stagger SC2 launches so they do not race for ports
done

wait
echo "[worker] node=$(hostname) finished its ${per_node} runs"
WORKER
chmod +x "${logs}/worker.sh"

echo "[run] 30 QMIX runs, hard maps, 5 seeds, ${PER_NODE} per node across ${SLURM_NNODES} nodes"
echo "[run] logs: ${logs}"
grep -vE '^\s*(#|$)' "${config}" | nl | sed 's/^/[run]   /'

srun --ntasks=2 --ntasks-per-node=1 "${logs}/worker.sh" "${logs}" "${PER_NODE}"

echo "[run] 30 QMIX runs, hard maps, 5 seeds finished"
