#!/bin/bash
#SBATCH --job-name=iql-seeds
#SBATCH --partition=batch
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=60000M
#SBATCH --time=5-00:00:00
#SBATCH --output=/projects/users/%u/marl-cluster/logs/%x-%j.out
#SBATCH --error=/projects/users/%u/marl-cluster/logs/%x-%j.err
set -uo pipefail

# ==============================================================================
# IQL, five seeds on the two discriminating scenarios: 30 runs total.
#
#   2 maps (5m_vs_6m, 3s_vs_5z) x 3 arms x 5 seeds
#
# WHY IQL RATHER THAN A SECOND CTDE METHOD
#
# The task description asks for "a state-of-the-art reinforcement learning
# method" (singular) and names the comparison as coordinated shared-memory
# exploration "compared to independent active learning". IQL is literally that:
# no mixer, no centralised critic, so the shared memory is the only coordination
# present. It also reuses q_learner, the learner that works -- MAPPO's
# ppo_learner failed three campaigns, see EPyMARL issue #61.
#
# No mechanism code was needed. IQL uses epsilon_greedy and agent_output_type=q,
# the same paths QMIX uses. Verified locally 2026-11-26 across 6 runs of 1.5M
# steps: zero NaN, q_taken_mean bounded 0.77-1.62 with no drift, all completed.
#
# PUBLISHED COMPARATORS (SMAC Table 2, test win rate %)
#   5m_vs_6m   IQL 49   (QMIX 70)
#   3s_vs_5z   IQL 45   (QMIX 87)
# Check the baseline arms against 49 and 45 before reading the mechanism arms.
#
# WHY ONE JOB SPANNING BOTH NODES
#
# The QOS allows one job per user (MaxJobsPU=1), so 30 separate jobs would run
# strictly sequentially. Instead this is a single job holding both nodes with 15
# concurrent runs each. Each node has 24 CPUs and 62 GB: ~1.6 cores and ~2.5 GB
# per run. Each node takes one scenario, so contention is identical across arms
# and seeds within a map.
#
# NO GPU IS REQUESTED. These are small networks and every step returns to the
# CPU for the StarCraft engine regardless; skipping --gres leaves the GPUs free
# and schedules sooner.
#
# TIMING. Measured locally at 6 concurrent (2.67 cores/run): ~91 steps/s, so
# 1.476M steps in 4h30. At 1.6 cores/run expect somewhat less, putting 10.05M
# near 37-45 h. --time is the full 5-day partition limit because all 30 runs
# share one job, so a TIMEOUT would destroy the whole campaign, and asking for
# more wall time costs nothing.
#
# iql.yaml is left at its defaults: epsilon_anneal_time 200000 (QMIX uses
# 50000), lr 3e-4, hidden_dim 128, mixer None. Each algorithm should use its own
# published configuration rather than being matched to the other.
# ==============================================================================

project="/projects/users/${USER}/marl-cluster"
image="/datasets/containers/ml-workspace.sif"
epymarl="${project}/epymarl"
venv="${project}/.venv-cluster"
config="${project}/configs/iql_runs.txt"
logs="${project}/logs/iql_seeds_${SLURM_JOB_ID}"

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
config="${project}/configs/iql_runs.txt"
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
            --config=iql --env-config=sc2 \
            with "env_args.map_name=${MAP}" \
                 "t_max=${STEPS}" \
                 test_nepisode=32 \
                 "test_interval=${TEST_INTERVAL}" \
                 use_cuda=False \
                 use_rnn=True \
                 save_model=True \
                 save_model_interval=2000000 \
                 "local_results_path=${project}/results/iql_seeds/${tag}" \
                 "seed=${SEED}" \
                 "${MECH[@]}" > "${logs}/${tag}.log" 2>&1 &
    sleep 10   # stagger SC2 launches so they do not race for ports
done

wait
echo "[worker] node=$(hostname) finished its ${per_node} runs"
WORKER
chmod +x "${logs}/worker.sh"

echo "[run] 30 IQL runs, ${PER_NODE} per node across ${SLURM_NNODES} nodes"
echo "[run] logs: ${logs}"
grep -vE '^\s*(#|$)' "${config}" | nl | sed 's/^/[run]   /'

srun --ntasks=2 --ntasks-per-node=1 "${logs}/worker.sh" "${logs}" "${PER_NODE}"

echo "[run] all IQL seed runs finished"
