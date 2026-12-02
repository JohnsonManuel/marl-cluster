#!/bin/bash
# ==============================================================================
# Backup QMIX campaign on a bare cloud VM. Mirrors cluster jobs 378 and 379.
#
#   bash cloud/run_qmix_backup.sh single  9 runs: all three maps, 3 arms, ONE
#                                         seed. Sized for a 16-vCPU CCX43. ~20 h
#   bash cloud/run_qmix_backup.sh hard    30 runs: 5m_vs_6m + 3s_vs_5z, 3 arms,
#                                         5 seeds, 10.05M steps.   ~20 h
#   bash cloud/run_qmix_backup.sh 3m      15 runs: 3m, 3 arms, 5 seeds,
#                                         4.05M steps.             ~6 h
#
# Reads the same configs as the Slurm jobs, so the two cannot drift apart:
#   configs/qmix_published_hard.txt
#   configs/qmix_published_3m.txt
#
# CONFIGURATION, validated before this campaign:
#   standardise_rewards=False   PyMARL, behind the published QMIX figures, has no
#                               such option. SMAC rewards are strictly
#                               non-negative, so subtracting a running mean turns
#                               ordinary timesteps into artificial penalties and
#                               the agent learns to die quickly. Measured on
#                               3s_vs_5z at 600k steps: with it ON, 0.0000
#                               enemies killed and 35-step episodes; OFF, 0.4437
#                               and 64.5.
#   use_rnn=True                EPyMARL's qmix.yaml ships False; PyMARL is always
#                               recurrent and SMAC is a Dec-POMDP.
#   use_cuda=False              213 steps/s on CPU against 161 on GPU.
#
# SIZING. Each run needs about 2 cores and 2.5 GB. MAXPAR defaults to 30, which
# suits a 48-vCPU box (~1.6 cores per run, the same density as the cluster, where
# the identical 30-run campaign took 19h55m). Override for other machines:
#
#   MAXPAR=16 bash cloud/run_qmix_backup.sh hard
#
# Detaches itself, so it survives logout. Writes to logs/ and results/ under the
# repository root.
# ==============================================================================
set -uo pipefail

PHASE="${1:-}"
case "${PHASE}" in
  single) CONFIG="configs/qmix_single_seed.txt";   DEFPAR=9  ;;
  hard)   CONFIG="configs/qmix_published_hard.txt"; DEFPAR=30 ;;
  3m)     CONFIG="configs/qmix_published_3m.txt";   DEFPAR=15 ;;
  *)      echo "usage: $0 {single|hard|3m}" >&2; exit 2 ;;
esac

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EPYMARL="${PROJECT}/epymarl"
PY="${PROJECT}/.venv/bin/python"
LOGS="${PROJECT}/logs/qmix_backup_${PHASE}"
MAXPAR="${MAXPAR:-${DEFPAR}}"

export SC2PATH="${PROJECT}/StarCraftII"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

[ -x "${PY}" ] || { echo "[error] venv missing -- run cloud/setup_vm.sh first" >&2; exit 1; }
[ -d "${SC2PATH}/Versions" ] || { echo "[error] StarCraft II missing at ${SC2PATH}" >&2; exit 1; }

mkdir -p "${LOGS}"
cd "${EPYMARL}" || exit 1

N=$(grep -cvE '^\s*(#|$)' "${PROJECT}/${CONFIG}")
echo "[backup] phase=${PHASE}  runs=${N}  concurrent=${MAXPAR}  cores=$(nproc)  $(date)"

i=0
while read -r ARM MAP OBS_SLICE STEPS SEED TEST_INTERVAL; do
    i=$((i+1))
    tag="${MAP}_${ARM}_s${SEED}"

    MECH=()
    if [ "${ARM}" != "baseline" ]; then
        MECH=(sm_active_selection=True sm_count_mode=per_agent sm_combine=minimum
              "sm_obs_slice=${OBS_SLICE}" sm_select_beta=0.1 sm_hash_dim=16
              "sm_beta_anneal_time=${STEPS}" sm_bonus_scaling=relative)
    fi

    while [ "$(jobs -rp | wc -l)" -ge "${MAXPAR}" ]; do sleep 30; done
    echo "[launch] ${i}/${N} ${tag}  steps=${STEPS} slice=${OBS_SLICE}"
    nohup "${PY}" src/main.py --config=qmix --env-config=sc2 \
        with "env_args.map_name=${MAP}" \
             "t_max=${STEPS}" \
             test_nepisode=32 \
             "test_interval=${TEST_INTERVAL}" \
             use_cuda=False \
             use_rnn=True \
             standardise_rewards=False \
             save_model=True \
             save_model_interval=2000000 \
             "local_results_path=${PROJECT}/results/qmix_backup_${PHASE}/${tag}" \
             "seed=${SEED}" \
             "${MECH[@]}" > "${LOGS}/${tag}.log" 2>&1 &
    sleep 8   # stagger SC2 launches so they do not race for ports
done < <(grep -vE '^\s*(#|$)' "${PROJECT}/${CONFIG}")

wait
echo "[backup] phase=${PHASE} finished  $(date)"
