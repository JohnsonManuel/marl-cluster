#!/bin/bash
# ==============================================================================
# One-shot setup for a BARE Linux VM (no Slurm, no Apptainer).
#
# Backup copy of the QMIX campaign, in case the university cluster becomes
# unavailable. Mirrors setup/01_setup_env.slurm with the scheduler and container
# layers stripped out, and installs torch directly instead of inheriting it from
# the managed image.
#
# TESTED ASSUMPTION: Ubuntu 24.04 with Python 3.12, matching the cluster's
# container. Earlier Pythons will fail -- EPyMARL's requirements resolve against
# 3.12 there.
#
# Usage, as root or with sudo, on a fresh VM:
#   git clone https://github.com/JohnsonManuel/marl-cluster.git
#   cd marl-cluster && bash cloud/setup_vm.sh
#
# Takes roughly 15-25 minutes, most of it the 4.7 GB StarCraft II download.
# ==============================================================================
set -euo pipefail

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EPYMARL="${PROJECT}/epymarl"
VENV="${PROJECT}/.venv"
SC2DIR="${PROJECT}/StarCraftII"
SMAC_SRC="${PROJECT}/smac"
EPYMARL_COMMIT="cbc38c09588064eab978501d0f12c2cf58fa7fc2"

echo "[setup] project root: ${PROJECT}"
echo "[setup] python: $(python3 -V)"

# --- 0. system packages -------------------------------------------------------
if command -v apt-get >/dev/null 2>&1; then
    echo "[setup] installing system packages"
    export DEBIAN_FRONTEND=noninteractive
    sudo apt-get update -qq
    sudo apt-get install -y -qq git unzip wget python3-venv python3-dev build-essential
fi

# --- 1. upstream EPyMARL, pinned ----------------------------------------------
if [ ! -d "${EPYMARL}/.git" ]; then
    echo "[setup] cloning upstream EPyMARL"
    git clone -q https://github.com/uoe-agents/epymarl.git "${EPYMARL}"
fi
git -C "${EPYMARL}" fetch -q --all || true
git -C "${EPYMARL}" checkout -q "${EPYMARL_COMMIT}"
echo "[setup] EPyMARL pinned at $(git -C "${EPYMARL}" rev-parse --short HEAD)"

# --- 2. our mechanism and bug fixes on top ------------------------------------
echo "[setup] copying mechanism and learner fixes"
mkdir -p "${EPYMARL}/src/learners" "${EPYMARL}/src/utils"
cp -v "${PROJECT}/mechanism/src/components/action_selectors.py"  "${EPYMARL}/src/components/"
cp -v "${PROJECT}/mechanism/src/components/shared_memory.py"     "${EPYMARL}/src/components/"
cp -v "${PROJECT}/mechanism/src/config/default.yaml"             "${EPYMARL}/src/config/"
cp -v "${PROJECT}/mechanism/src/controllers/basic_controller.py" "${EPYMARL}/src/controllers/"
cp -v "${PROJECT}/mechanism/src/run.py"                          "${EPYMARL}/src/"
cp -v "${PROJECT}/mechanism/src/runners/episode_runner.py"       "${EPYMARL}/src/runners/"
cp -v "${PROJECT}/mechanism/src/runners/parallel_runner.py"      "${EPYMARL}/src/runners/"
cp -v "${PROJECT}/mechanism/src/learners/q_learner.py"           "${EPYMARL}/src/learners/"
cp -v "${PROJECT}/mechanism/src/learners/ppo_learner.py"         "${EPYMARL}/src/learners/"
[ -f "${PROJECT}/mechanism/src/utils/logging.py" ] && \
  cp -v "${PROJECT}/mechanism/src/utils/logging.py"              "${EPYMARL}/src/utils/"

# --- 2b. make the SMAClite import lazy ----------------------------------------
# src/envs/__init__.py imports smaclite_wrapper at module scope, so importing any
# environment needs the smaclite package -- including SC2, the only one used.
# smaclite pulls Rtree==1.0.0, which needs libspatialindex and has no Python 3.12
# wheels, so the import is moved inside the function instead. Idempotent.
python3 - "${EPYMARL}/src/envs/__init__.py" <<'PATCH'
import sys, pathlib
p = pathlib.Path(sys.argv[1]); s = p.read_text()
top = "from .smaclite_wrapper import SMACliteWrapper\n"
body = """def smaclite_fn(**kwargs) -> MultiAgentEnv:
    kwargs = __check_and_prepare_smac_kwargs(kwargs)
    return SMACliteWrapper(**kwargs)"""
lazy = """def smaclite_fn(**kwargs) -> MultiAgentEnv:
    from .smaclite_wrapper import SMACliteWrapper

    kwargs = __check_and_prepare_smac_kwargs(kwargs)
    return SMACliteWrapper(**kwargs)"""
if lazy in s:
    print("[patch] already lazy"); sys.exit(0)
assert "\n" + top in s and body in s, "smaclite import pattern not found"
s = s.replace("\n" + top, "\n", 1).replace(body, lazy, 1)
p.write_text(s); print("[patch] smaclite import moved into smaclite_fn")
PATCH

# --- 3. venv, CPU-only torch --------------------------------------------------
# CPU-only torch is a much smaller download and QMIX runs on CPU anyway:
# measured 213 steps/s on CPU against 161 on GPU.
if [ ! -d "${VENV}" ]; then
    echo "[setup] creating venv"
    python3 -m venv "${VENV}"
fi
"${VENV}/bin/python" -m pip install -q --upgrade pip

echo "[setup] installing CPU-only torch"
"${VENV}/bin/python" -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu

# EPyMARL's own requirements, minus torch/torchvision (already installed above)
# and with the PyYAML pin relaxed: 5.3.1 does not build on Python 3.12, and every
# yaml.load() in EPyMARL passes an explicit Loader, so PyYAML 6 is equivalent.
REQS="${PROJECT}/requirements-cloud.txt"
grep -vE '^(torch|torchvision)\s*$' "${EPYMARL}/requirements.txt" \
  | sed 's/^PyYAML==5\.3\.1$/PyYAML/' > "${REQS}"
echo "[setup] installing $(grep -cvE '^\s*$' "${REQS}") python dependencies"
"${VENV}/bin/python" -m pip install -q -r "${REQS}"

# --- 3b. SMAC from a clone, so the map pack comes with it ---------------------
# "pip install git+...smac" installs the modules but drops every .SC2Map file:
# they are data, not modules, and are not declared as package data.
if [ ! -d "${SMAC_SRC}/.git" ]; then
    echo "[setup] cloning SMAC"
    git clone -q https://github.com/oxwhirl/smac.git "${SMAC_SRC}"
fi
"${VENV}/bin/python" -m pip install -q -e "${SMAC_SRC}"

# --- 4. StarCraft II headless -------------------------------------------------
if [ ! -d "${SC2DIR}" ]; then
    echo "[setup] downloading StarCraft II 4.10 (about 3.6 GB compressed)"
    cd "${PROJECT}"
    wget -q --show-progress -O SC2.4.10.zip \
        "http://blzdistsc2-a.akamaihd.net/Linux/SC2.4.10.zip"
    unzip -q -P iagreetotheeula SC2.4.10.zip -d "${PROJECT}"
    rm -f SC2.4.10.zip
fi

mkdir -p "${SC2DIR}/Maps"
MAPS="${SMAC_SRC}/smac/env/starcraft2/maps/SMAC_Maps"
[ -d "${MAPS}" ] || { echo "[error] SMAC map pack missing at ${MAPS}" >&2; exit 1; }
cp -r "${MAPS}" "${SC2DIR}/Maps/"
N=$(ls -1 "${SC2DIR}/Maps/SMAC_Maps" | wc -l)
echo "[setup] installed ${N} SMAC maps"
[ "${N}" -ge 20 ] || { echo "[error] expected >=20 maps, found ${N}" >&2; exit 1; }
for m in 3m 5m_vs_6m 3s_vs_5z; do
    [ -f "${SC2DIR}/Maps/SMAC_Maps/${m}.SC2Map" ] || \
      { echo "[error] required map ${m}.SC2Map missing" >&2; exit 1; }
done
echo "[setup] required maps present: 3m, 5m_vs_6m, 3s_vs_5z"

# --- 5. verify the import chain -----------------------------------------------
echo "[setup] verifying imports"
cd "${EPYMARL}"
SC2PATH="${SC2DIR}" "${VENV}/bin/python" -c "
import sys; sys.path.insert(0, 'src')
import torch, numpy, yaml, gymnasium, sacred, smac
import envs; envs.register_smac()
from envs import REGISTRY as env_REGISTRY
from runners import REGISTRY as r_REGISTRY
from controllers import REGISTRY as mac_REGISTRY
from components.shared_memory import SharedExplorationMemory
assert 'sc2' in env_REGISTRY, 'sc2 env failed to register'
print('torch     =', torch.__version__)
print('numpy     =', numpy.__version__)
print('gymnasium =', gymnasium.__version__)
print('envs      =', sorted(env_REGISTRY))
print('imports ok')
"

echo
echo "[setup] done"
echo "[setup] next: bash cloud/run_qmix_backup.sh hard     # 30 runs, ~20 h"
echo "[setup]       bash cloud/run_qmix_backup.sh 3m       # 15 runs, ~6 h"
