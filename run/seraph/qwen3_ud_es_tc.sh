#!/usr/bin/env bash
#SBATCH --job-name=kv-comm
#SBATCH --partition=batch_eebme_ugrad
#SBATCH --nodes=1
#SBATCH --nodelist=moana-y3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29G
#SBATCH --time=1-0
#SBATCH --output=results/comm/%x-%j.out
#SBATCH --error=results/comm/%x-%j.err

set -eo pipefail
: "${SLURM_JOB_ID:?submit through Slurm}"
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"

conda_base=$(conda info --base)
source "$conda_base/etc/profile.d/conda.sh"
conda activate lab
set -u

if [[ ${KV_TOP_ARCH_MAIN:-} == paper-system-compare-hotpotqa ]]; then
    unset KV_UPLINK_RATE
    arm_list=$(python -c 'from proposed.communication.system_comparison import SYSTEM_ARMS; print(" ".join(SYSTEM_ARMS))')
    read -r -a arms <<< "$arm_list"
    for arm in "${arms[@]}"; do
        printf 'System comparison arm %s\n' "$arm"
        KV_POSTER_SYSTEM_ARM="$arm" unshare --user --map-root-user --mount --net --propagation private \
            python -u -c 'from proposed.communication.private_network import run; run()'
    done
    exit 0
fi

exec unshare --user --map-root-user --mount --net --propagation private \
    python -u -c 'from proposed.communication.private_network import run; run()'
