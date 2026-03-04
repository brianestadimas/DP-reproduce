#!/bin/bash
#SBATCH -p dgx2q
#SBATCH -N 1
#SBATCH -n 6
#SBATCH --gres=gpu:1
#SBATCH --job-name=pretrain
#SBATCH --output=pretrain.out
#SBATCH --error=pretrain.err

source /home/brian/anaconda3/etc/profile.d/conda.sh
conda activate py310

BASE_DIR="/home/brian/D1/PhD-Thesis_Brian/dp-promise/_workdir"
DOING_DOWN_DIR="${BASE_DIR}/doing_eval"
DOWN_OUT_DIR="${BASE_DIR}/downstream"

cd /home/brian/D1/PhD-Thesis_Brian/dp-promise/evaluation || exit 1

for RUN_DIR in "${DOING_DOWN_DIR}"/*; do
    if [ -d "${RUN_DIR}" ]; then
        RUN_NAME=$(basename "${RUN_DIR}")

        SYNTH_PATH="${RUN_DIR}/evaluation/synthesis.npz"
        OUT_PATH="${DOWN_OUT_DIR}/${RUN_NAME}"

        if [ -f "${SYNTH_PATH}" ]; then
            mkdir -p "${OUT_PATH}"

            echo "Evaluating ${RUN_NAME}"

            python eval_downstream.py \
                --dataset mnist \
                --synthesis_path "${SYNTH_PATH}" \
                --output_path "${OUT_PATH}"
        else
            echo "Skipping ${RUN_NAME} (no synthesis.npz found)"
        fi
    fi
done
