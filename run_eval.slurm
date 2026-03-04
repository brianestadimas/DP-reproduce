#!/bin/bash
#SBATCH -p a100q
#SBATCH -N 1
#SBATCH -n 6
#SBATCH --gres=gpu:1
#SBATCH --job-name=pretrain
#SBATCH --output=pretrain.out
#SBATCH --error=pretrain.err

source /home/brian/anaconda3/etc/profile.d/conda.sh
conda activate py310

BASE_DIR="/home/brian/D1/PhD-Thesis_Brian/dp-promise/_workdir"
DOING_EVAL_DIR="${BASE_DIR}/doing_eval"
EVAL_OUT_DIR="${BASE_DIR}/evaluation"

cd /home/brian/D1/PhD-Thesis_Brian/dp-promise/evaluation || exit 1

for RUN_DIR in "${DOING_EVAL_DIR}"/*; do
  if [ -d "${RUN_DIR}" ]; then
    RUN_NAME="$(basename "${RUN_DIR}")"
    NPZ_DIR="${RUN_DIR}/evaluation"

    # Collect all .npz files in the evaluation folder
    NPZ_FILES=("${NPZ_DIR}"/*.npz)

    if [ ${#NPZ_FILES[@]} -eq 0 ]; then
      echo "Skipping ${RUN_NAME} (no .npz files found in ${NPZ_DIR})"
      continue
    fi

    echo "Found ${#NPZ_FILES[@]} npz file(s) for ${RUN_NAME}"

    for SYNTH_PATH in "${NPZ_FILES[@]}"; do
      NPZ_BASE="$(basename "${SYNTH_PATH}")"      # e.g., synthesis_epoch_20.npz
      NPZ_STEM="${NPZ_BASE%.npz}"                 # e.g., synthesis_epoch_20

      # out_path named same as the npz (stem), under the run name
      OUT_PATH="${EVAL_OUT_DIR}/${RUN_NAME}/${NPZ_STEM}"
      mkdir -p "${OUT_PATH}"

      echo "Evaluating ${RUN_NAME} -> ${NPZ_BASE}"

      python eval_vision.py \
        --dataset celeba \
        --synthesis_path "${SYNTH_PATH}" \
        --output_path "${OUT_PATH}"
    done
  fi
done
