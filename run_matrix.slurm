#!/bin/bash
#SBATCH -p hgx2q
#SBATCH -N 1
#SBATCH -n 6
#SBATCH --gres=gpu:1
#SBATCH --job-name=pretrain
#SBATCH --output=pretrain.out
#SBATCH --error=pretrain.err

source /home/brian/anaconda3/etc/profile.d/conda.sh

conda activate py310

cd /home/brian/D1/PhD-Thesis_Brian/dp-promise/MatrixFactorization

python train.py --config configs/dp_promise/mnist_28/eps10.0/config.yaml --note "MNIST_b16_SGD_phaseII_c1_old" --is-notc1