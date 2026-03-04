#!/bin/bash
#SBATCH -p hgx2q
#SBATCH -N 1
#SBATCH -n 6
#SBATCH --gres=gpu:1
#SBATCH --job-name=diffusion-model
#SBATCH --output=pretrain.out
#SBATCH --error=pretrain.err

source /home/brian/anaconda3/etc/profile.d/conda.sh

conda activate py310

cd /home/brian/D1/PhD-Thesis_Brian/dp-promise

# python train.py --config configs/dp_promise_new/mnist_28/eps10.0/config.yaml --note "MNIST_new_C1_PhaseI_10.0"
# python train.py --config configs/dp_promise_new/mnist_28/eps10.0/config.yaml --note "MNIST_new_noC1_PhaseI_10.0" --is-notc1

# python train.py --config configs/dp_promise_new/mnist_28/eps1.0/config.yaml --note "MNIST_new_C1_PhaseI_1.0"
# python train.py --config configs/dp_promise_new/mnist_28/eps1.0/config.yaml --note "MNIST_new_noC1_PhaseI_1.0" --is-notc1

# python train.py --config configs/dp_promise_new/mnist_28/eps0.2/config.yaml --note "MNIST_new_C1_PhaseI_0.2_norm"
# python train.py --config configs/dp_promise_new/mnist_28/eps0.2/config.yaml --note "MNIST_new_noC1_PhaseI_0.2" --is-notc1


# python train.py --config configs/dp_promise_new/mnist_28/eps10.0/config_noPhaseI.yaml --note "MNIST_new_C1_noPhaseI_10.0"
# python train.py --config configs/dp_promise_new/mnist_28/eps10.0/config_noPhaseI.yaml --note "MNIST_new_noC1_noPhaseI_10.0" --is-notc1

# python train.py --config configs/dp_promise_new/mnist_28/eps1.0/config_noPhaseI.yaml --note "MNIST_new_C1_noPhaseI_1.0_dynamic"
# python train.py --config configs/dp_promise_new/mnist_28/eps1.0/config_noPhaseI.yaml --note "MNIST_new_noC1_noPhaseI_1.0" --is-notc1

# python train.py --config configs/dp_promise_new/mnist_28/eps0.2/config_noPhaseI.yaml --note "MNIST_new_C1_noPhaseI_0.2_dynamic"
# python train.py --config configs/dp_promise_new/mnist_28/eps0.2/config_noPhaseI.yaml --note "MNIST_new_noC1_noPhaseI_0.2" --is-notc1

# python train.py --config configs/dp_promise_new/mnist_28/eps1.0/config.yaml --note "MNIST_new_C1_PhaseI_1.0_norm"


#python train.py --config configs/dp_promise_new/mnist_28/eps10.0/config_noPhaseI_S1000.yaml --note "MNIST_new_C1_S1000"

# python experiment_accuracy_dynamic_mnist.py

# python train_dpdm.py --config configs/dpdm/mnist_28/eps10.0/config_noPhaseI.yaml --note "MNIST_DDPM_10.0" --is-notc1

# python experiment_accuracy_dynamic_cifar.py

# python train.py --config configs/dp_promise_new/celeba_64/eps10.0/config_original.yaml --note "CelebA_b1_noC1_10.0" --is-notc1
# python train.py --config configs/dp_promise_new/celeba_64/eps1.0/config_original.yaml --note "CelebA_b1_noC1_1.0" --is-notc1

# python train_dynamic.py --config configs/dp_promise_new/celeba_64/eps10.0/config_dynamic.yaml --note "CelebA_C1_10.0_dynamic"

# python train.py --config configs/dp_promise_new/celeba_64/eps10.0/config_original.yaml --note "CelebA_b1_noC1_10.0" --is-notc1

# python train.py --config configs/dp_promise_new/celeba_64/eps10.0/config_noPhaseI.yaml --note "CelebA_b1_noC1_noPhaseI_10.0" --is-notc1

# python train.py --config configs/dp_promise_new/celeba_64/eps10.0/config_noPhaseI.yaml --note "CelebA_b1_noC1_noPhaseI_10.0" --is-notc1

# python train_dynamic.py --config configs/dp_promise_new/celeba_64/eps10.0/config_dynamic.yaml --note "CelebA_C1_10.0_dynamic"

python train_dynamic_mnist.py --config configs/dp_promise_new/mnist_28/eps0.2/config_noPhaseI.yaml --note "MNIST_new_C1_noPhaseI_0.2_dynamic_dpsgd" --target-epsilon 0.199