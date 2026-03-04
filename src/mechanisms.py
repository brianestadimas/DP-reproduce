import argparse

import torch
from torch.utils.data import DataLoader

from omegaconf import OmegaConf

from src.schedules import linear_beta_schedule
from src.utils import load_dataset_from_config

from scipy import optimize
from scipy.stats import norm
from math import sqrt
import numpy as np

##############################
import math
import numpy as np

def gdp_increment(sigma: float) -> float:
    return math.exp(1.0 / (sigma * sigma)) - 1.0

def compute_mu1_from_config(config, niter1_override=None):
    # matches your mechanism.py
    dataset = load_dataset_from_config(config)
    d = config.data.img_ch * config.data.img_size * config.data.img_size

    dataloader1 = DataLoader(dataset, batch_size=config.train.batch_size1)
    prob1 = 1.0 / len(dataloader1)

    betas = linear_beta_schedule(
        config.diffusion.timesteps,
        config.diffusion.beta_start,
        config.diffusion.beta_end,
    )
    alphas = 1 - betas
    alphas_cumprod = torch.cumprod(alphas, axis=0)
    S = max(1, min(int(config.dp.S), len(alphas_cumprod)))
    alpha_cumprod_S = float(alphas_cumprod[S - 1].cpu().numpy())

    niter1 = config.train.epochs1 * len(dataloader1) if niter1_override is None else int(niter1_override)

    mu1 = prob1 * math.sqrt(
        niter1 * (math.exp(4.0 * d * alpha_cumprod_S / (1.0 - alpha_cumprod_S)) - 1.0)
    )
    return mu1, prob1, niter1

def compute_mu2_scheduled_from_config(config, sigma_list):
    """
    sigma_list: list/array of sigma_t for each DP step in Phase II (length = number of DP steps actually taken)
    """
    dataset = load_dataset_from_config(config)
    dataloader2 = DataLoader(dataset, batch_size=config.train.batch_size2)
    prob2 = 1.0 / len(dataloader2)

    sum_exp = 0.0
    for sig in sigma_list:
        sum_exp += gdp_increment(float(sig))

    mu2 = prob2 * math.sqrt(sum_exp)
    return mu2, prob2, len(sigma_list)

##############################

def eps_from_mu_total(mu1, mu2, delta):
    mu_tot = math.sqrt(mu1 * mu1 + mu2 * mu2)
    eps = eps_from_mu(mu_tot, delta)
    return mu_tot, eps


# Dual between mu-GDP and (epsilon,delta)-DP
def delta_eps_mu(eps, mu):
    return norm.cdf(-eps / mu +
                    mu / 2) - np.exp(eps) * norm.cdf(-eps / mu - mu / 2)


# inverse Dual
def eps_from_mu(mu, delta):

    def f(x):
        return delta_eps_mu(x, mu) - delta

    return optimize.root_scalar(f, bracket=[0, 500], method='brentq').root


def gdp_mech(sample_rate1, sample_rate2, niter1, niter2, sigma,
             alpha_cumprod_S, d, delta):
    mu_1 = sample_rate1 * sqrt(niter1 * (np.exp(4 * d * alpha_cumprod_S / (1 - alpha_cumprod_S)) - 1))
    mu_2 = sample_rate2 * sqrt(niter2 * (np.exp(1 / (sigma ** 2)) - 1))
    mu = sqrt(mu_1 ** 2 + mu_2 ** 2)
    epsilon = eps_from_mu(mu, delta)
    return epsilon


def eps_from_config(config):
    dataset = load_dataset_from_config(config)
    d = config.data.img_ch * config.data.img_size * config.data.img_size

    dataloader1 = DataLoader(
        dataset,
        batch_size=config.train.batch_size1,
    )

    dataloader2 = DataLoader(
        dataset,
        batch_size=config.train.batch_size2,
    )

    prob1 = 1 / len(dataloader1)
    prob2 = 1 / len(dataloader2)
    niter1 = config.train.epochs1 * len(dataloader1)
    niter2 = config.train.epochs2 * len(dataloader2)

    betas = linear_beta_schedule(
        config.diffusion.timesteps,
        config.diffusion.beta_start,
        config.diffusion.beta_end,
    )

    alphas = 1 - betas
    alphas_cumprod = torch.cumprod(alphas, axis=0)
    alpha_cumprod_S = alphas_cumprod[config.dp.S - 1].numpy()

    epsilon = gdp_mech(
        sample_rate1=prob1,
        sample_rate2=prob2,
        niter1=niter1,
        niter2=niter2,
        sigma=config.dp.sigma,
        alpha_cumprod_S=alpha_cumprod_S,
        d=d,
        delta=config.dp.delta,
    )

    return epsilon


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        required=True,
    )
    opt, _ = parser.parse_known_args()
    config = OmegaConf.load(opt.config)

    delta = config.dp.delta
    eps = eps_from_config(config)
    print(f"(epsilon, delta) = ({eps}, {delta})")
