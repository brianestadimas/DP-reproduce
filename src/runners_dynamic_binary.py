from torchvision.utils import save_image
import torch
import numpy as np
import logging
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from src.trainers import DPPromiseTrainer
from src.trainers import VanillaDDPMTrainer
from src.ema import ExponentialMovingAverage
from src.utils import sample_example_image
from src.utils import sample_images

import importlib
opacus = importlib.import_module("src.opacus")

from opacus.data_loader import DPDataLoader
from opacus.utils.batch_memory_manager import BatchMemoryManager
from opacus import PrivacyEngine

# ===============================
# GDP accountant (Phase II only)
# ===============================
from src.mechanisms import compute_mu1_from_config
from scipy import optimize
from scipy.stats import norm
import math


def delta_eps_mu(eps, mu):
    return norm.cdf(-eps / mu + mu / 2) - np.exp(eps) * norm.cdf(-eps / mu - mu / 2)


def eps_from_mu(mu, delta):
    def f(x):
        return delta_eps_mu(x, mu) - delta

    return optimize.root_scalar(f, bracket=[0, 500], method="brentq").root


def gdp_increment(sigma):
    return math.exp(1.0 / (sigma * sigma)) - 1.0


"""=============================== Dynamic Paper ==============================="""
def mu_from_sigma(sigma: float) -> float:
    return 1.0 / float(sigma)

def sigma_from_mu(mu: float) -> float:
    return 1.0 / float(mu)

def expm1_safe(x: float) -> float:
    # stable for small x
    return math.expm1(x)

def compute_mu2_for_mu_decay_schedule(q: float, T: int, mu0: float, decay_rate: float) -> float:
    """
    Schedule: mu_t = mu0 / (decay_rate ** t), t=0..T-1
    Accountant term: sum_t (exp(mu_t^2)-1)
    """
    sum_exp = 0.0
    mu_t = float(mu0)
    for _ in range(T):
        sum_exp += expm1_safe(mu_t * mu_t)  # exp(mu^2)-1
        mu_t /= float(decay_rate)
    return float(q) * math.sqrt(sum_exp)

def eps_for_mu0(mu0: float, *, q: float, T: int, decay_rate: float, mu1: float, delta: float) -> float:
    mu2 = compute_mu2_for_mu_decay_schedule(q=q, T=T, mu0=mu0, decay_rate=decay_rate)
    mu_tot = math.sqrt(mu1 * mu1 + mu2 * mu2)
    return eps_from_mu(mu_tot, delta)

def search_mu0_for_eps(
    eps_target: float,
    *,
    q: float,
    T: int,
    decay_rate: float,
    mu1: float,
    delta: float,
    mu0_low: float = 1e-6,
    mu0_high: float = 1.0,
    iters: int = 60,
) -> float:
    """
    Monotone: mu0 ↑ => eps ↑ . Binary search mu0 so that eps(mu0) ≈ eps_target.
    Expands high automatically if needed.
    """
    # Expand upper bracket until it exceeds target
    eps_hi = eps_for_mu0(mu0_high, q=q, T=T, decay_rate=decay_rate, mu1=mu1, delta=delta)
    while eps_hi < eps_target:
        mu0_high *= 2.0
        if mu0_high > 1e3:
            break
        eps_hi = eps_for_mu0(mu0_high, q=q, T=T, decay_rate=decay_rate, mu1=mu1, delta=delta)

    low, high = float(mu0_low), float(mu0_high)
    for _ in range(iters):
        mid = 0.5 * (low + high)
        eps_mid = eps_for_mu0(mid, q=q, T=T, decay_rate=decay_rate, mu1=mu1, delta=delta)
        if eps_mid > eps_target:
            high = mid
        else:
            low = mid
    return 0.5 * (low + high)

def decay_rate_from_ratio(ratio: float, T: int) -> float:
    """
    We want: mu_{T-1} = mu0 / ratio  (ratio >= 1 means mu decays)
    With mu_t = mu0 / decay_rate^t, we need decay_rate^(T-1) = ratio.
    """
    ratio = float(ratio)
    if T <= 1:
        return 1.0
    return math.exp(math.log(ratio) / (T - 1))

def sigma_schedule_from_mu_decay(step: int, *, mu0: float, decay_rate: float) -> float:
    mu_t = float(mu0) / (float(decay_rate) ** int(step))
    return sigma_from_mu(mu_t)

"""=============================== End of Dynamic Paper ==============================="""


class OnlineGDPAccountant:
    """
    Tracks mu2 and epsilon step-by-step for scheduled sigma(t) (Phase II only).
    Uses:
        mu2^2 = q^2 * sum_t (exp(1/sigma_t^2) - 1)
        eps = eps_from_mu(mu2, delta)
    """

    def __init__(self, sample_rate, delta, mu1=0.0):
        self.q = float(sample_rate)
        self.delta = float(delta)
        self.mu1 = float(mu1)
        self.sum_exp = 0.0

    def step(self, sigma):
        self.sum_exp += gdp_increment(float(sigma))
        mu2 = self.q * math.sqrt(self.sum_exp)
        mu_tot = math.sqrt(self.mu1 * self.mu1 + mu2 * mu2)
        eps_tot = eps_from_mu(mu_tot, self.delta)
        return mu2, mu_tot, eps_tot


def tensorboard_dp_hook(writer, step_ref):
    def hook(opt):
        step = step_ref[0]

        # ---------------------------
        # Gradient / update norms
        # ---------------------------
        grad_norm = 0.0
        final_norm = 0.0

        for p in opt.params:
            if p.summed_grad is not None:
                grad_norm += p.summed_grad.norm(2).item() ** 2
            if hasattr(p, "grad") and p.grad is not None:
                final_norm += p.grad.norm(2).item() ** 2

        grad_norm = grad_norm ** 0.5
        final_norm = final_norm ** 0.5

        writer.add_scalar("dp/grad_norm", grad_norm, step)
        writer.add_scalar("dp/final_update_norm", final_norm, step)

        # ---------------------------
        # Adam diagnostics
        # ---------------------------
        if isinstance(opt.original_optimizer, torch.optim.Adam):
            m_norm, v_norm = 0.0, 0.0
            for p in opt.params:
                state = opt.state.get(p, {})
                if "exp_avg" in state:
                    m_norm += state["exp_avg"].norm(2).item() ** 2
                if "exp_avg_sq" in state:
                    v_norm += state["exp_avg_sq"].norm(2).item() ** 2

            writer.add_scalar("adam/m_norm", m_norm ** 0.5, step)
            writer.add_scalar("adam/v_norm", v_norm ** 0.5, step)

        if isinstance(opt.original_optimizer, torch.optim.SGD):
            momentum_norm = 0.0
            has_momentum = False

            for p in opt.params:
                state = opt.state.get(p, {})
                if "momentum_buffer" in state:
                    has_momentum = True
                    momentum_norm += state["momentum_buffer"].norm(2).item() ** 2

            if has_momentum:
                writer.add_scalar(
                    "sgd/momentum_norm",
                    momentum_norm ** 0.5,
                    step,
                )

        if hasattr(opt, "_last_seed_noise_norm"):
            writer.add_scalar(
                "dp/seed_noise_norm",
                opt._last_seed_noise_norm,
                step,
            )
            writer.add_scalar(
                "dp/correlated_noise_norm",
                opt._last_corr_noise_norm,
                step,
            )

        step_ref[0] += 1

    return hook


# ===============================
# Hardcoded sigma schedule
# ===============================
sigma_start = 1.03 #6.5 #1.03 #0.56
sigma_end = 1.25 #7.54 #1.28 #1.68
LOG_EVERY_N_DP_STEPS = 20  # print/log sigma & epsilon every N DP steps
EPS_TRIGGER = 9.98
# SIGMA_KIND = "power2"  # "linear", "power2", or "power4"


# sigma_start = 6.5
# sigma_end = 7.54
# LOG_EVERY_N_DP_STEPS = 20  # print/log sigma & epsilon every N
# EPS_TRIGGER = 0.98

# -------------------------------
# Binary-search dynamic schedule (paper-style mu(t), sigma=1/mu)
# -------------------------------
SIGMA_END_RATIO = sigma_end / sigma_start   # keep same "shape" as before (optional)
EPS_BUDGET = EPS_TRIGGER                    # the epsilon you want to calibrate to
INCLUDE_MU1_IN_BUDGET = True               # True: includes Phase I mu1; False: Phase II only

# enable the new mode
SIGMA_KIND = "mu_decay_bs"


def sigma_schedule(step, total_steps, sigma_start, sigma_end, kind="power2"):
    t = 0.0 if total_steps <= 1 else step / (total_steps - 1)
    t = max(0.0, min(1.0, t))

    if kind == "linear":
        w = t
    elif kind == "power2":
        w = t * t
    elif kind == "power4":
        w = t ** 4
    else:
        raise ValueError(kind)

    return sigma_start + (sigma_end - sigma_start) * w


# ===============================
# Main trainer (Phase II only)
# ===============================
def train_dp_promise(
    model: torch.nn.Module,
    dataloader1,  # kept for compatibility, not used
    dataloader2,
    *,
    config,
    workdir,
    is_notc1=False,
):
    savedir = workdir / "checkpoints"
    savedir.mkdir(exist_ok=True)

    samples_dir = workdir / "samples"
    samples_dir.mkdir(exist_ok=True)

    privacy_engine = PrivacyEngine()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.train.lr1)

    device = next(model.parameters()).device
    trainer = DPPromiseTrainer(config).to(device)

    ema = ExponentialMovingAverage(
        model.parameters(),
        decay=config.train.ema_rate,
    )

    device = next(model.parameters()).device
    trainer = DPPromiseTrainer(config).to(device)

    writer = SummaryWriter(log_dir=workdir / "tensorboard")
    global_step = 0  # unused
    # Phase I
    dataloader1 = DPDataLoader.from_data_loader(dataloader1)

    def train_non_private():
        all_loss = 0
        step = 0
        model.train()
        for X, y in tqdm(dataloader1):
            X = X.to(device)
            y = torch.zeros_like(y, dtype=torch.long).to(device)

            loss = trainer(model, X, y, phase="1")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            ema.update(model.parameters())

            all_loss += loss.item()
            step += 1

        all_loss /= step
        # logging.info(f"Epoch{epoch+1}: loss1 {all_loss}")

    logging.info("Training Phase I...")

    for epoch in range(config.train.epochs1):
        train_non_private()
    mu1, _, _ = compute_mu1_from_config(config, niter1_override=len(dataloader1))
    print(f"[GDP] Phase I mu1(1 epoch) = {mu1:.6f}")
    logging.info(f"[GDP] Phase I mu1(1 epoch) = {mu1:.6f}")

    # ---------------------------
    # Phase II setup
    # ---------------------------
    base_optimizer = torch.optim.Adam(model.parameters(), lr=config.train.lr2)

    # Make DP dataloader wrapper (as you did before for dataloader1)
    # Make DP dataloader wrapper (as you did before for dataloader1)
    dataloader2 = DPDataLoader.from_data_loader(dataloader2)

    # Total DP steps for the schedule (needs wrapped dataloader2)
    total_steps = config.train.epochs2 * len(dataloader2)
    sample_rate2 = 1.0 / len(dataloader2)

    # ---- Binary search for sigma_start using mu-schedule (paper-style) ----
    if SIGMA_KIND == "mu_decay_bs":
        decay_rate = decay_rate_from_ratio(SIGMA_END_RATIO, total_steps)

        mu1_for_budget = float(mu1) if INCLUDE_MU1_IN_BUDGET else 0.0
        mu0 = search_mu0_for_eps(
            eps_target=float(EPS_BUDGET),
            q=float(sample_rate2),
            T=int(total_steps),
            decay_rate=float(decay_rate),
            mu1=float(mu1_for_budget),
            delta=float(config.dp.delta),
        )

        sigma_start_cal = sigma_from_mu(mu0)                 # calibrated
        sigma_end_cal = sigma_start_cal * float(SIGMA_END_RATIO)

        logging.info(
            f"[CALIB] eps_budget={EPS_BUDGET:.3f}, delta={config.dp.delta}, "
            f"ratio={SIGMA_END_RATIO:.4f}, decay_rate={decay_rate:.6f}, "
            f"mu0={mu0:.6f}, sigma_start={sigma_start_cal:.6f}, sigma_end≈{sigma_end_cal:.6f}"
        )
        print(
            f"[CALIB] eps_budget={EPS_BUDGET:.3f}, delta={config.dp.delta}, "
            f"ratio={SIGMA_END_RATIO:.4f}, mu0={mu0:.6f}, "
            f"sigma_start={sigma_start_cal:.6f}, sigma_end≈{sigma_end_cal:.6f}"
        )
    else:
        mu0 = None
        decay_rate = None
        sigma_start_cal = float(sigma_start)
        sigma_end_cal = float(sigma_end)

    # Start private training at calibrated sigma_start (or fallback hardcoded)
    model, optimizer, dataloader2 = privacy_engine.make_private(
        module=model,
        optimizer=base_optimizer,
        data_loader=dataloader2,
        max_grad_norm=config.dp.max_grad_norm,
        noise_multiplier=float(sigma_start_cal),     # <-- IMPORTANT: calibrated!
        noise_multiplicity=config.train.num_noise_sample,
        is_c1=not is_notc1,
    )

    ema = ExponentialMovingAverage(
        model.parameters(),
        decay=config.train.ema_rate,
    )

    step_ref = [0]
    optimizer.attach_step_hook(tensorboard_dp_hook(writer, step_ref))

    # GDP accountant (Phase II only)
    sample_rate2 = 1.0 / len(dataloader2)
    # accountant = OnlineGDPAccountant(sample_rate=sample_rate2, delta=config.dp.delta)
    accountant = OnlineGDPAccountant(sample_rate=sample_rate2, delta=config.dp.delta, mu1=mu1)
    # accountant = OnlineGDPAccountant(sample_rate=sample_rate2, delta=config.dp.delta, mu1=mu1)


    # DP step counter (counts only non-skipped steps)
    N2 = 0

    # Total DP steps for the schedule
    total_steps = config.train.epochs2 * len(dataloader2)

    def set_sigma(sig):
        if hasattr(optimizer, "noise_multiplier"):
            optimizer.noise_multiplier = float(sig)
        elif hasattr(optimizer, "_noise_multiplier"):
            optimizer._noise_multiplier = float(sig)

    def train_private(epoch):
        nonlocal N2
        all_loss = 0.0
        step = 0
        model.train()
        last_eps = None

        with BatchMemoryManager(
            data_loader=dataloader2,
            max_physical_batch_size=config.train.max_physical_batch_size,
            optimizer=optimizer,
        ) as memory_safe_dataloader:

            for X, y in tqdm(memory_safe_dataloader):
                X = X.to(device)
                if config.data.class_condition:
                    y = y.to(device) + 1
                else:
                    y = torch.zeros_like(y, dtype=torch.long).to(device)

                # ---- scheduled sigma (based on DP steps, not microbatches) ----
                step_for_schedule = min(N2, total_steps - 1)

                if SIGMA_KIND == "mu_decay_bs":
                    sigma_t = sigma_schedule_from_mu_decay(
                        step_for_schedule,
                        mu0=mu0,
                        decay_rate=decay_rate,
                    )
                else:
                    sigma_t = sigma_schedule(
                        step=step_for_schedule,
                        total_steps=total_steps,
                        sigma_start=sigma_start_cal,
                        sigma_end=sigma_end_cal,
                        kind=SIGMA_KIND,
                    )
                set_sigma(sigma_t)

                loss = trainer(model, X, y, phase="2")

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                if not optimizer._is_last_step_skipped:
                    # Log training loss
                    dp_step = step_ref[0]
                    writer.add_scalar("train/dp_loss", loss.item(), dp_step)

                    # GDP accounting + logs
                    mu2, mu_tot, eps = accountant.step(sigma_t)
                    last_eps = eps

                    writer.add_scalar("dp/sigma", sigma_t, N2)
                    writer.add_scalar("dp/mu2", mu2, N2)
                    writer.add_scalar("dp/mu_total", mu_tot, N2)
                    writer.add_scalar("dp/epsilon_total", eps, N2)

                    if (N2 % LOG_EVERY_N_DP_STEPS) == 0:
                        logging.info(f"[DP] step={N2:5d} | sigma={sigma_t:.3f} | mu2={mu2:.3f} | muTot={mu_tot:.3f} | epsTot={eps:.3f}")

                    ema.update(model.parameters())
                    N2 += 1

                all_loss += loss.item()
                step += 1

        all_loss /= max(step, 1)
        logging.info(f"Epoch{epoch+1}: loss2 {all_loss:.6f}")
        if last_eps is not None:
            logging.info(f"[EPOCH {epoch+1}] eps≈{last_eps:.3f} (delta={config.dp.delta})")
            print(f"[EPOCH {epoch+1}] eps≈{last_eps:.3f} (delta={config.dp.delta})")

        return last_eps

    def save_step(epoch):
        if (epoch + 1) % 10 != 0 or epoch + 1 != config.train.epochs2:
            return
        torch.save(
            model._module.state_dict(),
            savedir / f"model_{epoch + 1}.ckpt",
        )
        torch.save(
            model._module.state_dict(),
            savedir / "model.ckpt",
        )
        ema.store(model.parameters())
        ema.copy_to(model.parameters())
        torch.save(
            model._module.state_dict(),
            savedir / f"ema_{epoch + 1}.ckpt",
        )
        torch.save(
            model._module.state_dict(),
            savedir / "ema.ckpt",
        )
        ema.restore(model.parameters())

    def test_step(epoch):
        ema.store(model.parameters())
        ema.copy_to(model.parameters())
        image = sample_example_image(model, config)
        save_image(image, samples_dir / f"{epoch + 1}.png")
        ema.restore(model.parameters())

    def final_step(synthesis_name="synthesis.npz"):
        images, labels = sample_images(model, config, num_samples=60000)
        (workdir / "evaluation").mkdir(exist_ok=True)
        np.savez(
            workdir / "evaluation" / synthesis_name,
            data=images.numpy(),
            labels=labels.numpy(),
        )

    logging.info("Training Phase II only with scheduled sigma...")

    # Phase II training loop (unchanged structure)
    for epoch in range(config.train.epochs2):
        last_eps = train_private(epoch)
        with torch.no_grad():
            test_step(epoch)
            save_step(epoch)

        if (last_eps is not None) and (last_eps >= EPS_TRIGGER):
            print(f"[STOP] eps≈{last_eps:.3f} >= {EPS_TRIGGER}. Running synthesis now.")
            final_step(synthesis_name="eps10_synthesis.npz")

    logging.info("Training complete")

    logging.info("Saving synthesis...")
    final_step()
