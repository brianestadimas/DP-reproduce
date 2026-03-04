from torchvision.utils import save_image
import torch
import numpy as np
import logging
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import TensorDataset, DataLoader

from src.trainers import DPPromiseTrainer
from src.trainers import VanillaDDPMTrainer
from src.ema import ExponentialMovingAverage
from src.utils import sample_example_image
from src.utils import sample_images
from src.tstr import evaluate_classifier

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

class OnlineGDPAccountant:
    """
    Tracks mu2 and epsilon step-by-step for scheduled sigma(t) (Phase II only).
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

        grad_norm = 0.0
        final_norm = 0.0

        for p in opt.params:
            if p.summed_grad is not None:
                grad_norm += p.summed_grad.norm(2).item() ** 2
            if hasattr(p, "grad") and p.grad is not None:
                final_norm += p.grad.norm(2).item() ** 2

        writer.add_scalar("dp/grad_norm", grad_norm ** 0.5, step)
        writer.add_scalar("dp/final_update_norm", final_norm ** 0.5, step)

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

        step_ref[0] += 1
    return hook

# ===============================
# Algorithm 1: Dynamic DP Schedule Parameters
# ===============================
  # Replace with your absolute final target epsilon
RHO_MU = 1.0 / 0.7     # From the paper: >1 means growing mu_t (shrinking noise over time)
LOG_EVERY_N_DP_STEPS = 20


def get_mu_tot_from_eps(eps, delta):
    """Step 1: Compute mu_tot corresponding to (epsilon, delta)."""
    if eps <= 0: return 0.0
    def f(mu):
        return delta_eps_mu(eps, mu) - delta
    return optimize.root_scalar(f, bracket=[1e-5, 50], method="brentq").root

def find_mu0(mu_target, T, p, rho_mu):
    """Step 2: Compute mu_0 using binary search based on Eq 10."""
    def obj(mu_0):
        t = np.arange(1, T + 1)
        mu_t = mu_0 * (rho_mu ** (t / T))
        
        # Prevent overflow in np.exp
        if np.any(mu_t > 20):
            return np.inf
            
        acc_mu = p * np.sqrt(np.sum(np.exp(mu_t**2) - 1))
        return acc_mu - mu_target

    try:
        return optimize.root_scalar(obj, bracket=[1e-5, 20]).root
    except ValueError as e:
        raise ValueError(f"Could not find mu_0 for the given parameters via binary search. {e}")

def dynamic_sigma_schedule(step, total_steps, mu_0, rho_mu):
    """Step 3: Compute sigma_t based on Eq 11. Opacus noise_multiplier is 1/mu_t."""
    t = step + 1 # 1-indexed to match the paper's math
    mu_t = mu_0 * (rho_mu ** (t / total_steps))
    return 1.0 / mu_t


# ===============================
# Main trainer
# ===============================
def train_dp_promise(
    model: torch.nn.Module,
    dataloader1, 
    dataloader2,
    *,
    config,
    workdir,
    is_notc1=False,
    target_epsilon=9.99,
    pretrained_mlp=None,
    pretrained_resnet=None,
):
    EPS_TRIGGER = target_epsilon
    TARGET_EPSILON = target_epsilon

    savedir = workdir / "checkpoints"
    savedir.mkdir(exist_ok=True)
    samples_dir = workdir / "samples"
    samples_dir.mkdir(exist_ok=True)

    privacy_engine = PrivacyEngine()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.train.lr1)
    device = next(model.parameters()).device
    trainer = DPPromiseTrainer(config).to(device)

    ema = ExponentialMovingAverage(model.parameters(), decay=config.train.ema_rate)
    writer = SummaryWriter(log_dir=workdir / "tensorboard")
    
    # --- Phase I ---
    dataloader1 = DPDataLoader.from_data_loader(dataloader1)

    def train_non_private():
        model.train()
        for X, y in tqdm(dataloader1):
            X = X.to(device)
            y = torch.zeros_like(y, dtype=torch.long).to(device)
            loss = trainer(model, X, y, phase="1")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            ema.update(model.parameters())

    logging.info("Training Phase I...")
    for epoch in range(config.train.epochs1):
        train_non_private()
    
    ema.copy_to(model.parameters())
    mu1, prob1, niter1 = compute_mu1_from_config(config, niter1_override=len(dataloader1))
    print(f"[GDP] Phase I mu1({config.train.epochs1} epoch) = {mu1:.6f}")
    logging.info(f"[GDP] Phase I mu1: {mu1:.6f}, prob1: {prob1:.6f}, niter1: {niter1}")

    # --- Phase II setup ---
    base_optimizer = torch.optim.Adam(model.parameters(), lr=config.train.lr2)
    dataloader2 = DPDataLoader.from_data_loader(dataloader2)
    
    # --------------------------------------------------------
    # Algorithm 1: Initialize Dynamic mu_t Math
    # --------------------------------------------------------
    total_steps = config.train.epochs2 * len(dataloader2)
    sample_rate2 = 1.0 / len(dataloader2)
    
    mu_tot_target = get_mu_tot_from_eps(TARGET_EPSILON, config.dp.delta)
    if mu_tot_target <= mu1:
        raise ValueError(f"Phase I already consumed mu1={mu1:.4f}, exceeding target mu_tot={mu_tot_target:.4f}")
    
    mu2_target = math.sqrt(mu_tot_target**2 - mu1**2)
    mu_0 = find_mu0(mu2_target, total_steps, sample_rate2, RHO_MU)
    
    initial_sigma = dynamic_sigma_schedule(0, total_steps, mu_0, RHO_MU)

    # Make private wrapper
    model, optimizer, dataloader2 = privacy_engine.make_private(
        module=model,
        optimizer=base_optimizer,
        data_loader=dataloader2,
        max_grad_norm=config.dp.max_grad_norm,
        noise_multiplier=initial_sigma,
        noise_multiplicity=config.train.num_noise_sample,
        is_c1=not is_notc1,
    )

    ema = ExponentialMovingAverage(model.parameters(), decay=config.train.ema_rate)
    step_ref = [0]
    optimizer.attach_step_hook(tensorboard_dp_hook(writer, step_ref))

    accountant = OnlineGDPAccountant(sample_rate=sample_rate2, delta=config.dp.delta, mu1=mu1)
    N2 = 0

    # PREDICT FINAL EPSILON (Sanity Check that Binary Search worked)
    _sum_exp = 0.0
    for _t in range(total_steps):
        _sig = dynamic_sigma_schedule(_t, total_steps, mu_0, RHO_MU)
        _sum_exp += gdp_increment(_sig)
        
    _mu2_final = sample_rate2 * math.sqrt(_sum_exp)
    _mu_tot_final = math.sqrt(mu1**2 + _mu2_final**2)
    _expected_final_eps = eps_from_mu(_mu_tot_final, config.dp.delta)
    
    predict_msg = (f"========== [GDP PREDICTION] ==========\n"
                   f"Math-Based Schedule Targeting Epsilon: {TARGET_EPSILON}\n"
                   f"Calculated mu_0 = {mu_0:.6f} via Binary Search\n"
                   f"Expected final epsilon after {total_steps} steps: {_expected_final_eps:.4f}\n"
                   f"======================================")
    print(predict_msg)
    logging.info(predict_msg)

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

                # Algorithm 1: Update dynamic sigma
                sigma_t = dynamic_sigma_schedule(
                    step=min(N2, total_steps - 1),
                    total_steps=total_steps,
                    mu_0=mu_0,
                    rho_mu=RHO_MU
                )
                set_sigma(sigma_t)

                loss = trainer(model, X, y, phase="2")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                if not optimizer._is_last_step_skipped:
                    dp_step = step_ref[0]
                    writer.add_scalar("train/dp_loss", loss.item(), dp_step)

                    mu2, mu_tot, eps = accountant.step(sigma_t)
                    last_eps = eps

                    writer.add_scalar("dp/sigma", sigma_t, N2)
                    writer.add_scalar("dp/epsilon_total", eps, N2)

                    if (N2 % LOG_EVERY_N_DP_STEPS) == 0:
                        logging.info(f"[DP] step={N2:5d} | sigma={sigma_t:.3f} | muTot={mu_tot:.3f} | epsTot={eps:.3f}")

                    ema.update(model.parameters())
                    N2 += 1

                all_loss += loss.item()
                step += 1

        all_loss /= max(step, 1)
        logging.info(f"Epoch{epoch+1}: loss2 {all_loss:.6f}")
        return last_eps

    def save_step(epoch):
        if (epoch + 1) % 10 != 0 or epoch + 1 != config.train.epochs2:
            return
        torch.save(model._module.state_dict(), savedir / f"model_{epoch + 1}.ckpt")
        torch.save(model._module.state_dict(), savedir / "model.ckpt")
        ema.store(model.parameters())
        ema.copy_to(model.parameters())
        torch.save(model._module.state_dict(), savedir / f"ema_{epoch + 1}.ckpt")
        torch.save(model._module.state_dict(), savedir / "ema.ckpt")
        ema.restore(model.parameters())

    def test_step(epoch):
        ema.store(model.parameters())
        ema.copy_to(model.parameters())
        image = sample_example_image(model, config)
        save_image(image, samples_dir / f"{epoch + 1}.png")
        ema.restore(model.parameters())

    def final_step(num_samples=60000, synthesis_name="synthesis.npz"):
        model.eval()
        ema.store(model.parameters())
        ema.copy_to(model.parameters())
        
        images, labels = sample_images(model, config, num_samples=num_samples)
        
        (workdir / "evaluation").mkdir(exist_ok=True)
        np.savez(
            workdir / "evaluation" / synthesis_name,
            data=images.numpy(),
            labels=labels.numpy(),
        )

        try:
            if pretrained_mlp is not None and pretrained_resnet is not None:
                syn_dataset = TensorDataset(images, labels)
                syn_loader = DataLoader(syn_dataset, batch_size=256, shuffle=False)
                mlp_acc = evaluate_classifier(pretrained_mlp, syn_loader, device)
                resnet_acc = evaluate_classifier(pretrained_resnet, syn_loader, device)
                print(f"Synthetic Accuracy | MLP: {mlp_acc*100:.2f}% | ResNet18: {resnet_acc*100:.2f}%")
        except Exception as e:
            logging.warning(f"Failed to evaluate TRTS: {e}")

        ema.restore(model.parameters())
        model.train()

    logging.info("Training Phase II only with mathematically rigorous dynamic sigma...")
    target_epsilons = [1.0, 4.0, 7.0]

    for epoch in range(config.train.epochs2):
        last_eps = train_private(epoch)
        
        # Predict epsilon for NEXT epoch using algorithm 1
        next_sum_exp = accountant.sum_exp
        start_step = (epoch + 1) * len(dataloader2)
        end_step = min(start_step + len(dataloader2), total_steps)
        
        for s in range(start_step, end_step):
            sig_t = dynamic_sigma_schedule(min(s, total_steps - 1), total_steps, mu_0, RHO_MU)
            next_sum_exp += gdp_increment(float(sig_t))
            
        next_mu2 = accountant.q * math.sqrt(next_sum_exp)
        next_mu_tot = math.sqrt(accountant.mu1**2 + next_mu2**2)
        next_eps = eps_from_mu(next_mu_tot, accountant.delta)
        
        logging.info(f"Epoch {epoch+1}/{config.train.epochs2} | Current Eps: {last_eps:.4f} | Predicted Next Eps: {next_eps:.4f}")

        with torch.no_grad():
            test_step(epoch)
            save_step(epoch)
            triggered_synthesis = False

            for t_eps in list(target_epsilons):
                if next_eps >= t_eps:
                    final_step(num_samples=10000, synthesis_name=f"synthesis_eps_{t_eps}_epoch_{epoch+1}.npz")
                    target_epsilons.remove(t_eps)
                    triggered_synthesis = True
                    break  

            if not triggered_synthesis and (epoch + 1) % 10 == 0:
                final_step(num_samples=10000, synthesis_name=f"synthesis_epoch_{epoch+1}.npz")

        if (last_eps is not None) and (last_eps >= EPS_TRIGGER):
            print(f"[STOP] eps≈{last_eps:.3f} >= {EPS_TRIGGER}. Running synthesis now.")
            final_step(num_samples=60000, synthesis_name="eps10_synthesis.npz")
            break

    logging.info("Training complete")
    final_step(num_samples=60000, synthesis_name="synthesis_final.npz")