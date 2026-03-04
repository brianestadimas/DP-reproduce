from torchvision.utils import save_image
import torch
import numpy as np
import logging
from tqdm import tqdm

from src.trainers import DPPromiseTrainer
from src.trainers import VanillaDDPMTrainer
from src.ema import ExponentialMovingAverage
from src.utils import sample_example_image
from src.utils import sample_images
from torch.utils.data import TensorDataset, DataLoader
from src.tstr import evaluate_classifier

import importlib
opacus = importlib.import_module('src.opacus')

from opacus.data_loader import DPDataLoader
from opacus.utils.batch_memory_manager import BatchMemoryManager
from opacus import PrivacyEngine
from src.mechanisms import compute_mu1_from_config, compute_mu2_scheduled_from_config, eps_from_mu_total

def train_ddpm(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    dataloader,
    *,
    workdir,
    config,
):
    # Preparation
    savedir = workdir / "checkpoints"
    savedir.mkdir(exist_ok=True)

    samples_dir = workdir / "samples"
    samples_dir.mkdir(exist_ok=True)

    device = next(model.parameters()).device
    trainer = VanillaDDPMTrainer(config).to(device)
    ema = ExponentialMovingAverage(
        model.parameters(),
        decay=config.train.ema_rate,
    )

    # Training step
    def train_step():
        model.train()
        metrics = {"loss": 0}

        for X, y in tqdm(dataloader):
            X = X.to(device)
            if config.data.class_condition:
                y = y.to(device) + 1
            else:
                y = torch.zeros_like(y, dtype=torch.long).to(device)
            loss = trainer(model, X, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            metrics["loss"] += loss.item()
            ema.update(model.parameters())

        for key in metrics:
            metrics[key] /= len(dataloader)

        return metrics

    # Test step
    def test_step(epoch):
        model.eval()
        ema.store(model.parameters())
        ema.copy_to(model.parameters())
        images = sample_example_image(model, config)
        save_image(images, samples_dir / f"{epoch + 1}.png")
        ema.restore(model.parameters())

    def save_step(epoch):
        torch.save(model.module.state_dict(),
                   savedir / f"model_{epoch+1}.ckpt")
        ema.store(model.parameters())
        ema.copy_to(model.parameters())
        torch.save(model.module.state_dict(), savedir / f"ema_{epoch+1}.ckpt")
        ema.restore(model.parameters())

    save_step(-1)
    test_step(-1)

    # Training loop
    for epoch in range(config.train.epochs):
        metrics = train_step()
        logging.info(f"Epoch{epoch+1}: {metrics}")
        with torch.no_grad():
            if (epoch + 1) % 10 == 0:
                save_step(epoch)
            test_step(epoch)


def train_dp_promise(
    model: torch.nn.Module,
    dataloader1,
    dataloader2,
    *,
    config,
    workdir,
    is_notc1=False,
    pretrained_mlp=None,
    pretrained_resnet=None,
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
        logging.info(f"Epoch{epoch+1}: loss1 {all_loss}")

    logging.info("Training Phase I...")

    # Phase I training loop
    for epoch in range(config.train.epochs1):
        train_non_private()

    ema.copy_to(model.parameters())
    # ---------------------------------------------------------
    # GDP ACCOUNTING: Calculate Phase I cost (mu1)
    # ---------------------------------------------------------
    mu1, prob1, niter1 = compute_mu1_from_config(config)
    logging.info(f"[GDP Phase I] mu1: {mu1:.6f}, prob1: {prob1:.6f}, niter1: {niter1}")

    # Phase II
    optimizer = torch.optim.Adam(model.parameters(), lr=config.train.lr2)
    ema = ExponentialMovingAverage(
        model.parameters(),
        decay=config.train.ema_rate,
    )

    N2 = 0
    model, optimizer, dataloader2 = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=dataloader2,
        max_grad_norm=config.dp.max_grad_norm,
        noise_multiplier=config.dp.sigma,
        noise_multiplicity=config.train.num_noise_sample,
        is_c1=not is_notc1,
    )

    # List to track the noise multipliers used at each valid DP step
    sigma_history = []
    def train_private(epoch):
        all_loss = 0
        step = 0
        nonlocal N2
        model.train()
        with BatchMemoryManager(
                data_loader=dataloader2,
                max_physical_batch_size=config.train.max_physical_batch_size,
                optimizer=optimizer) as memory_safe_dataloader:
            for X, y in tqdm(memory_safe_dataloader):
                X = X.to(device)
                if config.data.class_condition:
                    y = y.to(device) + 1
                else:
                    y = torch.zeros_like(y, dtype=torch.long).to(device)
                loss = trainer(model, X, y, phase="2")

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                prev_N2 = N2
                N2 += int(not optimizer._is_last_step_skipped)
                if N2 != prev_N2:
                    current_sigma = config.dp.sigma
                    sigma_history.append(current_sigma)

                if not optimizer._is_last_step_skipped:
                    ema.update(model.parameters())

                all_loss += loss.item()
                step += 1
        all_loss /= step
        logging.info(f"Epoch{epoch+1}: loss1 {all_loss}")

    def save_step(epoch):
        if (epoch + 1) % 10 != 0 or epoch + 1 != config.train.epochs2:
            return
        torch.save(
            model._module.state_dict(),
            savedir / f"model_{epoch + 1}.ckpt",
        )
        torch.save(
            model._module.state_dict(),
            savedir / f"model.ckpt",
        )
        ema.store(model.parameters())
        ema.copy_to(model.parameters())
        torch.save(
            model._module.state_dict(),
            savedir / f"ema_{epoch + 1}.ckpt",
        )
        torch.save(
            model._module.state_dict(),
            savedir / f"ema.ckpt",
        )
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
        np.savez(workdir / "evaluation" / synthesis_name,
                 data=images.numpy(), labels=labels.numpy())
        
        # ---------------------------------------------------------
        # Evaluate Synthetic Data Accuracy (TRTS)
        # ---------------------------------------------------------
        try:
            if pretrained_mlp is not None and pretrained_resnet is not None:
                logging.info(f"Evaluating TRTS accuracy for {synthesis_name}...")
                
                syn_dataset = TensorDataset(images, labels)
                syn_loader = DataLoader(syn_dataset, batch_size=256, shuffle=False)
                
                # Fast inference
                mlp_acc = evaluate_classifier(pretrained_mlp, syn_loader, device)
                resnet_acc = evaluate_classifier(pretrained_resnet, syn_loader, device)
                
                logging.info(f"Synthetic Accuracy | MLP: {mlp_acc*100:.2f}% | ResNet18: {resnet_acc*100:.2f}%")
        except:
            pass

        ema.restore(model.parameters())
        model.train()


    logging.info("Training Phase II...")
    # Targets for epsilon-triggered synthesis
    target_epsilons = [1.0, 4.0, 7.0]

    # Phase II training loop
    for epoch in range(config.train.epochs2):
        train_private(epoch)
        # ---------------------------------------------------------
        # GDP ACCOUNTING: Calculate total current epsilon
        # ---------------------------------------------------------
        mu2, prob2, niter2 = compute_mu2_scheduled_from_config(config, sigma_history)
        mu_tot, current_eps = eps_from_mu_total(mu1, mu2, config.dp.delta)
        
        logging.info(f"Epoch {epoch+1} / {config.train.epochs2} | Current Epsilon: {current_eps:.4f} "
                     f"(mu1={mu1:.4f}, mu2={mu2:.4f}, mu_tot={mu_tot:.4f}, total_steps={niter2}, delta={config.dp.delta})")
        
        current_sigma = getattr(optimizer, 'noise_multiplier', config.dp.sigma)
        next_sigma_history = sigma_history + [current_sigma] * len(dataloader2)
        next_mu2, _, _ = compute_mu2_scheduled_from_config(config, next_sigma_history)
        _, next_eps = eps_from_mu_total(mu1, next_mu2, config.dp.delta)
        
        logging.info(f"Epoch {epoch+1}/{config.train.epochs2} | Current Eps: {current_eps:.4f} | Predicted Next Eps: {next_eps:.4f}")
        
        with torch.no_grad():   
            test_step(epoch)
            save_step(epoch)
            triggered_synthesis = False

            # 3. Trigger synthesis if the NEXT epoch will cross the target
            # This guarantees we synthesize strictly BEFORE 1.0, 4.0, and 7.0
            for t_eps in list(target_epsilons):
                if next_eps >= t_eps:
                    final_step(num_samples=10000, synthesis_name=f"synthesis_eps_{t_eps}_epoch_{epoch+1}.npz")
                    target_epsilons.remove(t_eps)
                    triggered_synthesis = True
                    break  

            if not triggered_synthesis and (epoch + 1) % 3 == 0:
                final_step(num_samples=10000, synthesis_name=f"synthesis_epoch_{epoch+1}.npz")

    logging.info("Training complete")
    logging.info("Saving synthesis...")
    final_step()