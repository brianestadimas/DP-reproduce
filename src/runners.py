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
opacus = importlib.import_module('src.opacus')

from opacus.data_loader import DPDataLoader
from opacus.utils.batch_memory_manager import BatchMemoryManager
from opacus import PrivacyEngine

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

        # ---------------------------
        # SGD diagnostics (momentum)
        # ---------------------------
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

        # ---------------------------
        # DP noise diagnostics
        # ---------------------------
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
    writer = SummaryWriter(log_dir=workdir / "tensorboard")
    global_step = 0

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

    # ema.copy_to(model.parameters())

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
    step_ref = [0]  # mutable counter
    optimizer.attach_step_hook(
        tensorboard_dp_hook(writer, step_ref)
    )


    def train_private(epoch):
        all_loss = 0
        step = 0
        model.train()
        nonlocal N2
        with BatchMemoryManager(
                data_loader=dataloader2,
                max_physical_batch_size=config.train.max_physical_batch_size,
                optimizer=optimizer) as memory_safe_dataloader:
            print(len(memory_safe_dataloader))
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
                if not optimizer._is_last_step_skipped:
                    dp_step = step_ref[0]  # current step number (before hook increments)
                    writer.add_scalar("train/dp_loss", loss.item(), dp_step)


                prev_N2 = N2
                N2 += int(not optimizer._is_last_step_skipped)
                if N2 != prev_N2:
                    print("N2:", N2)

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

    logging.info("Training Phase II...")

    # Phase II training loop
    for epoch in range(config.train.epochs2):
        train_private(epoch)
        with torch.no_grad():
            test_step(epoch)
            save_step(epoch)

    logging.info("Training complete")

    def final_step():
        images, labels = sample_images(model, config, num_samples=60000)

        (workdir / "evaluation").mkdir(exist_ok=True)
        synthesis_name = f"synthesis.npz"
        np.savez(workdir / "evaluation" / synthesis_name,
                 data=images.numpy(), labels=labels.numpy())

    logging.info("Saving synthesis...")
    final_step()
