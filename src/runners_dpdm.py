from torchvision.utils import save_image
import torch
import numpy as np
import logging
from tqdm import tqdm

from src.trainers import DPPromiseTrainer
from src.ema import ExponentialMovingAverage
from src.utils import sample_example_image, sample_images
from torch.utils.data import TensorDataset, DataLoader
from src.tstr import evaluate_classifier

import importlib
opacus = importlib.import_module('src.opacus')

from opacus.data_loader import DPDataLoader
from opacus.utils.batch_memory_manager import BatchMemoryManager
from opacus import PrivacyEngine


def _predict_final_epsilon_like_opacus(
    *,
    accountant: str,
    dataset_size: int,
    batch_size: int,
    epochs: int,
    sigma: float,
    delta: float,
):
    """
    Simulate the Opacus accountant *before training* to predict final epsilon.

    Assumes 1 accountant.step() per optimizer step (logical batch).
    If your src.opacus uses `noise_multiplicity` to step the accountant multiple
    times per optimizer step, prediction may differ from runtime eps.
    """
    pe = PrivacyEngine(accountant=accountant)
    acc = pe.accountant

    steps_per_epoch = dataset_size // batch_size
    total_steps = steps_per_epoch * epochs
    sample_rate = batch_size / dataset_size

    for _ in range(total_steps):
        acc.step(noise_multiplier=sigma, sample_rate=sample_rate)

    eps = acc.get_epsilon(delta)
    return eps, total_steps, steps_per_epoch, sample_rate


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

    # -----------------------------
    # Use Opacus accountant (DPDM-style)
    # -----------------------------
    accountant = getattr(config.dp, "accountant", "rdp")  # "rdp" or "prv"
    privacy_engine = PrivacyEngine(accountant=accountant)
    logging.info(f"[Opacus] Using accountant='{accountant}'")

    device = next(model.parameters()).device
    trainer = DPPromiseTrainer(config).to(device)

    # -----------------------------
    # Phase I (non-private)
    # -----------------------------
    optimizer = torch.optim.Adam(model.parameters(), lr=config.train.lr1)
    ema = ExponentialMovingAverage(model.parameters(), decay=config.train.ema_rate)

    dataloader1 = DPDataLoader.from_data_loader(dataloader1)

    def train_non_private(epoch):
        model.train()
        total_loss, n = 0.0, 0
        for X, y in tqdm(dataloader1, desc=f"Phase I | epoch {epoch+1}"):
            X = X.to(device)
            y = torch.zeros_like(y, dtype=torch.long).to(device)

            loss = trainer(model, X, y, phase="1")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            ema.update(model.parameters())

            total_loss += loss.item()
            n += 1

        logging.info(f"[Phase I] epoch {epoch+1} | loss={total_loss/max(n,1):.6f}")

    logging.info("Training Phase I...")
    for epoch in range(config.train.epochs1):
        train_non_private(epoch)

    # Start Phase II from EMA weights (your original behavior)
    ema.copy_to(model.parameters())

    # -----------------------------
    # Phase II (private) - PRE-LOG FINAL EPSILON BUDGET
    # -----------------------------
    dataset_size = len(dataloader2.dataset) if hasattr(dataloader2, "dataset") else None
    if dataset_size is None:
        raise ValueError("Could not infer dataset_size from dataloader2.dataset")

    batch_size = int(config.train.batch_size2)
    epochs = int(config.train.epochs2)
    sigma = float(config.dp.sigma)
    delta = float(config.dp.delta)

    try:
        pred_eps, total_steps, steps_per_epoch, sample_rate = _predict_final_epsilon_like_opacus(
            accountant=accountant,
            dataset_size=dataset_size,
            batch_size=batch_size,
            epochs=epochs,
            sigma=sigma,
            delta=delta,
        )
        logging.info(
            "[DP BUDGET PREDICTION]\n"
            f" dataset_size    = {dataset_size}\n"
            f" batch_size      = {batch_size}\n"
            f" sample_rate(q)  = {sample_rate:.8f}\n"
            f" steps/epoch     = {steps_per_epoch}\n"
            f" total_steps     = {total_steps}\n"
            f" sigma           = {sigma}\n"
            f" delta           = {delta}\n"
            f" predicted_eps   = {pred_eps:.4f}  (after {epochs} epochs)"
        )
    except Exception as e:
        logging.warning(f"[DP BUDGET PREDICTION] Failed: {repr(e)}")

    optimizer = torch.optim.Adam(model.parameters(), lr=config.train.lr2)
    ema = ExponentialMovingAverage(model.parameters(), decay=config.train.ema_rate)

    model, optimizer, dataloader2 = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=dataloader2,
        max_grad_norm=config.dp.max_grad_norm,
        noise_multiplier=config.dp.sigma,
        noise_multiplicity=config.train.num_noise_sample,  # DPDM-style hook in your src.opacus
        is_c1=not is_notc1,
    )

    try:
        eps0 = privacy_engine.get_epsilon(config.dp.delta)
        logging.info(f"[Opacus] eps at start of Phase II: {eps0:.6f} (delta={config.dp.delta})")
    except Exception as e:
        logging.warning(f"[Opacus] Could not read eps at start: {repr(e)}")

    def test_step(epoch):
        model.eval()
        ema.store(model.parameters())
        ema.copy_to(model.parameters())
        image = sample_example_image(model, config)
        save_image(image, samples_dir / f"{epoch + 1}.png")
        ema.restore(model.parameters())
        model.train()

    def save_step(epoch):
        if ((epoch + 1) % 10 != 0) and ((epoch + 1) != config.train.epochs2):
            return

        torch.save(model._module.state_dict(), savedir / f"model_{epoch + 1}.ckpt")
        torch.save(model._module.state_dict(), savedir / "model.ckpt")

        ema.store(model.parameters())
        ema.copy_to(model.parameters())
        torch.save(model._module.state_dict(), savedir / f"ema_{epoch + 1}.ckpt")
        torch.save(model._module.state_dict(), savedir / "ema.ckpt")
        ema.restore(model.parameters())

    def final_step(num_samples=60000, synthesis_name="synthesis.npz"):
        model.eval()
        ema.store(model.parameters())
        ema.copy_to(model.parameters())

        images, labels = sample_images(model, config, num_samples=num_samples)

        (workdir / "evaluation").mkdir(exist_ok=True)
        np.savez(workdir / "evaluation" / synthesis_name,
                 data=images.numpy(), labels=labels.numpy())

        # -----------------------------
        # TRTS / TRTS-like accuracy evaluation (your original behavior)
        # -----------------------------
        try:
            if pretrained_mlp is not None and pretrained_resnet is not None:
                logging.info(f"Evaluating TRTS accuracy for {synthesis_name}...")

                syn_dataset = TensorDataset(images, labels)
                syn_loader = DataLoader(syn_dataset, batch_size=256, shuffle=False)

                mlp_acc = evaluate_classifier(pretrained_mlp, syn_loader, device)
                resnet_acc = evaluate_classifier(pretrained_resnet, syn_loader, device)

                logging.info(f"Synthetic Accuracy | MLP: {mlp_acc*100:.2f}% | ResNet18: {resnet_acc*100:.2f}%")
        except Exception as e:
            logging.warning(f"TRTS eval failed: {repr(e)}")

        ema.restore(model.parameters())
        model.train()

    def train_private(epoch):
        model.train()
        total_loss, n = 0.0, 0

        with BatchMemoryManager(
            data_loader=dataloader2,
            max_physical_batch_size=config.train.max_physical_batch_size,
            optimizer=optimizer,
        ) as memory_safe_dataloader:

            for X, y in tqdm(memory_safe_dataloader, desc=f"Phase II | epoch {epoch+1}"):
                X = X.to(device)
                if config.data.class_condition:
                    y = y.to(device)
                else:
                    y = torch.zeros_like(y, dtype=torch.long).to(device)

                loss = trainer(model, X, y, phase="2")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                if not optimizer._is_last_step_skipped:
                    ema.update(model.parameters())

                total_loss += loss.item()
                n += 1

        eps = privacy_engine.get_epsilon(config.dp.delta)
        logging.info(
            f"[Phase II] epoch {epoch+1}/{config.train.epochs2} | "
            f"loss={total_loss/max(n,1):.6f} | eps={eps:.4f} (delta={config.dp.delta})"
        )

    logging.info("Training Phase II...")
    test_step(-1)
    save_step(-1)

    for epoch in range(config.train.epochs2):
        train_private(epoch)
        with torch.no_grad():
            test_step(epoch)
            save_step(epoch)

            if (epoch + 1) % 10 == 0:
                final_step(num_samples=10000, synthesis_name=f"synthesis_epoch_{epoch+1}.npz")

    try:
        eps_final = privacy_engine.get_epsilon(config.dp.delta)
        logging.info(f"[Opacus] FINAL eps after Phase II: {eps_final:.4f} (delta={config.dp.delta})")
    except Exception as e:
        logging.warning(f"[Opacus] Could not read final eps: {repr(e)}")

    logging.info("Training complete. Saving final synthesis...")
    final_step()