from torchvision.utils import save_image
import torch
import numpy as np
import logging
from tqdm import tqdm
from copy import deepcopy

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

from torch.utils.data import Subset, DataLoader
import math
import random


# =========================
# Centralized baselines
# =========================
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

    # Phase II
    optimizer = torch.optim.Adam(model.parameters(), lr=config.train.lr2)
    ema = ExponentialMovingAverage(
        model.parameters(),
        decay=config.train.ema_rate,
    )

    model, optimizer, dataloader2 = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=dataloader2,
        max_grad_norm=config.dp.max_grad_norm,
        noise_multiplier=config.dp.sigma,
        noise_multiplicity=config.train.num_noise_sample,
    )

    def train_private(epoch):
        all_loss = 0
        step = 0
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


# =========================
# Federated + DP (FedAvg)
# =========================

def _clone_model_structure(model: torch.nn.Module) -> torch.nn.Module:
    # Make a fresh model with the same architecture (state dict will be copied in)
    new_model = deepcopy(model)
    for p in new_model.parameters():
        p.data = p.data.clone()
    return new_model


def _model_state_dict_cpu(m: torch.nn.Module):
    base = getattr(m, "_module", m)  # opacus wraps with _module
    return {k: v.detach().cpu() for k, v in base.state_dict().items()}


def _load_state_dict(m: torch.nn.Module, sd):
    base = getattr(m, "_module", m)
    base.load_state_dict(sd, strict=True)


def _partition_dataset(dataset, num_clients: int, seed: int):
    rng = np.random.RandomState(seed)
    indices = np.arange(len(dataset))
    rng.shuffle(indices)
    shards = np.array_split(indices, num_clients)
    subsets = [Subset(dataset, shard.tolist()) for shard in shards]
    return subsets


def _make_client_loaders_from_global(dataloader, num_clients, batch_size, num_workers):
    dataset = dataloader.dataset
    # Preserve reproducibility
    seed = getattr(dataloader, "generator", None)
    if seed is None:
        seed_val = 123
    else:
        try:
            # PyTorch Generator → best effort seed extraction
            seed_val = seed.initial_seed()
        except Exception:
            seed_val = 123

    subsets = _partition_dataset(dataset, num_clients, seed_val)
    client_loaders = []
    for ds in subsets:
        client_loaders.append(
            DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                drop_last=False,
                pin_memory=True,
            )
        )
    return client_loaders


def _fedavg(state_dicts, weights):
    """Weighted FedAvg over list of state_dicts."""
    assert len(state_dicts) == len(weights) and len(state_dicts) > 0
    agg = {}
    total_w = float(sum(weights))
    for k in state_dicts[0].keys():
        agg_k = None
        for sd, w in zip(state_dicts, weights):
            tensor = sd[k].float()
            if agg_k is None:
                agg_k = tensor * (w / total_w)
            else:
                agg_k += tensor * (w / total_w)
        agg[k] = agg_k
    return agg


def _count_examples_from_loader(loader):
    try:
        # If the dataset has __len__
        return len(loader.dataset)
    except Exception:
        # Fallback: approximate by batches × batch_size
        return len(loader) * loader.batch_size


def train_fedavg_dp_promise(
    model: torch.nn.Module,
    dataloader1_global,   # Phase I (non-private) global loader (used only to split evenly)
    dataloader2_global,   # Phase II (private) global loader (used only to split evenly)
    *,
    config,
    workdir,
):
    """
    Two-phase federated training:
      - Phase I: local non-private training (warmup) on each client
      - Phase II: local DP training with Opacus on each client
    Aggregation: FedAvg (weighted by client sample counts)
    """
    assert hasattr(config, "fed"), "Missing fed config section"

    # Dirs
    savedir = workdir / "checkpoints"
    savedir.mkdir(exist_ok=True)

    samples_dir = workdir / "samples"
    samples_dir.mkdir(exist_ok=True)

    device = next(model.parameters()).device
    trainer = DPPromiseTrainer(config).to(device)

    # Global EMA maintained at the server
    server_ema = ExponentialMovingAverage(
        model.parameters(),
        decay=config.train.ema_rate,
    )

    # -------------------------
    # Build client loaders
    # -------------------------
    num_clients = config.fed.num_clients
    clients_per_round = config.fed.clients_per_round

    client_loaders_phase1 = _make_client_loaders_from_global(
        dataloader1_global,
        num_clients=num_clients,
        batch_size=config.train.batch_size1,
        num_workers=config.data.num_workers,
    )
    client_loaders_phase2 = _make_client_loaders_from_global(
        dataloader2_global,
        num_clients=num_clients,
        batch_size=config.train.batch_size2,
        num_workers=config.data.num_workers,
    )

    # Helper: evaluation & checkpoint
    def server_test_and_save(epoch_idx: int, final: bool = False):
        model.eval()
        server_ema.store(model.parameters())
        server_ema.copy_to(model.parameters())
        image = sample_example_image(model, config)
        save_image(image, samples_dir / f"{epoch_idx + 1}.png")
        # Only save at milestones or final
        if final or ((epoch_idx + 1) % 10 == 0):
            torch.save(model.state_dict(), savedir / (f"model_{epoch_idx + 1}.ckpt" if not final else "model.ckpt"))
            torch.save(model.state_dict(), savedir / "model.ckpt")
            torch.save(model.state_dict(), savedir / (f"ema_{epoch_idx + 1}.ckpt" if not final else "ema.ckpt"))
            torch.save(model.state_dict(), savedir / "ema.ckpt")
        server_ema.restore(model.parameters())

    # -------------------------
    # Phase I: Non-private FL
    # -------------------------
    rounds1 = config.fed.rounds1
    local_epochs1 = config.fed.local_epochs1

    logging.info("Federated Phase I (non-private) ...")
    for r in range(rounds1):
        # Select clients (here: all clients for fair comparison)
        client_indices = list(range(num_clients))
        random.seed(config.train.seed + r)
        random.shuffle(client_indices)
        client_indices = client_indices[:clients_per_round]

        local_states = []
        local_weights = []

        for cid in client_indices:
            # Clone a local model and load current global weights
            local_model = _clone_model_structure(model).to(device)
            _load_state_dict(local_model, model.state_dict())
            optimizer = torch.optim.Adam(local_model.parameters(), lr=config.train.lr1)

            # Train locally
            local_loader = DPDataLoader.from_data_loader(client_loaders_phase1[cid])
            local_model.train()
            for _ in range(local_epochs1):
                all_loss = 0.0
                steps = 0
                for X, y in tqdm(local_loader, desc=f"P1 Client {cid} Round {r+1}"):
                    X = X.to(device)
                    y = torch.zeros_like(y, dtype=torch.long).to(device)
                    loss = trainer(local_model, X, y, phase="1")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    all_loss += loss.item()
                    steps += 1
                logging.info(f"[Phase I] round {r+1} client {cid} loss={all_loss/max(steps,1):.4f}")

            # Collect state and weight
            local_states.append(_model_state_dict_cpu(local_model))
            local_weights.append(_count_examples_from_loader(client_loaders_phase1[cid]))

        # Aggregate
        agg_state = _fedavg(local_states, local_weights)
        _load_state_dict(model, agg_state)
        server_ema.update(model.parameters())

        # Server-side eval/save preview
        with torch.no_grad():
            server_test_and_save(r, final=False)

    # Sync EMA to model before next phase
    server_ema.copy_to(model.parameters())

    # -------------------------
    # Phase II: Private FL
    # -------------------------
    rounds2 = config.fed.rounds2
    local_epochs2 = config.fed.local_epochs2

    logging.info("Federated Phase II (private, Opacus) ...")
    for r in range(rounds2):
        client_indices = list(range(num_clients))
        random.seed(config.train.seed + 10000 + r)
        random.shuffle(client_indices)
        client_indices = client_indices[:clients_per_round]

        local_states = []
        local_weights = []

        for cid in client_indices:
            # Local model with global init
            local_model = _clone_model_structure(model).to(device)
            _load_state_dict(local_model, model.state_dict())

            # Optimizer per client
            optimizer = torch.optim.Adam(local_model.parameters(), lr=config.train.lr2)

            # Opacus per client
            local_loader = client_loaders_phase2[cid]
            privacy_engine = PrivacyEngine()
            local_model.train()
            local_model, optimizer, private_loader = privacy_engine.make_private(
                module=local_model,
                optimizer=optimizer,
                data_loader=local_loader,
                max_grad_norm=config.dp.max_grad_norm,
                noise_multiplier=config.dp.sigma,
                noise_multiplicity=config.train.num_noise_sample,
            )

            # Memory-safe batches
            with BatchMemoryManager(
                data_loader=private_loader,
                max_physical_batch_size=config.train.max_physical_batch_size,
                optimizer=optimizer
            ) as memory_safe_loader:
                local_model.train()
                for _ in range(local_epochs2):
                    all_loss = 0.0
                    steps = 0
                    for X, y in tqdm(memory_safe_loader, desc=f"P2 Client {cid} Round {r+1}"):
                        X = X.to(device)
                        if config.data.class_condition:
                            y = y.to(device) + 1
                        else:
                            y = torch.zeros_like(y, dtype=torch.long).to(device)
                        loss = trainer(local_model, X, y, phase="2")
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                        all_loss += loss.item()
                        steps += 1
                    logging.info(f"[Phase II] round {r+1} client {cid} loss={all_loss/max(steps,1):.4f}")

            # Gather client weights/states (unwrap _module for Opacus)
            local_states.append(_model_state_dict_cpu(local_model))
            local_weights.append(_count_examples_from_loader(client_loaders_phase2[cid]))

        # Aggregate
        agg_state = _fedavg(local_states, local_weights)
        _load_state_dict(model, agg_state)
        server_ema.update(model.parameters())

        # Server-side eval/save preview
        with torch.no_grad():
            server_test_and_save(r, final=False)

            # synthesize 60k images every 5 rounds
            if (r) % 4 == 0 or (r + 1 == rounds2):
                logging.info(f"[SYNTHESIS] Generating 60000 samples at round {r+1}")
                server_ema.store(model.parameters())
                server_ema.copy_to(model.parameters())

                images, labels = sample_images(model, config, num_samples=60000)

                outdir = workdir / "evaluation"
                outdir.mkdir(exist_ok=True)

                np.savez(
                    outdir / f"synthesis_round{r+1}.npz",
                    data=images.numpy(),
                    labels=labels.numpy()
                )

                server_ema.restore(model.parameters())

    # -------------------------
    # Final synthesis for FID
    # -------------------------
    logging.info("Saving synthesis for evaluation...")
    server_ema.store(model.parameters())
    server_ema.copy_to(model.parameters())
    images, labels = sample_images(model, config, num_samples=60000)
    (workdir / "evaluation").mkdir(exist_ok=True)
    np.savez(workdir / "evaluation" / "synthesis.npz",
             data=images.numpy(), labels=labels.numpy())
    server_ema.restore(model.parameters())

    logging.info("Federated training complete.")
