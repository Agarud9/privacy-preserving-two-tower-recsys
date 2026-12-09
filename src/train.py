"""Deterministic training loop supporting standard Adam and Opacus DP-SGD."""

from __future__ import annotations

import random
import time
import warnings
from dataclasses import dataclass
from typing import List, Literal, Optional

import numpy as np
import torch
import torch.nn.functional as F
from opacus import PrivacyEngine
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.model import validate_for_dp


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


@dataclass(frozen=True)
class TrainConfig:
    """Training hyperparameters for standard and DP-SGD experiments."""

    epochs: int = 15
    batch_size: int = 512
    lr: float = 3e-3
    weight_decay: float = 1e-4
    optimizer_name: Literal["adam", "sgd"] = "adam"
    momentum: float = 0.9
    use_cosine_schedule: bool = False
    use_dp: bool = False
    target_epsilon: Optional[float] = None
    target_delta: float = 1e-6
    max_grad_norm: float = 1.0
    seed: int = 42
    device: str = "cpu"


@dataclass
class TrainResult:
    """Outputs of a single recommender training run."""

    model: nn.Module
    epoch_losses: List[float]
    final_train_loss: float
    train_time_sec: float
    achieved_epsilon: Optional[float]
    delta: Optional[float]
    noise_multiplier: Optional[float]


def train_recommender(
    model: nn.Module,
    train_dataset: Dataset,
    config: TrainConfig,
) -> TrainResult:
    """Train a ``TwoTowerRecommender`` using standard Adam or Opacus DP-SGD."""
    set_seed(config.seed)
    torch_device = torch.device(config.device)
    model = model.to(torch_device)

    loader_gen = torch.Generator()
    loader_gen.manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=False,
        generator=loader_gen,
    )

    if config.optimizer_name == "adam":
        optimizer: torch.optim.Optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
    elif config.optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config.lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    else:
        raise ValueError(f"Unsupported optimizer_name: {config.optimizer_name}")

    criterion: nn.Module = nn.BCEWithLogitsLoss()

    privacy_engine: Optional[PrivacyEngine] = None
    noise_multiplier: Optional[float] = None

    if config.use_dp:
        if config.target_epsilon is None:
            raise ValueError("target_epsilon must be set when use_dp=True.")
        validate_for_dp(model)
        privacy_engine = PrivacyEngine(accountant="rdp", secure_mode=False)
        model, optimizer, criterion, train_loader = (
            privacy_engine.make_private_with_epsilon(
                module=model,
                optimizer=optimizer,
                criterion=criterion,
                data_loader=train_loader,
                epochs=config.epochs,
                target_epsilon=config.target_epsilon,
                target_delta=config.target_delta,
                max_grad_norm=config.max_grad_norm,
                grad_sample_mode="ghost",
            )
        )
        noise_multiplier = float(optimizer.noise_multiplier)

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.epochs
        )
        if config.use_cosine_schedule
        else None
    )

    epoch_losses: List[float] = []
    start_time = time.perf_counter()

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*Full backward hook is firing.*",
            category=UserWarning,
        )
        for _ in range(config.epochs):
            model.train()
            running_loss = 0.0
            n_samples = 0

            for batch in train_loader:
                (
                    genre_profile,
                    age_scaled,
                    age_bucket,
                    gender,
                    occupation,
                    zip_code,
                    item_id,
                    item_genre,
                    labels,
                ) = [tensor.to(torch_device) for tensor in batch]

                if len(labels) == 0:
                    continue

                optimizer.zero_grad()
                logits = model(
                    genre_profile=genre_profile,
                    age_scaled=age_scaled,
                    age_bucket=age_bucket,
                    gender=gender,
                    occupation=occupation,
                    zip_code=zip_code,
                    item_id=item_id,
                    item_genre=item_genre,
                )
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

                batch_len = len(labels)
                raw_bce = float(
                    F.binary_cross_entropy_with_logits(
                        logits.detach(), labels
                    ).item()
                )
                running_loss += raw_bce * batch_len
                n_samples += batch_len

            if scheduler is not None:
                scheduler.step()

            epoch_loss = running_loss / max(n_samples, 1)
            epoch_losses.append(epoch_loss)

    train_time_sec = time.perf_counter() - start_time

    achieved_epsilon: Optional[float] = None
    delta_out: Optional[float] = None
    if privacy_engine is not None:
        achieved_epsilon = float(
            privacy_engine.get_epsilon(delta=config.target_delta)
        )
        delta_out = float(config.target_delta)

    # Unwrap Opacus GradSampleModule to return the clean standard nn.Module
    unwrapped_model = getattr(model, "_module", model)
    unwrapped_model.eval()

    return TrainResult(
        model=unwrapped_model,
        epoch_losses=epoch_losses,
        final_train_loss=float(epoch_losses[-1]),
        train_time_sec=float(train_time_sec),
        achieved_epsilon=achieved_epsilon,
        delta=delta_out,
        noise_multiplier=noise_multiplier,
    )
