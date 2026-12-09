"""Main entry point for running all six privacy-utility experiments.

Executes the full reproducible research pipeline on MovieLens 100K:
1. ``baseline``: full features, no DP protection.
2. ``minimization``: generalized age buckets, no zip code, no gender.
3. ``dp_eps_8``: full features + DP-SGD (target epsilon ~= 8, delta = 1e-6).
4. ``dp_eps_3``: full features + DP-SGD (target epsilon ~= 3, delta = 1e-6).
5. ``dp_eps_1``: full features + DP-SGD (target epsilon ~= 1, delta = 1e-6).
6. ``hybrid_min_dp3``: minimized features + DP-SGD (target epsilon ~= 3, delta = 1e-6).

All real metrics and ROC curves are persisted to ``results/metrics.json`` and
academic figures (300 DPI PNG + PDF) are generated into ``results/figures/``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import opacus
import torch

from src.attack_mia import run_loss_based_attack, run_shadow_classifier_attack
from src.data import InteractionDataset, PreparedData, load_and_preprocess
from src.evaluate import evaluate_ranking
from src.model import FeatureMode, TwoTowerConfig, TwoTowerRecommender
from src.train import TrainConfig, set_seed, train_recommender


@dataclass(frozen=True)
class ExperimentSpec:
    """Definition of a single experimental variant."""

    name: str
    feature_mode: FeatureMode
    use_dp: bool
    target_epsilon: Optional[float]


EXPERIMENT_SPECS: List[ExperimentSpec] = [
    ExperimentSpec(
        name="baseline",
        feature_mode="full",
        use_dp=False,
        target_epsilon=None,
    ),
    ExperimentSpec(
        name="minimization",
        feature_mode="minimized",
        use_dp=False,
        target_epsilon=None,
    ),
    ExperimentSpec(
        name="dp_eps_8",
        feature_mode="full",
        use_dp=True,
        target_epsilon=8.0,
    ),
    ExperimentSpec(
        name="dp_eps_3",
        feature_mode="full",
        use_dp=True,
        target_epsilon=3.0,
    ),
    ExperimentSpec(
        name="dp_eps_1",
        feature_mode="full",
        use_dp=True,
        target_epsilon=1.0,
    ),
    ExperimentSpec(
        name="hybrid_min_dp3",
        feature_mode="minimized",
        use_dp=True,
        target_epsilon=3.0,
    ),
]


def run_single_experiment(
    spec: ExperimentSpec,
    data: PreparedData,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    dp_epochs: int,
    dp_batch_size: int,
    dp_lr: float,
    dp_momentum: float,
    target_delta: float,
    max_grad_norm: float,
    seed: int,
    device: str,
) -> Dict[str, Any]:
    """Train target + shadow models and evaluate ranking and MIA metrics."""
    eff_epochs = dp_epochs if spec.use_dp else epochs
    eff_batch_size = dp_batch_size if spec.use_dp else batch_size
    eff_lr = dp_lr if spec.use_dp else lr
    eff_optimizer = "sgd" if spec.use_dp else "adam"
    eff_cosine = spec.use_dp

    print(
        f"\n[Experiment] {spec.name} "
        f"(mode={spec.feature_mode}, dp={spec.use_dp}, "
        f"opt={eff_optimizer}, lr={eff_lr}, bs={eff_batch_size}, "
        f"ep={eff_epochs}, target_eps={spec.target_epsilon})"
    )

    model_cfg = TwoTowerConfig(
        feature_mode=spec.feature_mode,
        num_items=data.num_items,
        num_occupations=data.num_occupations,
        num_zips=data.num_zips,
        num_genres=data.num_genres,
        num_age_buckets=data.num_age_buckets,
    )

    # 1. Target model training
    target_u, target_i, target_y = data.target_train_arrays
    target_dataset = InteractionDataset(
        user_ids=target_u,
        item_ids=target_i,
        labels=target_y,
        user_features=data.target_user_features,
        item_genres=data.item_genres,
    )
    set_seed(seed)
    target_model = TwoTowerRecommender(model_cfg)
    target_train_cfg = TrainConfig(
        epochs=eff_epochs,
        batch_size=eff_batch_size,
        lr=eff_lr,
        weight_decay=weight_decay,
        optimizer_name=eff_optimizer,
        momentum=dp_momentum,
        use_cosine_schedule=eff_cosine,
        use_dp=spec.use_dp,
        target_epsilon=spec.target_epsilon,
        target_delta=target_delta,
        max_grad_norm=max_grad_norm,
        seed=seed,
        device=device,
    )
    target_res = train_recommender(target_model, target_dataset, target_train_cfg)

    # 2. Recommendation utility evaluation (NDCG@10, HR@10)
    ranking_metrics = evaluate_ranking(
        model=target_res.model,
        loo_eval_candidates=data.loo_eval_candidates,
        user_features=data.target_user_features,
        item_genres=data.item_genres,
        k=10,
        device=device,
    )

    # 3. Shadow model training (independent seed, identical defense config)
    shadow_seed = seed + 1000
    shadow_u, shadow_i, shadow_y = data.shadow_train_arrays
    shadow_dataset = InteractionDataset(
        user_ids=shadow_u,
        item_ids=shadow_i,
        labels=shadow_y,
        user_features=data.shadow_user_features,
        item_genres=data.item_genres,
    )
    set_seed(shadow_seed)
    shadow_model = TwoTowerRecommender(model_cfg)
    shadow_train_cfg = TrainConfig(
        epochs=eff_epochs,
        batch_size=eff_batch_size,
        lr=eff_lr,
        weight_decay=weight_decay,
        optimizer_name=eff_optimizer,
        momentum=dp_momentum,
        use_cosine_schedule=eff_cosine,
        use_dp=spec.use_dp,
        target_epsilon=spec.target_epsilon,
        target_delta=target_delta,
        max_grad_norm=max_grad_norm,
        seed=shadow_seed,
        device=device,
    )
    shadow_res = train_recommender(shadow_model, shadow_dataset, shadow_train_cfg)

    # 4. Membership Inference Attacks (loss-based + shadow classifier)
    loss_mia = run_loss_based_attack(
        target_model=target_res.model,
        target_members=data.target_members,
        target_nonmembers=data.target_nonmembers,
        target_mia_queries=data.target_mia_queries,
        target_user_features=data.target_user_features,
        item_genres=data.item_genres,
        device=device,
    )
    shadow_mia = run_shadow_classifier_attack(
        target_model=target_res.model,
        shadow_model=shadow_res.model,
        target_members=data.target_members,
        target_nonmembers=data.target_nonmembers,
        shadow_members=data.shadow_members,
        shadow_nonmembers=data.shadow_nonmembers,
        target_mia_queries=data.target_mia_queries,
        shadow_mia_queries=data.shadow_mia_queries,
        target_user_features=data.target_user_features,
        shadow_user_features=data.shadow_user_features,
        item_genres=data.item_genres,
        seed=seed,
        device=device,
    )

    eps_str = (
        f"{target_res.achieved_epsilon:.4f}"
        if target_res.achieved_epsilon is not None
        else "N/A"
    )
    print(
        f"  NDCG@10={ranking_metrics['NDCG@10']:.4f} | "
        f"HR@10={ranking_metrics['HR@10']:.4f} | "
        f"MIA_AUC(loss)={loss_mia['roc_auc']:.4f} (Adv={loss_mia['advantage']:.4f}) | "
        f"MIA_AUC(shadow)={shadow_mia['roc_auc']:.4f} (Adv={shadow_mia['advantage']:.4f}) | "
        f"loss={target_res.final_train_loss:.4f} | "
        f"eps={eps_str} | time={target_res.train_time_sec:.2f}s"
    )

    return {
        "feature_mode": spec.feature_mode,
        "use_dp": spec.use_dp,
        "optimizer": eff_optimizer,
        "epochs": eff_epochs,
        "batch_size": eff_batch_size,
        "lr": eff_lr,
        "max_grad_norm": max_grad_norm if spec.use_dp else None,
        "target_epsilon": spec.target_epsilon,
        "num_parameters": int(
            sum(p.numel() for p in target_res.model.parameters())
        ),
        "NDCG@10": ranking_metrics["NDCG@10"],
        "HR@10": ranking_metrics["HR@10"],
        "MIA_AUC": shadow_mia["roc_auc"],
        "MIA_Advantage": shadow_mia["advantage"],
        "loss_mia_auc": loss_mia["roc_auc"],
        "loss_mia_advantage": loss_mia["advantage"],
        "shadow_mia_auc": shadow_mia["roc_auc"],
        "shadow_mia_advantage": shadow_mia["advantage"],
        "epsilon": target_res.achieved_epsilon,
        "delta": target_res.delta,
        "noise_multiplier": target_res.noise_multiplier,
        "train_time_sec": target_res.train_time_sec,
        "shadow_train_time_sec": shadow_res.train_time_sec,
        "shadow_achieved_epsilon": shadow_res.achieved_epsilon,
        "final_train_loss": target_res.final_train_loss,
        "epoch_losses": target_res.epoch_losses,
        "loss_mia": loss_mia,
        "shadow_mia": shadow_mia,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run privacy-utility Two-Tower recommender experiments."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dp-epochs", type=int, default=10)
    parser.add_argument("--dp-batch-size", type=int, default=4096)
    parser.add_argument("--dp-lr", type=float, default=0.25)
    parser.add_argument("--dp-momentum", type=float, default=0.9)
    parser.add_argument("--delta", type=float, default=1e-6)
    parser.add_argument("--max-grad-norm", type=float, default=8.0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--metrics-path", type=Path, default=Path("results/metrics.json")
    )
    parser.add_argument(
        "--figures-dir", type=Path, default=Path("results/figures")
    )
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--plots-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run all experiments, persist metrics.json, and generate plots."""
    args = parse_args()

    if args.plots_only:
        from src.plots import generate_all_plots

        generate_all_plots(args.metrics_path, args.figures_dir)
        return

    set_seed(args.seed)
    print("Loading and preprocessing MovieLens 100K...")
    data = load_and_preprocess(seed=args.seed)

    n_target_train = len(data.target_train_arrays[2])
    n_shadow_train = len(data.shadow_train_arrays[2])
    print(
        f"Data ready: users={data.num_users}, items={data.num_items}, "
        f"target_train={n_target_train}, shadow_train={n_shadow_train}, "
        f"delta={args.delta:.1e} (1/N={1.0 / n_target_train:.2e})"
    )

    experiments_out: Dict[str, Any] = {}
    for spec in EXPERIMENT_SPECS:
        experiments_out[spec.name] = run_single_experiment(
            spec=spec,
            data=data,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dp_epochs=args.dp_epochs,
            dp_batch_size=args.dp_batch_size,
            dp_lr=args.dp_lr,
            dp_momentum=args.dp_momentum,
            target_delta=args.delta,
            max_grad_norm=args.max_grad_norm,
            seed=args.seed,
            device=args.device,
        )

    payload: Dict[str, Any] = {
        "metadata": {
            "dataset": "MovieLens 100K",
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "dp_optimizer": "sgd",
            "dp_epochs": args.dp_epochs,
            "dp_batch_size": args.dp_batch_size,
            "dp_lr": args.dp_lr,
            "dp_momentum": args.dp_momentum,
            "dp_cosine_schedule": True,
            "target_delta": args.delta,
            "max_grad_norm": args.max_grad_norm,
            "device": args.device,
            "torch_version": torch.__version__,
            "opacus_version": opacus.__version__,
            "num_users": data.num_users,
            "num_items": data.num_items,
            "num_target_members": int(len(data.target_members)),
            "num_target_nonmembers": int(len(data.target_nonmembers)),
            "num_shadow_members": int(len(data.shadow_members)),
            "num_shadow_nonmembers": int(len(data.shadow_nonmembers)),
            "n_target_train_samples": int(n_target_train),
            "n_shadow_train_samples": int(n_shadow_train),
            "target_age_mean": data.target_user_features.age_mean,
            "target_age_std": data.target_user_features.age_std,
            "shadow_age_mean": data.shadow_user_features.age_mean,
            "shadow_age_std": data.shadow_user_features.age_std,
        },
        "experiments": experiments_out,
    }

    args.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved metrics to {args.metrics_path}")

    if not args.skip_plots:
        from src.plots import generate_all_plots

        generate_all_plots(args.metrics_path, args.figures_dir)
        print(f"Generated figures in {args.figures_dir}")


if __name__ == "__main__":
    main()
