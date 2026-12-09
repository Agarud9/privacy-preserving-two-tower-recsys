"""User-level Membership Inference Attacks (MIA) for Two-Tower recommenders.

Implements two complementary black-box/query-based user-level MIA methods:
1. Loss-based Threshold Attack (Yeom et al.): scores each user by negative
   mean BCE loss across a balanced set of independent query interactions.
2. Shadow-Model Classifier Attack (Shokri et al.): trains a standardized
   logistic regression attack classifier on 9 per-user loss/confidence
   statistics extracted from a disjoint shadow model trained under the exact
   same defense configuration, and evaluates it on the target model.

Metrics reported for both attacks:
- ROC-AUC
- MIA Advantage: ``max_tau |TPR(tau) - FPR(tau)|`` (Youden's J / KS statistic)
- Full ROC curve coordinates ``(fpr, tpr)`` for downstream plotting.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.data import PoolUserFeatures

MIA_FEATURE_NAMES = (
    "mean_loss",
    "std_loss",
    "min_loss",
    "max_loss",
    "median_loss",
    "mean_pos_prob",
    "mean_neg_prob",
    "confidence_margin",
    "mean_entropy",
)


@torch.no_grad()
def extract_user_mia_features(
    model: nn.Module,
    user_ids: Sequence[int],
    mia_queries: Dict[int, Tuple[np.ndarray, np.ndarray]],
    user_features: PoolUserFeatures,
    item_genres: np.ndarray,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract per-user mean losses and 9-dim attack feature vectors.

    Args:
        model: Trained Two-Tower recommender (wrapped or unwrapped).
        user_ids: Sequence of 0-based user IDs to evaluate.
        mia_queries: Mapping ``user_id -> (item_ids, binary_labels)``.
        user_features: Pool-specific user feature store.
        item_genres: Item genre matrix of shape ``(num_items, 19)``.
        device: Torch device string.

    Returns:
        Tuple ``(mean_losses, feature_matrix)`` with shapes
        ``(len(user_ids),)`` and ``(len(user_ids), 9)``.
    """
    model.eval()
    torch_device = torch.device(device)

    mean_losses = np.zeros(len(user_ids), dtype=np.float64)
    feature_matrix = np.zeros(
        (len(user_ids), len(MIA_FEATURE_NAMES)), dtype=np.float64
    )

    for idx, u in enumerate(user_ids):
        uid = int(u)
        items_np, labels_np = mia_queries[uid]
        n_q = len(items_np)

        genre_prof = torch.from_numpy(
            np.repeat(user_features.genre_profile[uid : uid + 1], n_q, axis=0)
        ).to(torch_device)
        age_scaled = torch.from_numpy(
            np.repeat(user_features.age_scaled[uid : uid + 1], n_q, axis=0)
        ).to(torch_device)
        age_bucket = torch.full(
            (n_q,), int(user_features.age_bucket[uid]), dtype=torch.long, device=torch_device
        )
        gender = torch.full(
            (n_q,), int(user_features.gender[uid]), dtype=torch.long, device=torch_device
        )
        occupation = torch.full(
            (n_q,), int(user_features.occupation[uid]), dtype=torch.long, device=torch_device
        )
        zip_code = torch.full(
            (n_q,), int(user_features.zip_code[uid]), dtype=torch.long, device=torch_device
        )

        item_id_t = torch.from_numpy(items_np).to(torch_device)
        item_genre_t = torch.from_numpy(item_genres[items_np]).to(torch_device)
        labels_t = torch.from_numpy(labels_np).to(torch_device)

        logits = model(
            genre_profile=genre_prof,
            age_scaled=age_scaled,
            age_bucket=age_bucket,
            gender=gender,
            occupation=occupation,
            zip_code=zip_code,
            item_id=item_id_t,
            item_genre=item_genre_t,
        )

        losses = F.binary_cross_entropy_with_logits(
            logits, labels_t, reduction="none"
        ).cpu().numpy()
        probs = torch.sigmoid(logits).cpu().numpy()
        probs_clipped = np.clip(probs, 1e-7, 1.0 - 1e-7)
        entropies = -(
            probs_clipped * np.log(probs_clipped)
            + (1.0 - probs_clipped) * np.log(1.0 - probs_clipped)
        )

        pos_mask = labels_np == 1.0
        neg_mask = labels_np == 0.0

        mean_loss = float(np.mean(losses))
        mean_pos_prob = float(np.mean(probs[pos_mask]))
        mean_neg_prob = float(np.mean(probs[neg_mask]))

        mean_losses[idx] = mean_loss
        feature_matrix[idx] = np.array(
            [
                mean_loss,
                float(np.std(losses)),
                float(np.min(losses)),
                float(np.max(losses)),
                float(np.median(losses)),
                mean_pos_prob,
                mean_neg_prob,
                mean_pos_prob - mean_neg_prob,
                float(np.mean(entropies)),
            ],
            dtype=np.float64,
        )

    return mean_losses, feature_matrix


def compute_mia_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> Dict[str, Any]:
    """Compute ROC-AUC, MIA Advantage, optimal threshold, and ROC curve."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    s_arr = np.asarray(scores, dtype=np.float64)

    auc = float(roc_auc_score(y_arr, s_arr))
    fpr, tpr, thresholds = roc_curve(y_arr, s_arr)

    diffs = np.abs(tpr - fpr)
    best_idx = int(np.argmax(diffs))
    advantage = float(diffs[best_idx])
    best_threshold = float(thresholds[best_idx])

    return {
        "roc_auc": auc,
        "advantage": advantage,
        "best_threshold": best_threshold,
        "tpr_at_best": float(tpr[best_idx]),
        "fpr_at_best": float(fpr[best_idx]),
        "fpr": [round(float(x), 6) for x in fpr],
        "tpr": [round(float(x), 6) for x in tpr],
    }


def run_loss_based_attack(
    target_model: nn.Module,
    target_members: Sequence[int],
    target_nonmembers: Sequence[int],
    target_mia_queries: Dict[int, Tuple[np.ndarray, np.ndarray]],
    target_user_features: PoolUserFeatures,
    item_genres: np.ndarray,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Execute user-level loss-based threshold MIA against the target model."""
    eval_users = np.concatenate([target_members, target_nonmembers])
    y_true = np.concatenate(
        [
            np.ones(len(target_members), dtype=np.int64),
            np.zeros(len(target_nonmembers), dtype=np.int64),
        ]
    )

    mean_losses, _ = extract_user_mia_features(
        model=target_model,
        user_ids=eval_users,
        mia_queries=target_mia_queries,
        user_features=target_user_features,
        item_genres=item_genres,
        device=device,
    )

    # Lower average loss implies higher likelihood of training membership
    scores = -mean_losses
    metrics = compute_mia_metrics(y_true=y_true, scores=scores)
    metrics["member_mean_loss"] = float(np.mean(mean_losses[: len(target_members)]))
    metrics["nonmember_mean_loss"] = float(
        np.mean(mean_losses[len(target_members) :])
    )
    return metrics


def run_shadow_classifier_attack(
    target_model: nn.Module,
    shadow_model: nn.Module,
    target_members: Sequence[int],
    target_nonmembers: Sequence[int],
    shadow_members: Sequence[int],
    shadow_nonmembers: Sequence[int],
    target_mia_queries: Dict[int, Tuple[np.ndarray, np.ndarray]],
    shadow_mia_queries: Dict[int, Tuple[np.ndarray, np.ndarray]],
    target_user_features: PoolUserFeatures,
    shadow_user_features: PoolUserFeatures,
    item_genres: np.ndarray,
    seed: int = 42,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Train shadow attack classifier on Shadow pool and evaluate on Target pool."""
    shadow_users = np.concatenate([shadow_members, shadow_nonmembers])
    y_shadow = np.concatenate(
        [
            np.ones(len(shadow_members), dtype=np.int64),
            np.zeros(len(shadow_nonmembers), dtype=np.int64),
        ]
    )

    target_users = np.concatenate([target_members, target_nonmembers])
    y_target = np.concatenate(
        [
            np.ones(len(target_members), dtype=np.int64),
            np.zeros(len(target_nonmembers), dtype=np.int64),
        ]
    )

    _, x_shadow = extract_user_mia_features(
        model=shadow_model,
        user_ids=shadow_users,
        mia_queries=shadow_mia_queries,
        user_features=shadow_user_features,
        item_genres=item_genres,
        device=device,
    )
    _, x_target = extract_user_mia_features(
        model=target_model,
        user_ids=target_users,
        mia_queries=target_mia_queries,
        user_features=target_user_features,
        item_genres=item_genres,
        device=device,
    )

    attack_clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )
    attack_clf.fit(x_shadow, y_shadow)

    shadow_scores = attack_clf.predict_proba(x_shadow)[:, 1]
    target_scores = attack_clf.predict_proba(x_target)[:, 1]

    metrics = compute_mia_metrics(y_true=y_target, scores=target_scores)
    metrics["shadow_train_auc"] = float(roc_auc_score(y_shadow, shadow_scores))
    return metrics
