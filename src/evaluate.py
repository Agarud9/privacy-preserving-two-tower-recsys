"""Ranking evaluation utilities (NDCG@10 and HR@10) for Two-Tower models."""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch
from torch import nn

from src.data import PoolUserFeatures


@torch.no_grad()
def evaluate_ranking(
    model: nn.Module,
    loo_eval_candidates: Dict[int, np.ndarray],
    user_features: PoolUserFeatures,
    item_genres: np.ndarray,
    k: int = 10,
    device: str = "cpu",
) -> Dict[str, float]:
    """Evaluate Leave-One-Out top-K ranking quality (NDCG@K and HR@K).

    For each evaluated user, ``loo_eval_candidates[uid]`` contains 100 items
    where index ``0`` is the held-out positive item and indices ``1..99`` are
    sampled negative items not seen by the user.
    """
    model.eval()
    torch_device = torch.device(device)

    hits: list[float] = []
    ndcgs: list[float] = []

    for uid in sorted(loo_eval_candidates.keys()):
        candidates = loo_eval_candidates[uid]
        n_cand = len(candidates)

        genre_prof = torch.from_numpy(
            np.repeat(user_features.genre_profile[uid : uid + 1], n_cand, axis=0)
        ).to(torch_device)
        age_scaled = torch.from_numpy(
            np.repeat(user_features.age_scaled[uid : uid + 1], n_cand, axis=0)
        ).to(torch_device)
        age_bucket = torch.full(
            (n_cand,),
            int(user_features.age_bucket[uid]),
            dtype=torch.long,
            device=torch_device,
        )
        gender = torch.full(
            (n_cand,),
            int(user_features.gender[uid]),
            dtype=torch.long,
            device=torch_device,
        )
        occupation = torch.full(
            (n_cand,),
            int(user_features.occupation[uid]),
            dtype=torch.long,
            device=torch_device,
        )
        zip_code = torch.full(
            (n_cand,),
            int(user_features.zip_code[uid]),
            dtype=torch.long,
            device=torch_device,
        )

        item_id_t = torch.from_numpy(candidates).to(torch_device)
        item_genre_t = torch.from_numpy(item_genres[candidates]).to(torch_device)

        scores = (
            model(
                genre_profile=genre_prof,
                age_scaled=age_scaled,
                age_bucket=age_bucket,
                gender=gender,
                occupation=occupation,
                zip_code=zip_code,
                item_id=item_id_t,
                item_genre=item_genre_t,
            )
            .cpu()
            .numpy()
        )

        # Deterministic ranking descending by score; index 0 is the positive item
        order = np.argsort(-scores, kind="mergesort")
        rank = int(np.where(order == 0)[0][0]) + 1  # 1-indexed rank

        if rank <= k:
            hits.append(1.0)
            ndcgs.append(1.0 / math.log2(rank + 1))
        else:
            hits.append(0.0)
            ndcgs.append(0.0)

    return {
        f"NDCG@{k}": float(np.mean(ndcgs)),
        f"HR@{k}": float(np.mean(hits)),
        "num_eval_users": int(len(hits)),
    }
