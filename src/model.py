"""Opacus-compatible Two-Tower neural recommender architecture.

The User Tower intentionally omits a ``user_id`` embedding table to avoid
artificial cold-start artifacts for non-member users during Membership
Inference Attack evaluation. Instead, users are represented via:
- A 19-dimensional normalized behavioral genre preference vector computed from
  the disjoint profile split of their history.
- Demographic features in either ``full`` mode (zip code embedding, occupation
  embedding, gender embedding, standardized continuous age) or ``minimized``
  mode (coarse 5-bucket age embedding and occupation embedding only).

The Item Tower combines public item ID embeddings with a linear projection of
the 19 binary genre indicators. All layers use ``LayerNorm`` instead of
``BatchNorm`` and pass strict Opacus ``ModuleValidator`` checks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from opacus.validators import ModuleValidator
from torch import Tensor, nn

FeatureMode = Literal["full", "minimized"]


@dataclass(frozen=True)
class TwoTowerConfig:
    """Hyperparameters for ``TwoTowerRecommender``."""

    feature_mode: FeatureMode
    num_items: int
    num_occupations: int
    num_zips: int
    num_genres: int = 19
    num_age_buckets: int = 5
    genre_proj_dim: int = 16
    item_emb_dim: int = 24
    occ_emb_dim: int = 8
    zip_emb_dim: int = 16
    gender_emb_dim: int = 4
    age_proj_dim: int = 4
    hidden_dim: int = 64
    tower_dim: int = 32
    dropout: float = 0.1


class TwoTowerRecommender(nn.Module):
    """Feature-based Two-Tower neural recommender compatible with DP-SGD."""

    def __init__(self, config: TwoTowerConfig) -> None:
        super().__init__()
        if config.feature_mode not in ("full", "minimized"):
            raise ValueError(f"Unsupported feature_mode: {config.feature_mode}")
        self.config = config
        self.scale = 1.0 / math.sqrt(config.tower_dim)

        # User Tower components (no user_id embedding table)
        self.user_genre_proj = nn.Linear(config.num_genres, config.genre_proj_dim)
        self.occ_emb = nn.Embedding(config.num_occupations, config.occ_emb_dim)

        if config.feature_mode == "full":
            self.zip_emb = nn.Embedding(config.num_zips, config.zip_emb_dim)
            self.gender_emb = nn.Embedding(2, config.gender_emb_dim)
            self.age_proj = nn.Linear(1, config.age_proj_dim)
            user_in_dim = (
                config.genre_proj_dim
                + config.zip_emb_dim
                + config.occ_emb_dim
                + config.gender_emb_dim
                + config.age_proj_dim
            )
        else:
            self.age_bucket_emb = nn.Embedding(
                config.num_age_buckets, config.age_proj_dim
            )
            user_in_dim = (
                config.genre_proj_dim
                + config.occ_emb_dim
                + config.age_proj_dim
            )

        self.user_mlp = nn.Sequential(
            nn.Linear(user_in_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.tower_dim),
        )

        # Item Tower components
        self.item_emb = nn.Embedding(config.num_items, config.item_emb_dim)
        self.item_genre_proj = nn.Linear(config.num_genres, config.genre_proj_dim)
        item_in_dim = config.item_emb_dim + config.genre_proj_dim

        self.item_mlp = nn.Sequential(
            nn.Linear(item_in_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.tower_dim),
        )

    def encode_user(
        self,
        genre_profile: Tensor,
        age_scaled: Tensor,
        age_bucket: Tensor,
        gender: Tensor,
        occupation: Tensor,
        zip_code: Tensor,
    ) -> Tensor:
        """Compute user tower embeddings of shape ``(batch_size, tower_dim)``."""
        genre_vec = self.user_genre_proj(genre_profile)
        occ_vec = self.occ_emb(occupation)

        if self.config.feature_mode == "full":
            zip_vec = self.zip_emb(zip_code)
            gender_vec = self.gender_emb(gender)
            age_vec = self.age_proj(age_scaled)
            user_concat = torch.cat(
                [genre_vec, zip_vec, occ_vec, gender_vec, age_vec], dim=-1
            )
        else:
            age_vec = self.age_bucket_emb(age_bucket)
            user_concat = torch.cat([genre_vec, occ_vec, age_vec], dim=-1)

        return self.user_mlp(user_concat)

    def encode_item(self, item_id: Tensor, item_genre: Tensor) -> Tensor:
        """Compute item tower embeddings of shape ``(batch_size, tower_dim)``."""
        item_vec = self.item_emb(item_id)
        genre_vec = self.item_genre_proj(item_genre)
        item_concat = torch.cat([item_vec, genre_vec], dim=-1)
        return self.item_mlp(item_concat)

    def forward(
        self,
        genre_profile: Tensor,
        age_scaled: Tensor,
        age_bucket: Tensor,
        gender: Tensor,
        occupation: Tensor,
        zip_code: Tensor,
        item_id: Tensor,
        item_genre: Tensor,
    ) -> Tensor:
        """Compute scaled dot-product interaction logits of shape ``(batch_size,)``."""
        user_vec = self.encode_user(
            genre_profile=genre_profile,
            age_scaled=age_scaled,
            age_bucket=age_bucket,
            gender=gender,
            occupation=occupation,
            zip_code=zip_code,
        )
        item_vec = self.encode_item(item_id=item_id, item_genre=item_genre)
        logits = torch.sum(user_vec * item_vec, dim=-1) * self.scale
        return logits


def validate_for_dp(model: nn.Module) -> None:
    """Validate strict Opacus DP-SGD compatibility and raise on violations."""
    errors = ModuleValidator.validate(model, strict=True)
    if errors:
        raise ValueError(
            "Model is not strictly compatible with Opacus DP-SGD: "
            + "; ".join(str(e) for e in errors)
        )
