"""MovieLens 100K downloader and leak-free preprocessing pipeline.

Implements:
- Automatic download and extraction of MovieLens 100K into ``data/raw/ml-100k``.
- Disjoint 50/50 user partitioning into Target (235 members / 235 non-members)
  and Shadow (236 members / 237 non-members) pools.
- Leak-free chronological split of every user's interaction history into:
  1. Profile split (earliest 40%, min 5 interactions) -> 19-dim L1-normalized
     behavioral genre preference vector.
  2. Core split (~60% up to penultimate interaction) -> model training and
     MIA evaluation queries.
  3. Leave-One-Out (LOO) split (most recent interaction) -> ranking evaluation
     (NDCG@10, HR@10).
- Training-only age standardization (computed exclusively on member users
  within each pool).
- Independent RNG streams for training negatives, MIA query negatives, and
  LOO ranking negatives.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
import torch
from torch.utils.data import Dataset

MOVIELENS_100K_ZIP_URLS = (
    "https://files.grouplens.org/datasets/movielens/ml-100k.zip",
    "https://raw.githubusercontent.com/rudrasingh21/Data-ML-100k-/master/ml-100k.zip",
)
MOVIELENS_100K_RAW_MIRRORS = (
    "https://huggingface.co/datasets/includeno/movielens-100k/resolve/main",
)
NUM_GENRES = 19
NUM_AGE_BUCKETS = 5


@dataclass(frozen=True)
class PoolUserFeatures:
    """User feature tensors indexed by 0-based ``user_id`` for a specific pool.

    Age standardization (``age_scaled``) is fitted exclusively on the member
    users of the corresponding pool (target or shadow) to avoid any
    statistical leakage from non-members.
    """

    genre_profile: np.ndarray  # (num_users, 19), float32
    age_scaled: np.ndarray  # (num_users, 1), float32
    age_bucket: np.ndarray  # (num_users,), int64
    gender: np.ndarray  # (num_users,), int64
    occupation: np.ndarray  # (num_users,), int64
    zip_code: np.ndarray  # (num_users,), int64
    age_mean: float
    age_std: float


@dataclass
class PreparedData:
    """Container holding all deterministic splits and metadata."""

    num_users: int
    num_items: int
    num_occupations: int
    num_zips: int
    num_genres: int
    num_age_buckets: int

    item_genres: np.ndarray  # (num_items, 19), float32

    target_members: np.ndarray
    target_nonmembers: np.ndarray
    shadow_members: np.ndarray
    shadow_nonmembers: np.ndarray

    target_user_features: PoolUserFeatures
    shadow_user_features: PoolUserFeatures

    # Training arrays: (user_ids, item_ids, labels)
    target_train_arrays: Tuple[np.ndarray, np.ndarray, np.ndarray]
    shadow_train_arrays: Tuple[np.ndarray, np.ndarray, np.ndarray]

    # Per-user MIA query pairs: dict[user_id] -> (item_ids, labels)
    target_mia_queries: Dict[int, Tuple[np.ndarray, np.ndarray]]
    shadow_mia_queries: Dict[int, Tuple[np.ndarray, np.ndarray]]

    # Ranking evaluation candidates for target_members:
    # dict[user_id] -> array of 100 item_ids where index 0 is the LOO positive
    loo_eval_candidates: Dict[int, np.ndarray]


class InteractionDataset(Dataset):
    """PyTorch Dataset yielding user features, item features, and binary labels."""

    def __init__(
        self,
        user_ids: np.ndarray,
        item_ids: np.ndarray,
        labels: np.ndarray,
        user_features: PoolUserFeatures,
        item_genres: np.ndarray,
    ) -> None:
        self.user_ids = np.asarray(user_ids, dtype=np.int64)
        self.item_ids = np.asarray(item_ids, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.float32)

        self.genre_profile = torch.from_numpy(
            user_features.genre_profile[self.user_ids]
        )
        self.age_scaled = torch.from_numpy(
            user_features.age_scaled[self.user_ids]
        )
        self.age_bucket = torch.from_numpy(
            user_features.age_bucket[self.user_ids]
        )
        self.gender = torch.from_numpy(user_features.gender[self.user_ids])
        self.occupation = torch.from_numpy(
            user_features.occupation[self.user_ids]
        )
        self.zip_code = torch.from_numpy(user_features.zip_code[self.user_ids])

        self.item_id_tensor = torch.from_numpy(self.item_ids)
        self.item_genre_tensor = torch.from_numpy(item_genres[self.item_ids])
        self.label_tensor = torch.from_numpy(self.labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        return (
            self.genre_profile[idx],
            self.age_scaled[idx],
            self.age_bucket[idx],
            self.gender[idx],
            self.occupation[idx],
            self.zip_code[idx],
            self.item_id_tensor[idx],
            self.item_genre_tensor[idx],
            self.label_tensor[idx],
        )


def download_movielens_100k(raw_dir: Path = Path("data/raw")) -> Path:
    """Download and extract MovieLens 100K if not already present."""
    dataset_dir = raw_dir / "ml-100k"
    required_files = ("u.data", "u.user", "u.item")
    if all((dataset_dir / fname).exists() for fname in required_files):
        return dataset_dir

    raw_dir.mkdir(parents=True, exist_ok=True)
    errors: List[str] = []

    for url in MOVIELENS_100K_ZIP_URLS:
        try:
            response = requests.get(url, timeout=8)
            response.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
                zf.extractall(raw_dir)
            if all((dataset_dir / fname).exists() for fname in required_files):
                return dataset_dir
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{url}: {exc}")

    # Fallback: fetch individual required files from public raw mirrors
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for base_url in MOVIELENS_100K_RAW_MIRRORS:
        try:
            for fname in required_files:
                resp = requests.get(f"{base_url}/{fname}", timeout=15)
                resp.raise_for_status()
                (dataset_dir / fname).write_bytes(resp.content)
            if all((dataset_dir / fname).exists() for fname in required_files):
                return dataset_dir
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{base_url}: {exc}")

    raise RuntimeError(
        "Failed to download MovieLens 100K from all configured sources:\n"
        + "\n".join(errors)
    )


def _age_to_bucket(age: int) -> int:
    """Generalize exact age into 5 coarse demographic buckets."""
    if age < 18:
        return 0
    if age <= 24:
        return 1
    if age <= 34:
        return 2
    if age <= 49:
        return 3
    return 4


def _sample_negatives(
    num_items: int,
    excluded: set[int],
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample ``count`` unique negative item IDs not in ``excluded``."""
    negatives: List[int] = []
    seen = set(excluded)
    while len(negatives) < count:
        needed = count - len(negatives)
        candidates = rng.integers(0, num_items, size=needed * 2)
        for item in candidates.tolist():
            if item not in seen:
                seen.add(item)
                negatives.append(item)
                if len(negatives) == count:
                    break
    return np.asarray(negatives, dtype=np.int64)


def _build_training_pairs(
    member_users: Sequence[int],
    core_items_by_user: Dict[int, np.ndarray],
    all_items_by_user: Dict[int, set[int]],
    num_items: int,
    num_negatives_per_pos: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct shuffled (user_id, item_id, label) arrays for model training."""
    user_list: List[np.ndarray] = []
    item_list: List[np.ndarray] = []
    label_list: List[np.ndarray] = []

    for u in member_users:
        pos_items = core_items_by_user[int(u)]
        n_pos = len(pos_items)
        neg_items = _sample_negatives(
            num_items=num_items,
            excluded=all_items_by_user[int(u)],
            count=n_pos * num_negatives_per_pos,
            rng=rng,
        )

        items_u = np.concatenate([pos_items, neg_items])
        labels_u = np.concatenate(
            [
                np.ones(n_pos, dtype=np.float32),
                np.zeros(len(neg_items), dtype=np.float32),
            ]
        )
        users_u = np.full(len(items_u), int(u), dtype=np.int64)

        user_list.append(users_u)
        item_list.append(items_u)
        label_list.append(labels_u)

    all_u = np.concatenate(user_list)
    all_i = np.concatenate(item_list)
    all_y = np.concatenate(label_list)

    perm = rng.permutation(len(all_y))
    return all_u[perm], all_i[perm], all_y[perm]


def _build_mia_queries(
    users: Sequence[int],
    core_items_by_user: Dict[int, np.ndarray],
    all_items_by_user: Dict[int, set[int]],
    num_items: int,
    max_pos_per_user: int,
    rng: np.random.Generator,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Build balanced positive/negative MIA evaluation queries per user.

    Uses an independent RNG stream so negative queries are completely
    independent of training negatives.
    """
    queries: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for u in users:
        uid = int(u)
        core_items = core_items_by_user[uid]
        if len(core_items) > max_pos_per_user:
            chosen_idx = rng.choice(
                len(core_items), size=max_pos_per_user, replace=False
            )
            pos_items = core_items[np.sort(chosen_idx)]
        else:
            pos_items = core_items.copy()

        neg_items = _sample_negatives(
            num_items=num_items,
            excluded=all_items_by_user[uid],
            count=len(pos_items),
            rng=rng,
        )
        items = np.concatenate([pos_items, neg_items])
        labels = np.concatenate(
            [
                np.ones(len(pos_items), dtype=np.float32),
                np.zeros(len(neg_items), dtype=np.float32),
            ]
        )
        queries[uid] = (items, labels)
    return queries


def _make_pool_user_features(
    ages_raw: np.ndarray,
    fit_users: np.ndarray,
    genre_profile: np.ndarray,
    age_bucket: np.ndarray,
    gender: np.ndarray,
    occupation: np.ndarray,
    zip_code: np.ndarray,
) -> PoolUserFeatures:
    """Create pool user features with age standardized strictly on ``fit_users``."""
    mean_age = float(np.mean(ages_raw[fit_users]))
    std_age = float(np.std(ages_raw[fit_users]))
    if std_age < 1e-8:
        std_age = 1.0
    age_scaled = ((ages_raw - mean_age) / std_age).astype(np.float32)[:, None]

    return PoolUserFeatures(
        genre_profile=genre_profile.astype(np.float32),
        age_scaled=age_scaled,
        age_bucket=age_bucket.astype(np.int64),
        gender=gender.astype(np.int64),
        occupation=occupation.astype(np.int64),
        zip_code=zip_code.astype(np.int64),
        age_mean=mean_age,
        age_std=std_age,
    )


def load_and_preprocess(
    raw_dir: Path = Path("data/raw"),
    seed: int = 42,
    profile_ratio: float = 0.4,
    min_profile_items: int = 5,
    num_negatives_train: int = 2,
    max_mia_pos_per_user: int = 20,
    num_loo_negatives: int = 99,
) -> PreparedData:
    """Download, parse, and deterministically split MovieLens 100K."""
    dataset_dir = download_movielens_100k(raw_dir)

    # 1. Load interactions
    ratings_df = pd.read_csv(
        dataset_dir / "u.data",
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
    )
    ratings_df["user_id"] = ratings_df["user_id"].astype(int) - 1
    ratings_df["item_id"] = ratings_df["item_id"].astype(int) - 1

    # 2. Load users
    users_df = pd.read_csv(
        dataset_dir / "u.user",
        sep="|",
        names=["user_id", "age", "gender", "occupation", "zip_code"],
        encoding="latin-1",
    )
    users_df["user_id"] = users_df["user_id"].astype(int) - 1
    users_df = users_df.sort_values("user_id").reset_index(drop=True)
    num_users = len(users_df)

    # 3. Load item genres (last 19 columns of u.item)
    item_cols = [
        "item_id",
        "title",
        "release_date",
        "video_release_date",
        "imdb_url",
    ] + [f"genre_{i}" for i in range(NUM_GENRES)]
    items_df = pd.read_csv(
        dataset_dir / "u.item",
        sep="|",
        names=item_cols,
        encoding="latin-1",
    )
    items_df["item_id"] = items_df["item_id"].astype(int) - 1
    items_df = items_df.sort_values("item_id").reset_index(drop=True)
    num_items = len(items_df)
    item_genres = items_df[[f"genre_{i}" for i in range(NUM_GENRES)]].to_numpy(
        dtype=np.float32
    )

    if num_users != 943 or num_items != 1682 or len(ratings_df) != 100_000:
        raise ValueError(
            "Unexpected MovieLens 100K dimensions: "
            f"users={num_users}, items={num_items}, ratings={len(ratings_df)}"
        )

    # 4. Chronological per-user split: profile (40%), core (~60%), LOO (last 1)
    ratings_sorted = ratings_df.sort_values(
        ["user_id", "timestamp", "item_id"], kind="mergesort"
    )
    grouped = ratings_sorted.groupby("user_id")["item_id"].apply(np.asarray)

    profile_items_by_user: Dict[int, np.ndarray] = {}
    core_items_by_user: Dict[int, np.ndarray] = {}
    loo_item_by_user: Dict[int, int] = {}
    all_items_by_user: Dict[int, set[int]] = {}
    genre_profiles = np.zeros((num_users, NUM_GENRES), dtype=np.float32)

    for uid in range(num_users):
        items_u = grouped.loc[uid].astype(np.int64)
        all_items_by_user[uid] = set(items_u.tolist())

        loo_item = int(items_u[-1])
        remaining = items_u[:-1]

        profile_len = max(min_profile_items, int(len(remaining) * profile_ratio))
        profile_len = min(profile_len, len(remaining) - 1)

        profile_items = remaining[:profile_len]
        core_items = remaining[profile_len:]

        profile_items_by_user[uid] = profile_items
        core_items_by_user[uid] = core_items
        loo_item_by_user[uid] = loo_item

        # L1-normalized behavioral genre preference vector strictly from profile
        genre_sum = item_genres[profile_items].sum(axis=0)
        total = float(genre_sum.sum())
        if total > 0.0:
            genre_profiles[uid] = genre_sum / total
        else:
            genre_profiles[uid] = np.full(
                NUM_GENRES, 1.0 / NUM_GENRES, dtype=np.float32
            )

    # 5. Encode demographic attributes
    ages_raw = users_df["age"].to_numpy(dtype=np.float32)
    age_bucket = np.asarray(
        [_age_to_bucket(int(a)) for a in ages_raw], dtype=np.int64
    )
    gender = (users_df["gender"] == "F").to_numpy(dtype=np.int64)

    occ_categories = sorted(users_df["occupation"].unique().tolist())
    occ_to_idx = {occ: idx for idx, occ in enumerate(occ_categories)}
    occupation = users_df["occupation"].map(occ_to_idx).to_numpy(dtype=np.int64)

    zip_categories = sorted(users_df["zip_code"].astype(str).unique().tolist())
    zip_to_idx = {z: idx for idx, z in enumerate(zip_categories)}
    zip_code = (
        users_df["zip_code"].astype(str).map(zip_to_idx).to_numpy(dtype=np.int64)
    )

    # 6. Disjoint 50/50 Target (470: 235/235) vs Shadow (473: 236/237) user split
    split_rng = np.random.default_rng(seed)
    shuffled_users = split_rng.permutation(num_users).astype(np.int64)

    target_members = np.sort(shuffled_users[:235])
    target_nonmembers = np.sort(shuffled_users[235:470])
    shadow_members = np.sort(shuffled_users[470:706])
    shadow_nonmembers = np.sort(shuffled_users[706:])

    # Sanity check: pairwise disjoint and complete partition
    all_assigned = np.concatenate(
        [target_members, target_nonmembers, shadow_members, shadow_nonmembers]
    )
    if len(all_assigned) != num_users or len(set(all_assigned.tolist())) != num_users:
        raise RuntimeError("User split is not a valid disjoint partition.")

    # 7. Training-only age standardization separately for Target and Shadow pools
    target_user_features = _make_pool_user_features(
        ages_raw=ages_raw,
        fit_users=target_members,
        genre_profile=genre_profiles,
        age_bucket=age_bucket,
        gender=gender,
        occupation=occupation,
        zip_code=zip_code,
    )
    shadow_user_features = _make_pool_user_features(
        ages_raw=ages_raw,
        fit_users=shadow_members,
        genre_profile=genre_profiles,
        age_bucket=age_bucket,
        gender=gender,
        occupation=occupation,
        zip_code=zip_code,
    )

    # 8. Build training datasets (dedicated RNG streams)
    target_train_arrays = _build_training_pairs(
        member_users=target_members,
        core_items_by_user=core_items_by_user,
        all_items_by_user=all_items_by_user,
        num_items=num_items,
        num_negatives_per_pos=num_negatives_train,
        rng=np.random.default_rng(seed + 101),
    )
    shadow_train_arrays = _build_training_pairs(
        member_users=shadow_members,
        core_items_by_user=core_items_by_user,
        all_items_by_user=all_items_by_user,
        num_items=num_items,
        num_negatives_per_pos=num_negatives_train,
        rng=np.random.default_rng(seed + 102),
    )

    # 9. Build MIA evaluation queries (independent RNG streams)
    target_all_users = np.concatenate([target_members, target_nonmembers])
    shadow_all_users = np.concatenate([shadow_members, shadow_nonmembers])

    target_mia_queries = _build_mia_queries(
        users=target_all_users,
        core_items_by_user=core_items_by_user,
        all_items_by_user=all_items_by_user,
        num_items=num_items,
        max_pos_per_user=max_mia_pos_per_user,
        rng=np.random.default_rng(seed + 201),
    )
    shadow_mia_queries = _build_mia_queries(
        users=shadow_all_users,
        core_items_by_user=core_items_by_user,
        all_items_by_user=all_items_by_user,
        num_items=num_items,
        max_pos_per_user=max_mia_pos_per_user,
        rng=np.random.default_rng(seed + 202),
    )

    # 10. Build LOO ranking evaluation candidates for target_members (independent RNG)
    loo_rng = np.random.default_rng(seed + 301)
    loo_eval_candidates: Dict[int, np.ndarray] = {}
    for u in target_members:
        uid = int(u)
        pos_item = np.asarray([loo_item_by_user[uid]], dtype=np.int64)
        neg_items = _sample_negatives(
            num_items=num_items,
            excluded=all_items_by_user[uid],
            count=num_loo_negatives,
            rng=loo_rng,
        )
        loo_eval_candidates[uid] = np.concatenate([pos_item, neg_items])

    return PreparedData(
        num_users=num_users,
        num_items=num_items,
        num_occupations=len(occ_categories),
        num_zips=len(zip_categories),
        num_genres=NUM_GENRES,
        num_age_buckets=NUM_AGE_BUCKETS,
        item_genres=item_genres,
        target_members=target_members,
        target_nonmembers=target_nonmembers,
        shadow_members=shadow_members,
        shadow_nonmembers=shadow_nonmembers,
        target_user_features=target_user_features,
        shadow_user_features=shadow_user_features,
        target_train_arrays=target_train_arrays,
        shadow_train_arrays=shadow_train_arrays,
        target_mia_queries=target_mia_queries,
        shadow_mia_queries=shadow_mia_queries,
        loo_eval_candidates=loo_eval_candidates,
    )
