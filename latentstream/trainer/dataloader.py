from __future__ import annotations

import math
import random
from functools import partial
from typing import Any, Optional

from slyme.context import Context, Ref
from slyme.node import Auto, node
from torch.utils.data import DataLoader, DistributedSampler, Sampler

from deepslyme.node.common import _seed_worker
from deepslyme.node.distributed import DistributedState


class DistributedCostBalancedSampler(Sampler[int]):
    """Length/cost-aware distributed sampler with mega-batch local sorting.

    Strategy:
    1) globally shuffle indices (per epoch);
    2) split into mega-batches and sort by cost inside each mega-batch;
    3) cut into global batches and optionally shuffle within each global batch;
    4) shard each global batch to ranks.
    """

    def __init__(
        self,
        costs: list[int],
        world_size: int,
        rank: int,
        per_rank_batch_size: int,
        *,
        shuffle: bool = True,
        mega_batch_mult: int = 50,
        seed: int = 42,
        drop_last: bool = False,
        skip_batches: int = 0,
    ) -> None:
        if per_rank_batch_size <= 0:
            raise ValueError(f"per_rank_batch_size must be > 0, got {per_rank_batch_size}")
        self.costs = [int(c) for c in costs]
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.per_rank_batch_size = int(per_rank_batch_size)
        self.global_batch_size = self.world_size * self.per_rank_batch_size
        self.shuffle = bool(shuffle)
        self.mega_batch_size = self.global_batch_size * max(1, int(mega_batch_mult))
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.skip_batches = int(skip_batches)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _pad_global_batch(self, gb: list[int], rng: random.Random) -> list[int]:
        if len(gb) >= self.global_batch_size:
            return gb
        if not gb:
            return gb
        need = self.global_batch_size - len(gb)
        extras = [gb[rng.randrange(0, len(gb))] for _ in range(need)]
        return gb + extras

    def _balance_global_batch(self, gb: list[int], rng: random.Random) -> list[list[int]]:
        """Balance one global batch across ranks by cumulative token cost.

        Each rank gets exactly ``per_rank_batch_size`` samples.
        Assignment is greedy on descending sample cost to equalize per-rank totals.
        """
        rank_bins: list[list[int]] = [[] for _ in range(self.world_size)]
        rank_costs = [0 for _ in range(self.world_size)]

        # Add random noise in tie-breaking while keeping descending-by-cost behavior.
        ranked = list(gb)
        rng.shuffle(ranked)
        ranked.sort(key=lambda i: self.costs[i], reverse=True)

        for idx in ranked:
            candidates = [
                r for r in range(self.world_size)
                if len(rank_bins[r]) < self.per_rank_batch_size
            ]
            # Greedy: place current sample to the currently lightest rank.
            best_cost = min(rank_costs[r] for r in candidates)
            best_ranks = [r for r in candidates if rank_costs[r] == best_cost]
            r = rng.choice(best_ranks)
            rank_bins[r].append(idx)
            rank_costs[r] += self.costs[idx]

        # Small randomization inside each rank bucket (doesn't affect cost sum).
        if self.shuffle:
            for r in range(self.world_size):
                rng.shuffle(rank_bins[r])
        return rank_bins

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.costs)))
        if self.shuffle:
            rng.shuffle(indices)

        ordered: list[int] = []
        for i in range(0, len(indices), self.mega_batch_size):
            mb = indices[i : i + self.mega_batch_size]
            mb.sort(key=lambda x: self.costs[x])
            ordered.extend(mb)

        global_batches: list[list[list[int]]] = []
        for i in range(0, len(ordered), self.global_batch_size):
            gb = ordered[i : i + self.global_batch_size]
            if len(gb) < self.global_batch_size:
                if self.drop_last:
                    continue
                gb = self._pad_global_batch(gb, rng)
            global_batches.append(self._balance_global_batch(gb, rng))

        if self.shuffle:
            rng.shuffle(global_batches)

        rank_indices: list[int] = []
        for gb_rank_bins in global_batches:
            rank_indices.extend(gb_rank_bins[self.rank])

        if self.skip_batches > 0:
            skip_n = self.skip_batches
            rank_indices = rank_indices[skip_n:]
            self.skip_batches = 0  # only skip once

        return iter(rank_indices)

    def __len__(self) -> int:
        if self.drop_last:
            num_global_batches = len(self.costs) // self.global_batch_size
        else:
            num_global_batches = math.ceil(len(self.costs) / self.global_batch_size)
        return num_global_batches * self.per_rank_batch_size


def _resolve_lengths(
    dataset: Any,
    *,
    length_column_name: str,
    group_by_modality_length: bool,
) -> Optional[list[int]]:
    if group_by_modality_length and hasattr(dataset, "modality_lengths"):
        vals = getattr(dataset, "modality_lengths")
        if vals is not None:
            return [int(v) for v in vals]

    if length_column_name and hasattr(dataset, "list_data_dict"):
        data = getattr(dataset, "list_data_dict")
        if data and isinstance(data[0], dict) and length_column_name in data[0]:
            return [int(sample.get(length_column_name, 1)) for sample in data]

    if length_column_name == "num_tokens" and hasattr(dataset, "pre_calculated_length"):
        vals = getattr(dataset, "pre_calculated_length")
        if vals is not None and len(vals) > 0:
            return [int(v) for v in vals]

    if hasattr(dataset, "lengths"):
        vals = getattr(dataset, "lengths")
        if vals is not None:
            return [int(v) for v in vals]

    return None


@node
def prepare_distributed_dataloader(
    ctx: Context,
    /,
    *,
    dataset: Auto[Any],
    data_collator: Auto[Any],
    bsz: Auto[int],
    num_workers: Auto[int],
    pin_memory: Auto[bool],
    persistent_workers: Auto[bool],
    drop_last: Auto[bool] = False,
    prefetch_factor: Auto[Optional[int]],
    process_index: Auto[int],
    dataloader: Ref[DataLoader],
    distributed_state: Auto[DistributedState],
    seed: Auto[int] = 42,
    is_training: Auto[bool] = True,
    group_by_length: Auto[bool] = False,
    group_by_modality_length: Auto[bool] = False,
    length_column_name: Auto[str] = "num_tokens",
    group_by_length_mega_batch_mult: Auto[int] = 50,
) -> Context:
    if group_by_length:
        costs = _resolve_lengths(
            dataset,
            length_column_name=str(length_column_name),
            group_by_modality_length=bool(group_by_modality_length),
        )
        if costs is None:
            raise ValueError(
                "group_by_length=True but failed to resolve sample lengths/costs from dataset."
            )
        sampler = DistributedCostBalancedSampler(
            costs=costs,
            world_size=int(distributed_state.num_processes),
            rank=int(distributed_state.process_index),
            per_rank_batch_size=int(bsz),
            shuffle=bool(is_training),
            mega_batch_mult=int(group_by_length_mega_batch_mult),
            seed=int(seed),
            drop_last=bool(drop_last),
        )
    else:
        sampler = DistributedSampler(
            dataset,
            num_replicas=distributed_state.num_processes,
            rank=distributed_state.process_index,
            shuffle=is_training,
            seed=seed,
            drop_last=drop_last,
        )

    dataloader_params = {
        "batch_size": bsz,
        "collate_fn": data_collator,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers,
        "sampler": sampler,
        "drop_last": drop_last,
    }

    if prefetch_factor is not None and num_workers > 0:
        dataloader_params["prefetch_factor"] = prefetch_factor

    if is_training:
        dataloader_params["worker_init_fn"] = partial(
            _seed_worker, num_workers=num_workers, rank=process_index
        )

    return ctx.set(dataloader, DataLoader(dataset, **dataloader_params))

