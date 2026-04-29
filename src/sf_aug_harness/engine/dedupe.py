"""Embedding-based semantic dedup for QA pairs.

Greedy linear pass: for each new item, compute its embedding (in batches),
compare against the running list of kept embeddings via a single matmul,
drop if any cosine similarity >= threshold, otherwise append to kept list.

O(n x k) memory where k is the count of kept items. Designed for ~50k QA
rows with ~768-dim embeddings (~150 MB float32 worst case).
"""

from __future__ import annotations

import asyncio
import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from sf_aug_harness.engine.runtime_paths import cache_dir

logger = logging.getLogger(__name__)


@dataclass
class DedupeStats:
    """Result of `dedupe_via_embeddings()`."""

    keep_indices: list[int] = field(default_factory=list)
    n_input: int = 0
    n_kept: int = 0
    n_dropped: int = 0
    sample_dropped: list[dict] = field(default_factory=list)
    # each sample_dropped item: {"dropped_idx": int, "kept_idx": int, "similarity": float}


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


async def _embed_batch(
    async_client, model: str, texts: list[str], *, max_retries: int = 5,
) -> np.ndarray:
    """Call the async embeddings API and return a (len(texts), D) float32 matrix.

    Wraps the call in exponential backoff so transient SeekrFlow errors
    (rate limits, 5xx, pydantic ValidationError on error-shape responses)
    don't immediately kill the dedup run.
    """
    import asyncio as _asyncio
    import random as _random

    delay = 1.0
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = await async_client.embeddings.create(model=model, input=texts)
            vectors = [item.embedding for item in response.data]
            return np.asarray(vectors, dtype=np.float32)
        except Exception as exc:
            last_exc = exc
            if attempt == max_retries:
                break
            sleep_for = delay + _random.uniform(0, 0.5)
            logger.warning(
                "embeddings.create failed (attempt %d/%d): %s — retrying in %.1fs",
                attempt + 1, max_retries + 1, type(exc).__name__, sleep_for,
            )
            await _asyncio.sleep(sleep_for)
            delay = min(delay * 2, 30.0)
    raise RuntimeError(
        f"embeddings.create failed after {max_retries + 1} attempts; last error: {last_exc!r}"
    )


async def dedupe_via_embeddings(
    items: list[str],
    async_client,
    *,
    model: str,
    threshold: float = 0.92,
    batch_size: int = 64,
    concurrency: int = 10,
    checkpoint_path: Path | None = None,
) -> DedupeStats:
    """Drop near-duplicates from `items` using cosine similarity of embeddings.

    Returns DedupeStats with keep_indices and sample_dropped (up to 5).
    Maintains a checkpoint at `checkpoint_path` (default
    `.sf-aug-harness/cache/dedupe_checkpoint.pkl`) every 16 batches; on retry
    resumes from last completed batch.
    """
    n = len(items)
    stats = DedupeStats(n_input=n)
    if n == 0:
        return stats

    if checkpoint_path is None:
        checkpoint_path = cache_dir() / "dedupe_checkpoint.pkl"
    checkpoint_path = Path(checkpoint_path)

    # Resume from checkpoint if present
    next_index = 0
    kept_embeds_list: list[np.ndarray] = []
    if checkpoint_path.exists():
        try:
            with checkpoint_path.open("rb") as f:
                ckpt = pickle.load(f)
            if ckpt.get("n_input") == n:  # only trust if input size matches
                next_index = ckpt["next_index"]
                stats.keep_indices = ckpt["keep_indices"]
                stats.sample_dropped = ckpt["sample_dropped"]
                kept_embeds_list = ckpt["kept_embeds_list"]
                logger.info("dedupe: resumed from checkpoint at index %d", next_index)
        except Exception as exc:
            logger.warning("dedupe: failed to load checkpoint (%s); starting fresh", exc)

    sem = asyncio.Semaphore(concurrency)

    async def _bounded_embed(texts: list[str]) -> np.ndarray:
        async with sem:
            return await _embed_batch(async_client, model, texts)

    batch_count = 0
    while next_index < n:
        end = min(next_index + batch_size, n)
        batch_texts = items[next_index:end]
        batch_embeds = await _bounded_embed(batch_texts)
        batch_embeds = _l2_normalize(batch_embeds)

        for local_i, vec in enumerate(batch_embeds):
            global_i = next_index + local_i

            if not kept_embeds_list:
                kept_embeds_list.append(vec)
                stats.keep_indices.append(global_i)
                continue

            kept_matrix = np.stack(kept_embeds_list)
            sims = kept_matrix @ vec  # cosine similarity (both already normalized)
            max_idx = int(np.argmax(sims))
            max_sim = float(sims[max_idx])

            if max_sim >= threshold:
                stats.n_dropped += 1
                if len(stats.sample_dropped) < 5:
                    stats.sample_dropped.append({
                        "dropped_idx": global_i,
                        "kept_idx": stats.keep_indices[max_idx],
                        "similarity": max_sim,
                    })
            else:
                kept_embeds_list.append(vec)
                stats.keep_indices.append(global_i)

        next_index = end
        batch_count += 1

        # Persist checkpoint every 16 batches
        if batch_count % 16 == 0 and next_index < n:
            try:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                with checkpoint_path.open("wb") as f:
                    pickle.dump({
                        "n_input": n,
                        "next_index": next_index,
                        "keep_indices": stats.keep_indices,
                        "sample_dropped": stats.sample_dropped,
                        "kept_embeds_list": kept_embeds_list,
                    }, f)
            except Exception as exc:
                logger.warning("dedupe: checkpoint write failed (%s); continuing", exc)

        if batch_count % 4 == 0 or next_index == n:
            logger.info(
                "dedupe: %d/%d processed, %d kept, %d dropped",
                next_index, n, len(stats.keep_indices), stats.n_dropped,
            )

    stats.n_kept = len(stats.keep_indices)

    # Clean up checkpoint on success
    if checkpoint_path.exists():
        try:
            checkpoint_path.unlink()
        except OSError:
            pass

    return stats
