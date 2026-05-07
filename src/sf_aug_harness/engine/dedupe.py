"""Embedding-based semantic dedup for QA pairs.

Greedy linear pass: for each new item, compute its embedding (in batches),
compare against the running list of kept embeddings via a single matmul,
drop if any cosine similarity >= threshold, otherwise append to kept list.

O(n x k) memory where k is the count of kept items. Designed for ~50k QA
rows with ~768-dim embeddings (~150 MB float32 worst case).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import pickle
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from sf_aug_harness.engine.runtime_paths import cache_dir

logger = logging.getLogger(__name__)

DEFAULT_DEDUPE_THRESHOLD = 0.995
CHECKPOINT_VERSION = 5
EMBEDDING_CACHE_VERSION = 1
DEDUPE_RESULT_CACHE_VERSION = 4


@dataclass
class DedupeStats:
    """Result of `dedupe_via_embeddings()`."""

    keep_indices: list[int] = field(default_factory=list)
    n_input: int = 0
    n_kept: int = 0
    n_dropped: int = 0
    sample_dropped: list[dict] = field(default_factory=list)
    dropped_pairs: list[dict] = field(default_factory=list)
    result_cache_hit: bool = False
    embedding_cache_hit: bool = False
    n_embeddings_loaded: int = 0
    n_embeddings_created: int = 0
    # each dropped pair item: {"dropped_idx": int, "kept_idx": int, "similarity": float}


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


def _input_hash(items: list[str]) -> str:
    h = hashlib.sha256()
    for item in items:
        encoded = item.encode("utf-8")
        h.update(len(encoded).to_bytes(8, "big"))
        h.update(encoded)
    return h.hexdigest()


def _checkpoint_config(*, model: str, threshold: float, batch_size: int) -> dict:
    return {
        "model": model,
        "threshold": threshold,
        "batch_size": batch_size,
    }


def embedding_cache_key(items: list[str], *, model: str) -> str:
    payload = {
        "version": EMBEDDING_CACHE_VERSION,
        "input_hash": _input_hash(items),
        "model": model,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def dedupe_result_cache_key(items: list[str], *, model: str, threshold: float) -> str:
    payload = {
        "version": DEDUPE_RESULT_CACHE_VERSION,
        "input_hash": _input_hash(items),
        "model": model,
        "threshold": threshold,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _checkpoint_matches(ckpt: dict, *, n: int, input_hash: str, config: dict) -> bool:
    next_index = ckpt.get("next_index")
    keep_indices = ckpt.get("keep_indices")
    kept_count = _checkpoint_embed_count(ckpt, "kept_embeds", "kept_embeds_list")
    all_count = _checkpoint_embed_count(ckpt, "all_embeds", "all_embeds_list")
    return (
        ckpt.get("version") == CHECKPOINT_VERSION
        and ckpt.get("n_input") == n
        and ckpt.get("input_hash") == input_hash
        and ckpt.get("config") == config
        and isinstance(next_index, int)
        and 0 <= next_index <= n
        and isinstance(keep_indices, list)
        and all(isinstance(i, int) and 0 <= i < next_index for i in keep_indices)
        and kept_count == len(keep_indices)
        and all_count == next_index
    )


def _checkpoint_embed_count(ckpt: dict, array_key: str, list_key: str) -> int | None:
    value = ckpt.get(array_key)
    if isinstance(value, np.ndarray):
        return int(value.shape[0]) if value.ndim == 2 else None
    value = ckpt.get(list_key)
    if isinstance(value, list):
        return len(value)
    return None


def _checkpoint_embeddings(ckpt: dict, array_key: str, list_key: str) -> np.ndarray:
    value = ckpt.get(array_key)
    if isinstance(value, np.ndarray):
        return np.asarray(value, dtype=np.float32)
    value = ckpt.get(list_key)
    if isinstance(value, list):
        if not value:
            return np.empty((0, 0), dtype=np.float32)
        return np.stack(value).astype(np.float32, copy=False)
    raise ValueError(f"checkpoint missing {array_key}/{list_key}")


def _result_cache_config(*, model: str, threshold: float) -> dict:
    return {
        "model": model,
        "threshold": threshold,
        "algorithm": "greedy-kept-v1",
    }


def _load_result_cache(
    path: Path,
    *,
    n: int,
    input_hash: str,
    config: dict,
) -> DedupeStats | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("dedupe: failed to load result cache (%s); recomputing", exc)
        return None
    if (
        payload.get("version") != DEDUPE_RESULT_CACHE_VERSION
        or payload.get("n_input") != n
        or payload.get("input_hash") != input_hash
        or payload.get("config") != config
    ):
        return None
    keep_indices = payload.get("keep_indices")
    sample_dropped = payload.get("sample_dropped")
    dropped_pairs = payload.get("dropped_pairs")
    if (
        not isinstance(keep_indices, list)
        or not all(isinstance(i, int) and 0 <= i < n for i in keep_indices)
        or not isinstance(sample_dropped, list)
        or not isinstance(dropped_pairs, list)
    ):
        return None
    return DedupeStats(
        keep_indices=keep_indices,
        n_input=n,
        n_kept=int(payload.get("n_kept", len(keep_indices))),
        n_dropped=int(payload.get("n_dropped", n - len(keep_indices))),
        sample_dropped=sample_dropped,
        dropped_pairs=dropped_pairs,
        result_cache_hit=True,
    )


def _write_result_cache(path: Path, *, input_hash: str, config: dict, stats: DedupeStats) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "version": DEDUPE_RESULT_CACHE_VERSION,
        "n_input": stats.n_input,
        "input_hash": input_hash,
        "config": config,
        "keep_indices": stats.keep_indices,
        "n_kept": stats.n_kept,
        "n_dropped": stats.n_dropped,
        "sample_dropped": stats.sample_dropped,
        "dropped_pairs": stats.dropped_pairs,
    }
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _load_embedding_cache(path: Path, *, n: int, input_hash: str, model: str) -> np.ndarray | None:
    try:
        with np.load(path, allow_pickle=False) as payload:
            if int(payload["version"]) != EMBEDDING_CACHE_VERSION:
                return None
            if int(payload["n_input"]) != n:
                return None
            if str(payload["input_hash"].item()) != input_hash:
                return None
            if str(payload["model"].item()) != model:
                return None
            embeddings = np.asarray(payload["embeddings"], dtype=np.float32)
    except Exception as exc:
        logger.warning("dedupe: failed to load embedding cache (%s); re-embedding", exc)
        return None
    if embeddings.ndim != 2 or embeddings.shape[0] != n:
        return None
    return embeddings


def _write_embedding_cache(
    path: Path,
    *,
    input_hash: str,
    model: str,
    embeddings: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp.open("wb") as f:
            np.savez_compressed(
                f,
                version=np.array(EMBEDDING_CACHE_VERSION, dtype=np.int64),
                n_input=np.array(embeddings.shape[0], dtype=np.int64),
                input_hash=np.array(input_hash),
                model=np.array(model),
                embeddings=np.asarray(embeddings, dtype=np.float32),
            )
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _dedupe_from_embeddings(
    items: list[str],
    embeddings: np.ndarray,
    *,
    threshold: float,
    progress_callback: Callable[[int, int, int, int], None] | None = None,
) -> DedupeStats:
    stats = DedupeStats(n_input=int(embeddings.shape[0]))
    n = stats.n_input
    if n == 0:
        return stats
    dim = int(embeddings.shape[1])
    kept_embeddings = np.empty((n, dim), dtype=np.float32)
    kept_count = 0
    next_progress_pct = 20
    for global_i, vec in enumerate(embeddings):
        if kept_count == 0:
            kept_embeddings[kept_count] = vec
            kept_count += 1
            stats.keep_indices.append(global_i)
        else:
            sims = kept_embeddings[:kept_count] @ vec
            max_idx = int(np.argmax(sims))
            max_sim = float(sims[max_idx])

            if max_sim >= threshold:
                kept_idx = stats.keep_indices[max_idx]
                stats.n_dropped += 1
                pair = {
                    "dropped_idx": global_i,
                    "kept_idx": kept_idx,
                    "similarity": max_sim,
                }
                stats.dropped_pairs.append(pair)
                if len(stats.sample_dropped) < 5:
                    stats.sample_dropped.append(pair)
            else:
                kept_embeddings[kept_count] = vec
                kept_count += 1
                stats.keep_indices.append(global_i)

        processed = global_i + 1
        pct_done = int(processed * 100 / n) if n else 100
        should_report_progress = processed == n or pct_done >= next_progress_pct
        if should_report_progress and progress_callback is not None:
            progress_callback(processed, n, len(stats.keep_indices), stats.n_dropped)
            while next_progress_pct <= pct_done:
                next_progress_pct += 20

    stats.n_kept = kept_count
    return stats


async def _embed_batch(
    async_client,
    model: str,
    texts: list[str],
    *,
    max_retries: int = 5,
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
                attempt + 1,
                max_retries + 1,
                type(exc).__name__,
                sleep_for,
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
    threshold: float = DEFAULT_DEDUPE_THRESHOLD,
    batch_size: int = 64,
    concurrency: int = 10,
    checkpoint_path: Path | None = None,
    embedding_cache_path: Path | None = None,
    result_cache_path: Path | None = None,
    progress_callback: Callable[[int, int, int, int], None] | None = None,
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

    input_hash = _input_hash(items)
    config = _checkpoint_config(model=model, threshold=threshold, batch_size=batch_size)
    result_config = _result_cache_config(model=model, threshold=threshold)

    if result_cache_path is not None:
        result_cache_path = Path(result_cache_path)
        if result_cache_path.exists():
            cached = _load_result_cache(
                result_cache_path,
                n=n,
                input_hash=input_hash,
                config=result_config,
            )
            if cached is not None:
                return cached

    if embedding_cache_path is not None:
        embedding_cache_path = Path(embedding_cache_path)
        if embedding_cache_path.exists():
            embeddings = _load_embedding_cache(
                embedding_cache_path,
                n=n,
                input_hash=input_hash,
                model=model,
            )
            if embeddings is not None:
                stats = _dedupe_from_embeddings(
                    items,
                    embeddings,
                    threshold=threshold,
                    progress_callback=progress_callback,
                )
                stats.embedding_cache_hit = True
                stats.n_embeddings_loaded = n
                if result_cache_path is not None:
                    _write_result_cache(
                        result_cache_path,
                        input_hash=input_hash,
                        config=result_config,
                        stats=stats,
                    )
                return stats

    if async_client is None:
        raise RuntimeError("embedding cache miss and async_client is required for dedup embeddings")

    # Resume from checkpoint if present and tied to this exact input/config.
    next_index = 0
    kept_embeddings: np.ndarray | None = None
    kept_count = 0
    all_embeddings: np.ndarray | None = None
    if checkpoint_path.exists():
        try:
            with checkpoint_path.open("rb") as f:
                ckpt = pickle.load(f)
            if _checkpoint_matches(ckpt, n=n, input_hash=input_hash, config=config):
                next_index = ckpt["next_index"]
                stats.keep_indices = ckpt["keep_indices"]
                stats.sample_dropped = ckpt["sample_dropped"]
                stats.dropped_pairs = ckpt.get("dropped_pairs", [])
                checkpoint_all = _checkpoint_embeddings(ckpt, "all_embeds", "all_embeds_list")
                checkpoint_kept = _checkpoint_embeddings(ckpt, "kept_embeds", "kept_embeds_list")
                if next_index > 0:
                    dim = int(checkpoint_all.shape[1])
                    all_embeddings = np.empty((n, dim), dtype=np.float32)
                    all_embeddings[:next_index] = checkpoint_all
                    kept_embeddings = np.empty((n, dim), dtype=np.float32)
                    kept_count = len(stats.keep_indices)
                    kept_embeddings[:kept_count] = checkpoint_kept
                stats.n_dropped = ckpt.get("n_dropped", next_index - len(stats.keep_indices))
                stats.n_embeddings_created = next_index
                logger.info("dedupe: resumed from checkpoint at index %d", next_index)
                if progress_callback is not None:
                    progress_callback(next_index, n, len(stats.keep_indices), stats.n_dropped)
            else:
                logger.info(
                    "dedupe: ignoring checkpoint for different input/config (%s)",
                    checkpoint_path,
                )
        except Exception as exc:
            logger.warning("dedupe: failed to load checkpoint (%s); starting fresh", exc)

    sem = asyncio.Semaphore(concurrency)

    async def _bounded_embed(texts: list[str]) -> np.ndarray:
        async with sem:
            return await _embed_batch(async_client, model, texts)

    batch_count = 0
    next_progress_pct = 20
    while next_index < n:
        end = min(next_index + batch_size, n)
        batch_texts = items[next_index:end]
        batch_embeds = await _bounded_embed(batch_texts)
        batch_embeds = _l2_normalize(batch_embeds)
        if all_embeddings is None or kept_embeddings is None:
            dim = int(batch_embeds.shape[1])
            all_embeddings = np.empty((n, dim), dtype=np.float32)
            kept_embeddings = np.empty((n, dim), dtype=np.float32)
        stats.n_embeddings_created += len(batch_texts)
        all_embeddings[next_index:end] = batch_embeds

        for local_i, vec in enumerate(batch_embeds):
            global_i = next_index + local_i

            if kept_count == 0:
                kept_embeddings[kept_count] = vec
                kept_count += 1
                stats.keep_indices.append(global_i)
                continue

            sims = kept_embeddings[:kept_count] @ vec  # cosine similarity (both already normalized)
            max_idx = int(np.argmax(sims))
            max_sim = float(sims[max_idx])

            if max_sim >= threshold:
                kept_idx = stats.keep_indices[max_idx]
                stats.n_dropped += 1
                pair = {
                    "dropped_idx": global_i,
                    "kept_idx": kept_idx,
                    "similarity": max_sim,
                }
                stats.dropped_pairs.append(pair)
                if len(stats.sample_dropped) < 5:
                    stats.sample_dropped.append(pair)
            else:
                kept_embeddings[kept_count] = vec
                kept_count += 1
                stats.keep_indices.append(global_i)

        next_index = end
        batch_count += 1

        # Persist checkpoint every 16 batches
        if batch_count % 16 == 0 and next_index < n:
            checkpoint_tmp = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
            try:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                with checkpoint_tmp.open("wb") as f:
                    pickle.dump(
                        {
                            "version": CHECKPOINT_VERSION,
                            "n_input": n,
                            "input_hash": input_hash,
                            "config": config,
                            "next_index": next_index,
                            "keep_indices": stats.keep_indices,
                            "n_dropped": stats.n_dropped,
                            "sample_dropped": stats.sample_dropped,
                            "dropped_pairs": stats.dropped_pairs,
                            "kept_embeds": kept_embeddings[:kept_count].copy(),
                            "all_embeds": all_embeddings[:next_index].copy(),
                        },
                        f,
                    )
                os.replace(checkpoint_tmp, checkpoint_path)
            except Exception as exc:
                checkpoint_tmp.unlink(missing_ok=True)
                logger.warning("dedupe: checkpoint write failed (%s); continuing", exc)

        pct_done = int(next_index * 100 / n)
        should_report_progress = next_index == n or pct_done >= next_progress_pct
        if should_report_progress:
            logger.info(
                "dedupe: %d/%d processed, %d kept, %d dropped",
                next_index,
                n,
                len(stats.keep_indices),
                stats.n_dropped,
            )
            if progress_callback is not None:
                progress_callback(next_index, n, len(stats.keep_indices), stats.n_dropped)
            while next_progress_pct <= pct_done:
                next_progress_pct += 20

    stats.n_kept = kept_count

    # Clean up checkpoint on success
    if checkpoint_path.exists():
        try:
            checkpoint_path.unlink()
        except OSError:
            pass

    if embedding_cache_path is not None and all_embeddings is not None:
        _write_embedding_cache(
            embedding_cache_path,
            input_hash=input_hash,
            model=model,
            embeddings=all_embeddings,
        )
    if result_cache_path is not None:
        _write_result_cache(
            result_cache_path,
            input_hash=input_hash,
            config=result_config,
            stats=stats,
        )

    return stats
