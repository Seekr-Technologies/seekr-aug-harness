from __future__ import annotations

import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from sf_aug_harness.engine.dedupe import (
    CHECKPOINT_VERSION,
    _checkpoint_config,
    _input_hash,
    dedupe_via_embeddings,
)


class _Embeddings:
    def __init__(self, vectors_by_text: dict[str, list[float]]):
        self._vectors_by_text = vectors_by_text
        self.calls: list[list[str]] = []

    async def create(self, *, model: str, input: list[str]):
        self.calls.append(list(input))
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=self._vectors_by_text[text]) for text in input]
        )


class _Client:
    def __init__(self, vectors_by_text: dict[str, list[float]]):
        self.embeddings = _Embeddings(vectors_by_text)


@pytest.mark.asyncio
async def test_dedupe_ignores_legacy_checkpoint_with_only_matching_row_count(tmp_path) -> None:
    checkpoint_path = tmp_path / "dedupe.pkl"
    checkpoint_path.write_bytes(
        pickle.dumps(
            {
                "n_input": 3,
                "next_index": 2,
                "keep_indices": [0],
                "sample_dropped": [],
                "kept_embeds_list": [np.array([1.0, 0.0], dtype=np.float32)],
            }
        )
    )
    client = _Client(
        {
            "a": [1.0, 0.0],
            "b": [0.0, 1.0],
            "c": [0.7, 0.7],
        }
    )

    stats = await dedupe_via_embeddings(
        ["a", "b", "c"],
        client,
        model="test-model",
        threshold=0.98,
        batch_size=2,
        concurrency=1,
        checkpoint_path=checkpoint_path,
    )

    assert client.embeddings.calls == [["a", "b"], ["c"]]
    assert stats.keep_indices == [0, 1, 2]


@pytest.mark.asyncio
async def test_dedupe_resumes_only_exact_input_and_config_checkpoint(tmp_path) -> None:
    items = ["a", "b", "c"]
    checkpoint_path = tmp_path / "dedupe.pkl"
    checkpoint_path.write_bytes(
        pickle.dumps(
            {
                "version": CHECKPOINT_VERSION,
                "n_input": len(items),
                "input_hash": _input_hash(items),
                "config": _checkpoint_config(
                    model="test-model",
                    threshold=0.98,
                    batch_size=2,
                ),
                "next_index": 2,
                "keep_indices": [0, 1],
                "n_dropped": 0,
                "sample_dropped": [],
                "kept_embeds_list": [
                    np.array([1.0, 0.0], dtype=np.float32),
                    np.array([0.0, 1.0], dtype=np.float32),
                ],
                "all_embeds_list": [
                    np.array([1.0, 0.0], dtype=np.float32),
                    np.array([0.0, 1.0], dtype=np.float32),
                ],
            }
        )
    )
    client = _Client(
        {
            "a": [1.0, 0.0],
            "b": [0.0, 1.0],
            "c": [0.7, 0.7],
        }
    )

    stats = await dedupe_via_embeddings(
        items,
        client,
        model="test-model",
        threshold=0.98,
        batch_size=2,
        concurrency=1,
        checkpoint_path=checkpoint_path,
    )

    assert client.embeddings.calls == [["c"]]
    assert stats.keep_indices == [0, 1, 2]


@pytest.mark.asyncio
async def test_dedupe_reuses_completed_result_cache_without_client(tmp_path) -> None:
    items = ["a", "b"]
    embedding_cache_path = tmp_path / "embeddings.npz"
    result_cache_path = tmp_path / "result.json"
    client = _Client(
        {
            "a": [1.0, 0.0],
            "b": [0.99, 0.1],
        }
    )

    first = await dedupe_via_embeddings(
        items,
        client,
        model="test-model",
        threshold=0.98,
        batch_size=2,
        concurrency=1,
        checkpoint_path=tmp_path / "dedupe.pkl",
        embedding_cache_path=embedding_cache_path,
        result_cache_path=result_cache_path,
    )
    assert client.embeddings.calls == [["a", "b"]]
    assert first.keep_indices == [0]
    assert embedding_cache_path.exists()
    assert result_cache_path.exists()

    second = await dedupe_via_embeddings(
        items,
        None,
        model="test-model",
        threshold=0.98,
        batch_size=2,
        concurrency=1,
        checkpoint_path=tmp_path / "dedupe.pkl",
        embedding_cache_path=embedding_cache_path,
        result_cache_path=result_cache_path,
    )

    assert second.result_cache_hit is True
    assert second.keep_indices == [0]


@pytest.mark.asyncio
async def test_dedupe_flags_high_similarity_rows_even_when_text_has_domain_specific_codes(
    tmp_path,
) -> None:
    items = [
        "Where is this rule? It is in section 42-711.",
        "Where is this rule? It is in section 42-716.",
    ]
    client = _Client(
        {
            items[0]: [1.0, 0.0],
            items[1]: [1.0, 0.0],
        }
    )

    stats = await dedupe_via_embeddings(
        items,
        client,
        model="test-model",
        threshold=0.995,
        batch_size=2,
        concurrency=1,
        checkpoint_path=tmp_path / "dedupe.pkl",
    )

    assert stats.keep_indices == [0]
    assert stats.n_dropped == 1
    assert stats.dropped_pairs == [{"dropped_idx": 1, "kept_idx": 0, "similarity": 1.0}]


@pytest.mark.asyncio
async def test_dedupe_reuses_embedding_cache_for_new_threshold(tmp_path) -> None:
    items = ["a", "b"]
    embedding_cache_path = tmp_path / "embeddings.npz"
    client = _Client(
        {
            "a": [1.0, 0.0],
            "b": [0.99, 0.1],
        }
    )

    await dedupe_via_embeddings(
        items,
        client,
        model="test-model",
        threshold=0.98,
        batch_size=2,
        concurrency=1,
        checkpoint_path=tmp_path / "dedupe.pkl",
        embedding_cache_path=embedding_cache_path,
        result_cache_path=tmp_path / "result-98.json",
    )

    cached = await dedupe_via_embeddings(
        items,
        None,
        model="test-model",
        threshold=0.999,
        batch_size=2,
        concurrency=1,
        checkpoint_path=tmp_path / "dedupe.pkl",
        embedding_cache_path=embedding_cache_path,
        result_cache_path=tmp_path / "result-999.json",
    )

    assert cached.embedding_cache_hit is True
    assert cached.n_embeddings_loaded == 2
    assert cached.keep_indices == [0, 1]


@pytest.mark.asyncio
async def test_dedupe_progress_callback_reports_milestones(tmp_path) -> None:
    items = ["a", "b", "c"]
    client = _Client(
        {
            "a": [1.0, 0.0],
            "b": [0.0, 1.0],
            "c": [0.7, 0.7],
        }
    )
    events: list[tuple[int, int, int, int]] = []

    stats = await dedupe_via_embeddings(
        items,
        client,
        model="test-model",
        threshold=0.98,
        batch_size=2,
        concurrency=1,
        checkpoint_path=tmp_path / "dedupe.pkl",
        progress_callback=lambda processed, total, kept, dropped: events.append(
            (processed, total, kept, dropped)
        ),
    )

    assert stats.keep_indices == [0, 1, 2]
    assert events == [(2, 3, 2, 0), (3, 3, 3, 0)]
