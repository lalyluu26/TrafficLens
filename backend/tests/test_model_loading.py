"""Cached AI startup must work without contacting Hugging Face."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from trafficlens.ai.models import ClipImageEmbedder, MultilingualTextEmbedder


@pytest.fixture(params=[ClipImageEmbedder, MultilingualTextEmbedder])
def embedder(request):
    return request.param


def test_cached_model_never_needs_the_hub(monkeypatch, embedder):
    model = object()

    def load(name, *, device, local_files_only=False):
        if not local_files_only:
            raise AssertionError("Network unavailable: cached startup must not contact the Hub")
        return model

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=load))
    assert embedder("cached-model", "cpu").model is model


def test_incomplete_cache_can_download_on_first_start(monkeypatch, embedder):
    model = object()
    load = Mock(side_effect=[OSError("Missing cached weights"), model])
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=load))
    assert embedder("new-model", "cpu").model is model
    assert load.call_count == 2
    assert load.call_args_list[0].kwargs["local_files_only"] is True
    assert not load.call_args_list[1].kwargs.get("local_files_only", False)


def test_model_runtime_error_is_not_retried_as_a_download(monkeypatch, embedder):
    load = Mock(side_effect=RuntimeError("Invalid model configuration"))
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=load))
    with pytest.raises(RuntimeError, match="Invalid model configuration"):
        embedder("broken-model", "cpu")
    assert load.call_count == 1


def test_failed_download_preserves_the_error(monkeypatch, embedder):
    load = Mock(side_effect=[OSError("Missing cached weights"), OSError("Hub unavailable")])
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=load))
    with pytest.raises(OSError, match="Hub unavailable"):
        embedder("new-model", "cpu")
