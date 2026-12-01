"""
Tests for the rag_memory plugin.

All tests use the zero-dependency ``memory://`` backend — no external DB needed.
"""

import pytest
from unittest.mock import patch

from ..rag_memory import RagMemory, _chunk_text, register_plugin
from ..backends import store_from_dsn
from ..backends.memory_numpy import MemoryNumpyStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fake_embedder(text: str):
    """Deterministic embedder: returns a 4-dim vector based on text hash."""
    import hashlib
    h = int(hashlib.md5(text.encode()).hexdigest(), 16)
    return [(h >> (i * 8) & 0xFF) / 255.0 for i in range(4)]


def _make_rag() -> RagMemory:
    return RagMemory(dsn="memory://", embedder=_fake_embedder)


# ---------------------------------------------------------------------------
# Backend: DSN factory
# ---------------------------------------------------------------------------

class TestStoreDsn:
    def test_memory_scheme_returns_numpy_store(self):
        store = store_from_dsn("memory://")
        assert isinstance(store, MemoryNumpyStore)

    def test_empty_dsn_defaults_to_memory(self):
        store = store_from_dsn("")
        assert isinstance(store, MemoryNumpyStore)

    def test_unknown_scheme_raises(self):
        with pytest.raises(ValueError, match="Unknown RAG backend scheme"):
            store_from_dsn("unknown://foo")


# ---------------------------------------------------------------------------
# Backend: MemoryNumpyStore
# ---------------------------------------------------------------------------

class TestMemoryNumpyStore:
    def test_upsert_and_get(self):
        store = MemoryNumpyStore()
        store.upsert("col", "id1", "hello world", [0.1, 0.9, 0.0, 0.0])
        rec = store.get("col", "id1")
        assert rec["text"] == "hello world"
        assert rec["id"] == "id1"

    def test_get_missing_returns_empty(self):
        store = MemoryNumpyStore()
        assert store.get("col", "nope") == {}

    def test_delete(self):
        store = MemoryNumpyStore()
        store.upsert("col", "id1", "text", [1.0, 0.0])
        assert store.delete("col", "id1") is True
        assert store.get("col", "id1") == {}
        assert store.delete("col", "id1") is False

    def test_query_cosine_ranking(self):
        store = MemoryNumpyStore()
        store.upsert("col", "a", "near", [1.0, 0.0, 0.0, 0.0])
        store.upsert("col", "b", "far", [0.0, 1.0, 0.0, 0.0])
        results = store.query("col", [1.0, 0.0, 0.0, 0.0], k=2)
        assert results[0]["id"] == "a"
        assert results[0]["score"] > results[1]["score"]

    def test_query_empty_collection(self):
        store = MemoryNumpyStore()
        assert store.query("empty", [1.0, 0.0], k=5) == []

    def test_query_with_filter(self):
        store = MemoryNumpyStore()
        store.upsert("col", "x", "match", [1.0, 0.0], metadata={"kind": "A"})
        store.upsert("col", "y", "no match", [1.0, 0.0], metadata={"kind": "B"})
        results = store.query("col", [1.0, 0.0], k=10, filter={"kind": "A"})
        assert len(results) == 1
        assert results[0]["id"] == "x"

    def test_list_collections(self):
        store = MemoryNumpyStore()
        store.upsert("col_a", "1", "text", [1.0])
        store.upsert("col_b", "2", "text", [0.0])
        assert set(store.list_collections()) == {"col_a", "col_b"}

    def test_reset(self):
        store = MemoryNumpyStore()
        store.upsert("col", "1", "text", [1.0])
        store.reset("col")
        assert store.query("col", [1.0], k=1) == []


# ---------------------------------------------------------------------------
# RagMemory: upsert / search / get / update / delete
# ---------------------------------------------------------------------------

class TestRagMemory:
    def test_upsert_and_search(self):
        rag = _make_rag()
        rag.upsert("docs", "Hello world", metadata={"type": "greeting"})
        results = rag.search("docs", "Hello world", k=1)
        assert len(results) == 1
        assert results[0]["text"] == "Hello world"

    def test_upsert_returns_id(self):
        rag = _make_rag()
        id1 = rag.upsert("docs", "text A", id="my-id")
        assert id1 == "my-id"

    def test_upsert_auto_generates_id(self):
        rag = _make_rag()
        id1 = rag.upsert("docs", "text A")
        assert id1 and isinstance(id1, str)

    def test_get_existing(self):
        rag = _make_rag()
        rag.upsert("docs", "some text", id="abc")
        rec = rag.get("docs", "abc")
        assert rec["text"] == "some text"

    def test_get_missing(self):
        rag = _make_rag()
        assert rag.get("docs", "missing") == {}

    def test_update_text(self):
        rag = _make_rag()
        rag.upsert("docs", "original", id="u1")
        result = rag.update("docs", "u1", text="updated")
        assert result is True
        assert rag.get("docs", "u1")["text"] == "updated"

    def test_update_missing_returns_false(self):
        rag = _make_rag()
        assert rag.update("docs", "nope", text="anything") is False

    def test_delete(self):
        rag = _make_rag()
        rag.upsert("docs", "bye", id="del1")
        assert rag.delete("docs", "del1") is True
        assert rag.get("docs", "del1") == {}

    def test_list_collections(self):
        rag = _make_rag()
        rag.upsert("alpha", "text")
        rag.upsert("beta", "text")
        cols = rag.list_collections()
        assert "alpha" in cols and "beta" in cols

    def test_search_empty_collection(self):
        rag = _make_rag()
        assert rag.search("nothing", "query", k=5) == []


# ---------------------------------------------------------------------------
# RagMemory: reindex
# ---------------------------------------------------------------------------

class TestReindex:
    def test_reindex_bulk_upsert(self):
        rag = _make_rag()
        docs = [
            {"collection": "kb", "text": "Doc one", "metadata": {"n": 1}},
            {"collection": "kb", "text": "Doc two", "metadata": {"n": 2}},
        ]
        count = rag.reindex(docs)
        assert count == 2
        results = rag.search("kb", "Doc", k=5)
        assert len(results) == 2

    def test_reindex_skips_missing_fields(self):
        rag = _make_rag()
        docs = [
            {"collection": "kb", "text": "valid"},
            {"text": "no collection"},
            {"collection": "kb"},
        ]
        count = rag.reindex(docs)
        assert count == 1


# ---------------------------------------------------------------------------
# RagMemory: ingest_document
# ---------------------------------------------------------------------------

class TestIngestDocument:
    def test_ingest_text_file(self, tmp_path):
        f = tmp_path / "note.txt"
        f.write_text("Sentence one. Sentence two. Sentence three.")
        rag = _make_rag()
        ids = rag.ingest_document("notes", str(f))
        assert len(ids) >= 1

    def test_ingest_markdown_file(self, tmp_path):
        f = tmp_path / "note.md"
        f.write_text("# Title\n\nSome content here. More content follows.")
        rag = _make_rag()
        ids = rag.ingest_document("notes", str(f))
        assert ids

    def test_ingest_missing_file_raises(self):
        rag = _make_rag()
        with pytest.raises(FileNotFoundError):
            rag.ingest_document("notes", "/nonexistent/file.txt")

    def test_ingest_attaches_metadata(self, tmp_path):
        f = tmp_path / "doc.txt"
        f.write_text("Important fact about the world.")
        rag = _make_rag()
        ids = rag.ingest_document("notes", str(f), metadata={"author": "test"})
        rec = rag.get("notes", ids[0])
        assert rec["metadata"].get("author") == "test"
        assert rec["metadata"].get("source_path") == str(f)

    def test_ingest_via_ocr_graceful_when_missing(self, tmp_path):
        f = tmp_path / "image.png"
        f.write_bytes(b"\x89PNG\r\n\x1a\n")  # minimal PNG header
        rag = _make_rag()
        with patch("maki.plugins.rag_memory.rag_memory.RagMemory._extract_via_ocr", return_value="ocr text"):
            ids = rag.ingest_document("notes", str(f))
        assert ids


# ---------------------------------------------------------------------------
# Text chunking helper
# ---------------------------------------------------------------------------

class TestChunkText:
    def test_short_text_returns_single_chunk(self):
        assert _chunk_text("short", 512, 64) == ["short"]

    def test_long_text_produces_multiple_chunks(self):
        text = ". ".join([f"Sentence {i}" for i in range(200)]) + "."
        chunks = _chunk_text(text, 200, 50)
        assert len(chunks) > 1

    def test_each_chunk_within_size_limit(self):
        text = ". ".join([f"Word {i}" for i in range(300)]) + "."
        for chunk in _chunk_text(text, 100, 20):
            assert len(chunk) <= 200  # generous: size is approximate

    def test_no_empty_chunks(self):
        text = "  ".join(["A" * 50] * 20)
        for chunk in _chunk_text(text, 100, 20):
            assert chunk.strip()


# ---------------------------------------------------------------------------
# register_plugin
# ---------------------------------------------------------------------------

def test_register_plugin_returns_rag_memory():
    inst = register_plugin(dsn="memory://", embedder=_fake_embedder)
    assert isinstance(inst, RagMemory)


# ---------------------------------------------------------------------------
# ALLOWED_METHODS contract
# ---------------------------------------------------------------------------

def test_allowed_methods_are_callable():
    from ..rag_memory import ALLOWED_METHODS
    rag = _make_rag()
    for method in ALLOWED_METHODS:
        assert callable(getattr(rag, method, None)), f"Missing method: {method}"


# ---------------------------------------------------------------------------
# Record id in the payload, backend options, Qdrant connection settings
# ---------------------------------------------------------------------------

class TestRagIdInPayload:
    def test_upsert_stores_id_without_touching_caller_metadata(self):
        rag = _make_rag()
        meta = {"author": "a"}
        rag.upsert("c", "hello", metadata=meta, id="doc-1")
        assert meta == {"author": "a"}
        assert rag.get("c", "doc-1")["metadata"] == {"author": "a", "_rag_id": "doc-1"}

    def test_update_with_new_metadata_keeps_the_id(self):
        rag = _make_rag()
        rag.upsert("c", "hello", id="doc-1")
        rag.update("c", "doc-1", metadata={"v": 2})
        assert rag.get("c", "doc-1")["metadata"] == {"v": 2, "_rag_id": "doc-1"}

    def test_search_can_filter_on_the_id(self):
        rag = _make_rag()
        rag.upsert("c", "hello", id="a")
        rag.upsert("c", "world", id="b")
        hits = rag.search("c", "hello", filter={"_rag_id": "b"})
        assert [h["id"] for h in hits] == ["b"]


class TestBackendOptions:
    def test_none_options_are_dropped(self):
        assert isinstance(store_from_dsn("memory://", api_key=None, https=None), MemoryNumpyStore)

    def test_unsupported_option_is_an_error(self):
        with pytest.raises(ValueError, match="api_key"):
            store_from_dsn("memory://", api_key="k")

    def test_log_line_hides_credentials_and_query(self):
        from ..rag_memory import _safe_dsn
        assert _safe_dsn("postgresql://u:secret@db:5432/x?sslmode=require") == "postgresql://db:5432/x"
        assert _safe_dsn("qdrant://[::1]:6333") == "qdrant://[::1]:6333"
        assert _safe_dsn("qdrant://h:notaport") == "qdrant://h:notaport"  # never raises
        assert _safe_dsn("memory://") == "memory://"


class TestQdrantSettings:
    def _store(self, dsn, monkeypatch, **kw):
        from ..backends import qdrant
        made = {}

        def client(**kwargs):
            made.update(kwargs)
            return object()

        monkeypatch.setattr(qdrant, "_QDRANT_AVAILABLE", True)
        monkeypatch.setattr(qdrant, "QdrantClient", client, raising=False)
        qdrant.QdrantStore(dsn, **kw)
        return made

    def test_defaults(self, monkeypatch):
        monkeypatch.delenv("QDRANT_API_KEY", raising=False)
        made = self._store("qdrant://h:7000", monkeypatch)
        assert made == {"host": "h", "port": 7000, "api_key": None, "https": None}

    def test_https_from_dsn_is_a_bool(self, monkeypatch):
        assert self._store("qdrant://h?https=true", monkeypatch)["https"] is True
        assert self._store("qdrant://h?https=0", monkeypatch)["https"] is False

    def test_https_argument_wins_over_dsn(self, monkeypatch):
        assert self._store("qdrant://h?https=true", monkeypatch, https=False)["https"] is False

    def test_bad_https_value_raises(self, monkeypatch):
        with pytest.raises(ValueError):
            self._store("qdrant://h?https=maybe", monkeypatch)

    def test_api_key_from_argument_or_env(self, monkeypatch):
        monkeypatch.setenv("QDRANT_API_KEY", "from-env")
        assert self._store("qdrant://h", monkeypatch)["api_key"] == "from-env"
        assert self._store("qdrant://h", monkeypatch, api_key="arg")["api_key"] == "arg"

    def test_api_key_in_dsn_is_refused(self, monkeypatch):
        with pytest.raises(ValueError):
            self._store("qdrant://h?api_key=secret", monkeypatch)

    def test_https_alone_reaches_the_store(self, monkeypatch):
        from ..backends import qdrant
        seen = {}
        monkeypatch.setattr(qdrant, "QdrantStore", lambda dsn, **kw: seen.update(kw) or object())
        store_from_dsn("qdrant://h", https=True)
        assert seen == {"https": True}


class TestQdrantInProcess:
    """Against a real qdrant-client (its in-process ``:memory:`` mode); skipped without the ``qdrant`` extra."""

    def _store(self):
        qdrant_client = pytest.importorskip("qdrant_client")
        from ..backends.qdrant import QdrantStore
        store = QdrantStore.__new__(QdrantStore)  # the constructor connects to host:port; use the local mode
        store._client = qdrant_client.QdrantClient(location=":memory:")
        store._dim = {}
        return store

    def test_upsert_query_get_delete(self):
        rag = RagMemory(dsn="memory://", embedder=_fake_embedder)
        rag._store = self._store()
        a = "00000000-0000-0000-0000-00000000000a"
        b = "00000000-0000-0000-0000-00000000000b"
        rag.upsert("docs", "vLLM batches requests", metadata={"topic": "vllm"}, id=a)
        rag.upsert("docs", "llama.cpp runs GGUF", metadata={"topic": "llamacpp"}, id=b)
        hits = rag.search("docs", "vLLM batches requests", k=2)
        assert hits[0]["id"] == a and hits[0]["text"] == "vLLM batches requests"
        assert hits[0]["metadata"] == {"topic": "vllm", "_rag_id": a}
        assert [h["id"] for h in rag.search("docs", "anything", k=5, filter={"topic": "llamacpp"})] == [b]
        assert rag.get("docs", b)["text"] == "llama.cpp runs GGUF"
        assert rag.delete("docs", a) is True
        assert rag.get("docs", a) == {}
        assert "docs" in rag.list_collections()

    def _rag(self):
        rag = RagMemory(dsn="memory://", embedder=_fake_embedder)
        rag._store = self._store()
        return rag

    def test_any_string_id_works_and_comes_back_as_given(self):
        # Qdrant only takes UUID or integer point ids; "doc-1" used to fail with "not a valid UUID".
        rag = self._rag()
        assert rag.upsert("docs", "hello there", id="doc-1") == "doc-1"
        assert rag.get("docs", "doc-1")["text"] == "hello there"
        assert rag.get("docs", "doc-1")["id"] == "doc-1"
        assert [h["id"] for h in rag.search("docs", "hello there", k=1)] == ["doc-1"]
        assert rag.upsert("docs", "hello again", id="doc-1") == "doc-1"  # same id, same point: an update
        assert len(rag.search("docs", "hello", k=10)) == 1
        assert rag.update("docs", "doc-1", metadata={"v": 2}) is True
        assert rag.get("docs", "doc-1")["metadata"] == {"v": 2, "_rag_id": "doc-1"}
        assert rag.delete("docs", "doc-1") is True
        assert rag.delete("docs", "doc-1") is False  # gone: reported like the other stores
        assert rag.get("docs", "doc-1") == {}

    def test_a_uuid_id_keeps_its_point_id(self):
        # Points written by earlier versions (UUID ids only) must still be found under the same id.
        rag = self._rag()
        point = "1b4e28ba-2fa1-11d2-883f-0016d3cca427"
        rag.upsert("docs", "x", id=point)
        assert [p.id for p in rag._store._client.retrieve("docs", ids=[point])] == [point]

    def test_reindex_with_plain_ids(self):
        rag = self._rag()
        assert rag.reindex([{"collection": "c", "text": "a", "id": "a-1"},
                            {"collection": "c", "text": "b", "id": "b-1"}]) == 2
        assert rag.get("c", "b-1")["text"] == "b"

    def test_missing_collection_is_empty_not_an_error(self):
        rag = self._rag()
        assert rag.search("nope", "anything") == []
        assert rag.get("nope", "x") == {}
        assert rag.delete("nope", "x") is False
