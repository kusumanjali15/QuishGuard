"""Tier-2 text encoder: ``sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`` on CPU.

Model input is ``normalize_url(url)`` (the same normalisation as the lexical
features). The output is the 384-dim mean-pooled embedding as float32, not
L2-normalised. ``max_seq_length`` is set explicitly (64 for this experiment);
longer inputs are truncated by the tokenizer.

Safety: ``check_input`` rejects non-strings, empty input, input that normalises
to nothing, and input longer than ``MAX_INPUT_CHARS`` (7,089: the maximum QR
capacity, ISO/IEC 18004 version 40, numeric mode) with ``EncoderInputError``.
A model that cannot be loaded raises ``EncoderUnavailable``. Both derive from
``EncoderError``, so a caller can catch one type; the cascade turns them into a
non-SAFE status. ``sentence_transformers`` is imported lazily, so importing this
module (and the unit tests) never downloads or loads the model.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from quishguard.features.normalize import normalize_url

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DIM = 384
DEFAULT_MAX_SEQ_LENGTH = 64
DEFAULT_BATCH_SIZE = 64
MAX_INPUT_CHARS = 7089
# Files needed by SentenceTransformer for this model (no ONNX / OpenVINO / TF copies).
_IGNORE = ["onnx/*", "openvino/*", "*.h5", "*.msgpack", "*.ot", "pytorch_model.bin"]
_VERSIONED = (
    "sentence-transformers",
    "transformers",
    "torch",
    "huggingface-hub",
    "numpy",
    "tokenizers",
    "safetensors",
)

F32 = npt.NDArray[np.float32]


class EncoderError(Exception):
    """Base class of every encoder failure."""


class EncoderInputError(EncoderError, ValueError):
    """The input cannot be encoded (not a string, empty, or too long)."""


class EncoderUnavailable(EncoderError, RuntimeError):
    """The encoder model cannot be loaded or produced an unusable output."""


class TextEncoder(Protocol):
    """What the cascade needs from an encoder (the real one or a test fake)."""

    model_name: str
    max_seq_length: int
    dim: int

    def encode_texts(self, texts: list[str]) -> F32: ...


def check_input(url: object) -> str:
    """Validate a raw URL and return the model input text (``normalize_url(url)``)."""
    if not isinstance(url, str):
        raise EncoderInputError(f"input must be str, got {type(url).__name__}")
    if len(url) > MAX_INPUT_CHARS:
        raise EncoderInputError(
            f"input is {len(url):,} characters; the maximum QR capacity is {MAX_INPUT_CHARS:,}"
        )
    if not url.strip():
        raise EncoderInputError("input is empty")
    text = normalize_url(url)
    if not text:
        raise EncoderInputError("input normalises to an empty string")
    return text


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def library_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": platform.python_version()}
    for name in _VERSIONED:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


class MiniLMEncoder:
    """The real encoder. Construction downloads (or reads from cache) a pinned snapshot."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
        revision: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        if max_seq_length < 1:
            raise ValueError("max_seq_length must be positive")
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.dim = DIM
        try:
            from huggingface_hub import snapshot_download
            from sentence_transformers import SentenceTransformer

            local = Path(snapshot_download(model_name, revision=revision, ignore_patterns=_IGNORE))
            self.model = SentenceTransformer(str(local), device="cpu")
        except Exception as e:  # import error, network, corrupt cache, ...
            raise EncoderUnavailable(f"cannot load {model_name}: {type(e).__name__}: {e}") from e
        self.model.eval()
        self.model.max_seq_length = max_seq_length
        self.local_dir = local
        # snapshots/<commit hash>/ in the Hugging Face cache layout
        self.revision = local.name if local.parent.name == "snapshots" else revision
        dim_fn = getattr(self.model, "get_embedding_dimension", None)
        if dim_fn is None:
            dim_fn = self.model.get_sentence_embedding_dimension
        got = dim_fn()
        if got != DIM:
            raise EncoderUnavailable(f"embedding dimension {got} != {DIM}")
        pooling = self.pooling_mode()
        if pooling != "mean":
            raise EncoderUnavailable(f"pooling mode {pooling!r} != 'mean'")

    def pooling_mode(self) -> str | None:
        for module in self.model:
            mode = getattr(module, "pooling_mode", None)
            if isinstance(mode, str):
                return mode
            if getattr(module, "pooling_mode_mean_tokens", False):
                return "mean"
        return None

    def encode_texts(self, texts: list[str], allow_empty: bool = False) -> F32:
        """Embeddings of already-normalised texts, shape ``(len(texts), 384)``, float32.

        ``allow_empty`` is for offline dataset embedding only (every pool row is
        embedded so all models see identical rows); the cascade never sets it.
        """
        if not texts:
            return np.zeros((0, DIM), dtype=np.float32)
        if any(not isinstance(t, str) or (not t and not allow_empty) for t in texts):
            raise EncoderInputError("every text must be a non-empty string")
        try:
            e = self.model.encode(
                texts,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=False,
                show_progress_bar=False,
            )
        except Exception as ex:
            raise EncoderUnavailable(f"encoding failed: {type(ex).__name__}: {ex}") from ex
        out = np.asarray(e, dtype=np.float32)
        if out.shape != (len(texts), DIM) or not np.isfinite(out).all():
            raise EncoderUnavailable(f"unusable encoder output, shape {out.shape}")
        return out

    def encode_urls(self, urls: list[object]) -> F32:
        """``check_input`` on every URL, then ``encode_texts``."""
        return self.encode_texts([check_input(u) for u in urls])

    def token_lengths(self, texts: list[str]) -> npt.NDArray[np.int64]:
        """Untruncated token counts (special tokens included), to count truncation."""
        tok = self.model.tokenizer
        ids = tok(texts, add_special_tokens=True, truncation=False)["input_ids"]
        return np.asarray([len(x) for x in ids], dtype=np.int64)

    def config(self, hash_files: bool = True) -> dict[str, Any]:
        """Everything needed to reproduce the embeddings."""
        files: dict[str, dict[str, Any]] = {}
        if hash_files:
            for p in sorted(self.local_dir.rglob("*")):
                if p.is_file():
                    real = p.resolve()
                    files[p.relative_to(self.local_dir).as_posix()] = {
                        "bytes": real.stat().st_size,
                        "sha256": _sha256(real),
                    }
        try:
            import torch

            threads: int | None = int(torch.get_num_threads())
        except Exception:
            threads = None
        return {
            "model_name": self.model_name,
            "revision": self.revision,
            "max_seq_length": int(self.model.max_seq_length),
            "dim": DIM,
            "pooling": self.pooling_mode(),
            "normalize_embeddings": False,
            "dtype": "float32",
            "input": "normalize_url(url)",
            "max_input_chars": MAX_INPUT_CHARS,
            "device": "cpu",
            "batch_size": self.batch_size,
            "torch_threads": threads,
            "versions": library_versions(),
            "files": files,
        }
