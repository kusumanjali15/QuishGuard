"""Fused Tier-2 input: the 28 main lexical features (same order) + 384 embedding dims.

Column order is ``MAIN_FEATURES`` then ``e0 .. e383``; width 412 is asserted on
every call. ``fused_spec_tag`` versions the layout together with the lexical
feature tag and the encoder settings that change the embedding (model name and
``max_seq_length``); a Tier-2 booster records it and the cascade refuses a
booster whose tag differs from the one the running code would produce.
"""

from __future__ import annotations

import hashlib

import numpy as np
import numpy.typing as npt
import pandas as pd

from quishguard.features.lexical import MAIN_FEATURES, feature_spec_tag

EMB_DIM = 384
EMB_COLUMNS: tuple[str, ...] = tuple(f"e{i}" for i in range(EMB_DIM))
FUSED_COLUMNS: tuple[str, ...] = (*MAIN_FEATURES, *EMB_COLUMNS)
FUSED_WIDTH = 412
FUSED_SPEC_NAME = "fused-lexical-minilm-v1"
assert len(MAIN_FEATURES) == 28 and len(FUSED_COLUMNS) == FUSED_WIDTH


class FusionError(ValueError):
    """Inputs cannot be fused (wrong shape, columns or non-finite values)."""


def fused_spec_tag(encoder_name: str, max_seq_length: int) -> str:
    """Name plus a hash of the column layout, lexical tag and encoder settings."""
    key = "|".join(
        [
            ",".join(FUSED_COLUMNS),
            feature_spec_tag(),
            encoder_name,
            str(int(max_seq_length)),
        ]
    )
    return f"{FUSED_SPEC_NAME}:{hashlib.sha256(key.encode()).hexdigest()[:12]}"


def fuse(lexical: pd.DataFrame | npt.ArrayLike, embeddings: npt.ArrayLike) -> pd.DataFrame:
    """412-column float64 frame ``[MAIN_FEATURES ; e0..e383]``.

    ``lexical`` is a frame with (at least) the ``MAIN_FEATURES`` columns, selected
    by name, or an ``(n, 28)`` array already in ``MAIN_FEATURES`` order.
    """
    if isinstance(lexical, pd.DataFrame):
        missing = [c for c in MAIN_FEATURES if c not in lexical.columns]
        if missing:
            raise FusionError(f"lexical frame lacks {missing}")
        lex = lexical[list(MAIN_FEATURES)].to_numpy(dtype=np.float64)
    else:
        lex = np.asarray(lexical, dtype=np.float64)
    emb = np.asarray(embeddings, dtype=np.float64)
    if lex.ndim != 2 or lex.shape[1] != len(MAIN_FEATURES):
        raise FusionError(f"lexical shape {lex.shape}, expected (n, {len(MAIN_FEATURES)})")
    if emb.ndim != 2 or emb.shape[1] != EMB_DIM:
        raise FusionError(f"embedding shape {emb.shape}, expected (n, {EMB_DIM})")
    if lex.shape[0] != emb.shape[0]:
        raise FusionError(f"row counts differ: {lex.shape[0]} lexical vs {emb.shape[0]} embedding")
    if not np.isfinite(emb).all():
        raise FusionError("non-finite embedding values")
    out = pd.DataFrame(np.hstack([lex, emb]), columns=list(FUSED_COLUMNS))
    if out.shape[1] != FUSED_WIDTH or tuple(out.columns) != FUSED_COLUMNS:
        raise FusionError(f"fused width {out.shape[1]} != {FUSED_WIDTH}")
    return out
