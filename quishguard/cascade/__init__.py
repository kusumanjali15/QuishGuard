"""Two-tier URL cascade (experiment): lexical L0 gatekeeper + MiniLM-fused LightGBM.

- ``encoder``: the multilingual MiniLM sentence encoder (lazy import, typed errors).
- ``fusion``: the 412-column fused matrix (28 lexical features + 384 embedding dims).
- ``cascade``: the decision logic; never returns ``SAFE`` on an error.

Nothing here is used by ``quishguard.scan``; the shipped scan path is unchanged.
"""

from quishguard.cascade.cascade import (
    Cascade,
    CascadeLayer,
    CascadeResult,
    CascadeThresholds,
)
from quishguard.cascade.encoder import (
    MAX_INPUT_CHARS,
    EncoderError,
    EncoderInputError,
    EncoderUnavailable,
    check_input,
)
from quishguard.cascade.fusion import FUSED_COLUMNS, FUSED_WIDTH, fuse, fused_spec_tag

__all__ = [
    "FUSED_COLUMNS",
    "FUSED_WIDTH",
    "MAX_INPUT_CHARS",
    "Cascade",
    "CascadeLayer",
    "CascadeResult",
    "CascadeThresholds",
    "EncoderError",
    "EncoderInputError",
    "EncoderUnavailable",
    "check_input",
    "fuse",
    "fused_spec_tag",
]
