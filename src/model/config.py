"""Configuration dataclass for the 100M hybrid RocketTransformer model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from simulator.constants import D_MODEL, PASSPORT_END_DIM, PASSPORT_START_DIM


@dataclass
class RocketModelConfig:
    """Architecture configuration for the 12-layer hybrid Rocket Design Transformer."""

    vocab_size: int = 8192
    d_model: int = D_MODEL
    num_layers: int = 12
    num_heads: int = 12
    d_head: int = 64
    d_ff: int = 2048
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    dropout: float = 0.0
    passport_start_dim: int = PASSPORT_START_DIM
    passport_end_dim: int = PASSPORT_END_DIM
    stage_accumulator_layer_idx: int = 4   # Floor 5 (0-indexed)
    physics_calculator_layer_idx: int = 5  # Floor 6 (0-indexed)

    def __post_init__(self) -> None:
        if self.d_model != self.num_heads * self.d_head:
            raise ValueError(
                f"d_model ({self.d_model}) must equal num_heads * d_head ({self.num_heads} * {self.d_head})"
            )
        if self.num_layers < 7:
            raise ValueError(f"num_layers must be >= 7 to host frozen layers 5 & 6, got {self.num_layers}")
        if self.passport_end_dim - self.passport_start_dim != 16:
            raise ValueError("Passport corridor must occupy exactly 16 dimensions (752..767)")
        if self.passport_end_dim > self.d_model:
            raise ValueError("passport_end_dim cannot exceed d_model")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RocketModelConfig:
        return cls(**data)
