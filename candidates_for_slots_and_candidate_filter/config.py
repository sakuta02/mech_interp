"""Настройки выборок, слоёв и вмешательств."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Config:
    MODEL: str = "openbmb/MiniCPM5-2B"
    DEVICE: str = "auto"
    SEED: int = 0
    MODULES: tuple = ("pool", "aliases", "used")
    POOL_FIT: int = 40
    POOL_TEST: int = 32
    POOL_TRANSFER: int = 20
    ALIAS_TRIPS: int = 40
    USED_FIT: int = 96
    USED_TEST: int = 72
    LAYERS: tuple | None = None
    ALPHAS: tuple = (1.0, 2.0)
    CTRL_ALPHA: float = 2.0
    GEN_LAYER: int = 24
    GEN_EXAMPLES: int = 12
    GEN_TOKENS: int = 32
    BATCH: int = 20
    BOOT: int = 400

    @classmethod
    def test(cls):
        return replace(cls(), POOL_FIT=2, POOL_TEST=1, POOL_TRANSFER=1,
                       ALIAS_TRIPS=1, USED_FIT=2, USED_TEST=1, LAYERS=(0, 24),
                       ALPHAS=(2.0,), GEN_EXAMPLES=1, GEN_TOKENS=16, BATCH=15, BOOT=32)
