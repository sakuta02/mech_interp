"""Размеры выборок, слои и сила вмешательств."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Config:
    MODEL: str = "openbmb/MiniCPM5-2B"
    DEVICE: str = "auto"
    SEED: int = 0
    FIT: int = 40
    VAL: int = 16
    IID: int = 56
    OOD: int = 24
    LATE: int = 16
    LAYERS: tuple | None = None
    ALPHAS: tuple = (0., .25, .5, 1.)
    BATCH: int = 12
    GEN_BLOCKS: int = 16
    GEN_TOKENS: int = 40
    BOOT: int = 400
    HEAD_LAYERS: int = 4
    HEADS: int = 4
    HEAD_SCAN_BLOCKS: int = 8

    @classmethod
    def test(cls):
        return replace(cls(), FIT=2, VAL=1, IID=1, OOD=1, LATE=1, LAYERS=(0, 24),
                       ALPHAS=(0., 1.), GEN_BLOCKS=1, GEN_TOKENS=24, BATCH=12, BOOT=32,
                       HEAD_LAYERS=1, HEADS=1, HEAD_SCAN_BLOCKS=1)
