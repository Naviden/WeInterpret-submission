"""The WeInterpret core algorithm: five stages, no I/O, no experiment logic."""
from src.weinterpret.core import (
    PipelineResult,
    WeInterpretConfig,
    build_frequency_matrix,
    dimension_differences,
    mapping_from_peculiar_frame,
    run,
    top_levels_by_column,
    top_percent_dims,
)
from src.weinterpret.rsca import normalize, rca, rsca

__all__ = [
    "run", "WeInterpretConfig", "PipelineResult",
    "dimension_differences", "top_percent_dims", "build_frequency_matrix",
    "top_levels_by_column", "mapping_from_peculiar_frame",
    "normalize", "rca", "rsca",
]
