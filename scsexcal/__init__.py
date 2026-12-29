"""scsexcal: Calibrated sex-ratio estimation & demultiplexing for pooled scRNA-seq.

Designed as a tiny, zero-bloat standalone utility (outside ImmunoChronos) to fix
the severe male-skew artifact produced by naive XIST-vs-ChrY thresholding in
shallow or 5' scRNA-seq datasets (e.g., 10x 5' R2-only PBMCs).
"""

from .core import (
    DEFAULT_CHRY_GENES,
    DEFAULT_FEMALE_GENES,
    DEFAULT_X_ESCAPE_GENES,
    SexCalibrationResult,
    assign_sex_from_donor_clusters,
    call_sex_calibrated,
    estimate_sex_ratio,
    make_balanced_sex_subsets,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_FEMALE_GENES",
    "DEFAULT_CHRY_GENES",
    "DEFAULT_X_ESCAPE_GENES",
    "SexCalibrationResult",
    "estimate_sex_ratio",
    "call_sex_calibrated",
    "make_balanced_sex_subsets",
    "assign_sex_from_donor_clusters",
]
