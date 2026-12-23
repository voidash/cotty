"""Cotty-Bench v2: Dual-sided open evaluation suite for AI detectors and text rewriters."""

__version__ = "2.0.0"

from cotty_bench.constraints import extract_constraints
from cotty_bench.rewriter_eval import evaluate_pair, evaluate_rewriter
from cotty_bench.detector_eval import evaluate_detector, compare_detectors

__all__ = [
    "__version__",
    "extract_constraints",
    "evaluate_pair",
    "evaluate_rewriter",
    "evaluate_detector",
    "compare_detectors",
]
