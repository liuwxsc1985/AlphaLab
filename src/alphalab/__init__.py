"""AlphaLab: Quantitative & general-purpose (T, N) panel research framework."""

from alphalab.evaluators import (
    CrossSectionEvaluator,
    EvalResult,
    FactorEvaluator,
    PanelRankICEvaluator,
    WMAPEMarginalEvaluator,
    dual_wmape,
    evaluate_expressions,
    wmape,
)
from alphalab.panel import GenericPanel

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "GenericPanel",
    "EvalResult",
    "FactorEvaluator",
    "PanelRankICEvaluator",
    "CrossSectionEvaluator",
    "WMAPEMarginalEvaluator",
    "evaluate_expressions",
    "wmape",
    "dual_wmape",
]
