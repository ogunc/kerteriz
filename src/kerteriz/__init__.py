"""kerteriz: risk and decision analysis under uncertainty.

Public names are imported on first use, so ``import kerteriz`` and the ``kerteriz`` command
start without loading NumPy, pandas or SciPy until a name that needs them is used.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

# module -> the public names it defines
_EXPORTS: dict[str, tuple[str, ...]] = {
    "kerteriz.charts": ("Chart",),
    "kerteriz.correlation": (
        "Correlation",
        "nearest_correlation",
    ),
    "kerteriz.data": (
        "DataSourceError",
        "inspect_table",
        "load_table",
    ),
    "kerteriz.datastats": (
        "Correlations",
        "Description",
        "HypothesisTest",
        "Outliers",
        "StatisticsError",
        "association",
        "compare_distributions",
        "compare_means",
        "correlations",
        "describe",
        "normality",
        "outliers",
    ),
    "kerteriz.decision_tree": (
        "DecisionTree",
        "EventValue",
        "ParameterInformation",
        "Solution",
        "TreeError",
        "TreeSimulation",
    ),
    "kerteriz.distributions": (
        "PERT",
        "Bernoulli",
        "Beta",
        "Binomial",
        "ContinuousDistribution",
        "Discrete",
        "DiscreteDistribution",
        "Distribution",
        "Empirical",
        "Exponential",
        "Gamma",
        "LogNormal",
        "Metalog",
        "NegativeBinomial",
        "Normal",
        "Poisson",
        "Triangular",
        "Uniform",
        "Weibull",
        "distribution_catalog",
        "distribution_types",
        "from_dict",
    ),
    "kerteriz.expressions": ("names_in",),
    "kerteriz.fitting": (
        "QQ",
        "Candidate",
        "Candidates",
        "FitResult",
        "candidates_from_percentiles",
        "fit",
        "fit_percentiles",
    ),
    "kerteriz.forecasting": (
        "Forecast",
        "ForecastDiagnostics",
        "forecast",
        "prepare_series",
    ),
    "kerteriz.influence_diagram": (
        "DiagramError",
        "InfluenceDiagram",
        "InformationValue",
    ),
    "kerteriz.model": (
        "Model",
        "ModelError",
    ),
    "kerteriz.optimization": (
        "Frontier",
        "OptimizationResult",
        "frontier",
        "optimize",
    ),
    "kerteriz.prediction": (
        "Predictor",
        "train",
    ),
    "kerteriz.regression": (
        "Diagnostics",
        "Regression",
        "regress",
    ),
    "kerteriz.sampling": (
        "sample",
        "uniforms",
    ),
    "kerteriz.schedule": (
        "CriticalPath",
        "Schedule",
        "ScheduleError",
        "ScheduleSimulation",
    ),
    "kerteriz.schedule_import": (
        "ImportedSchedule",
        "ImportReport",
        "ImportWarning",
        "ScheduleImportError",
        "read_mspdi",
        "read_xer",
    ),
    "kerteriz.sensitivity": (
        "SobolResult",
        "sobol",
        "spider",
        "tornado",
    ),
    "kerteriz.simulation": (
        "Result",
        "simulate",
    ),
    "kerteriz.statistics": (
        "CDF",
        "Histogram",
    ),
}
_LAZY = {name: module for module, names in _EXPORTS.items() for name in names}

if TYPE_CHECKING:
    from kerteriz.charts import Chart
    from kerteriz.correlation import Correlation, nearest_correlation
    from kerteriz.data import DataSourceError, load_table
    from kerteriz.datastats import (
        Correlations,
        Description,
        HypothesisTest,
        Outliers,
        StatisticsError,
        association,
        compare_distributions,
        compare_means,
        correlations,
        describe,
        normality,
        outliers,
    )
    from kerteriz.decision_tree import (
        DecisionTree,
        EventValue,
        ParameterInformation,
        Solution,
        TreeError,
        TreeSimulation,
    )
    from kerteriz.distributions import (
        PERT,
        Bernoulli,
        Beta,
        Binomial,
        ContinuousDistribution,
        Discrete,
        DiscreteDistribution,
        Distribution,
        Empirical,
        Exponential,
        Gamma,
        LogNormal,
        Metalog,
        NegativeBinomial,
        Normal,
        Poisson,
        Triangular,
        Uniform,
        Weibull,
        distribution_catalog,
        distribution_types,
        from_dict,
    )
    from kerteriz.expressions import names_in
    from kerteriz.fitting import (
        QQ,
        Candidate,
        Candidates,
        FitResult,
        candidates_from_percentiles,
        fit,
        fit_percentiles,
    )
    from kerteriz.forecasting import Forecast, ForecastDiagnostics, forecast, prepare_series
    from kerteriz.influence_diagram import DiagramError, InfluenceDiagram, InformationValue
    from kerteriz.model import Model, ModelError
    from kerteriz.optimization import Frontier, OptimizationResult, frontier, optimize
    from kerteriz.prediction import Predictor, train
    from kerteriz.regression import Diagnostics, Regression, regress
    from kerteriz.sampling import sample, uniforms
    from kerteriz.schedule import CriticalPath, Schedule, ScheduleError, ScheduleSimulation
    from kerteriz.schedule_import import (
        ImportedSchedule,
        ImportReport,
        ImportWarning,
        ScheduleImportError,
        read_mspdi,
        read_xer,
    )
    from kerteriz.sensitivity import SobolResult, sobol, spider, tornado
    from kerteriz.simulation import Result, simulate
    from kerteriz.statistics import CDF, Histogram


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'kerteriz' has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))


__all__ = [
    "PERT",
    "CDF",
    "Bernoulli",
    "Beta",
    "Binomial",
    "Candidate",
    "Candidates",
    "Chart",
    "ContinuousDistribution",
    "Correlation",
    "Correlations",
    "CriticalPath",
    "DataSourceError",
    "DecisionTree",
    "Description",
    "Diagnostics",
    "DiagramError",
    "Discrete",
    "DiscreteDistribution",
    "Distribution",
    "Empirical",
    "EventValue",
    "Exponential",
    "FitResult",
    "Forecast",
    "ForecastDiagnostics",
    "Frontier",
    "Gamma",
    "Histogram",
    "HypothesisTest",
    "ImportReport",
    "ImportWarning",
    "ImportedSchedule",
    "InfluenceDiagram",
    "InformationValue",
    "LogNormal",
    "Metalog",
    "Model",
    "ModelError",
    "NegativeBinomial",
    "Normal",
    "OptimizationResult",
    "Outliers",
    "ParameterInformation",
    "Poisson",
    "Predictor",
    "QQ",
    "Regression",
    "Result",
    "Schedule",
    "ScheduleError",
    "ScheduleImportError",
    "ScheduleSimulation",
    "SobolResult",
    "Solution",
    "StatisticsError",
    "TreeError",
    "TreeSimulation",
    "Triangular",
    "Uniform",
    "Weibull",
    "__version__",
    "association",
    "candidates_from_percentiles",
    "compare_distributions",
    "compare_means",
    "correlations",
    "describe",
    "distribution_catalog",
    "distribution_types",
    "fit",
    "fit_percentiles",
    "from_dict",
    "forecast",
    "frontier",
    "inspect_table",
    "load_table",
    "names_in",
    "nearest_correlation",
    "normality",
    "optimize",
    "outliers",
    "prepare_series",
    "read_mspdi",
    "read_xer",
    "regress",
    "sample",
    "simulate",
    "sobol",
    "spider",
    "tornado",
    "train",
    "uniforms",
]
