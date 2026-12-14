"""SynthForge: Synthetic tabular data generation, evaluation, and privacy risk framework."""

from synthforge.__about__ import __description__, __title__, __version__
from synthforge.constraints import ConstraintReport, ConstraintRule, ConstraintValidator
from synthforge.dataset import (
    ColumnSchema,
    ColumnType,
    DatasetSchema,
    DatasetSplits,
    load_dataset,
    profile_dataset,
    save_dataset,
    split_dataset,
)
from synthforge.evaluation import (
    ClassImbalanceExperiment,
    MemorizationAnalyzer,
    PrivacyRiskEvaluator,
    QualityEvaluator,
    QualityReport,
    RealVsSyntheticEvaluator,
    ReportGenerator,
    UtilityEvaluator,
)
from synthforge.generators import (
    BaseGenerator,
    BootstrapGenerator,
    CategoricalFrequencyGenerator,
    ConditionalGenerationResult,
    ConditionalSampler,
    EmpiricalGenerator,
    GANGenerator,
    GaussianCopulaGenerator,
    GaussianGenerator,
    IndependentMarginalGenerator,
    SyntheticDataGenerator,
    VAEGenerator,
)
from synthforge.hardware import HardwareProfile, detect_hardware
from synthforge.serialization import load_model, save_model
from synthforge.transforms import DataTransformer, FeatureSlice

__all__ = [
    "BaseGenerator",
    "BootstrapGenerator",
    "CategoricalFrequencyGenerator",
    "ClassImbalanceExperiment",
    "ColumnSchema",
    "ColumnType",
    "ConditionalGenerationResult",
    "ConditionalSampler",
    "ConstraintReport",
    "ConstraintRule",
    "ConstraintValidator",
    "DataTransformer",
    "DatasetSchema",
    "DatasetSplits",
    "EmpiricalGenerator",
    "FeatureSlice",
    "GANGenerator",
    "GaussianCopulaGenerator",
    "GaussianGenerator",
    "HardwareProfile",
    "IndependentMarginalGenerator",
    "MemorizationAnalyzer",
    "PrivacyRiskEvaluator",
    "QualityEvaluator",
    "QualityReport",
    "RealVsSyntheticEvaluator",
    "ReportGenerator",
    "SyntheticDataGenerator",
    "UtilityEvaluator",
    "VAEGenerator",
    "__description__",
    "__title__",
    "__version__",
    "detect_hardware",
    "load_dataset",
    "load_model",
    "profile_dataset",
    "save_dataset",
    "save_model",
    "split_dataset",
]
