"""Custom exception hierarchy for SynthForge."""


class SynthForgeError(Exception):
    """Base exception for all SynthForge errors."""


class SchemaValidationError(SynthForgeError):
    """Raised when dataset schema inference or validation fails."""


class DataLoadingError(SynthForgeError):
    """Raised when loading or exporting a dataset fails or exceeds safety limits."""


class DataLeakageError(SynthForgeError):
    """Raised when training/validation/test split leakage is detected."""


class GeneratorNotFittedError(SynthForgeError):
    """Raised when generate or save is called before fitting the generator."""


class ConditionalSamplingError(SynthForgeError):
    """Raised when a requested condition is invalid or unsupported by training data."""


class ConstraintViolationError(SynthForgeError):
    """Raised when strict constraint validation fails."""


class SerializationSecurityError(SynthForgeError):
    """Raised when model artifact loading detects unsafe formats or checksum mismatches."""


class DependencyMissingError(SynthForgeError):
    """Raised when an optional dependency (such as PyTorch) is required but unavailable."""
