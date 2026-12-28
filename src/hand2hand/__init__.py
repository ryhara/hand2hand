"""hand2hand: visualize, correspond, and convert parametric hand models."""

from hand2hand.conversion import (
    Camera,
    ConversionResult,
    Evaluation,
    conversion_methods,
    conversion_priors,
    convert,
    convertible_models,
    evaluate,
    register_adapter,
)
from hand2hand.models import (
    HandModel,
    ModelInfo,
    ModelOutput,
    available_models,
    get_model_class,
    get_model_info,
    load_model,
    register_model,
)

__all__ = [
    "Camera",
    "ConversionResult",
    "Evaluation",
    "HandModel",
    "ModelInfo",
    "ModelOutput",
    "available_models",
    "conversion_methods",
    "conversion_priors",
    "convert",
    "convertible_models",
    "evaluate",
    "get_model_class",
    "get_model_info",
    "load_model",
    "register_adapter",
    "register_model",
]
__version__ = "0.1.0"


def __getattr__(name: str):
    # Lazy access to model classes, e.g. ``hand2hand.MANO``.
    from hand2hand.models.registry import BUILTIN_MODELS, get_model_class

    for key, target in BUILTIN_MODELS.items():
        if (target.split(":")[1] if isinstance(target, str) else target.__name__) == name:
            return get_model_class(key)
    raise AttributeError(f"module 'hand2hand' has no attribute {name!r}")
