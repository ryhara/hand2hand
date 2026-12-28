"""Model registry.

Each model lives in its own module under ``hand2hand.models`` and is listed once in
``BUILTIN_MODELS``. To add a model, create the module and add one entry; to remove a
model, delete the module and its entry. Modules are imported lazily, so a broken or
missing model never affects the others.

Other packages add their own models with :func:`register_model`.
"""

from __future__ import annotations

import importlib
from typing import Any

from hand2hand.models.base import HandModel, ModelInfo

# registry key -> "module:ClassName" (or the class itself, for a registered model)
BUILTIN_MODELS: dict[str, Any] = {
    "anny": "hand2hand.models.anny:Anny",
    "dart": "hand2hand.models.dart:DART",
    "farm": "hand2hand.models.farm:FARM",
    "gnm": "hand2hand.models.gnm:GNM",
    "html": "hand2hand.models.html:HTML",
    "mano": "hand2hand.models.mano:MANO",
    "mhr": "hand2hand.models.mhr:MHR",
    "nimble": "hand2hand.models.nimble:NIMBLE",
    "piano": "hand2hand.models.piano:PIANO",
    "smpl": "hand2hand.models.smpl:SMPL",
    "smplh": "hand2hand.models.smplh:SMPLH",
    "smplx": "hand2hand.models.smplx:SMPLX",
    "soma": "hand2hand.models.soma:SOMA",
    "uhm": "hand2hand.models.uhm:UHM",
    "umetrack": "hand2hand.models.umetrack:UmeTrack",
}


def available_models() -> list[str]:
    return list(BUILTIN_MODELS)


def resolve_target(target: Any) -> type:
    """The class of a registry entry: the class itself, or ``"module:ClassName"``."""
    if not isinstance(target, str):
        return target
    module_name, class_name = target.split(":")
    return getattr(importlib.import_module(module_name), class_name)


def check_target(target: Any, base: type) -> None:
    """Raise unless ``target`` can be a registry entry for subclasses of ``base``."""
    if isinstance(target, str):
        if target.count(":") != 1:
            raise ValueError(f'Expected "module:ClassName", got {target!r}')
    elif not (isinstance(target, type) and issubclass(target, base)):
        raise TypeError(f"Expected a subclass of {base.__name__}, got {target!r}")


def register_model(target: Any, name: str | None = None) -> Any:
    """Add a model to the registry, or replace one, so that :func:`load_model` and
    ``hand2hand.convert`` find it by name.

    Args:
        target: A subclass of :class:`HandModel`, or ``"module:ClassName"`` to import it
            only when it is asked for.
        name: The registry key. Defaults to ``target.info.name`` (needed with a string).

    Returns ``target``, so it also works as a class decorator::

        @hand2hand.register_model
        class MyHand(hand2hand.MANO):
            info = dataclasses.replace(hand2hand.MANO.info, name="myhand")
    """
    check_target(target, HandModel)
    if name is None:
        if isinstance(target, str):
            raise ValueError("name is needed when the model is given as a string")
        name = target.info.name
    BUILTIN_MODELS[name.lower()] = target
    return target


def get_model_class(name: str) -> type[HandModel]:
    try:
        target = BUILTIN_MODELS[name.lower()]
    except KeyError:
        raise KeyError(
            f"Unknown model {name!r}. Available: {', '.join(available_models())}"
        ) from None
    return resolve_target(target)


def get_model_info(name: str) -> ModelInfo:
    return get_model_class(name).info


def load_model(
    name: str, *, backend: str = "numpy", device: Any = None, dtype: Any = None, **kwargs: Any
) -> HandModel:
    """Instantiate a model by name, e.g. ``load_model("mano", side="left")``.

    ``backend="torch"`` gives a model that takes and returns torch tensors (differentiable;
    ``device`` and ``dtype`` as in :meth:`HandModel.to`). Other arguments go to the model.
    """
    model = get_model_class(name)(**kwargs)
    if backend != "numpy" or device is not None or dtype is not None:
        model = model.to(backend, device=device, dtype=dtype)
    return model
