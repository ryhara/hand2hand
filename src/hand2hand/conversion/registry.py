"""Registry of conversion adapters.

Each model that can be converted has one adapter module in ``hand2hand.conversion`` and
one entry per part (hand, body) below. To add a model, write the adapter and add its
entries; to remove one, delete the module and its entries. Modules are imported lazily.

Other packages add or replace adapters with :func:`register_adapter`. A model without an
adapter of its own is converted with that of the model it derives from (see
:func:`adapter_key`).
"""

from __future__ import annotations

from typing import Any

from hand2hand.conversion.base import PARTS, Adapter
from hand2hand.models.base import HandModel
from hand2hand.models.registry import BUILTIN_MODELS, check_target, resolve_target

# model registry key -> "module:ClassName" (or the class itself, for a registered adapter)
HAND_ADAPTERS: dict[str, Any] = {
    "anny": "hand2hand.conversion.anny:AnnyHandAdapter",
    "gnm": "hand2hand.conversion.gnm:GnmHand",
    "mano": "hand2hand.conversion.mano:ManoHand",
    "mhr": "hand2hand.conversion.mhr:MhrHand",
    "nimble": "hand2hand.conversion.nimble:NimbleHand",
    "piano": "hand2hand.conversion.piano:PianoHand",
    "soma": "hand2hand.conversion.soma:SomaHand",
    "uhm": "hand2hand.conversion.uhm:UhmHand",
    "umetrack": "hand2hand.conversion.umetrack:UmeTrackHand",
}
BODY_ADAPTERS: dict[str, Any] = {
    "anny": "hand2hand.conversion.anny:AnnyBodyAdapter",
    "gnm": "hand2hand.conversion.gnm:GnmBody",
    "mhr": "hand2hand.conversion.mhr:MhrBody",
    "smpl": "hand2hand.conversion.smpl:SmplBody",
    "smplh": "hand2hand.conversion.smplh:SmplhBody",
    "smplx": "hand2hand.conversion.smplx:SmplxBody",
    "soma": "hand2hand.conversion.soma:SomaBody",
}
_ADAPTERS = {"hand": HAND_ADAPTERS, "body": BODY_ADAPTERS}


def convertible_models(part: str = "hand") -> list[str]:
    """Names of the models whose ``part`` (``"hand"`` or ``"body"``) can be converted."""
    return list(_ADAPTERS[part])


def default_part(src: str, dst: str) -> str:
    """The part to convert between two models when none is given: the hand if both have
    one, otherwise the body."""
    for part in PARTS:
        if src in _ADAPTERS[part] and dst in _ADAPTERS[part]:
            return part
    raise KeyError(
        f"No conversion between {src!r} and {dst!r}. Hands: {', '.join(HAND_ADAPTERS)}; "
        f"bodies: {', '.join(BODY_ADAPTERS)}"
    )


def register_adapter(target: Any, name: str | None = None, part: str | None = None) -> Any:
    """Add a conversion adapter to the registry, or replace one, so that
    ``hand2hand.convert`` uses it for the model called ``name``.

    Args:
        target: A subclass of :class:`~hand2hand.conversion.base.Adapter`, or
            ``"module:ClassName"`` to import it only when it is asked for.
        name: The name of the model (``model.info.name``). Defaults to
            ``target.model_name`` (needed with a string).
        part: ``"hand"`` or ``"body"``. Defaults to ``target.part`` (``"hand"`` with a
            string).

    Returns ``target``, so it also works as a class decorator.
    """
    check_target(target, Adapter)
    if isinstance(target, str):
        if name is None:
            raise ValueError("name is needed when the adapter is given as a string")
        part = part or "hand"
    else:
        name, part = name or target.model_name, part or target.part
    if part not in _ADAPTERS:
        raise ValueError(f"part must be one of {PARTS}, got {part!r}")
    _ADAPTERS[part][name.lower()] = target
    return target


def adapter_key(model: Any, part: str | None = None) -> str:
    """The name under which the adapter of a model is registered.

    ``model`` is a name, a model or a model class. That is the name of the model itself
    if it has an adapter for ``part`` (any part if None). Otherwise it is the name of the
    nearest class that the model derives from and that has one: a subclass that only adds
    to a model (a texture, say) is converted as that model. A class opts out with
    ``convert_as_parent = False``. Without any, the name of the model is returned.
    """
    tables = [_ADAPTERS[part]] if part in _ADAPTERS else list(_ADAPTERS.values())
    if isinstance(model, str):
        name = model.lower()
        if any(name in table for table in tables) or name not in BUILTIN_MODELS:
            return name
        cls = resolve_target(BUILTIN_MODELS[name])
    else:
        cls = model if isinstance(model, type) else type(model)
        name = cls.info.name
    if any(name in table for table in tables) or not cls.convert_as_parent:
        return name
    for base in cls.__mro__[1:]:
        info = base.__dict__.get("info") if issubclass(base, HandModel) else None
        if info is not None and any(info.name in table for table in tables):
            return info.name
    return name


def get_adapter_class(name: str, part: str = "hand") -> type[Adapter]:
    if part not in _ADAPTERS:
        raise ValueError(f"part must be one of {PARTS}, got {part!r}")
    try:
        target = _ADAPTERS[part][name.lower()]
    except KeyError:
        raise KeyError(
            f"Conversion of the {part} is not supported for model {name!r}. "
            f"Supported: {', '.join(convertible_models(part))}"
        ) from None
    return resolve_target(target)
