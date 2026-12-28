import pytest

import hand2hand
from hand2hand.models.base import HandModel
from hand2hand.models.registry import BUILTIN_MODELS


@pytest.mark.parametrize("name", list(BUILTIN_MODELS))
def test_registered_models_are_well_formed(name):
    cls = hand2hand.get_model_class(name)
    assert issubclass(cls, HandModel)
    info = cls.info
    assert info.name == name
    assert info.url.startswith("https://")
    assert info.license


def test_unknown_model():
    with pytest.raises(KeyError, match="Available"):
        hand2hand.get_model_class("nope")


def test_lazy_class_access():
    assert hand2hand.MANO is hand2hand.get_model_class("mano")
