"""Extending hand2hand from outside: registering models and adapters, subclasses of a
model, and adapters given to ``convert``."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import hand2hand
from hand2hand.conversion import HAND_ADAPTERS, conversion_priors, convert, get_adapter
from hand2hand.conversion.mano import ManoHand
from hand2hand.conversion.registry import adapter_key
from hand2hand.models.mano import MANO
from hand2hand.models.registry import BUILTIN_MODELS
from tests.conftest import real_model_dir_or_skip
from tests.models.test_mano import make_dummy_mano_dict

POSE = {"hand_pose": np.random.default_rng(0).normal(scale=0.2, size=45)}


class RenamedMANO(MANO):
    """A subclass with a name of its own and no adapter."""

    info = replace(MANO.info, name="renamed-mano")


class NotAHand(RenamedMANO):
    convert_as_parent = False


@pytest.fixture
def registries():
    """Restores the registries after a test that registers something."""
    saved = dict(BUILTIN_MODELS), dict(HAND_ADAPTERS)
    yield
    for registry, entries in zip((BUILTIN_MODELS, HAND_ADAPTERS), saved):
        registry.clear()
        registry.update(entries)


def _mano(cls=MANO, seed: int = 0) -> MANO:
    return cls.from_dict(make_dummy_mano_dict(seed))


def test_register_model(registries):
    assert hand2hand.register_model(RenamedMANO) is RenamedMANO
    assert "renamed-mano" in hand2hand.available_models()
    assert hand2hand.get_model_class("renamed-mano") is RenamedMANO
    assert hand2hand.RenamedMANO is RenamedMANO
    hand2hand.register_model(f"{__name__}:RenamedMANO", name="lazy")
    assert hand2hand.get_model_class("lazy") is RenamedMANO


def test_register_model_checks_its_arguments(registries):
    with pytest.raises(TypeError, match="HandModel"):
        hand2hand.register_model(ManoHand)
    with pytest.raises(ValueError, match="name is needed"):
        hand2hand.register_model(f"{__name__}:RenamedMANO")
    with pytest.raises(ValueError, match="module:ClassName"):
        hand2hand.register_model("no_colon", name="x")


def test_subclass_is_converted_as_its_parent():
    model = _mano(RenamedMANO)
    assert adapter_key(model) == "mano"
    result = convert(POSE, src=model, dst=_mano(seed=1), fit_surface=False)
    assert result.source_model is model
    reference = convert(POSE, src=_mano(), dst=_mano(seed=1), fit_surface=False)
    np.testing.assert_allclose(result.params["hand_pose"], reference.params["hand_pose"])


def test_subclass_can_opt_out():
    assert adapter_key(_mano(NotAHand)) == "renamed-mano"
    with pytest.raises(KeyError, match="No conversion"):
        convert(POSE, src=_mano(NotAHand), dst=_mano())


def test_register_adapter(registries):
    class Renamed(ManoHand):
        model_name = "renamed-mano"
        surface_samples = 7

    assert hand2hand.register_adapter(Renamed) is Renamed
    assert "renamed-mano" in hand2hand.convertible_models("hand")
    assert type(get_adapter(_mano(RenamedMANO))) is Renamed
    # An adapter of its own comes before that of the parent, also for a subclass.
    assert adapter_key(_mano(NotAHand)) == "renamed-mano"
    hand2hand.register_adapter("hand2hand.conversion.mano:ManoHand", name="other")
    assert "other" in hand2hand.convertible_models("hand")
    with pytest.raises(TypeError, match="Adapter"):
        hand2hand.register_adapter(MANO)


def test_convert_takes_adapters():
    source, target = get_adapter(_mano()), get_adapter(_mano(seed=1))
    # A prior that leaves the shape as it is
    target.groups = tuple(
        replace(g, prior=1e3, prior_keypoints=1e3) if g.name == "betas" else g
        for g in target.groups
    )
    groups = target.groups
    result = convert(POSE, src=source, dst=target, fit_surface=False)
    assert result.model is target.model
    assert np.abs(result.params["betas"]).max() < 1e-4
    assert target.groups is groups  # the given adapter is left as it was
    assert conversion_priors(target)["betas"] == 1e3
    fitted = convert(POSE, src=source, dst=target.model, fit_surface=False)
    assert np.abs(fitted.params["betas"]).max() > 1e-2


def test_adapter_of_the_wrong_part_or_side():
    adapter = get_adapter(_mano())
    with pytest.raises(ValueError, match="part"):
        get_adapter(adapter, part="body")
    with pytest.raises(ValueError, match="side"):
        get_adapter(adapter, side="left")


MARKERS = {
    "dart": "dart/template mesh/mano++ template/hand_01.obj",
    "html": "html/HTML_release_both_hands/TextureBasis/uvs_right.pkl",
}


@pytest.mark.parametrize("name", list(MARKERS))
def test_real_mano_subclasses_convert_as_mano(name):
    model_dir = real_model_dir_or_skip(MARKERS[name])
    real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    model = hand2hand.load_model(name, model_dir=model_dir)
    by_model = convert(POSE, src=model, dst="mano", model_dir=model_dir)
    assert by_model.errors.max() < 2e-3
    by_name = convert(POSE, src=name, dst="mano", model_dir=model_dir)
    np.testing.assert_allclose(by_name.params["hand_pose"], by_model.params["hand_pose"])
    back = convert(POSE, src="mano", dst=model, model_dir=model_dir)
    assert back.model is model
    assert back.errors.max() < 2e-3
