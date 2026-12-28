"""The conversion page of the hand2hand viewer (needs the hand2hand package).

    python web/serve.py              # serves every page; this one is at /convert/
    python web/convert/serve.py      # the same, but opens this page

Adds endpoints to the server of ``web/serve.py`` that run ``hand2hand.convert`` and
``hand2hand.evaluate`` on the parameters shown in the page, tell how far a conversion is,
and stop one. ``web/serve.py`` finds this file
by itself; removing this directory removes the page.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from hand2hand.conversion import conversion_methods, convert, evaluate_adapters, get_adapter
from hand2hand.conversion.base import prior_weights

PAGE = {"name": "Convert", "href": "/convert/"}
VIEWER_PLUGINS = ["/convert/match.js"]  # "Match pose" in the viewer, with the same endpoints
API_PREFIX = "/convert/api/"
MAX_BODY = 1 << 20


class Stopped(Exception):
    """The page asked to stop the conversion (or went away)."""


class Job:
    """A conversion that was asked for: how far it is, and whether it should stop."""

    def __init__(self) -> None:
        self.fraction: float | None = None  # None: not known (waiting, or no fit)
        self.stage = "waiting"
        self.stopped = False

    def report(self, fraction: float, stage: str) -> None:
        """Passed to ``convert`` as ``progress``; stops the fit by raising."""
        if self.stopped:
            raise Stopped
        self.fraction, self.stage = fraction, stage


class Converter:
    """Runs conversions for the page; keeps the loaded models and the last fitted shape."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self._adapters: dict[tuple, object] = {}
        self._shapes: dict[tuple, tuple] = {}  # key -> (source shape, fitted groups, error)
        self._lock = threading.Lock()  # one computation at a time: the models are shared
        self._jobs: dict[str, Job] = {}  # the conversions that run or wait, by the page's id

    def _adapter(self, spec: dict):
        """Adapter for ``{"model", "part", "side", "options"}`` (a hand by default)."""
        part = str(spec.get("part") or "hand")
        side = spec.get("side") or None
        options = {str(k): v for k, v in (spec.get("options") or {}).items()}
        if not all(isinstance(v, (str, bool)) for v in options.values()):
            raise ValueError("Model options must be strings or booleans")
        key = (str(spec["model"]), part, side, tuple(sorted(options.items())))
        if key not in self._adapters:
            self._adapters[key] = get_adapter(key[0], side, self.model_dir, part, **options)
        return self._adapters[key]

    def methods(self, request: dict) -> dict:
        """The conversion methods of the two models, and which of them convert ``src`` to
        ``dst`` (a method belongs to the model that it converts to)."""
        src, dst = (str(request[end]["model"]) for end in ("src", "dst"))
        part = str(request["dst"].get("part") or "hand")
        usable = conversion_methods(dst, part, src=src)
        names = dict.fromkeys((*conversion_methods(dst, part), *conversion_methods(src, part)))
        return {"methods": [{"name": name, "available": name in usable} for name in names]}

    def priors(self, request: dict) -> dict:
        """The priors of the fit to a model and their default weights."""
        with self._lock:  # the model may have to be loaded
            return {"priors": prior_weights(self._adapter(request["dst"]).groups)}

    def _run_method(self, method: str, request: dict, source, start: float) -> dict:
        """A conversion by a method of the target model, which sets that model up itself
        (the shape is taken over as it is: nothing is fitted or kept)."""
        result = convert(
            request["src"].get("params") or {}, src=source.model, dst=str(request["dst"]["model"]),
            side=source.side, part=source.part, method=method, model_dir=self.model_dir,
        )  # fmt: skip
        return _response(result, None, start)

    def progress(self, request: dict) -> dict:
        """How far the conversion ``job`` is (answered while it runs)."""
        job = self._jobs.get(str(request.get("job")))
        if job is None:
            return {"fraction": None, "stage": ""}
        return {"fraction": job.fraction, "stage": job.stage}

    def cancel(self, request: dict) -> dict:
        """Stop the conversion ``job``: at its next step, or before it starts."""
        job = self._jobs.get(str(request.get("job")))
        if job is not None:
            job.stopped = True
        return {"stopped": job is not None}

    def run(self, request: dict) -> dict:
        """Convert; with a ``job`` id, the conversion can be followed and stopped."""
        name = str(request.get("job") or "")
        job = Job()
        if name:
            self._jobs[name] = job
        try:
            return self._run(request, job)
        except Stopped:
            return {"stopped": True}
        finally:
            self._jobs.pop(name, None)

    def _run(self, request: dict, job: Job) -> dict:
        with self._lock:
            if job.stopped:  # while it waited for another computation
                raise Stopped
            job.stage = "loading"  # the models, the first time; then the fit reports
            start = time.perf_counter()
            source = self._adapter(request["src"])
            method = str(request.get("method") or "fit")
            if method != "fit":
                job.stage = "method"  # it does not tell how far it is, and cannot be stopped
                return self._run_method(method, request, source, start)
            target = self._adapter(request["dst"])
            params = request["src"].get("params") or {}
            init = request["dst"].get("params") or {}
            fit_shape = bool(request.get("fit_shape", True))
            if source.part != target.part:
                raise ValueError(f"Cannot convert a {source.part} to a {target.part}")
            fit_surface = fit_shape and bool(request.get("fit_surface", True))
            # A model without a surface (bones only) is fitted on its keypoints.
            fit_surface = fit_surface and source.has_surface and target.has_surface
            roles = ("shape", "surface") if fit_surface else ("shape",)
            priors = {str(k): float(v) for k, v in (request.get("priors") or {}).items()}
            cache_key = (id(source), id(target), fit_surface, tuple(sorted(priors.items())))

            shape_groups = target.groups_with_role(*roles)
            surface_error = None
            if fit_shape and shape_groups:
                # The shape only depends on the source shape: refit it only when that changes.
                sx = source.from_model_params(**params)
                shape_key = b"".join(
                    np.ascontiguousarray(sx[g.name]).tobytes()
                    for g in source.groups_with_role("shape", "surface")
                )
                cached = self._shapes.get(cache_key)
                if cached and cached[0] == shape_key:
                    x = target.from_model_params(**init)
                    x.update(cached[1])
                    init = target.to_model_params(x)
                    surface_error = cached[2]
                    fit_shape = False  # bodies still match the surface in the pose

            result = convert(
                params, src=source.model, dst=target.model, side=source.side, part=source.part,
                fit_shape=fit_shape, fit_surface=fit_surface, init=init, model_dir=self.model_dir,
                progress=job.report, priors=priors,
            )  # fmt: skip
            if fit_shape and shape_groups:
                fitted = target.from_model_params(**result.params)
                shapes = {g.name: fitted[g.name] for g in shape_groups}
                if result.surface_error is not None:
                    surface_error = float(result.surface_error[0])
                self._shapes[cache_key] = (shape_key, shapes, surface_error)
            return _response(result, surface_error, start)

    def evaluate(self, request: dict) -> dict:
        """Metrics between the models of the two sides (``src`` is the reference)."""
        with self._lock:
            start = time.perf_counter()
            source = self._adapter(request["src"])
            target = self._adapter(request["dst"])
            result = evaluate_adapters(
                source,
                source.from_model_params(**(request["src"].get("params") or {})),
                target,
                target.from_model_params(**(request["dst"].get("params") or {})),
            )
            metrics = {k: (v if np.isfinite(v) else None) for k, v in result.summary().items()}
            return {"metrics": metrics, "seconds": time.perf_counter() - start}


def _response(result, surface_error: float | None, start: float) -> dict:
    errors = result.errors[0]
    # Where the root of the result is, seen from the root of the source: the page draws
    # the two in one frame with it (the models put e.g. the wrist at different places).
    offset = (result.keypoints[0, 0] - result.source_keypoints[0, 0]).tolist()
    return {
        "root_offset": offset,
        "params": {
            k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in result.params.items()
        },
        "errors": errors.tolist(),
        "mean_error": float(errors.mean()),
        "max_error": float(errors.max()),
        "surface_error": surface_error,
        "seconds": time.perf_counter() - start,
    }


def extend(handler: type, model_dir: Path) -> type:
    """``handler`` (the request handler of ``web/serve.py``) with the endpoints of this page."""
    converter = Converter(model_dir)
    actions = {
        "convert": converter.run,
        "evaluate": converter.evaluate,
        "methods": converter.methods,
        "priors": converter.priors,
        "progress": converter.progress,
        "cancel": converter.cancel,
    }

    class ConvertHandler(handler):
        def do_POST(self):
            path = urlsplit(self.path).path
            if not path.startswith(API_PREFIX):
                # Not for this page: another extension of the server may take it.
                parent = getattr(super(), "do_POST", None)
                if parent is None:
                    self.send_error(404)
                else:
                    parent()
                return
            action = actions.get(path[len(API_PREFIX) :])
            if action is None:
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= MAX_BODY:
                    raise ValueError("Invalid request size")
                status, body = 200, action(json.loads(self.rfile.read(length)))
            except Exception as err:  # reported to the page
                status, body = 400, {"error": f"{type(err).__name__}: {err}"}
            self.send_json(body, status)

    return ConvertHandler


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import serve  # web/serve.py

    serve.main(start=PAGE["href"])
