"""HTML hand texture model (Qian et al., "HTML: A Parametric Hand Texture Model for 3D
Hand Reconstruction and Personalization", ECCV 2020).

Project page: https://handtracker.mpi-inf.mpg.de/projects/HandTextureModel/

HTML is a texture for the mesh of MANO: a linear (PCA) space of texture images and UV
coordinates for the MANO faces. The geometry is MANO itself, so this model needs the MANO
files as well as the HTML download. Neither is distributed with hand2hand; HTML is for
non-commercial scientific research only.

Usage::

    html = hand2hand.load_model("html", side="right")
    out = html(betas=np.zeros(10), hand_pose=np.zeros(45))  # as MANO
    image = html.texture(np.zeros(101))  # (1, 1024, 1024, 3): RGB in [0, 1], first row at the top
    image = html.texture(shading_removal=False)  # the texture space without shading removal
    html.uvs, html.uv_faces  # UV coordinates and, for each face, their indices

The texture coefficients are in standard deviations. To convert the hand to another model,
convert it as MANO.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hand2hand.io.legacy_pickle import load_legacy_pickle
from hand2hand.models.base import ModelInfo
from hand2hand.models.mano import MANO
from hand2hand.paths import ModelNotFoundError, PathLike, find_model_file

INFO = ModelInfo(
    name="html",
    display_name="HTML",
    url="https://handtracker.mpi-inf.mpg.de/projects/HandTextureModel/",
    license="HTML model license (non-commercial scientific research only)",
    redistributable=False,
)

#: The texture images are square, of this many pixels a side.
TEXTURE_SIZE = 1024
#: Directory (in ``TextureBasis`` of the download) of each texture space: with the shading
#: removed from the scans (the albedo), and without that step.
TEXTURE_DIRS = {True: "model_sr", False: "model_wosr"}
TEXTURE_FILENAME = "model.pkl"
_CANDIDATES = (
    "html",
    "html/TextureBasis",
    "html/HTML_release_both_hands/TextureBasis",
    "HTML_release_both_hands/TextureBasis",
    "TextureBasis",
)


def _uv_filename(side: str) -> str:
    if side not in ("right", "left"):
        raise ValueError(f"side must be 'right' or 'left', got {side!r}")
    return f"uvs_{side}.pkl"


class _TextureFiles:
    """The UV coordinates and the texture spaces read so far. Kept in one object so that
    the copies of a model (``.to(...)``) share them, and they stay NumPy arrays."""

    def __init__(self, directory: Path | None, uv: dict, spaces: dict | None = None) -> None:
        self.directory = directory
        self.uvs = np.asarray(uv["verts_uvs"], dtype=np.float64).reshape(-1, 2)
        self.uv_faces = np.asarray(uv["faces_uvs"], dtype=np.int64).reshape(-1, 3)
        if self.uv_faces.size and not (
            0 <= self.uv_faces.min() and self.uv_faces.max() < len(self.uvs)
        ):
            raise ValueError("The UV faces refer to UV coordinates that are not there")
        self.spaces = dict(spaces or {})  # shading_removal -> contents of its file

    def space(self, shading_removal: bool) -> dict:
        key = bool(shading_removal)
        if key not in self.spaces:
            name = f"{TEXTURE_DIRS[key]}/{TEXTURE_FILENAME}"
            path = self.directory / name if self.directory is not None else None
            if path is None or not path.is_file():
                where = f" in {self.directory}" if self.directory is not None else ""
                raise ModelNotFoundError(
                    f"The texture of HTML needs {name}{where}. Download HTML from {INFO.url} "
                    "(registration and a license agreement are required) and extract it."
                )
            self.spaces[key] = load_legacy_pickle(path)
        return self.spaces[key]


class HTML(MANO):
    """HTML: the MANO hand with a parametric texture.

    The forward pass is that of :class:`~hand2hand.models.mano.MANO` (same arguments and
    output). The texture comes from :meth:`texture`, to be used with :attr:`uvs` and
    :attr:`uv_faces`.

    Args:
        side: ``"right"`` or ``"left"``.
        model_dir: The model root, with both downloads in it. Defaults to
            ``$HAND2HAND_MODEL_DIR`` or ``./models``. The official archive can be used as
            extracted (``html/HTML_release_both_hands/TextureBasis/...``); a directory
            containing ``uvs_right.pkl``, ``uvs_left.pkl``, ``model_sr/`` and
            ``model_wosr/`` also works. The texture spaces (258 MB each) are read when
            :meth:`texture` first needs them.
        mano_dir: Where the MANO files are, if not under ``model_dir`` (as for
            :class:`~hand2hand.models.mano.MANO`).
        fix_left_shapedirs: As for MANO.
    """

    info = INFO

    def __init__(
        self,
        side: str = "right",
        model_dir: PathLike | None = None,
        *,
        mano_dir: PathLike | None = None,
        fix_left_shapedirs: bool = True,
    ) -> None:
        uv_path = find_model_file(
            _uv_filename(side),
            candidates=_CANDIDATES,
            model_dir=model_dir,
            model_name=INFO.display_name,
            download_url=INFO.url,
        )
        super().__init__(
            side,
            mano_dir if mano_dir is not None else model_dir,
            fix_left_shapedirs=fix_left_shapedirs,
        )
        self._set_texture_files(_TextureFiles(Path(uv_path).parent, _read_uv(uv_path)))

    @classmethod
    def from_dict(  # type: ignore[override]
        cls,
        data: dict,
        uv: dict,
        side: str = "right",
        *,
        textures: dict | None = None,
        fix_left_shapedirs: bool = True,
    ) -> HTML:
        """Build from the contents of the files (e.g. for tests): ``data`` of the MANO
        model, ``uv`` of ``uvs_<side>.pkl`` and, optionally, ``textures``: the contents of
        ``model_sr/model.pkl`` under ``True`` and of ``model_wosr/model.pkl`` under ``False``."""
        obj = super().from_dict(data, side, fix_left_shapedirs=fix_left_shapedirs)
        obj._set_texture_files(_TextureFiles(None, uv, textures))
        return obj

    def _set_texture_files(self, files: _TextureFiles) -> None:
        if files.uv_faces.shape != self.faces.shape:
            raise ValueError(
                f"The UV file has {len(files.uv_faces)} faces, the MANO mesh {len(self.faces)}"
            )
        self._files = files

    @property
    def uvs(self) -> np.ndarray:
        """``(T, 2)`` UV coordinates (v = 0 at the bottom of the image). There are more of
        them than vertices: the surface is cut along seams."""
        return self._files.uvs

    @property
    def uv_faces(self) -> np.ndarray:
        """``(F, 3)`` indices into :attr:`uvs` of the corners of ``faces``."""
        return self._files.uv_faces

    def num_texture_coefficients(self, shading_removal: bool = True) -> int:
        """Number of components of the texture space (reads its file)."""
        return int(np.asarray(self._files.space(shading_removal)["basis"]).shape[1])

    def texture(
        self, coefficients: np.ndarray | None = None, *, shading_removal: bool = True
    ) -> np.ndarray:
        """The texture image for coefficients of the texture space. Computed with NumPy.

        Args:
            coefficients: ``(B, n)`` or ``(n,)``, ``n`` up to the number of components
                (101); the rest are zero. They are in standard deviations: a few units
                each. ``None`` gives the mean texture.
            shading_removal: The texture space built from the scans with their shading
                removed (the albedo, ``model_sr``); ``False`` for the one without that
                step (``model_wosr``).

        Returns:
            ``(B, 1024, 1024, 3)`` float32: RGB in [0, 1], the first row at the top of
            the image. Pixels outside the UV layout are black.
        """
        space = self._files.space(shading_removal)
        basis = np.asarray(space["basis"])
        mean = np.asarray(space["mean"]).reshape(-1)
        index_map = np.asarray(space["index_map"]).reshape(-1)
        if coefficients is None:
            coefficients = np.zeros((1, 0))
        coefficients = np.atleast_2d(np.asarray(coefficients, dtype=np.float32))
        count = coefficients.shape[1]
        if count > basis.shape[1]:
            raise ValueError(f"The texture has {basis.shape[1]} coefficients, got {count}")
        values = (coefficients @ basis[:, :count].T + mean) / 255.0
        size = TEXTURE_SIZE
        flat = np.zeros((len(coefficients), 3 * size * size), dtype=np.float32)
        flat[:, index_map] = np.clip(values, 0.0, 1.0)
        # The file lists the pixels channel by channel, and within a channel column by column.
        return np.ascontiguousarray(flat.reshape(-1, 3, size, size).transpose(0, 3, 2, 1))


def _read_uv(path: PathLike) -> dict:
    uv = load_legacy_pickle(path)
    if "verts_uvs" not in uv or "faces_uvs" not in uv:
        raise ValueError(f"{path} is not a UV file of HTML (no 'verts_uvs' / 'faces_uvs')")
    return uv
