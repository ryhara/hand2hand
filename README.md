# hand2hand

[![awesome-hand-model](https://img.shields.io/badge/awesome--hand--model-web%20page-blue)](https://ryhara.github.io/awesome-hand-model/)

A unified toolkit for loading, visualizing, and converting parametric hand models (including body and face models).

![Left hands of ten models side by side: MANO, DART, UmeTrack, PIANO, NIMBLE, UHM, SOMA-X, MHR, Anny and GNM](assets/models.png)


https://github.com/user-attachments/assets/7a121eb9-66a8-459c-b1ee-a2b1a25acaa9

## Supported models

Every model can be loaded in Python, shown in the viewer, and converted to any other model that shares a part (hand or body). HTML and DART are converted as MANO; FARM is not converted.

| Model | Covers | Model license | Details |
| --- | --- | --- | --- |
| [MANO](https://mano.is.tue.mpg.de/) | hand | Non-commercial | [`mano.py`](src/hand2hand/models/mano.py) |
| [HTML](https://handtracker.mpi-inf.mpg.de/projects/HandTextureModel/) | hand (a texture for the MANO mesh) | Non-commercial | [`html.py`](src/hand2hand/models/html.py) |
| [DART](https://dart2022.github.io/) | hand (MANO with a longer wrist, textures and accessories) | Unknown (MANO: non-commercial) | [`dart.py`](src/hand2hand/models/dart.py) |
| [UmeTrack](https://github.com/facebookresearch/UmeTrack) | hand | CC BY-NC 4.0 | [`umetrack.py`](src/hand2hand/models/umetrack.py) |
| [NIMBLE](https://github.com/reyuwei/NIMBLE_model) | hand (skin, muscles, bones) | Unknown | [`nimble.py`](src/hand2hand/models/nimble.py) |
| [PIANO](https://github.com/reyuwei/PIANO_model) | hand (bones) | Unknown | [`piano.py`](src/hand2hand/models/piano.py) |
| [UHM](https://github.com/facebookresearch/UHM) | hand (with the forearm) | CC BY-NC 4.0 | [`uhm.py`](src/hand2hand/models/uhm.py) |
| [FARM](https://github.com/dfki-av/EgoForce) (EgoForce) | forearm (alone or on a MANO hand) | CC BY-NC 4.0 | [`farm.py`](src/hand2hand/models/farm.py) |
| [SOMA-X](https://github.com/NVlabs/SOMA-X) | body, hands | Apache-2.0 | [`soma.py`](src/hand2hand/models/soma.py) |
| [Anny](https://github.com/naver/anny) | body, hands, face | Apache-2.0 (code), CC0 (assets) | [`anny.py`](src/hand2hand/models/anny.py) |
| [GNM](https://github.com/google/GNM) | body, hands, face | Apache-2.0 | [`gnm.py`](src/hand2hand/models/gnm.py) |
| [SMPL](https://smpl.is.tue.mpg.de/) | body | Non-commercial | [`smpl.py`](src/hand2hand/models/smpl.py) |
| [SMPL+H](https://mano.is.tue.mpg.de/) | body, hands | Non-commercial | [`smplh.py`](src/hand2hand/models/smplh.py) |
| [SMPL-X](https://smpl-x.is.tue.mpg.de/) | body, hands, face | Non-commercial | [`smplx.py`](src/hand2hand/models/smplx.py) |
| [MHR](https://github.com/facebookresearch/MHR) | body, hands, face | Apache-2.0 | [`mhr.py`](src/hand2hand/models/mhr.py) |

The parameters and options of each model are described at the top of its file (*Details*).

## Installation

```bash
# Everything: PyTorch, SOMA-X and Anny (those two need Python ≥ 3.10)
pip install "hand2hand[all] @ git+https://github.com/ryhara/hand2hand.git"

# Core only (NumPy)
pip install git+https://github.com/ryhara/hand2hand.git
```

Single extras:

| Extra | What it adds |
| --- | --- |
| `torch` | the PyTorch backend (not needed if you already have PyTorch) |
| `soma` | SOMA-X, through the official [`py-soma-x`](https://pypi.org/project/py-soma-x/) package (Python ≥ 3.10) |
| `anny` | Anny, through the official [`anny`](https://pypi.org/project/anny/) package (Python ≥ 3.10) |
| `all` | all of the above |

Extras combine: `hand2hand[torch,soma]`.

With uv, or from a clone of the repository:

| | uv | pip |
| --- | --- | --- |
| In your project, core | `uv add git+https://github.com/ryhara/hand2hand.git` | `pip install git+https://github.com/ryhara/hand2hand.git` |
| In your project, with extras | `uv add "hand2hand[all] @ git+https://github.com/ryhara/hand2hand.git"` | `pip install "hand2hand[all] @ git+https://github.com/ryhara/hand2hand.git"` |
| From a clone, core | `uv sync` | `pip install -e .` |
| From a clone, with extras | `uv sync --extra all` | `pip install -e ".[all]"` |

## Model files

Model files are **not** included due to their licenses: download the ones you need from their official sources into `./models` (or set `HAND2HAND_MODEL_DIR`, or pass `model_dir=`).

| Model | Where to get it | What to download | Registration | License |
| --- | --- | --- | :---: | --- |
| MANO, SMPL+H | [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/) → Download | *Models & Code* (`mano_v1_2.zip`); SMPL+H (`SMPLH_male.pkl` / `SMPLH_female.pkl`) is included | Required | Non-commercial |
| HTML | [GVV assets portal](https://gvv-assets.mpi-inf.mpg.de/HandTextureModel/) (see the [project page](https://handtracker.mpi-inf.mpg.de/projects/HandTextureModel/)) | `HTML_release.zip` (514 MB); the MANO files are needed as well | Required | Non-commercial scientific research only |
| DART | [DART repository](https://github.com/DART2022/DART) → *RAW* | `DART_texture&template mesh.zip` (1.9 GB), extracted into `models/dart/`; the MANO files are needed as well | — | Unknown (the mesh is based on MANO: non-commercial) |
| SMPL | [smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de/) → Download | *SMPL for Python* (`SMPL_python_v.1.1.0.zip`) | Required | Non-commercial |
| SMPL-X | [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/) → Download | *SMPL-X v1.1* (`models_smplx_v1_1.zip`); only the `.npz` files are needed | Required | Non-commercial |
| MHR | [MHR releases](https://github.com/facebookresearch/MHR/releases) | `mhr-assets-v1-common.zip` and `mhr-assets-v1-lod1.zip` | — | Apache-2.0 |
| UmeTrack | [UmeTrack repository](https://github.com/facebookresearch/UmeTrack) | `dataset/generic_hand_model.json` | — | CC BY-NC 4.0 (non-commercial) |
| NIMBLE | [NIMBLE_model repository](https://github.com/reyuwei/NIMBLE_model) → *Getting Started* | `NIMBLE_DICT_9137.pkl`; `NIMBLE_MANO_VREG.pkl` for the MANO topology and a closer conversion with MANO; `NIMBLE_TEX_DICT.pkl` and `NIMBLE_TEX_FUV.pkl` for the texture | — | Unknown |
| PIANO | [PIANO_model repository](https://github.com/reyuwei/PIANO_model) | `piano_model/PIANO_RIGHT_dict.pkl` | — | Unknown |
| UHM | [UHM repository](https://github.com/facebookresearch/UHM) | `UHM/template.obj`, `UHM/template.pkl`, and `ckpt.pth` (the link in `UHM/README.md`; 1.2 GB) | — | CC BY-NC 4.0 (non-commercial) |
| FARM | [EgoForce repository](https://github.com/dfki-av/EgoForce) | `models/arm_model_param_data.npy`; the MANO files for the forearm with a hand | — | CC BY-NC 4.0 (non-commercial) |
| GNM | [google/gnm-v4 on Hugging Face](https://huggingface.co/google/gnm-v4) | `v4_0/gnm_body.npz` (GNM Body v4.0, 79 MB) | — | Apache-2.0 |
| SOMA-X | [nvidia/SOMA-X on Hugging Face](https://huggingface.co/nvidia/SOMA-X) | nothing: the `soma` package downloads its assets on first use (about 800 MB) | — | Apache-2.0 |
| Anny | [naver/anny](https://github.com/naver/anny) | nothing: the assets come with the `anny` package | — | Apache-2.0 (code), CC0 (assets) |

Direct downloads:

```bash
# UmeTrack
curl -L --create-dirs -o models/umetrack/generic_hand_model.json \
  https://raw.githubusercontent.com/facebookresearch/UmeTrack/main/dataset/generic_hand_model.json
# FARM
curl -L --create-dirs -o models/farm/arm_model_param_data.npy \
  https://raw.githubusercontent.com/dfki-av/EgoForce/main/models/arm_model_param_data.npy
# GNM
curl -L --create-dirs -o models/gnm/v4_0/gnm_body.npz \
  https://huggingface.co/google/gnm-v4/resolve/main/v4_0/gnm_body.npz
```

<details>
<summary><b>Directory layout</b></summary>

Archives can be extracted as they are.

```
.
└── models/
    ├── mano_v1_2/            # extracted MANO archive
    │   └── models/
    │       ├── MANO_RIGHT.pkl
    │       ├── MANO_LEFT.pkl
    │       ├── SMPLH_male.pkl     # SMPL+H
    │       └── SMPLH_female.pkl
    ├── html/                 # extracted HTML archive
    │   └── HTML_release_both_hands/
    │       └── TextureBasis/
    │           ├── uvs_right.pkl
    │           ├── uvs_left.pkl
    │           ├── model_sr/model.pkl     # texture space, shading removed
    │           └── model_wosr/model.pkl   # texture space, with shading
    ├── dart/                 # extracted DART archive
    │   ├── template mesh/
    │   │   └── mano++ template/hand_01.obj
    │   └── texture&accessories/
    ├── SMPL_python_v.1.1.0/  # extracted "SMPL for Python" archive
    │   └── smpl/models/
    │       └── basicmodel_{neutral,m,f}_lbs_10_207_0_v1.1.0.pkl
    ├── smplx/                # from models_smplx_v1_1.zip (extract it next to models/)
    │   └── SMPLX_{NEUTRAL,MALE,FEMALE}.npz
    ├── mhr/
    │   └── assets/           # MHR converted assets
    │       ├── rig.npz
    │       └── lod1.npz
    ├── umetrack/
    │   └── generic_hand_model.json
    ├── nimble/
    │   └── assets/           # the official download
    │       ├── NIMBLE_DICT_9137.pkl
    │       ├── NIMBLE_MANO_VREG.pkl   # optional: the MANO topology
    │       ├── NIMBLE_TEX_DICT.pkl    # optional: the texture
    │       └── NIMBLE_TEX_FUV.pkl     # optional: its UV coordinates
    ├── piano/
    │   └── piano_model/      # from the official repository
    │       └── PIANO_RIGHT_dict.pkl
    ├── farm/
    │   └── arm_model_param_data.npy
    ├── gnm/
    │   └── v4_0/
    │       └── gnm_body.npz
    └── uhm/                  # the UHM folder of the official repository also works
        ├── template.obj
        ├── template.pkl
        └── ckpt.pth          # downloaded separately
```

</details>

<details>
<summary><b>Optional: vertex correspondences for more accurate body conversion</b></summary>

| Between | Where to get it | What to download | Put it in |
| --- | --- | --- | --- |
| SMPL / SMPL+H ⇔ SMPL-X | [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/) → Download (registration required) | the model transfer data (`*_deftrafo_setup.pkl`, `smplx_mask_ids.npy`) | `models/model_transfer/` |
| SMPL / SMPL+H / SMPL-X ⇔ MHR | [MHR repository](https://github.com/facebookresearch/MHR/tree/main/tools/mhr_smpl_conversion/assets) | the `*_mapping.npz` files | `models/mhr/mhr_smpl_conversion/assets/` |

The MHR mappings can be downloaded with:

```bash
for f in smpl2mhr_mapping smplx2mhr_mapping mhr2smpl_mapping mhr2smplx_mapping; do
  curl -L --create-dirs -o models/mhr/mhr_smpl_conversion/assets/$f.npz \
    https://raw.githubusercontent.com/facebookresearch/MHR/main/tools/mhr_smpl_conversion/assets/$f.npz
done
```

They are made for the LOD 1 mesh of MHR (`lod1.npz`).

</details>

## Usage

### Load a model

Every model is loaded by name and returns the same output type, in metres.

```python
import numpy as np
import hand2hand

hand2hand.available_models()  # ['anny', 'dart', 'farm', 'gnm', 'html', ...]

mano = hand2hand.load_model("mano", side="right")
out = mano(betas=np.zeros(10), hand_pose=np.zeros(45))
out.vertices, out.joints, out.faces  # (1, 778, 3), (1, 16, 3), (1538, 3)

body = hand2hand.load_model("gnm", part="body")  # models with a hand and a body
```

### PyTorch

With `backend="torch"`, a model takes and returns tensors and is differentiable.

```python
import torch

mano = hand2hand.load_model("mano", backend="torch", device="cuda")
hand_pose = torch.zeros(8, 45, device="cuda", requires_grad=True)
mano(hand_pose=hand_pose).joints.sum().backward()
```

### Convert between models

The target model is fitted to the source model, so the result is an approximation.

```python
result = hand2hand.convert({"hand_pose": np.zeros(45)}, src="mano", dst="mhr", side="right")
out = result.model(**result.params)  # the converted hand
print(result.evaluate())  # how close it is

body = hand2hand.convert({"body_pose": np.zeros(69)}, src="smpl", dst="smplx")
```

Options and other conversion methods are described in [`conversion/__init__.py`](src/hand2hand/conversion/__init__.py).

### Extend

Your own models and conversion settings plug in from outside, without editing hand2hand.

<details>
<summary><b>Subclasses, adapters and the registries</b></summary>

A subclass of a model is converted as that model (as DART and HTML are converted as MANO):

```python
class MyHand(hand2hand.MANO):
    def forward(self, **params): ...


result = hand2hand.convert(params, src=MyHand(), dst="mhr")
```

To change how a model is fitted, take its adapter, edit it, and pass it in place of the model:

```python
from hand2hand.conversion import get_adapter

target = get_adapter("mhr", side="right")
target.surface_samples = 2000  # see conversion/base.py for the settings
result = hand2hand.convert(params, src="mano", dst=target)
```

A new model is a subclass of `hand2hand.HandModel`; to convert it, write an `Adapter` for it
([`conversion/base.py`](src/hand2hand/conversion/base.py)). Register them to use them by name:

```python
hand2hand.register_model(MyModel)  # name: MyModel.info.name
hand2hand.register_adapter(MyModelHand)  # name: MyModelHand.model_name
hand2hand.convert(params, src="mano", dst="mymodel")
```

Registering under an existing name replaces the built-in class.

</details>

### Viewer

Compare models side by side, and try conversions on the **Convert** page, in your browser (localhost only).

<p align="center">
  <img src="assets/viewer_models.png" width="49%" alt="The viewer: the list of supported models next to four left hands (MANO, DART, NIMBLE and MHR)">
  <img src="assets/viewer_controls.png" width="49%" alt="The viewer: a MANO left hand with numbered joints, next to sliders for its shape and pose">
</p>

The **Convert** page shows the source and the converted result side by side, or overlaid, with the evaluation at the bottom.

<p align="center">
  <img src="assets/convert_side_by_side.png" width="49%" alt="The Convert page: a MANO left hand and the GNM hand converted from it, side by side">
  <img src="assets/convert_overlay.png" width="49%" alt="The Convert page: the same two hands overlaid">
</p>

```bash
hand2hand-viewer --model-dir models  # http://127.0.0.1:8000
python -m hand2hand.viewer --model-dir models  # the same, as a Python module
```

Other options: `--port N`, `--no-browser`. In a clone of the repository, `python web/serve.py` starts it as well.

On a remote server, forward the port and open `http://localhost:8000` on your machine:

```bash
ssh -L 8000:127.0.0.1:8000 server  # then, there: hand2hand-viewer --model-dir models --no-browser
```

Or let it listen on the network with `--host 0.0.0.0` and open `http://<IP address>:8000`. There is no password: whoever reaches the port can read your model files, so use it on a trusted network only. To open it under a name instead of an IP address (the server's hostname, a tunnel), add `--allow-host NAME`.

## License

The hand2hand source code is released under the [Apache License 2.0](LICENSE).

Each model is governed by its own license, which hand2hand does **not** change; converted results may be subject to the licenses of both the source and the target models.

## Citation

If you use hand2hand in your research, please cite this software and the papers of the models you use.

```bibtex
@software{hara2026hand2hand,
  author  = {Hara, Ryosei},
  title   = {hand2hand: A Unified Toolkit for Visualizing and Converting Parametric Hand Models},
  year    = {2026},
  url     = {https://github.com/ryhara/hand2hand},
  license = {Apache-2.0}
}
```
