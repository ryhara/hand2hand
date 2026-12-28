// Registry of model adapters: one file per model under this directory.
// To add a model, create `<id>.js` exporting an adapter and list it here;
// to remove one, delete its file and its entry.
//
// Adapter interface:
//   id, name, url, license
//   group: "hand" | "body"        where it is listed (a body model may have hand variants)
//   requirements: string           shown when the model files are not found
//   hint: string (optional)        shown instead, for a model that needs no files
//   variants(paths) -> [{ key, label, files: { role: path } }]
//       Given the paths in the model directory, the variants that can be shown
//       (e.g. MANO "Left" / "Right"). Each variant is shown at most once.
//   load(variant, open) -> Promise<instance>
//       open(path) returns a byte source (see sources.js).
// Instance interface:
//   label, params, paramSpec() (see mano.js), forward(params)
//     -> { vertices: Float64Array(V*3), joints: Float64Array(J*3), faces: Uint32Array,
//          parents: Int32Array, origin?: [x, y, z] (subtracted for display) }
//        (to change the mesh, return another `faces` array, not the same one modified)
//        optional `layers`, `uv` and `texture`: ranges of `faces` with their own colour and
//        opacity, UV coordinates and an image to draw on the mesh (see layers.js)
//   palmFrame(joints) -> { normal, up }   (optional; enables palm/back views)
//   onChange: set by the viewer; call it when the output changes asynchronously
import { ANNY } from "./anny.js";
import { DART } from "./dart.js";
import { FARM } from "./farm.js";
import { GNM } from "./gnm.js";
import { HTML } from "./html.js";
import { MANO } from "./mano.js";
import { MHR } from "./mhr.js";
import { NIMBLE } from "./nimble.js";
import { PIANO } from "./piano.js";
import { SMPL } from "./smpl.js";
import { SMPLH } from "./smplh.js";
import { SMPLX } from "./smplx.js";
import { SOMAX } from "./soma.js";
import { UHM } from "./uhm.js";
import { UmeTrack } from "./umetrack.js";

export const MODELS = [MANO, HTML, DART, UmeTrack, NIMBLE, PIANO, UHM, FARM, SMPL, SMPLH, SMPLX, MHR, SOMAX, ANNY, GNM];
