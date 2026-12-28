// How the mesh of a model is drawn: as one surface in the model's colour, in layers
// (consecutive ranges of its faces with their own colour and opacity, e.g. bones and
// muscles under a translucent skin), or with a texture.
//
// The pages keep setting colour, opacity, wireframe and shading on one material, the
// base; the materials that are drawn follow it.
//
// A model output may carry:
//   layers: [{ count, color?, opacity?, texture?, transparent? }]
//     count: number of face indices (3 per triangle) of the layer, in the order of `faces`
//     color: CSS colour; the model's colour if absent
//     opacity: multiplies the opacity chosen for the model
//     texture: the image of this layer, instead of the one of the whole model; null for none
//     transparent: the image has parts to see through (its alpha is used)
//   uv: { coords: Float32Array(T*2), faces: Uint32Array(F*3) }
//     UV coordinates (v = 0 at the bottom of the image) and, for each corner of `faces`,
//     the index of its coordinates. A vertex may have several (along seams).
//   texture: { data: Uint8ClampedArray(width*height*4), width, height, version }
//     RGBA image, the first row at the top; drawn where `uv` is given. `version` changes
//     when the pixels do. Outside [0, 1] it repeats.

import * as THREE from "three";

import { splitAtSeams, vertexNormals } from "./seams.js";

/** The material that stands for the whole mesh (the one to change). */
export function baseMaterial(mesh) {
  return mesh.userData.base ?? mesh.material;
}

/** Show the output of a model (its vertices, faces, layers and texture) on `mesh`. */
export function setSurface(mesh, out) {
  const geo = mesh.geometry;
  const state = mesh.userData;
  const layers = out.layers?.length ? out.layers : null;
  const images = layers
    ? layers.map((layer) => (layer.texture === undefined ? (layer.color ? null : out.texture) : layer.texture) ?? null)
    : [out.texture ?? null];
  const uv = out.uv && images.some(Boolean) ? out.uv : null;
  if (state.faces !== out.faces || (state.uvFaces ?? null) !== (uv?.faces ?? null)) {
    state.faces = out.faces;
    state.uvFaces = uv?.faces ?? null;
    // With a texture, a vertex on a seam is drawn once for each of its UV coordinates.
    state.split = uv ? splitAtSeams(out.faces, uv.faces, uv.coords) : null;
    geo.setIndex(new THREE.BufferAttribute(state.split ? state.split.faces : out.faces, 1));
    if (state.split) geo.setAttribute("uv", new THREE.BufferAttribute(state.split.uvs, 2));
    else geo.deleteAttribute("uv");
  }
  const { split } = state;
  if (split) {
    // Normals of the surface as a whole, so that the seams do not show in the shading.
    const normals = vertexNormals(out.vertices, out.faces);
    const count = split.source.length;
    const position = new Float32Array(count * 3), normal = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const v = split.source[i] * 3;
      for (let c = 0; c < 3; c++) {
        position[i * 3 + c] = out.vertices[v + c];
        normal[i * 3 + c] = normals[v + c];
      }
    }
    geo.setAttribute("position", new THREE.BufferAttribute(position, 3));
    geo.setAttribute("normal", new THREE.BufferAttribute(normal, 3));
  } else {
    geo.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(out.vertices), 3));
    // computeVertexNormals() writes into the normals that are there: after a change of
    // mesh they are those of another number of vertices.
    if (geo.attributes.normal && geo.attributes.normal.count !== out.vertices.length / 3) geo.deleteAttribute("normal");
    geo.computeVertexNormals();
  }
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  setLayers(mesh, layers, split ? images : images.map(() => null));
}

/** The three.js texture of an image; the ones made before are kept by their pixels. */
function textureOf(image, maps) {
  let map = maps.get(image.data);
  if (map && (map.image.width !== image.width || map.image.height !== image.height)) {
    map.dispose();
    map = null;
  }
  if (!map) {
    map = new THREE.DataTexture(image.data, image.width, image.height, THREE.RGBAFormat);
    map.colorSpace = THREE.SRGBColorSpace;
    map.wrapS = map.wrapT = THREE.RepeatWrapping;
    map.generateMipmaps = true;
    map.minFilter = THREE.LinearMipmapLinearFilter;
    map.magFilter = THREE.LinearFilter;
    maps.set(image.data, map);
  }
  if (map.userData.version !== image.version) {
    map.userData.version = image.version;
    map.needsUpdate = true;
  }
  return map;
}

function setLayers(mesh, layers, images) {
  const state = mesh.userData;
  const base = baseMaterial(mesh);
  state.base = base;

  // The textures: one for each image, whichever layers use it.
  const maps = (state.maps ??= new Map());
  state.layerMaps = images.map((image) => (image ? textureOf(image, maps) : null));
  for (const [data, map] of maps) {
    if (state.layerMaps.includes(map)) continue;
    map.dispose();
    maps.delete(data);
  }

  // A texture without layers is one layer over all faces. Without either, the base
  // material is drawn as it is.
  const drawn = layers ?? (images[0] ? [{ count: Infinity }] : null);
  // The materials are kept while the layers are the same ones; their opacity may change.
  const key = drawn ? JSON.stringify(drawn.map((l, i) => [l.count, l.color, Boolean(images[i])])) : "";
  state.layers = drawn;
  if ((state.layersKey ?? "") !== key) {
    if (Array.isArray(mesh.material)) for (const material of mesh.material) material.dispose();
    mesh.geometry.clearGroups();
    state.layersKey = key;
    if (drawn) {
      let start = 0;
      drawn.forEach((layer, i) => {
        mesh.geometry.addGroup(start, layer.count, i);
        start += layer.count;
      });
      mesh.material = drawn.map(() => base.clone());
    } else {
      mesh.material = base;
    }
  }
  syncLayers(mesh);
}

/** Bring the materials that are drawn in line with the base material (after changing it). */
export function syncLayers(mesh) {
  const { layers, base, layerMaps } = mesh.userData;
  if (!layers) return;
  layers.forEach((layer, i) => {
    const material = mesh.material[i];
    const map = layerMaps[i];
    const changed = material.map !== map || material.flatShading !== base.flatShading;
    material.copy(base);
    if (layer.color) material.color.set(layer.color);
    // The image gives the colour; the model's colour would tint it.
    if (map) material.color.set(0xffffff);
    material.map = map;
    const opacity = base.opacity * (layer.opacity ?? 1);
    material.visible = opacity > 0;
    const transparent = opacity < 1 || Boolean(map && layer.transparent);
    if (material.transparent !== transparent || changed) material.needsUpdate = true;
    material.opacity = opacity;
    material.transparent = transparent;
    material.depthWrite = opacity === 1;
  });
}

/** Free the materials and the texture of a mesh, however it is drawn. */
export function disposeMaterials(mesh) {
  if (Array.isArray(mesh.material)) for (const material of mesh.material) material.dispose();
  for (const map of mesh.userData.maps?.values() ?? []) map.dispose();
  baseMaterial(mesh).dispose();
}
