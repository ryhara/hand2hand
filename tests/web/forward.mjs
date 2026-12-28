// Run a viewer model adapter and print its output as JSON.
// Usage: node forward.mjs <adapter id> <variant key> <model dir> <params.json>
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { MODELS } from "../../web/js/models/index.js";
import { BytesSource } from "../../web/js/sources.js";

const [, , adapterId, variantKey, dir, paramsPath] = process.argv;

function walk(d) {
  return readdirSync(d).flatMap((name) => {
    const path = join(d, name);
    return statSync(path).isDirectory() ? walk(path) : [relative(dir, path).split("\\").join("/")];
  });
}

const adapter = MODELS.find((m) => m.id === adapterId);
const variant = adapter.variants(walk(dir)).find((v) => v.key === variantKey);
if (!variant) throw new Error(`No variant '${variantKey}' of ${adapterId} in ${dir}`);
const instance = await adapter.load(variant, (path) => new BytesSource(readFileSync(join(dir, path))));
for (const [key, value] of Object.entries(JSON.parse(readFileSync(paramsPath, "utf8")))) {
  if (Array.isArray(value) && instance.params[key]?.set) instance.params[key].set(value);
  else instance.params[key] = value;
}
await instance.prepare?.();
const out = instance.forward();
console.log(JSON.stringify({
  vertices: Array.from(out.vertices),
  joints: Array.from(out.joints),
  faces: Array.from(out.faces),
  vertexIndices: out.vertexIndices ? Array.from(out.vertexIndices) : null,
  status: instance.status ?? "",
  uv: out.uv ? { coords: Array.from(out.uv.coords), faces: Array.from(out.uv.faces) } : null,
  // An image is large: its size and the pixels at the positions asked for in `texturePixels`.
  texture: out.texture ? {
    width: out.texture.width,
    height: out.texture.height,
    pixels: (instance.params.texturePixels ?? []).map((i) => Array.from(out.texture.data.subarray(i * 4, i * 4 + 4))),
  } : null,
}));
