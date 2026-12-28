// Parse an .obj file with the viewer's reader and print the result as JSON.
// Usage: node obj.mjs <file.obj>
import { readFileSync } from "node:fs";
import { parseObj } from "../../web/js/obj.js";

const mesh = parseObj(readFileSync(process.argv[2], "utf8"));
console.log(JSON.stringify(Object.fromEntries(
  Object.entries(mesh).map(([key, value]) => [key, value && Array.from(value)]),
)));
