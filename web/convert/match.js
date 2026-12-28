// "Match pose" in the viewer: the models follow the pose of the first one that was shown.
// A plugin of the viewer (see the end of ../js/main.js), listed by serve.py next to this
// file; it asks the same server as the conversion page to fit each pose.
//
// The models are matched in groups: the hands of one side together, and the bodies
// together. In each group the first model shown is the reference. Only the pose is fitted;
// every model keeps its own shape.
import { BRIDGES } from "./bridge.js";

const API = new URL("api/", import.meta.url);
const STORE_KEY = "hand2hand-match-pose";
const DELAY = 120; // ms without changes of the reference before fitting
const PROGRESS_INTERVAL = 300; // ms

async function post(action, body) {
  const res = await fetch(new URL(action, API), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error ?? `HTTP ${res.status}`);
  return data;
}

export function install(viewer) {
  const link = document.createElement("link");
  link.rel = "stylesheet";
  link.href = new URL("match.css", import.meta.url);
  document.head.appendChild(link);

  const box = document.createElement("div");
  box.className = "match-pose";
  box.innerHTML = `
    <label class="switch"><input type="checkbox" role="switch"><span class="track"></span>
      <span class="match-title">Match pose</span></label>
    <p class="match-note">Every model follows the pose of the first one shown: hands with hands
      (of the same side), bodies with bodies. Shapes are kept.</p>
    <p class="match-status" hidden></p>
    <progress class="match-bar" max="1" hidden></progress>`;
  const input = box.querySelector("input");
  const statusEl = box.querySelector(".match-status");
  const bar = box.querySelector(".match-bar");
  viewer.slot.appendChild(box);
  viewer.slot.hidden = false;

  const fitted = new WeakMap(); // follower -> the reference pose (as JSON) that it was fitted to
  const failures = new Map(); // follower -> why its last fit failed
  let timer = 0;
  let running = null; // { job, key }: the fit that the server runs now
  let again = false; // something changed while a fit ran

  /** What the entry is for hand2hand.convert, or null when it cannot be converted. */
  function kind(entry) {
    const [id, variant] = entry.variantId.split(":");
    const bridge = BRIDGES[id];
    const what = bridge?.variants[variant];
    return what ? { bridge, part: what.part, side: what.side ?? null, options: what.options ?? null } : null;
  }

  function spec(entry) {
    const { bridge, part, side, options } = kind(entry);
    const { instance } = entry;
    return {
      model: bridge.python, part, side,
      options: { ...options, ...bridge.options?.(instance.params, instance) },
      params: bridge.toPython(instance.params),
    };
  }

  /** [reference, followers] of each group, in the order in which the models were shown. */
  function groups() {
    const byGroup = new Map();
    for (const entry of viewer.entries) {
      const what = kind(entry);
      if (!what) continue;
      const name = `${what.part}:${what.side}`;
      if (!byGroup.has(name)) byGroup.set(name, [entry, []]);
      else byGroup.get(name)[1].push(entry);
    }
    return [...byGroup.values()];
  }

  function setStatus(text = "", isError = false) {
    statusEl.textContent = text;
    statusEl.hidden = !text;
    statusEl.classList.toggle("error-text", isError);
  }

  /** Marks the cards (reference / follower) and tells what is matched. */
  function describe() {
    for (const entry of viewer.entries) delete entry.el.dataset.pose;
    const following = new Map(); // follower -> its reference
    if (input.checked) {
      for (const [reference, followers] of groups()) {
        for (const follower of followers) following.set(follower, reference);
      }
    }
    // The parameters of a follower are set by the fit: its controls are folded away.
    for (const entry of viewer.entries) {
      const reference = following.get(entry);
      viewer.lock(entry, reference ? `Follows the pose of ${reference.instance.label}. Turn Match pose off to edit.` : null);
    }
    for (const key of [...failures.keys()]) if (!viewer.entries.includes(key)) failures.delete(key);
    if (!input.checked) {
      setStatus();
      return;
    }
    const lines = [];
    for (const [reference, followers] of groups()) {
      if (followers.length === 0) continue;
      reference.el.dataset.pose = "reference";
      for (const follower of followers) follower.el.dataset.pose = "follower";
      const count = followers.length === 1 ? "1 model follows" : `${followers.length} models follow`;
      lines.push(`Reference: ${reference.instance.label} (${count})`);
    }
    for (const [follower, message] of failures) lines.push(`${follower.instance.label}: ${message}`);
    setStatus(lines.join("\n") || "Show two hands of the same side, or two bodies.", failures.size > 0);
  }

  async function watch(job, label) {
    while (running?.job === job) {
      try {
        const { fraction } = await post("progress", { job });
        if (running?.job !== job) break;
        bar.hidden = false;
        if (typeof fraction === "number") bar.value = fraction;
        else bar.removeAttribute("value");
        bar.title = `Matching ${label}`;
      } catch {
        // the fit itself reports a server that is gone
      }
      await new Promise((resolve) => setTimeout(resolve, PROGRESS_INTERVAL));
    }
    bar.hidden = true;
  }

  /** Fit the pose of `follower` to that of `reference`. False: stopped, or out of date. */
  async function match(reference, follower, src, key) {
    const job = crypto.randomUUID();
    running = { job, key };
    watch(job, follower.instance.label);
    try {
      const data = await post("convert", {
        job, method: "fit", src, dst: spec(follower), fit_shape: false, fit_surface: false,
      });
      if (data.stopped || !input.checked || !viewer.entries.includes(follower)) return false;
      kind(follower).bridge.fromPython(follower.instance.params, data.params);
      // Both are now in the frame of the reference: draw them turned the same way.
      viewer.orientAs(follower, viewer.entries.includes(reference) ? reference : null);
      viewer.refresh(follower);
      viewer.layout();
      failures.delete(follower);
    } catch (err) {
      failures.set(follower, err.message);
    } finally {
      running = null;
    }
    fitted.set(follower, key);
    return true;
  }

  async function pump() {
    if (!input.checked) return;
    if (running) {
      again = true;
      // Stop a fit to a pose that the reference has left.
      const current = groups().some(([reference]) => JSON.stringify(spec(reference)) === running.key);
      if (!current) post("cancel", { job: running.job }).catch(() => {});
      return;
    }
    do {
      again = false;
      describe();
      for (const [reference, followers] of groups()) {
        for (const follower of followers) {
          if (!viewer.entries.includes(reference) || !viewer.entries.includes(follower)) continue;
          const src = spec(reference);
          const key = JSON.stringify(src);
          if (fitted.get(follower) === key) continue;
          if (!(await match(reference, follower, src, key))) again = again || input.checked;
        }
      }
    } while (again && input.checked);
    describe();
  }

  function schedule() {
    clearTimeout(timer);
    timer = setTimeout(pump, DELAY);
  }

  input.addEventListener("change", () => {
    localStorage.setItem(STORE_KEY, input.checked ? "1" : "0");
    box.classList.toggle("on", input.checked);
    if (input.checked) {
      schedule();
    } else {
      if (running) post("cancel", { job: running.job }).catch(() => {});
      // The models stay as they are, and are fitted again when this is turned on again.
      for (const entry of viewer.entries) {
        fitted.delete(entry);
        viewer.orientAs(entry, null);
      }
      failures.clear();
    }
    describe();
  });
  viewer.on("update", schedule);
  viewer.on("list", () => { describe(); schedule(); });

  // `?match=1|0`; without it, as it was left.
  input.checked = (viewer.query.get("match") ?? localStorage.getItem(STORE_KEY)) === "1";
  box.classList.toggle("on", input.checked);
  describe();
}
