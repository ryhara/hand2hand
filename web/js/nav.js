// Links between the pages of the local server. The server lists them in /pages.json
// (see serve.py); with a single page, or without that file, nothing is shown.
const nav = document.getElementById("pages");

function normalise(path) {
  return path.replace(/index\.html$/, "");
}

try {
  const response = await fetch("/pages.json");
  const pages = response.ok ? await response.json() : [];
  if (nav && pages.length > 1) {
    for (const page of pages) {
      const link = document.createElement("a");
      link.href = page.href;
      link.textContent = page.name;
      if (normalise(location.pathname) === page.href) link.setAttribute("aria-current", "page");
      nav.append(link);
    }
    nav.hidden = false;
  }
} catch {
  // Not served by serve.py: no links.
}
