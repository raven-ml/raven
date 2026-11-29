// The script of quill's pages, which read whole without it. It gives each
// block of code a copy button, shows one figure of a group at a time, sizes
// islands' frames, and takes ← and → to a book's previous and next pages. The
// live page's script starts with it; its names stay in this block.

"use strict";

{
  const root = document.documentElement;
  root.classList.add("script");
  const status = document.createElement("div");
  status.className = "said";
  status.setAttribute("role", "status");

  // [choose radio] shows the figure of its group that [radio] names, and
  // makes it the group's tab stop. Radios and images are in the same order.
  function choose(radio) {
    const figure = radio.closest("figure");
    const images = figure.querySelectorAll(":scope > .frame > img");
    figure.querySelectorAll(":scope > .switch > button").forEach((b, i) => {
      const on = b === radio;
      b.setAttribute("aria-checked", String(on));
      b.tabIndex = on ? 0 : -1;
      images[i].classList.toggle("shown", on);
    });
  }

  // [copy button] copies the code beside [button], and says so on it and in
  // the page's live region for a moment.
  async function copy(button) {
    const code = button.parentElement.querySelector("code").textContent;
    let said = "Copied";
    try { await navigator.clipboard.writeText(code); } catch { said = "Not copied"; }
    button.textContent = status.textContent = said;
    setTimeout(() => (button.textContent = "Copy", status.textContent = ""), 1500);
  }

  document.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (button?.matches("figure > .switch > button")) choose(button);
    else if (button?.matches(".code-box > .copy")) copy(button);
  });

  // An island's frame reports its height once its scripts ran, and then takes
  // its still's place; a height of 0, of an island that shows nothing, or a
  // negative one, from an island that failed, gives the still back. Any frame can post anything, so only a finite number from
  // the frame's own window counts, held to [tallest] pixels.
  const tallest = 4096;
  addEventListener("message", (event) => {
    const height = event.data;
    if (typeof height !== "number" || !Number.isFinite(height)) return;
    const frame = [...document.querySelectorAll("iframe.island")]
      .find((f) => f.contentWindow === event.source);
    if (!frame) return;
    const shown = height > 0;
    frame.style.height = shown ? `${Math.min(height, tallest)}px` : "";
    frame.classList.toggle("shown", shown);
    frame.parentElement.classList.toggle("ran", shown);
  });

  // In a group, the arrows choose the previous or next radio, round the end.
  // Elsewhere ← and → follow the pager's links while the focus is on the page
  // or on a box that does not scroll sideways: a box that scrolls, a control
  // or a field keeps its keys.
  const steps = { ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1 };
  const pages = { ArrowLeft: "prev", ArrowRight: "next" };
  document.addEventListener("keydown", (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const at = document.activeElement;
    if (steps[event.key] && at.matches("figure > .switch > button")) {
      const radios = [...at.parentElement.children];
      const n = radios.length;
      const next = radios[(radios.indexOf(at) + steps[event.key] + n) % n];
      event.preventDefault();
      choose(next);
      next.focus();
      return;
    }
    const still = at.matches("[tabindex]") && at.scrollWidth <= at.clientWidth;
    if (!pages[event.key] || (at !== document.body && !still)) return;
    document.querySelector(`.pager a[rel="${pages[event.key]}"]`)?.click();
  });

  // The live page edits code in place, and gives cells their own tools.
  document.addEventListener("DOMContentLoaded", () => {
    if (root.classList.contains("live")) return;
    document.body.append(status);
    for (const pre of document.querySelectorAll("main pre.code")) {
      const box = document.createElement("div");
      const button = document.createElement("button");
      box.className = "code-box";
      Object.assign(button, { type: "button", className: "copy", textContent: "Copy" });
      pre.replaceWith(box);
      box.append(pre, button);
    }
  });
}
