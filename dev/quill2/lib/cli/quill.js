// The live page. The server renders every cell; this script swaps what the
// server streams into the page, and sends Shift-Enter, inputs' values, Stop
// and Run fresh.

"use strict";

// The page loads this script with the token in its URL: only the page can
// read it, and every POST carries it.
const token = new URL(document.currentScript.src).searchParams.get("t");

function post(path, body = "") {
  return fetch(path, {
    method: "POST",
    headers: { "X-Quill-Token": token },
    body,
  });
}

// The bar: what the session does, Stop and Run fresh.

function button(label, onclick) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = label;
  b.addEventListener("click", onclick);
  return b;
}

const status = document.createElement("span");
status.className = "status";
status.setAttribute("role", "status");
const hint = document.createElement("span");
hint.textContent = "Shift-Enter runs from the selected cell.";
const stop = button("Stop", () => post("/stop"));
const fresh = button("Run fresh", () => post("/fresh"));
stop.disabled = true;

const bar = document.createElement("div");
bar.className = "live-bar";
bar.append(status, hint, stop, fresh);
document.body.append(bar);

// The selected cell, by its index, which outlives the cell's element.

let selected = null;

function cellAt(index) {
  return document.querySelector(`main .cell[data-cell="${index}"]`);
}

function select(cell) {
  for (const c of document.querySelectorAll("main .cell.selected")) {
    c.classList.remove("selected");
  }
  selected = cell ? cell.dataset.cell : null;
  if (cell) cell.classList.add("selected");
}

function selectFrom(event) {
  const cell = event.target.closest("main .cell[data-cell]");
  if (cell) select(cell);
}

document.addEventListener("click", selectFrom);
document.addEventListener("focusin", selectFrom);
document.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || !event.shiftKey || selected === null) return;
  event.preventDefault();
  post("/run", selected);
});

// Inputs. A control sends its value once it is set: a slider when it is
// let go, and shows its value while it moves.

function inputOf(event) {
  return event.target.closest("main [data-input]");
}

document.addEventListener("input", (event) => {
  const output = inputOf(event)?.querySelector("output");
  if (output) output.textContent = event.target.value;
});

document.addEventListener("change", (event) => {
  const input = inputOf(event);
  if (!input) return;
  const t = event.target;
  const value = t.type === "checkbox" ? String(t.checked) : t.value;
  post("/input?label=" + encodeURIComponent(input.dataset.input), value);
});

// What the server streams.

const events = new EventSource("/events?t=" + encodeURIComponent(token));

events.addEventListener("page", (event) => {
  const page = new DOMParser().parseFromString(event.data, "text/html");
  const main = page.querySelector("main");
  if (main) document.querySelector("main").replaceWith(main);
  document.title = page.title;
  if (selected !== null) select(cellAt(selected));
});

events.addEventListener("cell", (event) => {
  const template = document.createElement("template");
  template.innerHTML = event.data;
  const cell = template.content.firstElementChild;
  const old = cell && cellAt(cell.dataset.cell);
  if (!old) return;
  old.replaceWith(cell);
  if (selected === cell.dataset.cell) cell.classList.add("selected");
});

events.addEventListener("status", (event) => {
  const [state, ...text] = event.data.split("\n");
  status.textContent = text.join("\n");
  stop.disabled = state !== "busy";
});

events.addEventListener("error", () => {
  status.textContent = "Lost quill; reconnecting.";
  stop.disabled = true;
});
