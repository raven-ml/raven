// The live page. The server renders every cell; this script swaps what the
// server streams into the page, edits a cell's code in a textarea, and sends
// edits, Shift-Enter, inputs' values, Stop and Run fresh.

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

// The bar: what the session does, adding and deleting the selected cell, Stop
// and Run fresh.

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
const usage =
  "Edit a cell's code in place; Shift-Enter runs from the selected cell.";
hint.textContent = usage;
const add = button("Add cell below", () => change("/add"));
const remove = button("Delete cell", () => {
  if (selected !== null && confirm(`Delete cell ${Number(selected) + 1}?`)) {
    change("/delete");
  }
});
const stop = button("Stop", () => post("/stop"));
const fresh = button("Run fresh", () => post("/fresh"));
stop.disabled = true;

const bar = document.createElement("div");
bar.className = "live-bar";
bar.append(status, hint, add, remove, stop, fresh);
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

// Editing. A cell's code becomes a textarea when it takes the focus. A
// textarea knows the source its text is based on, [base], and the digest of
// the file's bytes that held it, which an edit carries: the server writes only
// over those bytes, so a save from elsewhere is never overwritten unseen. A
// changed text is written when it loses the focus, and by Shift-Enter, which
// also runs from the cell; the server then sends the cell back highlighted.

let digest = null; // Of the bytes of the page the server sent last.

function codeOf(pre) {
  return pre.querySelector("code").textContent;
}

// A source's lines end with a newline; a textarea shows them without the last.
function shown(source) {
  return source.endsWith("\n") ? source.slice(0, -1) : source;
}

function sourceOf(ta) {
  return ta.value === "" ? "" : ta.value + "\n";
}

function changed(ta) {
  return ta.value !== shown(ta.base);
}

function fit(ta) {
  ta.rows = Math.max(1, ta.value.split("\n").length);
}

function edit(pre) {
  const ta = document.createElement("textarea");
  ta.spellcheck = false;
  ta.setAttribute("aria-label", "Code of the cell");
  ta.pre = pre;
  ta.index = Number(pre.closest(".cell[data-cell]").dataset.cell);
  ta.base = codeOf(pre);
  ta.digest = digest;
  ta.value = shown(ta.base);
  fit(ta);
  pre.replaceWith(ta);
  ta.focus();
}

// [write ta run] sends [ta]'s text, and runs from its cell when [run]. Until
// the server sends the cell back, the text counts as the file's, the textarea
// has no digest, and its former base, [was], still finds its cell.
async function write(ta, run) {
  const index = ta.closest(".cell[data-cell]")?.dataset.cell;
  if (index === undefined) return;
  if (ta.digest === null) return conflict(ta, `Cell ${index} changed.`);
  const base = ta.base;
  const sent = ta.digest;
  ta.was = base;
  ta.base = sourceOf(ta);
  ta.digest = null;
  const query = `cell=${index}&digest=${sent}${run ? "&run" : ""}`;
  const r = await post("/edit?" + query, ta.base);
  ta.was = null;
  if (r.ok) {
    hint.textContent = usage;
    return;
  }
  ta.base = base;
  ta.digest = sent;
  if (!ta.isConnected) place(ta, document.querySelector("main"));
  const why = await r.text();
  if (r.status === 409) return conflict(ta, why);
  hint.textContent = why;
}

// The file changed under [ta]: the author is told, and the next write
// replaces the cell as the file holds it now.
function conflict(ta, why) {
  hint.textContent = why + " Your text is kept; writing it again replaces it.";
  if (ta.detached) return;
  ta.base = codeOf(ta.pre);
  ta.digest = digest;
}

// A textarea that lost the focus goes back to the highlighted code, once the
// server holds its text. The check waits a turn: moving a textarea between
// elements, as a swap does, takes its focus and gives it back.
function leave(ta) {
  setTimeout(() => {
    if (document.activeElement === ta || !ta.isConnected) return;
    if (ta.digest === null) return; // A write is on its way.
    if (changed(ta)) write(ta, false);
    else ta.replaceWith(ta.pre);
  });
}

function indent(ta) {
  if (!document.execCommand("insertText", false, "  ")) {
    ta.setRangeText("  ", ta.selectionStart, ta.selectionEnd, "end");
    fit(ta);
  }
}

document.addEventListener("focusin", (event) => {
  if (event.target.matches("main .cell[data-cell] > pre.code")) {
    edit(event.target);
  }
});

document.addEventListener("focusout", (event) => {
  if (event.target.matches("main .cell > textarea")) leave(event.target);
});

document.addEventListener("keydown", (event) => {
  const editing = event.target.matches("main .cell > textarea");
  const ta = editing ? event.target : null;
  if (ta && event.key === "Tab" && !event.shiftKey) {
    event.preventDefault();
    indent(ta);
    return;
  }
  if (ta && event.key === "Escape") {
    ta.blur();
    return;
  }
  if (event.key !== "Enter" || !event.shiftKey || selected === null) return;
  event.preventDefault();
  if (ta && changed(ta)) write(ta, true);
  else post("/run", selected);
  ta?.blur();
});

// [change path] adds a cell below the selected one, or deletes it, over the
// bytes the page shows. An added cell takes the focus once the page shows it.
let added = null;

async function change(path) {
  if (selected === null || digest === null) return;
  if (path === "/add") added = String(Number(selected) + 1);
  const r = await post(`${path}?cell=${selected}&digest=${digest}`);
  if (r.ok) return;
  added = null;
  hint.textContent = await r.text();
}

// [place ta main] puts the textarea [ta] in [main], a page the server sent, in
// place of the code of the cell whose code is the source [ta] is based on, or
// was before a write on its way, or else its text, nearest the cell it was
// in. It takes the page's digest when the file holds its base there. With no
// such cell, its cell is gone or changed, and [ta] stays out of every cell, so
// that no write of it lands in another.
function place(ta, main) {
  let home = null;
  if (!ta.detached) {
    for (const cell of main.querySelectorAll(".cell[data-cell]")) {
      const pre = cell.querySelector(":scope > pre.code");
      const code = pre && codeOf(pre);
      const ours = code === ta.base || code === ta.was;
      if (!pre || !(ours || shown(code) === ta.value)) continue;
      // A cell that holds the base beats one that holds the text, which may be
      // a paste of another cell's code.
      const far = Math.abs(Number(cell.dataset.cell) - ta.index);
      const rank = ours ? 0 : 1;
      const nearer = home && rank === home.rank && far < home.far;
      if (!home || rank < home.rank || nearer) home = { cell, pre, far, rank };
    }
  }
  if (!home) return detach(ta, main);
  const source = codeOf(home.pre);
  if (shown(source) === ta.value) ta.base = source;
  if (source === ta.base) ta.digest = digest;
  ta.pre = home.pre;
  ta.index = Number(home.cell.dataset.cell);
  home.pre.replaceWith(ta);
}

// [detach ta main] keeps [ta] in [main] below the cell it was in, in a box of
// its own that writes nothing.
function detach(ta, main) {
  let box = ta.closest(".detached");
  if (!box) {
    ta.detached = true;
    ta.digest = null;
    box = document.createElement("div");
    box.className = "cell detached";
    const note = document.createElement("p");
    note.textContent =
      `Cell ${ta.index + 1} changed in the file. Your text is kept here, ` +
      "unwritten.";
    box.append(note, ta);
  }
  const after = main.querySelector(`.cell[data-cell="${ta.index}"]`);
  if (after) after.after(box);
  else main.append(box);
}

// [keeps ta] holds when [ta] goes on into a page the server sends.
function keeps(ta) {
  return document.activeElement === ta || changed(ta) || ta.detached;
}

// [swap replace] runs [replace], which swaps elements, and gives the focus
// back to the textarea that had it.
function swap(replace) {
  const ta = document.activeElement;
  const editing = ta instanceof HTMLTextAreaElement;
  const at = editing && [ta.selectionStart, ta.selectionEnd, ta.scrollTop];
  replace();
  if (!editing || !ta.isConnected) return;
  ta.focus();
  ta.setSelectionRange(at[0], at[1]);
  ta.scrollTop = at[2];
}

// Inputs. A control sends its value once it is set: a slider when it is
// let go, and shows its value while it moves.

function inputOf(event) {
  return event.target.closest("main [data-input]");
}

document.addEventListener("input", (event) => {
  if (event.target.matches("main .cell > textarea")) fit(event.target);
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

events.addEventListener("file", (event) => {
  digest = event.data;
});

events.addEventListener("page", (event) => {
  const page = new DOMParser().parseFromString(event.data, "text/html");
  const main = page.querySelector("main");
  document.title = page.title;
  if (!main) return;
  swap(() => {
    for (const ta of document.querySelectorAll("main .cell > textarea")) {
      if (keeps(ta)) place(ta, main);
    }
    document.querySelector("main").replaceWith(main);
  });
  if (selected !== null) select(cellAt(selected));
  const cell = added === null ? null : cellAt(added);
  if (cell) {
    added = null;
    cell.querySelector(":scope > pre.code")?.focus();
  }
});

events.addEventListener("cell", (event) => {
  const template = document.createElement("template");
  template.innerHTML = event.data;
  const cell = template.content.firstElementChild;
  const old = cell && cellAt(cell.dataset.cell);
  if (!old) return;
  const ta = old.querySelector(":scope > textarea");
  swap(() => {
    old.replaceWith(cell);
    if (ta && keeps(ta)) place(ta, document.querySelector("main"));
  });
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
