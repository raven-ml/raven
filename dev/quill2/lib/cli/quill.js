// The live page. The server renders every cell; this script swaps in what the
// server streams, gives each code cell its actions and the keyboard, edits a
// cell's code in a textarea, and sends edits, runs, inputs' values and Stop.
//
// The keyboard has two modes. In command mode the focus is on a cell's
// element, and letters act on the cell. In edit mode it is on the cell's
// textarea. Only the selected cell is a tab stop.

"use strict";

// The page loads this script with the token in its URL: only the page can
// read it, and every POST carries it.
const token = new URL(document.currentScript.src).searchParams.get("t");
document.documentElement.classList.add("live");

// Requests go one at a time, in order, so that a write the page sent reaches
// the server before the change that follows it. A change names its cell by an
// index, and the bytes the index counts in by their digest. Both are found
// when its turn comes: the index in the page shown, carried through the
// writes the page made since, which each answer with the digest of the bytes
// they wrote. A change the file moved past is refused. No request goes before
// the first page gives the digest of the bytes it shows.

// The writes, by the digest each was sent against: [to], the digest it
// answered, and how it moved the cells, by [by] from the cell [at] on.
const writes = new Map();
let last = null; // The digest the last write answered.
let queue = Promise.resolve();
let pageShown = null;
const firstPage = new Promise((resolve) => {
  pageShown = resolve;
});

// [failure why] is a request that failed for [why], as [send] gives it.
function failure(why) {
  return { ok: false, status: 0, text: async () => why };
}

// [where target] gives, when called, the index of the cell [target] names, and
// the digest of the bytes the index counts in; null once a write deleted the
// cell. [target] is an element, which once no longer shown keeps its index as
// it was, an [{ index, digest }], or null for the top of the notebook.
function where(target) {
  const indexOf = (element) => {
    if (!element) return 0;
    return Number(cellOf(element)?.dataset.cell ?? element.index);
  };
  const fixed = target?.digest ? target : { index: indexOf(target), digest: shownDigest };
  return () => {
    const now = target?.isConnected ? { index: indexOf(target), digest: shownDigest } : fixed;
    let { index, digest } = now;
    const seen = new Set();
    while (digest !== last && writes.has(digest) && !seen.has(digest)) {
      seen.add(digest);
      const write = writes.get(digest);
      if (write.by < 0 && index === write.at) return null;
      if (index > write.at || (index === write.at && write.by > 0)) index += write.by;
      digest = write.to;
    }
    return { index, digest };
  };
}

// [send path body target moves] posts [body] to [path] once the requests
// before it are answered. With [target], [path] and [body] may be functions of
// the cell [where] gives then, and [moves] of its index is how the change
// moves the cells. A change the file moved past forgets the deleted cell.
function send(path, body = "", target, moves) {
  const find = target !== undefined ? where(target) : null;
  queue = queue.then(async () => {
    await firstPage;
    const cell = find ? find() : {};
    if (!cell) return failure("the cell is gone.");
    const value = (f) => (typeof f === "function" ? f(cell) : f);
    const init = { method: "POST", headers: { "X-Quill-Token": token }, body: value(body) };
    let response;
    try {
      response = await fetch(value(path), init);
    } catch {
      return failure("quill is not answering.");
    }
    if (response.status === 409) forget();
    const to = response.ok ? response.headers.get("X-Quill-Digest") : null;
    if (to) {
      writes.set(cell.digest, { to, at: 0, by: 0, ...moves?.(cell.index) });
      last = to;
    }
    response.cell = cell;
    return response;
  });
  return queue;
}

// [make tag props attrs children] is a new element.
function make(tag, props = {}, attrs = {}, children = []) {
  const e = Object.assign(document.createElement(tag), props);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...children);
  return e;
}

// The bar's icons, drawn in the text's colour; a narrow bar shows only them.
const icons = {
  stop: '<rect x="4" y="4" width="8" height="8" fill="currentColor"/>',
  all: '<path d="M2 3v10l6-5zM8 3v10l6-5z" fill="currentColor"/>',
  fresh: '<path d="M13 8a5 5 0 1 1-1.6-3.7M13.5 2v3h-3"/>',
};

function button(label, onclick, name, icon) {
  const svg = icon ? `<svg viewBox="0 0 16 16" aria-hidden="true">${icons[icon]}</svg>` : "";
  const attrs = name ? { "aria-label": name } : {};
  const b = make("button", { type: "button", innerHTML: `${svg}<span></span>` }, attrs);
  b.lastChild.textContent = label;
  b.addEventListener("click", onclick);
  return b;
}

// The status bar: the session's state, which links to the cell it names, a
// notice with its actions, Stop while a run is on, and the runs of every cell.

const state = make("a", { className: "state" });
const notice = make("span", { className: "notice" }, { role: "status" });
const announce = make("span", { className: "announce" }, { role: "status" });
const stop = button("Stop", () => send("/stop"), null, "stop");
stop.hidden = true;
const all = button("Run all", () => send("/all"), null, "all");
all.className = "primary";
const bar = make("div", { className: "live-bar" }, { role: "region", "aria-label": "Notebook" }, [
  state,
  notice,
  stop,
  all,
  button("Restart and run all", () => send("/fresh"), null, "fresh"),
  button("?", () => sheet.showModal(), "Keyboard shortcuts"),
  announce,
]);
document.body.prepend(bar);

// A focused cell never sits under the bar.
new ResizeObserver(() => {
  const h = bar.getBoundingClientRect().height;
  document.documentElement.style.setProperty("--bar", `${h + 24}px`);
}).observe(bar);

// [say text actions] shows [text] in the bar, with a button for each pair
// [label, onclick] of [actions]. A focused button it replaces gives the focus
// to the selected cell.
function say(text, actions = []) {
  if (notice.contains(document.activeElement)) cellAt(selected)?.focus();
  notice.replaceChildren(text, ...actions.map(([l, f]) => button(l, f)));
}

const keys = [
  ["Ctrl-Enter, Cmd-Enter", "Run to this cell"],
  ["Shift-Enter", "Run to this cell, then select the next one"],
  ["Alt-Enter", "Run to this cell, then add a cell below"],
  ["Ctrl-Shift-Enter", "Run all, rerunning a stopped cell"],
  ["Up, Down, K, J", "Select the cell above or below"],
  ["Enter", "Edit the selected cell"],
  ["Esc", "Stop editing; Esc then Tab leaves the cell"],
  ["Tab, Shift-Tab", "While editing, indent or outdent the lines"],
  ["A, B", "Add a cell above or below, and edit it"],
  ["D D", "Delete the cell"],
  ["Z", "Restore the deleted cell"],
  ["I I", "Stop the run"],
  ["?", "Show these keys"],
];
const rows = keys.map(([k, what]) => {
  const cells = [make("th", { textContent: k }), make("td", { textContent: what })];
  return make("tr", {}, {}, cells);
});
const sheet = make("dialog", { className: "sheet" }, { "aria-label": "Keyboard shortcuts" }, [
  make("p", { textContent: "Letters act on the selected cell, outside its code." }),
  make("table", {}, {}, rows),
  button("Close", () => sheet.close()),
]);
document.body.append(sheet);

// Cells. The selected cell is kept by its index, which outlives its element.

let selected = null;

const main = () => document.querySelector("main");
const cells = () => [...document.querySelectorAll("main .cell[data-cell]")];
const cellAt = (i) => document.querySelector(`main .cell[data-cell="${i}"]`);
const number = (cell) => Number(cell.dataset.cell) + 1;
const cellOf = (e) => e?.closest?.("main .cell[data-cell]");
const textarea = (cell) => cell?.querySelector(":scope > textarea");

// [rove cell] makes the selected cell, or the first when none is, the one tab
// stop among the cells, with its buttons and inputs after it.
function rove(cell) {
  const i = cell.dataset.cell;
  const on = selected === null ? i === "0" : i === selected;
  cell.tabIndex = on ? 0 : -1;
  cell.classList.toggle("selected", i === selected);
  for (const e of cell.querySelectorAll("button, input, select, a, .outputs pre")) e.tabIndex = on ? 0 : -1;
}

function select(cell, focus = true) {
  selected = cell ? cell.dataset.cell : null;
  for (const c of cells()) rove(c);
  if (cell && focus) cell.focus();
}

// [decorate cell] links the locations in a cell's errors, and makes it a tab
// stop when selected. The server gives the cell its actions.
function decorate(cell) {
  for (const samp of cell.querySelectorAll(".outputs pre.error samp")) locate(samp);
  rove(cell);
}

// [locate samp] makes each location in an error that names a cell's line,
// "(cell 4, line 2)", a link that edits the cell at that line.
function locate(samp) {
  for (const node of [...samp.childNodes]) {
    if (node.nodeType !== Node.TEXT_NODE) continue;
    const text = node.textContent;
    const parts = [];
    let from = 0;
    for (const m of text.matchAll(/\(cell (\d+), lines? (\d+)(?:-\d+)?\)/g)) {
      const a = make("a", { href: "#", textContent: m[0] });
      Object.assign(a.dataset, { cell: String(m[1] - 1), line: m[2] });
      parts.push(text.slice(from, m.index), a);
      from = m.index + m[0].length;
    }
    if (parts.length > 0) node.replaceWith(...parts, text.slice(from));
  }
}

// Editing. A cell's code becomes a textarea on Enter or a click. A textarea
// knows the source its text is based on, [base]. A changed text is written
// when it loses the focus, on Esc, and by a run of its cell; the server then
// sends the cell back highlighted.

const codeOf = (pre) => pre.querySelector("code").textContent;

// A source's lines end with a newline; a textarea shows them without the last.
const shown = (source) => (source.endsWith("\n") ? source.slice(0, -1) : source);
const sourceOf = (ta) => (ta.value === "" ? "" : ta.value + "\n");
const changed = (ta) => ta.value !== shown(ta.base);
const fit = (ta) => (ta.rows = Math.max(1, ta.value.split("\n").length));

// [edit cell line] edits the cell's code, with the line [line], from 1,
// selected when given.
function edit(cell, line) {
  const pre = cell?.querySelector(":scope > pre.code");
  let ta = textarea(cell);
  if (pre) {
    const props = { spellcheck: false, placeholder: "Empty cell: press Enter to edit" };
    ta = make("textarea", props, { "aria-label": `Code of cell ${number(cell)}` });
    Object.assign(ta, { pre, index: Number(cell.dataset.cell), base: codeOf(pre) });
    ta.value = shown(ta.base);
    fit(ta);
    pre.replaceWith(ta);
  }
  if (!ta) return;
  ta.focus();
  if (!line) return;
  const lines = ta.value.split("\n");
  const start = lines.slice(0, line - 1).join("\n").length + (line > 1 ? 1 : 0);
  ta.setSelectionRange(start, start + (lines[line - 1] ?? "").length);
}

const refusedText = "The file changed since the page showed it. Your text is kept, unwritten.";

// [flag ta] shows the textarea's state in its cell: "Edited" in place of the
// cell's mark while its text differs from the file, and why a write failed,
// with the choice a refused one left.
function flag(ta) {
  const cell = ta.closest(".cell");
  const state = cell?.querySelector(":scope > .outputs > .state");
  if (state && !state.querySelector(".edit")) {
    state.prepend(make("strong", { className: "edit", textContent: "Edited" }));
  }
  state?.classList.toggle("edited", changed(ta));
  cell?.querySelector(":scope > .note")?.remove();
  const why = ta.refused ? refusedText : ta.failed;
  if (!why) return;
  const actions = (ta.refused ?? []).map(([l, f]) => button(l, f));
  const note = make("div", { className: "note" }, { role: "alert" }, [make("p", { textContent: why })]);
  note.append(...actions);
  ta.after(note);
}

function resolve(ta) {
  ta.refused = ta.failed = null;
  flag(ta);
}

// [write ta run] sends [ta]'s text, and runs to its cell when [run]. Until
// the server answers, the text counts as the file's, and its former base,
// [was], still finds its cell. A write the file refused waits for a choice;
// one that failed otherwise goes again at the next blur or Esc.
async function write(ta, run) {
  if (ta.detached || !cellOf(ta)) return;
  const base = ta.base;
  Object.assign(ta, { was: base, base: sourceOf(ta), pending: true });
  const path = ({ index, digest }) => `/edit?cell=${index}&digest=${digest}${run ? "&run" : ""}`;
  const response = await send(path, ta.base, ta);
  Object.assign(ta, { was: null, pending: false });
  if (response.ok) return resolve(ta);
  ta.base = base;
  if (!ta.isConnected) place(ta, main());
  const why = await response.text();
  if (response.status !== 409) {
    ta.failed = `Cell ${ta.index + 1} was not written: ${why}`;
    flag(ta);
    return;
  }
  const writeMine = () => {
    resolve(ta);
    write(ta, false);
  };
  const useFile = () => {
    resolve(ta);
    ta.replaceWith(ta.pre);
  };
  ta.refused = [
    ["Write mine", writeMine],
    ["Use the file's", useFile],
  ];
  flag(ta);
}

// A textarea that loses the focus is written at once, so that the write goes
// before what the author does next. Its text stays until the server sends
// the cell back. A swap moves textareas, which takes their focus and gives it
// back, and writes nothing.
let swapping = false;

function leave(ta) {
  if (swapping || document.activeElement === ta || !ta.isConnected) return;
  if (ta.pending || ta.refused || ta.detached) return;
  if (changed(ta)) write(ta, false);
  else ta.replaceWith(ta.pre);
}

// [insert ta text] types [text] over the selection, as the browser's undo
// keeps it.
function insert(ta, text) {
  const typed = document.execCommand("insertText", false, text);
  if (!typed) ta.setRangeText(text, ta.selectionStart, ta.selectionEnd, "end");
  fit(ta);
  flag(ta);
}

// [indent ta out] indents the selected lines by two spaces, or outdents them
// when [out]. A caret alone, indenting, types two spaces.
function indent(ta, out) {
  const [v, s, e] = [ta.value, ta.selectionStart, ta.selectionEnd];
  if (s === e && !out) return insert(ta, "  ");
  const a = v.lastIndexOf("\n", s - 1) + 1;
  let b = v.indexOf("\n", e);
  if (b < 0) b = v.length;
  if (e > s && v[e - 1] === "\n") b = e - 1;
  const lines = v.slice(a, b).split("\n");
  const text = lines.map((l) => (out ? l.replace(/^ {1,2}/, "") : "  " + l)).join("\n");
  ta.setSelectionRange(a, b);
  insert(ta, text);
  ta.setSelectionRange(a, a + text.length);
}

// Enter keeps the line's indentation.
function newline(ta) {
  const v = ta.value;
  const start = v.lastIndexOf("\n", ta.selectionStart - 1) + 1;
  insert(ta, "\n" + v.slice(start, ta.selectionStart).match(/^ */)[0]);
}

// [run cell all] runs to [cell], or every cell when [all], once its text is
// written.
function run(cell, all = false) {
  const ta = textarea(cell);
  const unwritten = ta && changed(ta) && !ta.detached;
  if (unwritten && !all) return write(ta, true);
  if (unwritten) write(ta, false);
  if (all) send("/all");
  else send("/run", ({ index }) => String(index), cell);
}

// Adding and deleting. A cell a change wrote is edited or selected once the
// page of the bytes it wrote shows it, which may come before or after its
// answer. A deleted cell is remembered by the change that restores it, until
// another delete, a restore that succeeds, or a change the file moved past.

let added = null;
let undo = null;

// [arrive response at then] waits for [response]'s page, then calls [then] on
// the cell at [at]; [arrive()] checks the page shown.
function arrive(response, at, then) {
  if (response) {
    added = { at: String(at), digest: response.headers.get("X-Quill-Digest"), then };
  }
  if (added?.digest !== shownDigest) return;
  const waiting = added;
  added = null;
  waiting.then(cellAt(waiting.at));
}

function forget() {
  if (!undo) return;
  undo = null;
  say("");
}

async function addAt(cell, above = false) {
  const moves = (index) => ({ at: above ? index : index + 1, by: 1 });
  const path = ({ index, digest }) => `/add?cell=${index}&digest=${digest}${above ? "&above" : ""}`;
  const response = await send(path, "", cell, moves);
  if (!response.ok) return say(`No cell was added: ${await response.text()}`);
  arrive(response, moves(response.cell.index).at, edit);
}

async function remove(cell) {
  const path = ({ index, digest }) => `/delete?cell=${index}&digest=${digest}`;
  const response = await send(path, "", cell, (index) => ({ at: index, by: -1 }));
  const body = await response.text();
  const n = (response.cell?.index ?? Number(cell.dataset.cell)) + 1;
  if (!response.ok) return say(`Cell ${n} was not deleted: ${body}`);
  // The answer is the deleted cell's index, where its text goes back, and the
  // text: "3 12\n…".
  const [, index, at, text] = body.match(/^(\d+) (\d+)\n([\s\S]*)$/);
  const digest = response.headers.get("X-Quill-Digest");
  undo = { index: Number(index), digest, at, text };
  say(`Deleted cell ${n}.`, [["Undo", restore]]);
}

async function restore() {
  const deleted = undo;
  if (!deleted || deleted.sending) return;
  deleted.sending = true;
  const path = ({ index, digest }) => `/insert?cell=${index}&at=${deleted.at}&digest=${digest}`;
  const moves = (index) => ({ at: index, by: 1 });
  const response = await send(path, deleted.text, deleted, moves);
  deleted.sending = false;
  const n = deleted.index + 1;
  if (!response.ok) {
    const again = undo === deleted ? [["Undo", restore]] : [];
    return say(`Cell ${n} was not restored: ${await response.text()}`, again);
  }
  if (undo === deleted) undo = null;
  say(`Restored cell ${response.cell.index + 1}.`);
  arrive(response, response.cell.index, select);
}

// The keyboard.

let pressed = { key: null, at: 0 };

// [twice key] holds when [key] is pressed a second time within a second.
function twice(key) {
  const again = pressed.key === key && Date.now() - pressed.at < 1000;
  pressed = again ? { key: null, at: 0 } : { key, at: Date.now() };
  return again;
}

function move(cell, by) {
  const all = cells();
  const next = all[all.indexOf(cell) + by];
  if (next) select(next);
  return next;
}

// Shift-Enter selects the next cell, or stays on the last; Alt-Enter adds one.
function runKey(event, cell) {
  event.preventDefault();
  say("");
  run(cell);
  if (event.altKey) return addAt(cell);
  if (event.ctrlKey || event.metaKey || !move(cell, 1)) select(cell);
}

function editKey(event, ta) {
  const plain = !(event.ctrlKey || event.metaKey || event.altKey);
  const act = {
    Escape: () => select(cellOf(ta)),
    Tab: () => plain && indent(ta, event.shiftKey),
    Enter: () => plain && !event.shiftKey && newline(ta),
  }[event.key];
  if (act) event.preventDefault();
  act?.();
}

function commandKey(event, cell) {
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  const act = {
    ArrowUp: () => move(cell, -1),
    k: () => move(cell, -1),
    ArrowDown: () => move(cell, 1),
    j: () => move(cell, 1),
    Enter: () => edit(cell),
    a: () => addAt(cell, true),
    b: () => addAt(cell),
    d: () => twice("d") && remove(cell),
    z: () => restore(),
  }[event.key];
  if (!act) return;
  event.preventDefault();
  say("");
  act();
}

// [pageKey event] acts on a key for the whole notebook, and tells whether it
// did. These keys work wherever the focus is, letters outside what takes text.
function pageKey(event) {
  const mod = event.ctrlKey || event.metaKey;
  if (event.key === "Enter" && mod && event.shiftKey) {
    run(cellOf(event.target), true);
    return true;
  }
  const typing = event.target.closest?.("input, select, textarea, dialog");
  if (mod || event.altKey || typing) return false;
  if (event.key === "?") {
    sheet.showModal();
    return true;
  }
  if (event.key !== "i") return false;
  if (twice("i")) send("/stop");
  return true;
}

document.addEventListener("keydown", (event) => {
  keyed = true;
  const cell = cellOf(event.target);
  const ta = event.target.matches?.("main .cell > textarea") ? event.target : null;
  const mod = event.shiftKey || event.ctrlKey || event.metaKey || event.altKey;
  if (pageKey(event)) {
    event.preventDefault();
    say("");
    return;
  }
  if (event.key === "Enter" && cell && mod) return runKey(event, cell);
  if (ta) return editKey(event, ta);
  if (cell && event.target === cell) commandKey(event, cell);
});

// The pointer: a click on code edits it, unless it selects text; elsewhere
// in a cell it selects the cell.

document.addEventListener("click", (event) => {
  const to = event.target.closest("a[data-line]");
  const act = event.target.closest("main :is(.tools button, .add)");
  const of = cellOf(act);
  if (!notice.contains(event.target)) say("");
  if (act?.matches(".run")) return run(of);
  if (act?.matches(".delete")) return remove(of);
  if (act) return addAt(of, !of);
  if (to || event.target === state) event.preventDefault();
  if (to) return edit(cellAt(to.dataset.cell), Number(to.dataset.line));
  if (event.target === state) {
    if (named) select(cellAt(named - 1));
    return;
  }
  const cell = cellOf(event.target);
  if (!cell || event.target.closest("button, input, select, textarea, a, label")) return;
  if (!getSelection().isCollapsed) return;
  if (event.target.closest("pre.code")) return edit(cell);
  select(cell);
});

document.addEventListener("focusin", (event) => {
  const cell = cellOf(event.target);
  if (cell && cell.dataset.cell !== selected) select(cell, false);
});

document.addEventListener("focusout", (event) => {
  if (event.target.matches("main .cell > textarea")) leave(event.target);
});

// [place ta main] puts the textarea [ta] in [main], a page the server sent, in
// place of the code of the cell whose code is the source [ta] is based on, or
// was before a write on its way, or else its text, nearest the cell it was
// in. With no such cell, its cell is gone or changed, and [ta] stays out of
// every cell, so that no write of it lands in another.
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
  Object.assign(ta, { pre: home.pre, index: Number(home.cell.dataset.cell) });
  home.pre.replaceWith(ta);
  flag(ta);
}

// [detach ta main] keeps [ta] in [main] below the cell it was in, in a box of
// its own, which writes it as a new cell or discards it.
function detach(ta, main) {
  let box = ta.closest(".detached");
  if (!box) {
    ta.detached = true;
    const keep = async () => {
      const path = ({ index, digest }) => `/add?cell=${index}&digest=${digest}`;
      const moves = (index) => ({ at: index + 1, by: 1 });
      const response = await send(path, sourceOf(ta), ta, moves);
      if (response.ok) box.remove();
      else say(`Your text was not written: ${await response.text()}`);
    };
    const why = `Cell ${ta.index + 1} changed in the file. Your text is kept here, unwritten.`;
    box = make("div", { className: "cell detached" }, {}, [
      make("p", { textContent: why }, { role: "alert" }),
      ta,
      button("Write as a new cell", keep),
      button("Discard", () => box.remove()),
    ]);
  }
  const after = main.querySelector(`.cell[data-cell="${ta.index}"]`);
  if (after) after.after(box);
  else main.append(box);
}

// [keeps ta] holds when [ta] goes on into a page the server sends.
const keeps = (ta) => document.activeElement === ta || changed(ta) || ta.detached || ta.refused;

// [swap replace same] runs [replace], which swaps elements, and gives the focus
// back to the element that had it, or else to the cell now at its cell's
// index, or, when [same] says it is the same cell, to its element of the same
// name.
function swap(replace, same = false) {
  const had = document.activeElement;
  const ta = had instanceof HTMLTextAreaElement && had;
  const at = ta && [ta.selectionStart, ta.selectionEnd, ta.scrollTop];
  const index = cellOf(had)?.dataset.cell;
  const name = had?.getAttribute?.("aria-label");
  swapping = true;
  try {
    replace();
  } finally {
    swapping = false;
  }
  if (had?.isConnected && had !== document.body) {
    had.focus({ preventScroll: true });
    if (ta) [ta.selectionStart, ta.selectionEnd, ta.scrollTop] = at;
    return;
  }
  const cell = index !== undefined && (cellAt(index) ?? cellAt(index - 1));
  if (!cell) return;
  const named = [...cell.querySelectorAll("[aria-label]")];
  const again = same && named.find((e) => e.getAttribute("aria-label") === name);
  (again || cell).focus({ preventScroll: true });
}

// Inputs. A control sends its value when it is set: a slider once it settles,
// when it is let go or 300 ms after its last key, at its step's precision, or
// to 4 significant digits without a step. A control the author holds or has
// focused is never replaced: what the server sends for its cell waits until
// it is let go.

let held = null;
let settling = 0;
let keyed = false; // Whether a key, not the pointer, moved the slider last.
const keyWait = 300; // How long, in ms, a slider waits after its last key.
const waiting = new Map(); // The cell events that wait for [held].
const inputOf = (e) => e.target.closest?.("main [data-input]");

function tidy(t) {
  if (t.type === "checkbox") return String(t.checked);
  if (t.type !== "range") return t.value;
  const v = Number(t.value);
  if (t.step && t.step !== "any") return v.toFixed((t.step.split(".")[1] ?? "").length);
  return String(Number(v.toPrecision(4)));
}

function shows(t) {
  const output = t.closest("[data-input]")?.querySelector("output");
  if (output) output.textContent = tidy(t);
  if (t.type === "range") t.setAttribute("aria-valuetext", tidy(t));
}

function setInput(t) {
  const label = t.closest("[data-input]").dataset.input;
  send("/input?label=" + encodeURIComponent(label), tidy(t));
}

document.addEventListener("input", (event) => {
  const t = event.target;
  if (t.matches("main .cell > textarea")) {
    fit(t);
    flag(t);
    return;
  }
  if (inputOf(event)) shows(t);
});

document.addEventListener("change", (event) => {
  if (!inputOf(event)) return;
  const t = event.target;
  if (t.type !== "range") {
    setInput(t);
    return;
  }
  clearTimeout(settling);
  settling = setTimeout(() => setInput(t), keyed ? keyWait : 0);
});

document.addEventListener("pointerdown", (event) => {
  keyed = false;
  if (inputOf(event)) held = event.target;
});

function release() {
  held = null;
  for (const data of waiting.values()) swapCell(data);
  waiting.clear();
}

document.addEventListener("pointerup", release);
document.addEventListener("pointercancel", release);

document.addEventListener("click", (event) => {
  const reset = event.target.closest("main [data-input] .reset");
  const t = reset?.closest("[data-input]").querySelector("input, select");
  if (!t) return;
  if (t.type === "checkbox") t.checked = reset.dataset.default === "true";
  else t.value = reset.dataset.default;
  shows(t);
  setInput(t);
});

// [keepInputs old cell] moves into [cell] the control of [old] that has the
// focus, in place of its new one. A cell that runs again shows its controls
// only once it reads them: until then it keeps [old]'s.
function keepInputs(old, cell) {
  const boxes = [...old.querySelectorAll(":scope > .outputs > [data-input]")];
  const outputs = cell?.querySelector(":scope > .outputs");
  if (!outputs) return;
  if (cell.dataset.mark === "running" && !outputs.querySelector("[data-input]")) {
    outputs.querySelector(":scope > .state").after(...boxes);
    return;
  }
  const box = boxes.find((b) => b.contains(document.activeElement));
  if (box) outputs.querySelector(`[data-input="${CSS.escape(box.dataset.input)}"]`)?.replaceWith(box);
}

// The timers: of the run, in the bar, and of each running cell.

let busy = false;
let started = 0;
let status = "";
let named = null; // The cell the status names, from 1.
const since = new Map(); // When each running cell started, by index.
const title = document.title;
const seconds = (from) => `${Math.round((Date.now() - from) / 1000)} s`;

function tick() {
  state.textContent = busy ? `${status.replace(/\.$/, "")} · ${seconds(started)}` : status;
  const running = [...document.querySelectorAll('main .cell[data-mark="running"]')];
  for (const i of since.keys()) if (!running.some((c) => c.dataset.cell === i)) since.delete(i);
  for (const cell of running) {
    if (!since.has(cell.dataset.cell)) since.set(cell.dataset.cell, Date.now());
    const label = cell.querySelector(":scope > .outputs > .state > strong:not(.edit)");
    if (label) label.textContent = `Running · ${seconds(since.get(cell.dataset.cell))}`;
  }
}

setInterval(() => {
  if (busy) tick();
}, 1000);

// What the server streams.

const events = new EventSource("/events?t=" + encodeURIComponent(token));
let next = null; // The digest of the page the stream sends next.
let shownDigest = null; // Of the page shown.

events.addEventListener("file", (event) => {
  next = event.data;
});

events.addEventListener("page", (event) => {
  const fresh = new DOMParser().parseFromString(event.data, "text/html").querySelector("main");
  if (!fresh) return;
  shownDigest = next;
  pageShown();
  swap(() => {
    for (const ta of document.querySelectorAll("main .cell > textarea")) if (keeps(ta)) place(ta, fresh);
    const old = cellOf(document.activeElement);
    if (old) keepInputs(old, fresh.querySelector(`.cell[data-cell="${old.dataset.cell}"]`));
    main().replaceWith(fresh);
    for (const c of cells()) decorate(c);
  });
  // A selected cell past the last gives its selection to the last.
  select(selected === null ? null : (cellAt(selected) ?? cells().at(-1)), false);
  arrive();
  tick();
});

function swapCell(data) {
  const template = make("template", { innerHTML: data });
  const cell = template.content.firstElementChild;
  const old = cell && cellAt(cell.dataset.cell);
  if (!old) return;
  if (held && old.contains(held)) return waiting.set(cell.dataset.cell, data);
  const ta = textarea(old);
  const tail = [...old.querySelectorAll(".outputs > pre.output")].pop();
  const follow = !tail || tail.scrollTop + tail.clientHeight >= tail.scrollHeight - 2;
  swap(() => {
    keepInputs(old, cell);
    old.replaceWith(cell);
    if (ta && keeps(ta)) place(ta, main());
    decorate(cell);
  }, true);
  // A streaming cell's output follows its tail, unless the author scrolled up,
  // and a selected cell below it holding the focus stays in view.
  const now = [...cell.querySelectorAll(".outputs > pre.output")].pop();
  if (now && follow && cell.dataset.mark === "running") now.scrollTop = now.scrollHeight;
  const chosen = cellAt(selected);
  const above = Number(cell.dataset.cell) < Number(selected);
  if (above && chosen?.contains(document.activeElement)) chosen.scrollIntoView({ block: "nearest" });
  tick();
}

events.addEventListener("cell", (event) => swapCell(event.data));

events.addEventListener("status", (event) => {
  const [s, ...text] = event.data.split("\n");
  const was = busy;
  busy = s === "busy";
  status = text.join(" ");
  named = Number(status.match(/cell (\d+)/i)?.[1]) || null;
  // The state is a link only when it names a cell.
  state.toggleAttribute("href", Boolean(named));
  if (busy && !was) started = Date.now();
  if (was && !busy) {
    const took = ((Date.now() - started) / 1000).toFixed(1);
    announce.textContent = status.startsWith("Ran") ? status.replace(/\.$/, ` in ${took} s.`) : status;
  }
  stop.hidden = !busy;
  const failed = !busy && /failed|died/.test(status);
  document.title = (busy ? "Running · " : failed ? "Failed · " : "") + title;
  tick();
});

events.addEventListener("error", () => {
  status = "Lost quill; reconnecting.";
  busy = false;
  stop.hidden = true;
  tick();
});

for (const c of cells()) decorate(c);
