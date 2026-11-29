// The live page. The server renders every cell; this script swaps in what the
// server streams, gives each code cell its actions and the keyboard, edits a
// cell's code in a textarea, and sends edits, runs, inputs' values and Stop.
// The server sends it after the static page's script, page.js.
//
// The keyboard has two modes. In command mode the focus is on a cell's
// element, and letters act on the cell. In edit mode it is on the cell's
// textarea. Command mode visits cells and blocks of text, the Markdown between
// two cells, in file order; only the selected one is a tab stop. A block of
// text edits in place.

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
// answered, how it moved the cells, by [by] from the cell [at] on, and how it
// moved the blocks of text, [prose], likewise.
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

// [indexOf element] is the index of the cell, or of the block of text, that
// holds [element], or else the index it kept.
function indexOf(element) {
  if (!element) return 0;
  return Number(cellOf(element)?.dataset.cell ?? blockOf(element)?.dataset.prose ?? element.index);
}

// [where target prose] gives, when called, the index of the cell [target]
// names, or of the block of text when [prose], and the digest of the bytes the
// index counts in; null once a write deleted it. [target] is an element, which
// once no longer shown keeps its index as it was, an [{ index, digest }], or
// null for the top of the notebook. A target with [position] names a place
// between cells, which outlives the cell below it and stays above a cell
// added there.
function where(target, prose = false) {
  const fixed = target?.digest ? target : { index: indexOf(target), digest: shownDigest };
  return () => {
    // An index taken before the stream's first page counts in its bytes, which
    // the HTML the page loaded showed.
    fixed.digest ??= shownDigest;
    const now = target?.isConnected ? { index: indexOf(target), digest: shownDigest } : fixed;
    let { index, digest } = now;
    const seen = new Set();
    while (digest !== last && writes.has(digest) && !seen.has(digest)) {
      seen.add(digest);
      const write = writes.get(digest);
      const { at, by } = prose ? write.prose : write;
      // A deleted cell joins the texts above and below it into one.
      const gone = index === at || (prose && index === at + 1);
      if (by < 0 && gone && !target?.position) return null;
      if (index > at || (index === at && by > 0 && !target?.position)) index += by;
      digest = write.to;
    }
    return { index, digest };
  };
}

// [adds at block] moves the cells from [at] and the blocks from [block] down.
const adds = (at, block) => ({ at, by: 1, prose: { at: block, by: 1 } });

// [send path body target moves prose] posts [body] to [path] once the requests
// before it are answered. With [target], [path] and [body] may be functions of
// what [where target prose] gives then, and [moves] of its index is how the
// change moves the cells and blocks. A change the file moved past, or one
// other than a delete or a restore, forgets the deleted cells.
function send(path, body = "", target, moves, prose = false) {
  const find = target !== undefined ? where(target, prose) : null;
  queue = queue.then(async () => {
    await firstPage;
    const cell = find ? find() : {};
    if (!cell) return failure("the cell is gone.");
    const value = (f) => (typeof f === "function" ? f(cell) : f);
    const init = { method: "POST", headers: { "X-Quill-Token": token }, body: value(body) };
    const url = value(path);
    let response;
    try {
      response = await fetch(url, init);
    } catch {
      return failure("quill is not answering.");
    }
    if (response.status === 409) forget();
    const to = response.ok ? response.headers.get("X-Quill-Digest") : null;
    if (to) {
      writes.set(cell.digest, { to, at: 0, by: 0, prose: { at: 0, by: 0 }, ...moves?.(cell.index) });
      last = to;
    }
    if (to && !/^\/(delete|insert)\?/.test(url)) forget();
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
// [label, onclick] of [actions], or, with no text, the last delete's Undo
// while there is one: a phone has no Z. A focused button it replaces gives the
// focus to the selected cell.
function say(text, actions = []) {
  if (notice.contains(document.activeElement)) itemAt(selected)?.focus();
  if (text === "" && undos.length > 0) {
    text = `Deleted cell ${undos.at(-1).index + 1}.`;
    actions = [
      ["Undo", restore],
      ["Dismiss", forget],
    ];
  }
  notice.replaceChildren(text, ...actions.map(([l, f]) => button(l, f)));
}

const keys = [
  ["Ctrl-Enter, Cmd-Enter", "Run to this cell"],
  ["Shift-Enter", "Run to this cell, then select the next one"],
  ["Alt-Enter", "Run to this cell, then add a cell below"],
  ["Ctrl-Shift-Enter", "Run all, rerunning a stopped cell"],
  ["Up, Down, K, J", "Select the cell or text above or below"],
  ["Enter", "Edit the selected cell or text"],
  ["Esc", "Stop editing; Esc then Tab leaves the cell"],
  ["Tab, Shift-Tab", "While editing code, indent or outdent the lines"],
  ["Ctrl-/, Cmd-/", "While editing code, comment or uncomment the lines"],
  ["A, B", "Add a cell above or below, and edit it"],
  ["T", "Edit the text below the cell, or the selected text, on a new paragraph"],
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

// Cells and blocks of text. The selected one is kept by its key, its kind and
// index, which outlive its element.

let selected = null;

const main = () => document.querySelector("main");
const cells = () => [...document.querySelectorAll("main .cell[data-cell]")];
const cellAt = (i) => document.querySelector(`main .cell[data-cell="${i}"]`);
const number = (cell) => Number(cell.dataset.cell) + 1;
const cellOf = (e) => e?.closest?.("main .cell[data-cell]");
const textarea = (cell) => cell?.querySelector(":scope > .editor > textarea");
const blockOf = (e) => e?.closest?.("main .prose");
const blockAt = (k) => document.querySelector(`main .prose[data-prose="${k}"]`);
const markdownOf = (block) => block.querySelector(":scope > template").content.textContent;
const items = () => [...document.querySelectorAll("main :is(.cell[data-cell], .prose:not([hidden]))")];
const keyOf = (e) => (e.matches(".cell") ? `cell ${e.dataset.cell}` : `prose ${e.dataset.prose}`);
const itemAt = (key) => items().find((e) => keyOf(e) === key);
const itemOf = (e) => cellOf(e) ?? blockOf(e);

// [rove item first] makes [item] the one tab stop among the cells and blocks
// when it is selected, or when none is and it is the [first], with a cell's
// buttons and inputs after it.
function rove(item, first) {
  const on = selected === null ? first : keyOf(item) === selected;
  item.tabIndex = on ? 0 : -1;
  item.classList.toggle("selected", keyOf(item) === selected);
  if (!item.matches(".cell")) return;
  for (const e of item.querySelectorAll("button, input, select, a, .outputs :is(pre, .frame)[tabindex]")) e.tabIndex = on ? 0 : -1;
}

function roveAll() {
  const all = items();
  for (const e of all) rove(e, e === all[0]);
}

function select(item, focus = true) {
  selected = item ? keyOf(item) : null;
  roveAll();
  if (item && focus) item.focus();
}

// [decorate cell] links the locations in a cell's errors. The server gives the
// cell its actions.
function decorate(cell) {
  for (const samp of cell.querySelectorAll(".outputs pre.error samp")) locate(samp);
}

// A link to another site opens in a new tab, which keeps the live page.
function decorateAll() {
  for (const c of cells()) decorate(c);
  for (const a of document.querySelectorAll("main a[href]")) {
    const away = /^https?:$/.test(a.protocol) && a.origin !== location.origin;
    if (away) Object.assign(a, { target: "_blank", rel: "noopener" });
  }
  roveAll();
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

// Editing. A cell's code becomes a textarea on Enter or a click, over a copy
// of the code that shows its text highlighted. A textarea knows the source its
// text is based on, [base]. A changed text is written when it loses the
// focus, on Esc, and by a run of its cell.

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
    const shade = make("pre", { className: "code" }, { "aria-hidden": "true" }, [make("code")]);
    shade.firstChild.innerHTML = pre.firstChild.innerHTML;
    const box = make("div", { className: "editor" }, {}, [shade, ta]);
    Object.assign(ta, { pre, box, shade, autos: [], index: Number(cell.dataset.cell), base: codeOf(pre) });
    ta.value = shown(ta.base);
    fit(ta);
    pre.replaceWith(box);
  }
  if (!ta) return;
  ta.focus();
  if (line) pick(ta, line);
}

// [pick ta line] selects the line [line] of [ta], from 1.
function pick(ta, line) {
  const lines = ta.value.split("\n");
  const start = lines.slice(0, line - 1).join("\n").length + (line > 1 ? 1 : 0);
  ta.setSelectionRange(start, start + (lines[line - 1] ?? "").length);
}

// [chars text bytes] is how many characters of [text] its first [bytes] bytes
// of UTF-8 hold: the server counts bytes, a textarea characters.
function chars(text, bytes) {
  const head = new TextEncoder().encode(text).slice(0, bytes);
  return new TextDecoder().decode(head).length;
}

// [editError cell line] edits [cell] with the characters its error names
// selected, while its code is the code that ran, or else its line [line].
function editError(cell, line) {
  edit(cell, line);
  const ta = textarea(cell);
  const span = ta?.pre.dataset.error?.split("-");
  if (!span || changed(ta)) return;
  ta.setSelectionRange(chars(ta.value, Number(span[0])), chars(ta.value, Number(span[1])));
}

const refusedText = "The file changed since the page showed it. Your text is kept, unwritten.";

// [point code i] is the text node of [code] that holds its character [i], and
// the offset of [i] in it.
function point(code, i) {
  const walk = document.createTreeWalker(code, NodeFilter.SHOW_TEXT);
  let node = walk.nextNode();
  while (node && i > node.length) {
    i -= node.length;
    node = walk.nextNode();
  }
  return node ? [node, i] : [code, code.childNodes.length];
}

// [piece code from to] is a copy of what [code] shows from its character
// [from] to [to], highlighting included.
function piece(code, from, to) {
  const range = document.createRange();
  range.setStart(...point(code, from));
  range.setEnd(...point(code, to));
  return range.cloneContents();
}

// [splice code text] shows [text] in [code], keeping what [code] shows of the
// text [text] starts and ends with: only the span that changed is plain.
function splice(code, text) {
  const old = code.textContent;
  const most = Math.min(old.length, text.length);
  let head = 0;
  while (head < most && old[head] === text[head]) head++;
  let tail = 0;
  while (tail < most - head && old[old.length - 1 - tail] === text[text.length - 1 - tail]) tail++;
  const before = piece(code, 0, head);
  const after = piece(code, old.length - tail, old.length);
  code.replaceChildren(before, text.slice(head, text.length - tail), after);
}

// [paint ta] shows [ta]'s text in the copy under it: at once, the span that
// changed plain, then as the server highlights it, if the text is the same
// then. One request goes at a time, and the text that changed while it went
// goes next.
async function paint(ta) {
  const code = ta.shade.firstChild;
  splice(code, sourceOf(ta));
  if (ta.asking) return;
  ta.asking = true;
  let text = null;
  let html = null;
  while (html !== undefined && text !== sourceOf(ta)) {
    text = sourceOf(ta);
    html = await highlight(ta, text);
  }
  ta.asking = false;
  if (html !== undefined && sourceOf(ta) === text) code.innerHTML = html;
}

// [highlight ta text] is [text] as the server highlights it, or undefined.
// The error stays underlined while the code up to its end is the code that
// ran.
async function highlight(ta, text) {
  const ran = codeOf(ta.pre);
  const error = ta.pre.dataset.error;
  const end = chars(ran, Number(error?.split("-")[1]));
  const query = error && text.startsWith(ran.slice(0, end)) ? `?error=${error}` : "";
  const init = { method: "POST", headers: { "X-Quill-Token": token }, body: text };
  const response = await fetch("/highlight" + query, init).catch(() => null);
  if (!response?.ok) return undefined;
  return response.text();
}

// [note ta why actions] shows below [ta] why its text was not written, with a
// button for each pair [label, onclick] of [actions], or no note without
// [why].
function note(ta, why, actions = []) {
  const at = ta.box ?? ta;
  if (at.nextElementSibling?.matches(".note")) at.nextElementSibling.remove();
  if (!why) return;
  const children = [make("p", { textContent: why }), ...actions.map(([l, f]) => button(l, f))];
  at.after(make("div", { className: "note" }, { role: "alert" }, children));
}

// [flag ta] shows the textarea's state: "Edited" in place of its cell's
// reason while its text differs from the file, in the cell's description too,
// and why a write failed, with the choice a refused one left.
function flag(ta) {
  const cell = cellOf(ta);
  const state = cell?.querySelector(":scope > .outputs > .state");
  const id = `edit-${cell?.dataset.cell}`;
  if (state && !state.querySelector(".edit")) {
    state.prepend(make("span", { className: "why edit", id, textContent: "Edited" }));
  }
  if (state) {
    state.classList.toggle("edited", changed(ta));
    const ids = (cell.getAttribute("aria-describedby") ?? "").replace(/edit-\d+ ?/, "");
    cell.setAttribute("aria-describedby", (changed(ta) ? `${id} ` : "") + ids);
    // The cell below shows the reason it hid as this cell's while this one's
    // edit replaces it.
    const next = `.cell[data-cell="${number(cell)}"] > .outputs > .state > .why.hidden`;
    cell.parentElement.querySelector(next)?.classList.toggle("exposed", changed(ta));
  }
  note(ta, ta.refused ? refusedText : ta.failed, ta.refused ?? []);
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
    ta.box.replaceWith(ta.pre);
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
  if (blockOf(ta)) return changed(ta) ? writeText(ta) : closeText(ta);
  finish(ta);
  if (changed(ta)) write(ta, false);
  else ta.box.replaceWith(ta.pre);
}

// [insert ta text] types [text] over the selection, as the browser's undo
// keeps it when [ta] has the focus.
function insert(ta, text) {
  const typed = document.activeElement === ta && document.execCommand("insertText", false, text);
  if (!typed) ta.setRangeText(text, ta.selectionStart, ta.selectionEnd, "end");
  fit(ta);
  flag(ta);
}

// [lines ta f] replaces the lines the selection touches by [f] of them, and
// selects them.
function lines(ta, f) {
  const [v, s, e] = [ta.value, ta.selectionStart, ta.selectionEnd];
  const a = v.lastIndexOf("\n", s - 1) + 1;
  let b = v.indexOf("\n", e);
  if (b < 0) b = v.length;
  if (e > s && v[e - 1] === "\n") b = e - 1;
  const text = f(v.slice(a, b).split("\n")).join("\n");
  ta.setSelectionRange(a, b);
  insert(ta, text);
  ta.setSelectionRange(a, a + text.length);
}

// [indent ta out] indents the selected lines by two spaces, or outdents them
// when [out]. A caret alone, indenting, types two spaces.
function indent(ta, out) {
  if (ta.selectionStart === ta.selectionEnd && !out) return insert(ta, "  ");
  lines(ta, (ls) => ls.map((l) => (out ? l.replace(/^ {1,2}/, "") : "  " + l)));
}

// [comment ta] wraps the selected lines, after their indentation, in one
// comment, or, when they are one comment, unwraps it.
function comment(ta) {
  lines(ta, (ls) => {
    const [, lead, body, trail] = ls.join("\n").match(/^(\s*)([\s\S]*?)(\s*)$/);
    if (body === "") return ls;
    const close = [...lex(body)].find((k) => k.t === "*)" && k.depth === 0);
    const one = body.startsWith("(*") && close?.at === body.length - 2;
    const inner = body.slice(2, -2).replace(/^ /, "").replace(/ $/, "");
    return (lead + (one ? inner : `(* ${body} *)`) + trail).split("\n");
  });
}

// Indentation is two spaces a level. A line that ends with a word or bracket
// of [opens] opens a level. A line that starts with a closer of [pairs] goes
// to the indentation of its opener's line; a case, "|", to its match's
// column, or one level in from a match that does not start its line; [else]
// to its [if]'s column, or its [then]'s when that starts its line; and [with]
// to its [try]'s or [match]'s column. A "|" that starts a longer operator, as
// "|>" does, is no case.
const opens = /(=|->|[([{]|\[\||\b(begin|struct|sig|object|do|then|else|try|match|function|with))\s*$/;
const pairs = {
  ")": ["("],
  "]": ["["],
  "|]": ["[|"],
  "}": ["{"],
  end: ["begin", "struct", "sig", "object"],
  done: ["do"],
  in: ["let"],
  else: ["if"],
  with: ["try", "match"],
  "|": ["match", "function", "try"],
};
const words = /\b(?:begin|struct|sig|object|end|do|done|let|in|match|function|try|if|then|else|with)\b/;

// What OCaml reads as one token that holds no bracket or keyword: a string, a
// quoted string such as {id|…|id}, or a character, such as '"' or '\''.
const string = String.raw`"(?:\\[\s\S]|[^"\\])*"`;
const quoted = String.raw`\{([a-z_]*)\|[\s\S]*?\|\1\}`;
const character = String.raw`'(?:\\(?:[\\'"ntbr ]|\d{3}|x[0-9a-fA-F]{2}|o[0-3][0-7]{2})|[^\\'\n])'`;
const brackets = String.raw`\(\*|\*\)|\[\||\|\]|[()[\]{}]`;
const lexeme = new RegExp(`${string}|${quoted}|${character}|${brackets}|${words.source}`, "g");

// [lex code] is each bracket, keyword, and comment opener and closer of
// [code], as [{ t, at, depth }], [depth] being how many comments hold it. It
// skips literals, in comments too, as OCaml reads them.
function* lex(code) {
  let depth = 0;
  for (const m of code.matchAll(lexeme)) {
    const t = m[0];
    if (t.length > 1 && `"'{`.includes(t[0])) continue;
    if (t === "(*") depth++;
    if (t === "*)" && depth > 0) depth--;
    yield { t, at: m.index, depth };
  }
}

// [column before closer] is the column a line that starts with [closer] takes
// after the code [before], or null when [closer] has no opener there.
function column(before, closer) {
  const stack = [];
  let previous = null;
  for (const { t, at: index, depth } of lex(before)) {
    if (depth > 0 || t === "(*" || t === "*)") continue;
    // A [then] belongs to the nearest [if]. A [with] closes nothing: a match's
    // cases follow it.
    if (t === "then") {
      const open = stack.findLast((o) => o.t === "if");
      if (open) open.then = index;
    }
    if (t === "then" || t === "with") continue;
    // An [if] after an [else] on its line takes the [else]'s place, so that
    // the [else]s of a chain align.
    const chained = t === "if" && previous?.t === "else" && !before.slice(previous.at, index).includes("\n");
    const at = chained ? previous.at : index;
    previous = { t, at: index };
    if (!pairs[t]) {
      stack.push({ t, at });
      continue;
    }
    let top = stack.pop();
    while (top && !pairs[t].includes(top.t)) top = stack.pop();
  }
  const open = stack.findLast((o) => pairs[closer].includes(o.t));
  if (!open) return null;
  const start = (i) => before.lastIndexOf("\n", i - 1) + 1;
  const indent = (i) => before.slice(start(i)).match(/^ */)[0].length;
  const leads = (i) => i === start(i) + indent(i);
  if (closer === "else" && open.then !== undefined && leads(open.then)) return open.then - start(open.then);
  if (closer === "else" || closer === "with") return open.at - start(open.at);
  if (closer !== "|" || leads(open.at)) return indent(open.at);
  return indent(open.at) + 2;
}

// [dedent ta word] moves the caret's line to its closer's column, when it
// holds only a closing bracket, or with [word], a closing word or a case's
// "|" and the space or line end that completes it.
function dedent(ta, word) {
  const v = ta.value;
  const at = ta.selectionStart;
  const start = v.lastIndexOf("\n", at - 1) + 1;
  const m = v.slice(start, at).match(word ? /^( *)(end|done|in|else|with|\|) ?$/ : /^( *)(\)|\]|\|\]|\})$/);
  const to = m && column(v.slice(0, start), m[2]);
  if (to === null || to === m[1].length) return;
  ta.setSelectionRange(start, start + m[1].length);
  insert(ta, " ".repeat(to));
  const caret = at - m[1].length + to;
  ta.setSelectionRange(caret, caret);
}

// Enter puts a closing word under its opener, then starts the next line at
// the line's indentation, a level in after a line that opens one. A line of
// spaces alone is left empty. In an empty pair the page typed, the closer goes
// on a line of its own, at the opener's line's indentation.
function newline(ta) {
  dedent(ta, true);
  const v = ta.value;
  const at = ta.selectionStart;
  const start = v.lastIndexOf("\n", at - 1) + 1;
  const line = v.slice(start, at);
  const indent = line.match(/^ */)[0];
  const inner = indent + (opens.test(line) ? "  " : "");
  const paired = ta.autos.at(-1) === v.length - at && v[at] !== '"' && closers[v[at - 1]] === v[at];
  if (paired && at === ta.selectionEnd) {
    ta.autos.pop();
    insert(ta, "\n" + inner + "\n" + indent);
    ta.setSelectionRange(at + 1 + inner.length, at + 1 + inner.length);
    return;
  }
  const rest = v.slice(ta.selectionEnd).split("\n")[0];
  if (line !== "" && line.trim() === "" && rest === "") ta.setSelectionRange(start, at);
  insert(ta, "\n" + inner);
}

// [finish ta] puts a closing word that ends its line under its opener when
// editing ends, as a space or Enter after it does.
function finish(ta) {
  const rest = ta.value.slice(ta.selectionEnd).split("\n")[0];
  if (rest.trim() === "") dedent(ta, true);
}

// Brackets. An opener types its closer too, at a line's end or before a closer
// or a space, and a quote after no letter does; typing a closer the page typed
// steps over it. [ta.autos] holds where each closer the page typed is, as its
// distance from the text's end.
const closers = { "(": ")", "[": "]", "{": "}", '"': '"' };

// [pair ta key] is what typing [key] does in [ta] when it opens or closes a
// pair, or null when it only types.
function pair(ta, key) {
  const [v, at] = [ta.value, ta.selectionStart];
  const auto = ta.autos.at(-1) === v.length - at;
  if (v[at] === key && auto && Object.values(closers).includes(key)) return () => step(ta);
  const room = at === ta.selectionEnd && /^[\n)\]} ]?$/.test(v.slice(at, at + 1));
  if (!closers[key] || !room || (key === '"' && /\w/.test(v[at - 1] ?? ""))) return null;
  return () => {
    insert(ta, key + closers[key]);
    ta.setSelectionRange(at + 1, at + 1);
    ta.autos.push(v.length - at + 1);
  };
}

// [unpair ta] is what Backspace does between an opener and the closer the page
// typed for it: it deletes both.
function unpair(ta) {
  const [v, at] = [ta.value, ta.selectionStart];
  const auto = ta.autos.at(-1) === v.length - at;
  if (!auto || at !== ta.selectionEnd || closers[v[at - 1]] !== v[at]) return null;
  return () => {
    ta.autos.pop();
    ta.setSelectionRange(at - 1, at + 1);
    insert(ta, "");
  };
}

// A closer stepped over that starts its line puts the line under its opener,
// as a typed one does.
function step(ta) {
  const at = ta.selectionStart + 1;
  ta.autos.pop();
  ta.setSelectionRange(at, at);
  dedent(ta, false);
}

// [run cell all] runs to [cell], or every cell when [all], once its text is
// written.
function run(cell, all = false) {
  const ta = textarea(cell);
  if (ta) finish(ta);
  const unwritten = ta && changed(ta) && !ta.detached;
  if (unwritten && !all) return write(ta, true);
  if (unwritten) write(ta, false);
  if (all) send("/all");
  else send("/run", ({ index }) => String(index), cell);
}

// Text. A block of text becomes a textarea of its Markdown on Enter or a
// double click outside its links, and is written as code is, when it loses the
// focus or on Esc. A text the server refuses stays in its textarea, with why.

// [editText block more at] edits the block of text [block], on a new first
// paragraph when [more], with the caret at the index [at] of its Markdown when
// given, or else at its end.
function editText(block, more = false, at = null) {
  let ta = block.querySelector(":scope > textarea");
  if (!ta) {
    ta = make("textarea", { className: "text", placeholder: "Text, in Markdown" }, { "aria-label": "Text" });
    Object.assign(ta, { index: Number(block.dataset.prose), base: markdownOf(block) });
    ta.value = ta.base;
    block.append(ta);
  }
  block.hidden = false;
  block.classList.add("editing");
  if (more && ta.value !== "") ta.value = "\n\n" + ta.value;
  ta.focus();
  const caret = at ?? (more ? 0 : ta.value.length);
  ta.setSelectionRange(caret, caret);
}

// [sourceAt block node offset] is the index in [block]'s Markdown of the
// character [offset] of its text node [node], found by matching its text
// nodes in order, or null where the Markdown does not hold that text as shown.
function sourceAt(block, node, offset) {
  const markdown = markdownOf(block);
  const walk = document.createTreeWalker(block, NodeFilter.SHOW_TEXT);
  let from = 0;
  for (let n = walk.nextNode(); n; n = walk.nextNode()) {
    const at = markdown.indexOf(n.textContent, from);
    if (n === node) return at < 0 ? null : at + offset;
    if (at >= 0 && n.textContent.trim() !== "") from = at + n.textContent.length;
  }
  return null;
}

// A block left empty hides again, and gives its selection to the cell above.
function closeText(ta) {
  const block = blockOf(ta);
  note(ta, null);
  ta.remove();
  block.classList.remove("editing");
  block.hidden = markdownOf(block) === "";
  if (block.hidden && keyOf(block) === selected) select(cellAt(ta.index - 1) ?? items()[0]);
}

async function writeText(ta) {
  const base = ta.base;
  Object.assign(ta, { was: base, base: ta.value, pending: true });
  const path = ({ index, digest }) => `/prose?block=${index}&digest=${digest}`;
  const response = await send(path, ta.value, ta, null, true);
  Object.assign(ta, { was: null, pending: false, failed: null });
  // A refusal names the line of the text that holds what it refuses.
  if (!response.ok) {
    ta.base = base;
    const why = response.status === 409 ? "The file changed since the page showed it" : await response.text();
    ta.failed = `${why.replace(/\.$/, "")}. Your text is kept, unwritten; leaving it writes it again.`;
    const line = Number(response.headers?.get("X-Quill-Line"));
    if (line > 0) pick(ta, line);
  }
  if (ta.isConnected) flag(ta);
  else placeText(ta, main());
}

// [placeText ta main] puts the textarea [ta] of a block of text in [main], in
// the block that holds its base, or its base before a write on its way,
// nearest its own, or else, saying so, in the block at its index.
function placeText(ta, main) {
  const blocks = [...main.querySelectorAll(".prose[data-prose]")];
  const ours = blocks.filter((b) => [ta.base, ta.was].includes(markdownOf(b)));
  const far = (b) => Math.abs(Number(b.dataset.prose) - ta.index);
  const home = ours.sort((x, y) => far(x) - far(y))[0] ?? blocks[Math.min(ta.index, blocks.length - 1)];
  if (ours.length === 0) ta.failed = "This text changed in the file. Leaving yours writes it over the file's.";
  ta.index = Number(home.dataset.prose);
  home.hidden = false;
  home.classList.add("editing");
  home.append(ta);
  flag(ta);
}

// Adding and deleting. A cell a change wrote is edited or selected once the
// page of the bytes it wrote shows it, which may come before or after its
// answer. Each deleted cell is remembered by the change that restores it, the
// last deleted on top, until a restore that succeeds, a change other than a
// delete or a restore, a change the file moved past, or Dismiss.

let added = null;
const undos = [];
let deleting = 0;
let removing = Promise.resolve(); // The last delete, until its cell is remembered.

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
  if (undos.length === 0) return;
  undos.length = 0;
  say("");
}

// [addAt target above atEnd] adds a cell below the cell [target], or above it
// when [above]; with [atEnd], [target] is the last block of text, and the cell
// goes after it.
async function addAt(target, above = false, atEnd = false) {
  const moves = (index) => adds(above ? index : index + 1, index + 1);
  const path = ({ index, digest }) => `/add?cell=${index}&digest=${digest}${above ? "&above" : ""}`;
  const response = await send(path, "", target, moves, atEnd);
  if (!response.ok) return say(`No cell was added: ${await response.text()}`);
  arrive(response, moves(response.cell.index).at, edit);
}

// A restore asked for before a delete's answer waits for it.
function remove(cell) {
  removing = removeCell(cell);
  return removing;
}

async function removeCell(cell) {
  const path = ({ index, digest }) => `/delete?cell=${index}&digest=${digest}`;
  const moves = (index) => ({ at: index, by: -1, prose: { at: index, by: -1 } });
  document.documentElement.classList.add("deleting");
  const response = await send(path, "", cell, moves);
  const body = await response.text();
  const n = (response.cell?.index ?? Number(cell.dataset.cell)) + 1;
  if (!response.ok) {
    document.documentElement.classList.remove("deleting");
    return say(`Cell ${n} was not deleted: ${body}`);
  }
  // The answer is the deleted cell's index, where its text goes back, and the
  // text: "3 12\n…".
  const [, index, at, text] = body.match(/^(\d+) (\d+)\n([\s\S]*)$/);
  const digest = response.headers.get("X-Quill-Digest");
  undos.push({ index: Number(index), digest, at, text, position: true });
  say("");
  arrive(response, Math.max(0, Number(index) - 1), deleted);
}

// Once the page shows a delete, the cell above is selected, and for a second
// no Delete shows, so that a second click where the deleted cell's Delete was
// deletes nothing.
function deleted(above) {
  if (above) select(above);
  clearTimeout(deleting);
  deleting = setTimeout(() => document.documentElement.classList.remove("deleting"), 1000);
}

async function restore() {
  await removing;
  const deleted = undos.pop();
  if (!deleted) return;
  const path = ({ index, digest }) => `/insert?cell=${index}&at=${deleted.at}&digest=${digest}`;
  const moves = (index) => adds(index, index + 1);
  const response = await send(path, deleted.text, deleted, moves);
  const more = () => (undos.length > 0 ? [["Undo", restore]] : []);
  if (!response.ok) {
    undos.push(deleted);
    return say(`Cell ${deleted.index + 1} was not restored: ${await response.text()}`, more());
  }
  say(`Restored cell ${response.cell.index + 1}.`, more());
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

// [move item by among] selects the item [by] places from [item] in [among],
// the cells and blocks by default.
function move(item, by, among = items()) {
  const next = among[among.indexOf(item) + by];
  if (next) select(next);
  return next;
}

// Shift-Enter selects the next cell, or stays on the last; Alt-Enter adds one.
function runKey(event, cell) {
  event.preventDefault();
  say("");
  run(cell);
  if (event.altKey) return addAt(cell);
  if (event.ctrlKey || event.metaKey || !move(cell, 1, cells())) select(cell);
}

// In a block's textarea, Esc writes it and selects the block, Shift-Enter
// writes it and selects what follows, and Ctrl/Cmd-Enter writes it and stays.
function textKey(event, ta) {
  const block = blockOf(ta);
  const mod = event.ctrlKey || event.metaKey;
  const enter = event.key === "Enter" && !event.altKey;
  if (event.key === "Escape") select(block);
  if (enter && event.shiftKey && !mod && !move(block, 1)) select(block);
  if (enter && mod && !event.shiftKey && changed(ta)) writeText(ta);
  if (event.key === "Escape" || (enter && event.shiftKey !== mod)) event.preventDefault();
}

function editKey(event, ta) {
  const plain = !(event.ctrlKey || event.metaKey || event.altKey);
  if (event.key === "Escape") finish(ta);
  const keyed = {
    Escape: () => select(cellOf(ta)),
    Backspace: plain && unpair(ta),
    Tab: plain && (() => indent(ta, event.shiftKey)),
    Enter: plain && !event.shiftKey && (() => newline(ta)),
    "/": (event.ctrlKey || event.metaKey) && (() => comment(ta)),
  }[event.key];
  const act = keyed || (plain && pair(ta, event.key));
  if (!act) return;
  event.preventDefault();
  act();
}

// [addNear block below] adds a cell below the block of text [block], or above
// it: next to the cell on that side, after the last block, or else next to
// the cell on the other side.
function addNear(block, below) {
  const k = Number(block.dataset.prose);
  const next = cellAt(k);
  const previous = cellAt(k - 1);
  if (below && !next && previous) return addAt(block, true, true);
  if (below ? next || !previous : !previous) return addAt(next, true);
  return addAt(previous, false);
}

function commandKey(event, item) {
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  const cell = item.matches(".cell") ? item : null;
  const act = {
    ArrowUp: () => move(item, -1),
    k: () => move(item, -1),
    ArrowDown: () => move(item, 1),
    j: () => move(item, 1),
    Enter: () => (cell ? edit(cell) : editText(item)),
    a: () => (cell ? addAt(cell, true) : addNear(item, false)),
    b: () => (cell ? addAt(cell) : addNear(item, true)),
    t: () => editText(cell ? blockAt(number(cell)) : item, true),
    d: () => cell && twice("d") && remove(cell),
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
  const ta = event.target.matches?.("main .editor > textarea") ? event.target : null;
  const text = event.target.matches?.("main .prose > textarea") ? event.target : null;
  const item = itemOf(event.target);
  const mod = event.shiftKey || event.ctrlKey || event.metaKey || event.altKey;
  if (pageKey(event)) {
    event.preventDefault();
    say("");
    return;
  }
  if (event.key === "Enter" && cell && mod) return runKey(event, cell);
  if (ta) return editKey(event, ta);
  if (text) return textKey(event, text);
  if (item && event.target === item) commandKey(event, item);
});

// The pointer: a click on code edits it, unless it selects text; elsewhere
// in a cell, or on text outside its links, it selects the cell or block. A
// double click on text edits it.

document.addEventListener("click", (event) => {
  const to = event.target.closest("a[data-line]");
  const act = event.target.closest("main :is(.tools button, .add, .to, .text)");
  const of = cellOf(act);
  const block = blockOf(event.target);
  if (!notice.contains(event.target)) say("");
  if (act?.matches(".run")) return run(of);
  if (act?.matches(".delete")) return remove(of);
  if (act?.matches(".to[data-edit]")) return editError(cellAt(act.dataset.edit));
  if (act?.matches(".to")) return run(cellAt(act.dataset.to));
  if (act?.matches(".text")) return editText(blockAt(Number(of.dataset.cell) + 1), true);
  if (act) return addAt(of, !of);
  const quiet = !event.target.closest("a, button, textarea") && getSelection().isCollapsed;
  if (block && quiet) return select(block);
  if (to || event.target === state) event.preventDefault();
  if (to) return editError(cellAt(to.dataset.cell), Number(to.dataset.line));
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

// A double click on text edits it with the caret where it was clicked.
document.addEventListener("dblclick", (event) => {
  const block = blockOf(event.target);
  if (!block || event.target.closest("a, button, textarea")) return;
  const point = document.caretPositionFromPoint?.(event.clientX, event.clientY);
  editText(block, false, point && sourceAt(block, point.offsetNode, point.offset));
});

document.addEventListener("focusin", (event) => {
  const item = itemOf(event.target);
  if (item && keyOf(item) !== selected) select(item, false);
});

document.addEventListener("focusout", (event) => {
  if (event.target.matches("main :is(.editor, .prose) > textarea")) leave(event.target);
});

// While an input method composes, the textarea shows its own text.
document.addEventListener("compositionstart", (event) => event.target.box?.classList.add("composing"));
document.addEventListener("compositionend", (event) => event.target.box?.classList.remove("composing"));

// The copy under a textarea scrolls with it.
function follow(event) {
  if (event.target.shade) event.target.shade.scrollLeft = event.target.scrollLeft;
}

document.addEventListener("scroll", follow, true);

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
  home.pre.replaceWith(ta.box);
  flag(ta);
  paint(ta);
}

// [detach ta main] keeps [ta] in [main] below the cell it was in, in a box of
// its own, which writes it as a new cell or discards it.
function detach(ta, main) {
  let box = ta.closest(".detached");
  if (!box) {
    ta.detached = true;
    const keep = async () => {
      const path = ({ index, digest }) => `/add?cell=${index}&digest=${digest}`;
      const moves = (index) => adds(index + 1, index + 1);
      const response = await send(path, sourceOf(ta), ta, moves);
      if (response.ok) box.remove();
      else say(`Your text was not written: ${await response.text()}`);
    };
    const why = `Cell ${ta.index + 1} changed in the file. Your text is kept here, unwritten.`;
    box = make("div", { className: "cell detached" }, {}, [
      make("p", { textContent: why }, { role: "alert" }),
      ta.box,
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
  const text = had === blockOf(had) ? had.dataset.prose : null;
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
  if (text !== null) blockAt(text)?.focus({ preventScroll: true });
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

// Typing a closing bracket, a case, or the space after a closing word, can
// move the line; then the code is painted.
document.addEventListener("input", (event) => {
  const t = event.target;
  const typed = event.inputType === "insertText" ? event.data : null;
  if (t.shade && typed === " ") dedent(t, true);
  if (t.shade && [")", "]", "}"].includes(typed)) dedent(t, false);
  if (t.shade) paint(t);
  if (t.matches("main :is(.editor, .prose) > textarea")) {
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

// An island runs on its button, in a frame that its server serves sandboxed,
// under the island's source: opening the page runs nothing. The frame is named
// by the island's cell, whose element the page replaces when its data changes.
document.addEventListener("click", (event) => {
  const island = event.target.closest("main .island .run-island")?.closest(".island");
  if (!island) return;
  const name = cellAt(island.dataset.islandCell)?.dataset.island;
  if (!name) return;
  const frame = Object.assign(document.createElement("iframe"),
    { className: "island", title: "Island", src: `/island/${name}` });
  frame.setAttribute("sandbox", "allow-scripts");
  island.querySelector(":scope > iframe")?.remove();
  island.append(frame);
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
    const label = cell.querySelector(":scope > .outputs > .state > .why:not(.edit)");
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
    for (const ta of document.querySelectorAll("main :is(.editor, .prose) > textarea")) {
      if (keeps(ta)) (blockOf(ta) ? placeText : place)(ta, fresh);
    }
    const old = cellOf(document.activeElement);
    if (old) keepInputs(old, fresh.querySelector(`.cell[data-cell="${old.dataset.cell}"]`));
    main().replaceWith(fresh);
    decorateAll();
  });
  // A selection that is gone goes to the last cell.
  select(selected === null ? null : (itemAt(selected) ?? cells().at(-1)), false);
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
    roveAll();
  }, true);
  // A streaming cell's output follows its tail, unless the author scrolled up,
  // and a selected cell below it holding the focus stays in view.
  const now = [...cell.querySelectorAll(".outputs > pre.output")].pop();
  if (now && follow && cell.dataset.mark === "running") now.scrollTop = now.scrollHeight;
  const chosen = itemAt(selected);
  const above = items().indexOf(cell) < items().indexOf(chosen);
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

decorateAll();
