# Reviewing quill

## Design

- A branch for one command (`run`, `check`, `html`, `open`) for what the
  document, the runner or the page should state.
- Knowledge of a raven library in quill, such as a printer it installs or a
  type it reads. A library's `LIB.top` owns that.
- A rule of the file's format outside `quill_doc.mli`.

## Semantics

References: CommonMark and GitHub Flavored Markdown for the file, the OCaml
toplevel for what a cell's phrases do and print, MathML Core and TeX for
math, HTML and Content Security Policy for pages.

Failure here is a run that changes a byte the author wrote, a stored output
that a fresh run would not produce, or a page that shows something the file
does not hold. Then a notebook that reads one way on GitHub and another in
quill.

- A cell's region through parse, run and write: empty and failing cells,
  `.fails`, CR LF line ends, a fence inside a cell, a file without a final
  newline.
- A live session after an edit or a restore against a fresh run of the same
  file.
- Math that GitHub would read differently from quill.
- A runner that links more or less than the notebook declares.

## Skip

`lib/html/fonts/*.woff2`, `gen/math_chars.txt`.
