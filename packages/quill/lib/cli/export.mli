(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Static pages: a notebook as one HTML file, a book as a site.

    Export runs no cell. It refuses a {!Quill_doc.stale} notebook, a figure
    whose bytes do not digest to its name, and a link or image whose file is
    missing, is not a regular file, or lies outside the notebook's directory
    (the index's, for a book), links resolved. The same sources give the same
    bytes. *)

val islands : Quill_doc.t -> (unit, Notebook.error) result
(** [islands doc] checks that a page can show each island of [doc]: its cell's
    data files and its scripts' files are regular files in the notebook's
    directory or below it, links resolved, and their bytes fit a frame
    ({!Quill_html.islands}). *)

val page : Quill_doc.t -> (string, Notebook.error) result
(** [page doc] writes the page of [doc] to [NAME.html] beside [NAME.md], and is
    that path. The page is one file: quill's stylesheet and fonts, its images
    and figures are [data:] URLs, its islands' data and scripts are in their
    frames, and its Source link holds [NAME.md] as a [data:text/markdown] URL
    that saves as [NAME.md]. A link to another local file keeps its relative
    URL. *)

val site : dir:string -> Quill_doc.t -> (int, Notebook.error) result
(** [site ~dir index] writes the site of the book [index] lists into the
    directory [dir], created if needed, and is the number of pages written, the
    book's one page included. Each page of the book, at the path [P.md] relative
    to the index's directory, is [dir/P.html], beside a copy of [P.md] for its
    Source link; each figure, image and file its text links to is copied to its
    own path; a link to a page of the book leads to its [.html]. The whole book
    on one page is [dir/book.html], and quill's stylesheet and fonts are under
    [dir/_quill/]. A book whose page or linked file would be [book.html] or lie
    under [_quill/], or a linked file whose path is a page's, is refused, and so
    is a link whose path, joined to its page's directory, leaves the index's
    directory, wherever it resolves. *)
