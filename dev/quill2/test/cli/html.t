quill html writes a notebook's page beside it: one file, which loads
nothing from another host, connects nowhere, and runs no script but
quill's own, inline, which its policy allows by its hash.

  $ export XDG_CACHE_HOME=$PWD/cache
  $ cat > plain.md <<'MD'
  > # Plain
  > 
  > A notebook with a figure.
  > 
  > ```ocaml {.run #box caption="A box."}
  > let svg = {|<svg width="80" height="40"><rect width="80" height="40"/></svg>|}
  > let show ppf () =
  >   Format.pp_open_stag ppf
  >     (Format.String_tag ("quill.display\nimage/svg+xml\n\n" ^ svg));
  >   Format.pp_print_string ppf "a box";
  >   Format.pp_close_stag ppf ()
  > let () = Format.printf "%a@." show ()
  > ```
  > 
  > See [§](#box) and [the data](data.csv).
  > MD
  $ echo 1,2 > data.csv
  $ quill2 run plain.md
  quill: plain.md: 1 cell, 1 figure
  $ quill2 html plain.md
  quill: wrote plain.html
  $ grep -o 'Content-Security-Policy" content="[^"]*' plain.html | sed "s/sha256-[^']*/sha256-HASH/"
  Content-Security-Policy" content="default-src 'none'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:; base-uri 'none'; form-action 'none'; script-src 'sha256-HASH'
  $ quill-policy plain.html
  plain.html: allows exactly its scripts (1)
  $ sed 's/<script>/<script>;/' plain.html > edited.html
  $ quill-policy edited.html > /dev/null
  [1]

A checkout that turns each line's end into CR LF changes no script for the
browser, which reads CR LF as a newline before hashing.

  $ awk '{ printf "%s\r\n", $0 }' plain.html > crlf.html
  $ cmp -s plain.html crlf.html || echo differs
  differs
  $ quill-policy crlf.html
  crlf.html: allows exactly its scripts (1)
  $ grep -o ' \(src\|href\)="[^"#][^",;]*' plain.html | sort -u
   href="data.csv
   href="data:text/markdown
   src="data:image/svg+xml
  $ grep -o '<footer>.*download="[^"]*"' plain.html | sed 's/,[^"]*/,…/'
  <footer><a href="data:text/markdown;charset=utf-8;base64,…" download="plain.md"
  $ grep -o 'Figure 1</span> A box.' plain.html
  Figure 1</span> A box.
  $ grep -o 'style="--natural: [^"]*"' plain.html
  style="--natural: 80px"
  $ grep -o '<a href="#box" class="ref">[^<]*' plain.html
  <a href="#box" class="ref">Figure 1

The same sources give the same bytes.

  $ cp plain.html first.html
  $ quill2 html plain.md
  quill: wrote plain.html
  $ cmp first.html plain.html

A notebook whose cells or outputs changed since its last run is refused,
and so is a figure whose bytes no longer match its name.

  $ cp plain.md ran.md.keep
  $ sed -i.bak 's/80/90/' plain.md
  $ quill2 html plain.md
  plain.md: its cells or outputs changed since its last run; quill run stores them anew
  [1]
  $ cp ran.md.keep plain.md
  $ for f in plain.figures/*.svg; do echo '<svg/>' > $f; done
  $ quill2 html plain.md
  File "plain.md", line 5, characters 0-37:
  Error: this figure's bytes do not digest to its name; quill run writes it anew
  [2]

A link or an image whose file is missing, or lies outside the notebook's
directory, is an error at its destination.

  $ mkdir inner
  $ cat > inner/links.md <<'MD'
  > # Links
  > 
  > [gone](gone.csv), [above](../data.csv) and ![a dot](dot.txt "A dot").
  > MD
  $ echo dot > inner/dot.txt
  $ quill2 html inner/links.md
  File "inner/links.md", line 3, characters 7-15:
  Error: gone.csv does not exist
  File "inner/links.md", line 3, characters 26-37:
  Error: ../data.csv leads outside the notebook's directory
  File "inner/links.md", line 3, characters 52-59:
  Error: an image is an SVG, PNG, JPEG, GIF or WebP file
  [2]
  $ ls inner
  dot.txt
  links.md

A book's index writes a site into the directory -o names: a page per
chapter beside its notebook, the files they show and link to, quill's
files under _quill/, and book.html, the whole book on one page.

  $ mkdir -p book/chapters/img
  $ cat > book/index.md <<'MD'
  > # Book
  > 
  > A book of two chapters.
  > 
  > ## Basics
  > 
  > 1. [One](chapters/one.md)
  > 2. [Two](chapters/two.md)
  > MD
  $ cat > book/chapters/one.md <<'MD'
  > # One
  > 
  > The first.
  > 
  > ## Start
  > 
  > Read [§](two.md#more), with ![a dot](img/dot.svg "A dot").
  > MD
  $ cat > book/chapters/two.md <<'MD'
  > # Two
  > 
  > The second.
  > 
  > ## More
  > 
  > Back to [one](one.md) and [the index](../index.md).
  > MD
  $ echo '<svg width="6pt" height="6pt"/>' > book/chapters/img/dot.svg
  $ quill2 html book/index.md
  book/index.md is a book's index: name the site's directory with -o DIR
  [1]
  $ quill2 html plain.md -o site
  File "plain.md", lines 5-21, characters 0-61:
  Error: an index holds no cell
  [2]

With -o, quill reads the file as a book's index, and reports what is
wrong with it at its lines; without, it writes the page of anything but
an index.

  $ cat > list.md <<'MD'
  > # Reading
  > 
  > 1. [One](book/chapters/one.md)
  > 2. Two, unlinked.
  > MD
  $ quill2 html list.md -o site
  File "list.md", line 4, characters 0-17:
  Error: an item of an index is one link to a chapter's .md file
  [2]
  $ quill2 html list.md
  quill: wrote list.html
  $ quill2 html book/index.md -o site
  quill: wrote site: 4 pages
  $ find site -type f | sort
  site/_quill/fonts/math-400.woff2
  site/_quill/fonts/mono-400.woff2
  site/_quill/fonts/sans-400-italic.woff2
  site/_quill/fonts/sans-400.woff2
  site/_quill/fonts/sans-600.woff2
  site/_quill/fonts/serif-600.woff2
  site/_quill/quill.css
  site/book.html
  site/chapters/img/dot.svg
  site/chapters/one.html
  site/chapters/one.md
  site/chapters/two.html
  site/chapters/two.md
  site/index.html
  site/index.md
  $ cmp book/chapters/one.md site/chapters/one.md

Each page's policy allows exactly its scripts: quill's on a page with
code or a neighbour, and none on a page with neither.

  $ quill-policy list.html $(find site -name '*.html' | sort)
  list.html: allows exactly its scripts (0)
  site/book.html: allows exactly its scripts (0)
  site/chapters/one.html: allows exactly its scripts (1)
  site/chapters/two.html: allows exactly its scripts (1)
  site/index.html: allows exactly its scripts (1)

An image whose width quill reads keeps three quarters of it: 6pt is 8px.

  $ grep -o 'style="--natural: [^"]*"' site/chapters/one.html site/book.html
  site/chapters/one.html:style="--natural: 8px"
  site/book.html:style="--natural: 8px"

Every page's links and images lead to a file of the site.

  $ cat > resolves.sh <<'SH'
  > root=$(cd "$1" && pwd -P)
  > find "$1" -name '*.html' | sort | while read -r page; do
  >   dir=$(dirname "$page")
  >   grep -o '\(href\|src\)="[^"#][^"]*"' "$page" | sed 's/^[a-z]*="//; s/"$//; s/#.*//' |
  >   grep -v '^[a-z]*:' | while read -r url; do
  >     file="$dir/$url"
  >     real=$(cd "$(dirname "$file")" 2>/dev/null && pwd -P)
  >     case "$real/" in
  >       "$root"/*) [ -f "$file" ] || echo "$page: $url is missing" ;;
  >       *) echo "$page: $url leaves the site" ;;
  >     esac
  >   done
  > done
  > SH
  $ sh resolves.sh site
  $ grep -o 'href="[^"]*"' site/chapters/two.html | sort -u
  href="#contents"
  href="#more"
  href="../_quill/quill.css"
  href="../book.html"
  href="../index.html"
  href="one.html"
  href="two.html"
  href="two.md"
  $ grep -o '<a [^>]*class="ref">[^<]*' site/chapters/one.html
  <a href="two.html#more" class="ref">§2.1
  $ grep -o '<article id="[^"]*"' site/book.html
  <article id="one"
  <article id="two"
  $ grep -o '<a href="#two/more" class="ref">[^<]*' site/book.html
  <a href="#two/more" class="ref">§2.1

A page of the book whose name the site keeps for itself is refused.

  $ cp book/chapters/one.md book/book.md
  $ cat >> book/index.md <<'MD'
  > 3. [Again](book.md)
  > MD
  $ quill2 html book/index.md -o site2
  book.md belongs to the site: book.html is the book on one page, and _quill/ holds quill's files
  [1]
  $ ls site2
  ls: site2: No such file or directory
  [1]
