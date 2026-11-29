(* Blog posts: each docs/blog/<date>-<slug>.md rendered into the post layout at
   /blog/<slug>/, inside the head, header and footer of the blog's page, and the
   feed of them all. A post is a record of its date: a note above it says so. *)

open Html

let months =
  [|
    "January";
    "February";
    "March";
    "April";
    "May";
    "June";
    "July";
    "August";
    "September";
    "October";
    "November";
    "December";
  |]

(* "2026-07" or "2026-07-14": its month and year, "July 2026". *)
let month_year date =
  let m = int_of_string (String.sub date 5 2) in
  months.(m - 1) ^ " " ^ String.sub date 0 4

(* Minutes to read [html]'s text at 230 words a minute, at least one. Tags count
   as spaces, so a figure's markup adds no words. *)
let minutes html =
  let text = Buffer.create (String.length html) in
  let in_tag = ref false in
  String.iter
    (fun c ->
      match c with
      | '<' -> in_tag := true
      | '>' when !in_tag ->
          in_tag := false;
          Buffer.add_char text ' '
      | '\n' | '\t' -> Buffer.add_char text ' '
      | c -> if not !in_tag then Buffer.add_char text c)
    html;
  let words =
    List.length
      (List.filter (( <> ) "")
         (String.split_on_char ' ' (Buffer.contents text)))
  in
  max 1 ((words + 229) / 230)

(* A post's page, from its rendered document. *)
let page ~layout ~prev ~next (p : Repo.post) (b : Body.t) =
  let body = b.body and contents = b.contents in
  let toc =
    concat_map
      (fun (id, html) -> sprintf {|<a href="#%s">%s</a>|} (esc id) html)
      contents
  in
  let link label (q : Repo.post option) attrs =
    match q with
    | Some q ->
        sprintf
          {|<a href="/blog/%s/"%s><span class="caption">%s</span><span style="color: var(--text-0)">%s</span></a>|}
          q.slug attrs label (esc q.title)
    | None ->
        sprintf
          {|<a href="/blog/"%s><span class="caption">%s</span><span style="color: var(--text-0)">All posts</span></a>|}
          attrs label
  in
  let lede =
    match b.lead with
    | Some l -> sprintf {|<p class="lead prose md">%s</p>|} l
    | None -> ""
  in
  let main =
    sprintf
      {|<div class="pad post-wrap">
<div class="post-col">
<header class="post-head">
<nav aria-label="Breadcrumb" class="crumbs"><a href="/blog/">blog</a><span aria-hidden="true"> / </span><span aria-current="page">%s</span></nav>
<h1 id="%s" class="h1-article">%s</h1>
<p class="label"><time datetime="%s">%s</time> · %d min read</p>
%s
<p class="card small post-note">This post is a record of %s: its numbers and code are as of then, and the API may have changed since. <a href="/performance/">Current measurements →</a></p>
<details class="phone-only docmenu"><summary>contents</summary><nav class="toc" aria-label="Contents, menu">%s</nav></details>
</header>
<div class="post-grid">
<article class="post-body">
<div class="quill">
%s</div>
<div class="card post-support">
<div class="stack" style="gap: 4px"><p class="h4">Raven is built in public.</p><p class="small">Sponsorship funds the road to 1.0.</p></div>
<div class="links"><a href="/sponsor/" class="btn btn-1">sponsor raven</a><a href="/blog/feed.xml" class="btn btn-2">rss</a></div>
</div>
<nav aria-label="Posts" class="pager">%s%s</nav>
</article>
<aside class="rail" aria-label="Contents"><nav class="toc" aria-label="Contents"><p class="label">contents</p>%s</nav></aside>
</div>
</div>
</div>|}
      p.date (esc b.title_id) b.title_html p.date p.date (minutes body) lede
      (month_year p.date) toc body
      (link "← older" prev {| rel="prev"|})
      (link "newer →" next {| class="next" rel="next"|})
      toc
  in
  Page.with_main ~head:quill_head layout
    ~title:(p.title ^ " — raven blog")
    ~description:(Option.value p.blurb ~default:p.title)
    (`Main main)

(* The posts as RSS 2.0. *)
let feed posts =
  let date (p : Repo.post) =
    let day =
      if String.length p.date = 10 then String.sub p.date 8 2 else "01"
    in
    sprintf "%s %s %s 00:00:00 +0000" day
      (String.sub months.(int_of_string (String.sub p.date 5 2) - 1) 0 3)
      (String.sub p.date 0 4)
  in
  let item (p : Repo.post) =
    sprintf
      "<item><title>%s</title><link>https://raven-ml.dev/blog/%s/</link><guid>https://raven-ml.dev/blog/%s/</guid><pubDate>%s</pubDate>%s</item>\n"
      (esc p.title) p.slug p.slug (date p)
      (match p.blurb with
      | Some b -> sprintf "<description>%s</description>" (esc b)
      | None -> "")
  in
  sprintf
    {|<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0"><channel>
<title>raven blog</title><link>https://raven-ml.dev/blog/</link><description>Notes from building Raven.</description>
%s</channel></rss>
|}
    (concat_map item posts)
