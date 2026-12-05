(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let strf = Printf.sprintf

(* A file's modification time, size and inode, if it exists. *)
type stat = (float * int * int) option

type limits = {
  line : int;
  fields : int;
  body : int;
  head : float;
  send : float;
  send_buffer : int option;
  connections : int;
  idle : float;
}

(* The largest body: a cell's source, which a page sends whole. *)
let max_body = 1_048_576

(* A page holds one connection to its events, and makes one at a time for the
   rest. *)
let default_limits =
  {
    line = 8192;
    fields = 64;
    body = max_body;
    head = 10.;
    send = 10.;
    send_buffer = None;
    connections = 64;
    idle = 15.;
  }

type t = {
  file : string;
  limits : limits;
  connected : int Atomic.t; (* The connections being handled. *)
  slots : Mutex.t; (* Held to free a connection, and to wait for one. *)
  freed : Condition.t;
  session : Session.t;
  socket : Unix.file_descr;
  port : int;
  token : string;
  wake : Unix.file_descr * Unix.file_descr; (* Written to stop the server. *)
  images : (string, stat * (string * float option)) Hashtbl.t;
      (* The [data:] URL and natural width of each image file read, with its
         file's [stat_key]. *)
  lock : Mutex.t; (* Guards [images]. *)
  reading : Mutex.t;
      (* Guards [stat], held while any file is read or the notebook written:
         closing a descriptor on the notebook in this process would drop an
         edit's lock. *)
  mutable stat : stat; (* Of the file, last read. *)
  mutable threads : Thread.t list;
}

let url t = strf "http://127.0.0.1:%d/?t=%s" t.port t.token

(* Tokens *)

let token_bytes = 16

let token () =
  let b =
    In_channel.with_open_bin "/dev/urandom" (fun ic ->
        really_input_string ic token_bytes)
  in
  String.concat ""
    (List.init token_bytes (fun i -> strf "%02x" (Char.code b.[i])))

(* [same a b] compares in time that depends on the lengths only. *)
let same a b =
  String.length a = String.length b
  &&
  let d = ref 0 in
  String.iteri (fun i c -> d := !d lor (Char.code c lxor Char.code b.[i])) a;
  !d = 0

(* Images *)

let stat_key file =
  match Unix.stat file with
  | st -> Some (st.st_mtime, st.st_size, st.st_ino)
  | exception Unix.Unix_error _ -> None

let notebook_dir t = Filename.dirname t.file

(* [image t path] is the [data:] URL of the image [path], relative to the
   notebook's directory, and its natural width, when it is a regular file under
   that directory, links resolved. It reads under [reading], since the image can
   be the notebook. *)
let image t path =
  Mutex.protect t.reading @@ fun () ->
  let file = Filename.concat (notebook_dir t) path in
  match Web.under ~dir:(notebook_dir t) file with
  | None -> None
  | Some real -> (
      let key = stat_key real in
      let cached =
        Mutex.protect t.lock (fun () -> Hashtbl.find_opt t.images real)
      in
      match cached with
      | Some (k, url) when k = key && Option.is_some key -> Some url
      | _ -> (
          match Web.read_regular real with
          | exception (Unix.Unix_error _ | Sys_error _) -> None
          | None -> None
          | Some bytes ->
              let url =
                (Web.data_url path bytes, Quill_html.natural_width path bytes)
              in
              Mutex.protect t.lock (fun () ->
                  Hashtbl.replace t.images real (key, url));
              Some url))

(* [file_bytes t path] is the bytes of the file [path], relative to the
   notebook's directory, when it is a regular file under that directory, links
   resolved. It reads under [reading], since the file can be the notebook. *)
let file_bytes t path =
  Mutex.protect t.reading @@ fun () ->
  let file = Filename.concat (notebook_dir t) path in
  match Web.under ~dir:(notebook_dir t) file with
  | None -> Error (strf "%s leads outside the notebook's directory" path)
  | Some real -> (
      match Web.read_regular real with
      | Some bytes -> Ok bytes
      | None -> Error (strf "%s is not a regular file" path)
      | exception (Unix.Unix_error _ | Sys_error _) ->
          Error (strf "%s cannot be read" path))

(* [reader t v] reads an island's file for the page of [v]: the data of a run
   the file does not store yet, or else the file. *)
let reader t (v : Session.view) path =
  match List.assoc_opt path v.figures with
  | Some bytes -> Ok bytes
  | None -> file_bytes t path

(* Pages *)

let script_path = "/quill.js"

(* The live page's script starts with the static page's, which shows figure
   groups and follows a book's pages on ← and →. *)
let script = Quill_html.script ^ List.assoc "quill.js" Live_assets.files
let assets_dir = "/_quill"
let float_text = Quill.Session.float_text

let control : Quill.Session.control -> Quill_html.control = function
  | Float { min; max; step } ->
      let step = Option.fold ~none:"any" ~some:float_text step in
      Range { min = float_text min; max = float_text max; step }
  | Int { min; max } ->
      Range { min = string_of_int min; max = string_of_int max; step = "1" }
  | Bool -> Checkbox
  | Choice choices -> Menu choices
  | Text -> Field

(* Why the input refused the value set [v], whose default the cell read. *)
let refusal (c : Quill.Session.control) v =
  let why =
    match c with
    | Float { min; max; _ } ->
        strf "%s is outside %s..%s" v (float_text min) (float_text max)
    | Int { min; max } -> strf "%s is outside %d..%d" v min max
    | Bool -> strf "%s is not true or false" v
    | Choice _ | Text (* A text field takes every string. *) ->
        strf "%S is not a choice" v
  in
  why ^ "; using the default"

(* [input values i] is the control of [i], which holds the value set for it, if
   one is, and says when the read refused that value. *)
let input values (i : Quill_protocol.input) =
  let set = List.assoc_opt i.label values in
  {
    Quill_html.label = i.label;
    control = control i.control;
    value = Option.value ~default:i.value set;
    default = i.default;
    note =
      (match i.refused with
      | Some v when set = Some v -> Some (refusal i.control v)
      | _ -> None);
  }

(* [shown_doc v] is the notebook of [v] with the outputs the page shows, their
   locations at the lines of the file, which a reader opens. *)
let shown_doc (v : Session.view) =
  Quill_doc.with_regions v.doc
    (List.map
       (fun (c : Session.cell) -> Quill_doc.placed v.doc c.region)
       v.cells)

(* [render t v] is the page of [v] and its cells' elements. Images are in the
   page as [data:] URLs, so the page needs no route to the notebook's files and
   a figure a loop redraws needs no file. An image that is not a regular file
   under the notebook's directory links to a path the server does not serve. *)
let render t (v : Session.view) =
  (* A run under a tenth of a second shows no time: it would print 0.0 s under
     every cell that defines a value. *)
  let shown_time = 0.1 in
  let by_cell f =
    List.concat
      (List.mapi
         (fun i c -> Option.fold ~none:[] ~some:(fun x -> [ (i, x) ]) (f c))
         v.cells)
  in
  let marks = by_cell (fun (c : Session.cell) -> c.mark) in
  let times =
    by_cell (fun (c : Session.cell) ->
        Option.bind c.took (fun s -> if s < shown_time then None else Some s))
  in
  let inputs =
    List.mapi
      (fun i (c : Session.cell) -> (i, List.map (input v.values) c.inputs))
      v.cells
  in
  let link (d : Quill_html.dest) : (Quill_html.resolved, string) result =
    let served = "/" ^ Web.encode d.path in
    match (d.kind, List.assoc_opt d.path v.figures) with
    | Image, Some bytes ->
        Ok
          {
            url = Web.data_url d.path bytes;
            width = Quill_html.natural_width d.path bytes;
          }
    | Image, None -> (
        match image t d.path with
        | Some (url, width) -> Ok { url; width }
        | None -> Ok { url = served; width = None })
    | Link, _ -> Ok { url = served; width = None }
  in
  let errors = by_cell (fun (c : Session.cell) -> c.error_at) in
  let doc = shown_doc v in
  match
    Quill_html.render ~marks ~inputs ~times ~errors ~actions:true
      ~read:(reader t v) ~link doc
  with
  | Error es ->
      let report =
        String.concat "\n"
          (List.map (Format.asprintf "%a" Quill_doc.pp_error) es)
      in
      let escaped =
        String.concat ""
          (List.map
             (function
               | '<' -> "&lt;"
               | '>' -> "&gt;"
               | '&' -> "&amp;"
               | c -> String.make 1 c)
             (List.of_seq (String.to_seq report)))
      in
      ( strf
          "<!doctype html>\n\
           <title>quill</title>\n\
           <main class=\"quill\"><pre class=\"error\">%s</pre></main>\n"
          escaped,
        [] )
  | Ok page ->
      ( Quill_html.document
          ~script:(strf "%s?t=%s" script_path t.token)
          ~assets:(Shared { dir = assets_dir })
          ~source:
            (strf "%s?t=%s" (Web.encode (Filename.basename t.file)) t.token)
          page,
        page.cells )

(* Responses *)

let common =
  [
    ("Referrer-Policy", "no-referrer");
    ("X-Content-Type-Options", "nosniff");
    ("Cache-Control", "no-store");
  ]

let sandboxed =
  ( "Content-Security-Policy",
    "default-src 'none'; style-src 'unsafe-inline'; sandbox" )
  :: common

(* [island t hex] is the island of the page the server shows whose digest is
   [hex], if there is one. *)
let island t hex =
  let v = Session.view t.session in
  match Quill_html.islands ~read:(reader t v) (shown_doc v) with
  | Ok islands ->
      List.find_opt (fun (i : Quill_html.island) -> i.digest = hex) islands
  | Error _ -> None

let island_prefix = "/island/"

let text oc status body =
  Http.respond oc status
    ~headers:(("Content-Type", "text/plain; charset=utf-8") :: sandboxed)
    body

let file oc path bytes =
  Http.respond oc 200
    ~headers:(("Content-Type", Web.media_type path) :: sandboxed)
    bytes

let hosts t = [ strf "127.0.0.1:%d" t.port; strf "localhost:%d" t.port ]
let origins t = List.map (fun h -> "http://" ^ h) (hosts t)

(* The stream of events *)

type sent = {
  doc : string option; (* The bytes of the notebook the page shows. *)
  cells : string list; (* The cells' elements. *)
  status : bool * string;
}

let status_data (busy, status) = (if busy then "busy\n" else "idle\n") ^ status

(* [push t oc v sent] sends what [v] changes from [sent]. Cells are compared by
   their elements, since a cell's element shows what the cell above it shows. *)
let push t oc (v : Session.view) sent =
  let bytes = Quill_doc.to_string v.doc in
  let page, cells = render t v in
  let same_page =
    sent.doc = Some bytes && List.length sent.cells = List.length cells
  in
  if not same_page then begin
    Http.event oc "file" (Notebook.digest bytes);
    Http.event oc "page" page
  end
  else
    List.iter2
      (fun was now -> if was <> now then Http.event oc "cell" now)
      sent.cells cells;
  let status = (v.busy, v.status) in
  if status <> sent.status then Http.event oc "status" (status_data status);
  { doc = Some bytes; cells; status }

(* A stream writes only on a change, so a page closed while nothing changes
   would hold its connection forever: after [t.limits.idle] seconds without one,
   the stream sends a comment, whose write fails once the page is gone. *)
let stream t oc =
  Http.events oc ~headers:sandboxed;
  let rec loop g sent =
    let until = Unix.gettimeofday () +. t.limits.idle in
    match Session.await ~until t.session g with
    | None -> ()
    | Some now when now = g ->
        Http.comment oc;
        loop g sent
    | Some now -> loop now (push t oc (Session.view t.session) sent)
  in
  loop 0
    (push t oc (Session.view t.session)
       { doc = None; cells = []; status = (false, "") })

(* The file *)

(* How often the server looks at the notebook's file. *)
let watch_interval = 0.2

(* A report names the notebook by its name, as the page does. *)
let report_error = function
  | Notebook.Malformed es ->
      let named (e : Quill_doc.error) =
        let file = Filename.basename e.loc.file in
        Format.asprintf "%a" Quill_doc.pp_error
          { e with loc = { e.loc with file } }
      in
      String.concat "\n" (List.map named es)
  | Failed m -> m

(* [check t] reads the file when it changed since it was last read. One check
   runs at a time, so that once {!settle}'s check returns, every change seen is
   in the session. *)
let check t =
  Mutex.protect t.reading @@ fun () ->
  let key = stat_key t.file in
  if key <> t.stat then begin
    t.stat <- key;
    match Notebook.read t.file with
    | Ok doc ->
        let shown = (Session.view t.session).doc in
        if Quill_doc.to_string doc <> Quill_doc.to_string shown then
          Session.edit t.session doc
    | Error e -> Session.unreadable t.session (report_error e)
  end

(* [write_change t ~digest ?run change] writes [change] against the bytes
   [digest] names, and makes the result the session's notebook, with a run to
   cell [run] when given; it is the notebook written and, for a delete, the
   change that undoes it. The session takes it before the file is read again, so
   that a later save wins. A refusal reads the file now, so that the page is
   sent what it holds. *)
let write_change t ~digest ?run change =
  let written =
    Mutex.protect t.reading @@ fun () ->
    let written = Notebook.write_change t.file ~digest change in
    Result.iter (fun (doc, _) -> Session.write ?run t.session doc) written;
    written
  in
  (match written with Error (Notebook.Failed _) -> check t | _ -> ());
  written

(* [unrendered t ~digest change] is why the page could not render the notebook a
   prose edit [change] against the bytes [digest] would write: a page that does
   not render shows no text to edit back. *)
(* Checking that a change renders needs no URL. *)
let unlinked _ : (Quill_html.resolved, string) result =
  Ok { url = ""; width = None }

let unrendered t ~digest (change : Notebook.change) =
  match change with
  | Prose (k, text) -> (
      let doc = (Session.view t.session).doc in
      let fits = k >= 0 && k <= List.length (Quill_doc.cells doc) in
      if (not fits) || Notebook.digest (Quill_doc.to_string doc) <> digest then
        None
      else
        match Quill_doc.with_prose doc k text with
        | Error _ -> None
        | Ok doc -> (
            let read = reader t (Session.view t.session) in
            match Quill_html.render ~read ~link:unlinked doc with
            | Ok _ -> None
            | Error es -> Some (Notebook.Malformed es)))
  | Source _ | Add_below _ | Add_above _ | Delete _ | Insert _ -> None

(* [refusal s es] is why the text [s] of a prose block was refused, each message
   once, and the line of [s], from 1, that holds what the first refuses, when
   [s] read alone places it: the opening fence of a cell, or what the file or
   the page refuses. *)
let refusal s (es : Quill_doc.error list) =
  let add messages (e : Quill_doc.error) =
    if List.mem e.message messages then messages else messages @ [ e.message ]
  in
  let messages = List.fold_left add [] es in
  let first = match messages with m :: _ -> m | [] -> "" in
  let named (e : Quill_doc.error) =
    if e.message = first then Some e.loc.first_line else None
  in
  let line =
    match Quill_doc.of_string ~file:"text.md" s with
    | Error es -> List.find_map named es
    | Ok alone -> (
        match Quill_doc.cells alone with
        | c :: _ -> Some c.loc.first_line
        | [] -> (
            match Quill_html.render ~link:unlinked alone with
            | Ok _ -> None
            | Error es -> List.find_map named es))
  in
  let why = String.concat ". " (List.map String.capitalize_ascii messages) in
  match line with
  | None -> (why, [])
  | Some l ->
      ( strf "%s (line %d of this text)" why l,
        [ ("X-Quill-Line", string_of_int l) ] )

(* Requests *)

let http_limits t =
  { Http.line = t.limits.line; fields = t.limits.fields; body = t.limits.body }

(* The page's own files, which hold nothing of the notebook, are public. The
   page, its events and the notebook's source take the token in the URL's [t]: a
   page another server on 127.0.0.1 serves cannot read it from a cookie. *)
let get t oc (r : Http.request) =
  let path = r.path in
  let authorized =
    Option.fold ~none:false ~some:(same t.token) (List.assoc_opt "t" r.query)
  in
  let asset =
    let prefix = assets_dir ^ "/" in
    if String.starts_with ~prefix path then
      List.assoc_opt
        (String.sub path (String.length prefix)
           (String.length path - String.length prefix))
        Quill_html.files
    else None
  in
  let private_path =
    path = "/" || path = "/events" || path = "/" ^ Filename.basename t.file
  in
  (* An island holds the notebook's data, but only a page that holds its digest
     can name it, and its frame holds no token. *)
  let framed =
    if String.starts_with ~prefix:island_prefix path then
      let n = String.length island_prefix in
      island t (String.sub path n (String.length path - n))
    else None
  in
  match (asset, framed) with
  | Some bytes, _ -> file oc path bytes
  | None, _ when path = script_path -> file oc path script
  | None, Some i ->
      Http.respond oc 200
        ~headers:
          (("Content-Type", "text/html; charset=utf-8")
          :: ("Content-Security-Policy", Quill_html.island_policy i)
          :: common)
        i.document
  | None, None when not private_path -> text oc 404 "Not found."
  | None, None when not authorized ->
      text oc 403 "Open the page through the link quill printed."
  | None, None when path = "/" ->
      Http.respond oc 200
        ~headers:
          (("Content-Type", "text/html; charset=utf-8")
          :: ("Content-Security-Policy", "frame-ancestors 'none'")
          :: common)
        (fst (render t (Session.view t.session)))
  | None, None when path = "/events" -> stream t oc
  | None, None ->
      (* Under [reading], since closing a descriptor on the file would drop the
         lock of an edit being written. *)
      let bytes =
        Mutex.protect t.reading (fun () ->
            In_channel.with_open_bin t.file In_channel.input_all)
      in
      file oc path bytes

let post t reader oc (r : Http.request) =
  let token = Http.header r "x-quill-token" in
  match (Http.header r "origin", token) with
  | None, _ -> text oc 403 "A POST names its origin."
  | _, None -> text oc 403 "A POST carries the page's token."
  | Some _, Some token when not (same token t.token) ->
      text oc 403 "This token is not this page's."
  | Some _, Some _ -> (
      let ok () = Http.respond oc 204 ~headers:sandboxed "" in
      match r.path with
      | "/run" -> (
          match Http.body reader (http_limits t) r with
          | Error e -> text oc e.status e.why
          | Ok body -> (
              match int_of_string_opt body with
              | Some i when i >= 0 ->
                  Session.run t.session (i + 1);
                  ok ()
              | _ -> text oc 400 "/run takes a cell's index."))
      | "/input" -> (
          match
            (List.assoc_opt "label" r.query, Http.body reader (http_limits t) r)
          with
          | _, Error e -> text oc e.status e.why
          | None, Ok _ ->
              text oc 400 "/input takes an input's label as its query's label."
          | Some label, Ok value ->
              Session.set t.session label value;
              ok ())
      | "/highlight" -> (
          match Http.body reader (http_limits t) r with
          | Error e -> text oc e.status e.why
          | Ok body ->
              let error =
                Option.bind (List.assoc_opt "error" r.query) (fun s ->
                    Scanf.sscanf_opt s "%d-%d%!" (fun a b -> (a, b)))
              in
              Http.respond oc 200
                ~headers:
                  (("Content-Type", "text/html; charset=utf-8") :: sandboxed)
                (Quill_html.highlight ?error body))
      | "/edit" | "/add" | "/delete" | "/insert" | "/prose" -> (
          let number name =
            match
              Option.bind (List.assoc_opt name r.query) int_of_string_opt
            with
            | Some i when i >= 0 -> Some i
            | _ -> None
          in
          let change body : (Notebook.change, string) result =
            match (r.path, number "cell", number "at") with
            | "/prose", _, _ -> (
                match number "block" with
                | Some k -> Ok (Prose (k, body))
                | None ->
                    Error "/prose takes a block's index as its query's block.")
            | _, None, _ ->
                Error (r.path ^ " takes a cell's index as its query's cell.")
            | "/insert", Some cell, Some at ->
                Ok (Insert { cell; at; text = body })
            | "/insert", Some _, None ->
                Error "/insert takes a byte's offset as its query's at."
            | "/edit", Some i, _ -> Ok (Source (i, body))
            | "/add", Some i, _ when List.mem_assoc "above" r.query ->
                Ok (Add_above (i, body))
            | "/add", Some i, _ -> Ok (Add_below (i, body))
            | _, Some i, _ -> Ok (Delete i)
          in
          let run =
            if r.path = "/edit" && List.mem_assoc "run" r.query then
              Option.map succ (number "cell")
            else None
          in
          match
            (List.assoc_opt "digest" r.query, Http.body reader (http_limits t) r)
          with
          | _, Error e -> text oc e.status e.why
          | None, Ok _ ->
              text oc 400
                (r.path
               ^ " takes the digest of the bytes the page shows as its query's \
                  digest.")
          | Some digest, Ok body -> (
              match change body with
              | Error why -> text oc 400 why
              | Ok change -> (
                  match
                    match unrendered t ~digest change with
                    | Some e -> Error e
                    | None -> write_change t ~digest ?run change
                  with
                  | Error (Malformed es) when r.path = "/prose" ->
                      let why, headers = refusal body es in
                      Http.respond oc 400
                        ~headers:
                          (("Content-Type", "text/plain; charset=utf-8")
                           :: headers
                          @ sandboxed)
                        why
                  | Error (Malformed _ as e) -> text oc 400 (report_error e)
                  | Error (Failed _ as e) -> text oc 409 (report_error e)
                  | Ok (doc, undo) -> (
                      (* The digest of the bytes written lets the page send its
                         next change before the page it streams arrives. A
                         delete answers the insert that undoes it. *)
                      let headers =
                        ( "X-Quill-Digest",
                          Notebook.digest (Quill_doc.to_string doc) )
                        :: sandboxed
                      in
                      match undo with
                      | Some (Insert { cell; at; text }) ->
                          Http.respond oc 200
                            ~headers:
                              (("Content-Type", "text/plain; charset=utf-8")
                              :: headers)
                            (strf "%d %d\n%s" cell at text)
                      | _ -> Http.respond oc 204 ~headers ""))))
      | "/stop" ->
          Session.stop t.session;
          ok ()
      | "/all" ->
          Session.all t.session;
          ok ()
      | "/fresh" ->
          Session.fresh t.session;
          ok ()
      | _ -> text oc 404 "Not found.")

let route t reader oc (r : Http.request) =
  let host_ok =
    Option.fold ~none:false
      ~some:(fun h -> List.mem h (hosts t))
      (Http.header r "host")
  in
  let origin_ok =
    Option.fold ~none:true
      ~some:(fun o -> List.mem o (origins t))
      (Http.header r "origin")
  in
  if not host_ok then text oc 403 "This server answers 127.0.0.1 and localhost."
  else if not origin_ok then text oc 403 "This server answers its own pages."
  else
    match r.meth with
    | "GET" -> get t oc r
    | "POST" -> post t reader oc r
    | _ -> text oc 405 "This server answers GET and POST."

(* [handle t fd] answers the request on [fd], then closes it. The head and body
   must arrive within [t.limits.head], and a write that waits [t.limits.send],
   then again for the one byte a channel retries, fails, so that no client holds
   a connection by being slow: a page that stops reading its events is
   dropped. *)
let free t =
  Mutex.protect t.slots @@ fun () ->
  Atomic.decr t.connected;
  Condition.broadcast t.freed

let handle t fd =
  let oc = Unix.out_channel_of_descr fd in
  Fun.protect ~finally:(fun () ->
      close_out_noerr oc;
      free t)
  @@ fun () ->
  try
    Unix.setsockopt_float fd SO_SNDTIMEO t.limits.send;
    Option.iter (Unix.setsockopt_int fd SO_SNDBUF) t.limits.send_buffer;
    let reader =
      Http.reader fd ~deadline:(Unix.gettimeofday () +. t.limits.head)
    in
    match Http.read reader (http_limits t) with
    | Error e -> text oc e.status e.why
    | Ok r -> route t reader oc r
  with Sys_error _ | Sys_blocked_io | Unix.Unix_error _ -> (
    (* The close would flush what the failed write left, and wait again. *)
    try Unix.shutdown fd SHUTDOWN_ALL with Unix.Unix_error _ -> ())

(* [refuse fd] answers a connection over the limit, without reading it, and
   closes it. The answer fits an empty socket's buffer, so the write does not
   wait. *)
let refuse fd =
  let answer =
    "HTTP/1.1 503 Service Unavailable\r\n\
     Content-Length: 0\r\n\
     Connection: close\r\n\
     \r\n"
  in
  (try ignore (Unix.write_substring fd answer 0 (String.length answer))
   with Unix.Unix_error _ -> ());
  Unix.close fd

(* The listening socket does not block, so that no accept waits while it holds
   {!Child.creating}: [select] may say a connection waits when it has gone. An
   accepted socket takes the listening one's O_NONBLOCK, which its handler does
   not expect. *)
let accept t =
  match Child.creating (fun () -> Unix.accept ~cloexec:true t.socket) with
  | exception
      Unix.Unix_error ((EINTR | EAGAIN | EWOULDBLOCK | ECONNABORTED), _, _) ->
      ()
  | fd, _ -> (
      Unix.clear_nonblock fd;
      if Atomic.fetch_and_add t.connected 1 >= t.limits.connections then begin
        free t;
        refuse fd
      end
      else
        match Thread.create (handle t) fd with
        | _ -> ()
        | exception (Sys_error _ | Failure _) ->
            free t;
            refuse fd)

let serve t =
  let rec loop () =
    match Unix.select [ t.socket; fst t.wake ] [] [] (-1.) with
    | ready, _, _ when List.mem (fst t.wake) ready -> ()
    | _ ->
        accept t;
        loop ()
    | exception Unix.Unix_error (EINTR, _, _) -> loop ()
  in
  loop ()

(* The watcher waits on [t.wake], which {!close} writes, so that closing does
   not wait for its next look. *)
let watch t =
  let rec loop () =
    match Unix.select [ fst t.wake ] [] [] watch_interval with
    | [], _, _ ->
        check t;
        loop ()
    | _ -> ()
    | exception Unix.Unix_error (EINTR, _, _) -> loop ()
  in
  loop ()

let settle t =
  check t;
  Session.settle t.session

(* Starting and stopping *)

let listen () =
  let socket =
    Child.creating (fun () -> Unix.socket ~cloexec:true PF_INET SOCK_STREAM 0)
  in
  match
    Unix.set_nonblock socket;
    Unix.bind socket (ADDR_INET (Unix.inet_addr_loopback, 0));
    Unix.listen socket 64;
    Unix.getsockname socket
  with
  | ADDR_INET (_, port) -> Ok (socket, port)
  | ADDR_UNIX _ -> Error "the server's address is not an internet address"
  | exception Unix.Unix_error (e, _, _) ->
      Unix.close socket;
      Error (Unix.error_message e)

(* Stop and the runner's end rest on POSIX signals. *)
let unsupported =
  "quill open: live pages are not supported on Windows; use quill run"

let start ?(limits = default_limits) ~runner file =
  if Sys.win32 then Error (Notebook.Failed unsupported)
  else
    match Notebook.read file with
    | Error _ as e -> e
    | Ok doc -> (
        match listen () with
        | Error e ->
            Error
              (Notebook.Failed (strf "%s: cannot serve its page: %s" file e))
        | Ok (socket, port) ->
            (* A write to a page that closed fails with EPIPE. A handler, unlike
               ignoring the signal, does not pass to the runners quill
               starts. *)
            if not Sys.win32 then
              Sys.set_signal Sys.sigpipe (Signal_handle (fun _ -> ()));
            let t =
              {
                file;
                limits;
                connected = Atomic.make 0;
                slots = Mutex.create ();
                freed = Condition.create ();
                session = Session.create ~runner doc;
                socket;
                port;
                token = token ();
                wake = Child.creating (Unix.pipe ~cloexec:true);
                images = Hashtbl.create 16;
                lock = Mutex.create ();
                reading = Mutex.create ();
                stat = stat_key file;
                threads = [];
              }
            in
            t.threads <- [ Thread.create serve t; Thread.create watch t ];
            Ok t)

let close t =
  ignore (Unix.write_substring (snd t.wake) "x" 0 1);
  Session.close t.session;
  List.iter Thread.join t.threads;
  Unix.close t.socket;
  Unix.close (fst t.wake);
  Unix.close (snd t.wake)

let connections t = Atomic.get t.connected

let await_connections t n =
  Mutex.protect t.slots @@ fun () ->
  while Atomic.get t.connected > n do
    Condition.wait t.freed t.slots
  done
