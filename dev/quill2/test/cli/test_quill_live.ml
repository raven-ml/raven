(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The live page over HTTP on loopback, with quill itself as the runner. *)

open Windtrap

let strf = Printf.sprintf
let runner = Filename.concat (Sys.getcwd ()) "../../bin/quill/main.bc.exe"
let cell source = "```ocaml {.run}\n" ^ source ^ "\n```\n"
let notebook cells = "# Notebook\n\n" ^ String.concat "\n" (List.map cell cells)
let write file s = Out_channel.with_open_bin file (fun oc -> output_string oc s)
let read file = In_channel.with_open_bin file In_channel.input_all

(* A page being served *)

type live = { live : Quill_cli.live; port : int; token : string; dir : string }

let address live =
  let url = Quill_cli.live_url live in
  Scanf.sscanf url "http://127.0.0.1:%d/?t=%s" (fun port token -> (port, token))

(* [with_live ?dir ?files ?limits source f] serves the notebook [source] as
   [nb.md] in [dir], beside [files], under [limits], and closes it when [f]
   returns or raises. *)
let with_live ?(dir = temp_dir ()) ?(files = []) ?limits source f =
  let file = Filename.concat dir "nb.md" in
  write file source;
  List.iter (fun (name, bytes) -> write (Filename.concat dir name) bytes) files;
  let live =
    match Quill_cli.open_live ?limits ~runner file with
    | Ok l -> l
    | Error e -> failf "%s does not open: %s" file e
  in
  let port, token = address live in
  Fun.protect
    ~finally:(fun () -> Quill_cli.close_live live)
    (fun () -> f { live; port; token; dir })

(* A client *)

type response = {
  status : int;
  headers : (string * string) list;
  body : string;
}

let connect port =
  let s = Unix.socket ~cloexec:true PF_INET SOCK_STREAM 0 in
  Unix.connect s (ADDR_INET (Unix.inet_addr_loopback, port));
  s

let split_head s =
  match String.split_on_char '\n' s with
  | [] -> failf "%S is no response" s
  | status :: fields ->
      let status = Scanf.sscanf status "HTTP/1.1 %d" Fun.id in
      let field l =
        match String.index_opt l ':' with
        | None -> None
        | Some i ->
            Some
              ( String.lowercase_ascii (String.sub l 0 i),
                String.trim (String.sub l (i + 1) (String.length l - i - 1)) )
      in
      (status, List.filter_map field fields)

let parse s =
  let crlf = "\r\n\r\n" in
  let rec find i =
    if i + 4 > String.length s then failf "%S has no end of head" s
    else if String.sub s i 4 = crlf then i
    else find (i + 1)
  in
  let i = find 0 in
  let status, headers = split_head (String.sub s 0 i) in
  { status; headers; body = String.sub s (i + 4) (String.length s - i - 4) }

(* [exchange port raw] sends the bytes [raw] and reads the response, until the
   server closes the connection. *)
let exchange port raw =
  let s = connect port in
  let ic = Unix.in_channel_of_descr s in
  Fun.protect ~finally:(fun () -> close_in_noerr ic) @@ fun () ->
  ignore (Unix.write_substring s raw 0 (String.length raw));
  parse (In_channel.input_all ic)

let host l = strf "127.0.0.1:%d" l.port
let origin l = "http://" ^ host l

(* [request l ?host ?headers ?body meth path] is the raw request; [host] is
   [l]'s by default, and [Some ""] sends none. *)
let request l ?host:h ?(headers = []) ?body meth path =
  let h = Option.value h ~default:(host l) in
  let headers =
    (if h = "" then [] else [ ("Host", h) ])
    @ headers
    @
    match body with
    | None -> []
    | Some b -> [ ("Content-Length", string_of_int (String.length b)) ]
  in
  strf "%s %s HTTP/1.1\r\n%s\r\n%s" meth path
    (String.concat "" (List.map (fun (n, v) -> strf "%s: %s\r\n" n v) headers))
    (Option.value body ~default:"")

let get l path =
  let path =
    strf "%s%st=%s" path (if String.contains path '?' then "&" else "?") l.token
  in
  exchange l.port (request l "GET" path)

let post l path body =
  exchange l.port
    (request l
       ~headers:[ ("Origin", origin l); ("X-Quill-Token", l.token) ]
       ~body "POST" path)

let posted l path body =
  let r = post l path body in
  equal ~msg:(path ^ " is accepted") int 204 r.status

let header r name = List.assoc_opt name r.headers

(* Cells of a page *)

let cell_start i = strf "<div class=\"cell\" data-cell=\"%d\"" i
let cell_end = "</div>\n</div>\n"

let find_from s i sub =
  let n = String.length sub in
  let rec go i =
    if i + n > String.length s then None
    else if String.sub s i n = sub then Some i
    else go (i + 1)
  in
  go i

(* [cells page] is the element of each cell in the HTML [page]. *)
let cells page =
  let rec go i acc =
    match find_from page 0 (cell_start i) with
    | None -> List.rev acc
    | Some a -> (
        match find_from page a cell_end with
        | None -> failf "cell %d of the page does not end" i
        | Some b ->
            go (i + 1)
              (String.sub page a (b + String.length cell_end - a) :: acc))
  in
  go 0 []

(* [outputs element] is [element] without the controls of inputs, which a live
   page shows and a run never stores. *)
let rec outputs element =
  let control = "<label class=\"input\"" and close = "</label>\n" in
  match find_from element 0 control with
  | None -> element
  | Some a -> (
      match find_from element a close with
      | None -> failf "a control does not end in %S" element
      | Some b ->
          let b = b + String.length close in
          outputs
            (String.sub element 0 a
            ^ String.sub element b (String.length element - b)))

let marked element =
  let head = String.sub element 0 (String.index element '\n') in
  Option.is_some (find_from head 0 "data-mark=")

let page l =
  let r = get l "/" in
  equal ~msg:"the page is served" int 200 r.status;
  r.body

let settle l = Quill_cli.settle l.live

(* Access *)

type row = {
  name : string;
  raw : live -> string;  (** The request. *)
  status : int;
  fields : live -> (string * string) list;  (** Header fields it must hold. *)
}

let row ?(fields = fun _ -> []) name status raw = { name; raw; status; fields }
let sandbox = "default-src 'none'; style-src 'unsafe-inline'; sandbox"
let post_headers l = [ ("Origin", origin l); ("X-Quill-Token", l.token) ]
let with_token l path = strf "%s?t=%s" path l.token

(* [set l label value] sets the input [label] to [value], as its control
   does. *)
let set l label value =
  let r =
    exchange l.port
      (request l ~headers:(post_headers l) ~body:value "POST"
         ("/input?label=" ^ label))
  in
  equal ~msg:"the value is accepted" int 204 r.status

let rows =
  [
    row "the page without the token" 403 (fun l -> request l "GET" "/");
    row "the page with another token" 403 (fun l ->
        request l "GET" "/?t=0123456789abcdef0123456789abcdef");
    row "the page"
      ~fields:(fun _ ->
        [
          ("content-type", "text/html; charset=utf-8");
          ("content-security-policy", "frame-ancestors 'none'");
        ])
      200
      (fun l -> request l "GET" (with_token l "/"));
    row "the page at localhost" 200 (fun l ->
        request l ~host:(strf "localhost:%d" l.port) "GET" (with_token l "/"));
    row "another host" 403 (fun l ->
        request l
          ~host:(strf "attacker.example:%d" l.port)
          "GET" (with_token l "/"));
    row "another port in the host" 403 (fun l ->
        request l
          ~host:(strf "127.0.0.1:%d" (l.port + 1))
          "GET" (with_token l "/"));
    row "no host" 403 (fun l -> request l ~host:"" "GET" (with_token l "/"));
    row "a GET from another origin" 403 (fun l ->
        request l
          ~headers:[ ("Origin", "http://attacker.example") ]
          "GET" (with_token l "/"));
    row "a POST without an origin" 403 (fun l ->
        request l
          ~headers:[ ("X-Quill-Token", l.token) ]
          ~body:"" "POST" "/stop");
    row "a POST from another origin" 403 (fun l ->
        request l
          ~headers:
            [
              ("Origin", "http://attacker.example"); ("X-Quill-Token", l.token);
            ]
          ~body:"" "POST" "/stop");
    row "a POST without the token" 403 (fun l ->
        request l ~headers:[ ("Origin", origin l) ] ~body:"" "POST" "/stop");
    row "a POST with the token in its URL" 403 (fun l ->
        request l
          ~headers:[ ("Origin", origin l) ]
          ~body:"" "POST" (with_token l "/stop"));
    row "a POST with another token" 403 (fun l ->
        request l
          ~headers:
            [
              ("Origin", origin l);
              ("X-Quill-Token", "0123456789abcdef0123456789abcdef");
            ]
          ~body:"" "POST" "/stop");
    row "a POST"
      ~fields:(fun _ -> [ ("content-security-policy", sandbox) ])
      204
      (fun l -> request l ~headers:(post_headers l) ~body:"" "POST" "/stop");
    row "a run of no cell" 400 (fun l ->
        request l ~headers:(post_headers l) ~body:"first" "POST" "/run");
    row "a run of a negative cell" 400 (fun l ->
        request l ~headers:(post_headers l) ~body:"-1" "POST" "/run");
    row "a value of no input" 400 (fun l ->
        request l ~headers:(post_headers l) ~body:"0.5" "POST" "/input");
    row "a value of an input"
      ~fields:(fun _ -> [ ("content-security-policy", sandbox) ])
      204
      (fun l ->
        request l ~headers:(post_headers l) ~body:"0.5" "POST" "/input?label=lr");
    row "the script, which is public"
      ~fields:(fun _ ->
        [
          ("content-type", "text/javascript; charset=utf-8");
          ("content-security-policy", sandbox);
        ])
      200
      (fun l -> request l "GET" "/quill.js");
    row "the stylesheet, which is public"
      ~fields:(fun _ -> [ ("content-type", "text/css; charset=utf-8") ])
      200
      (fun l -> request l "GET" "/_quill/quill.css");
    row "the events without the token" 403 (fun l -> request l "GET" "/events");
    row "the events with another token" 403 (fun l ->
        request l "GET" "/events?t=0123456789abcdef0123456789abcdef");
    row "the source"
      ~fields:(fun _ -> [ ("content-security-policy", sandbox) ])
      200
      (fun l -> request l "GET" (with_token l "/nb.md"));
    row "the source without the token" 403 (fun l -> request l "GET" "/nb.md");
    row "an image the page shows, by its path" 404 (fun l ->
        request l "GET" (with_token l "/fig.svg"));
    row "a file the page does not show" 404 (fun l ->
        request l "GET" (with_token l "/secret.txt"));
    row "a path out of the directory" 404 (fun l ->
        request l "GET" (with_token l "/../nb.md"));
    row "an encoded path out of the directory" 404 (fun l ->
        request l "GET" (with_token l "/%2e%2e/nb.md"));
    row "another method" 405 (fun l ->
        request l ~body:"" "PUT" (with_token l "/"));
    row "no request" 400 (fun _ -> "hello\r\n\r\n");
  ]

let access_notebook = "# Access\n\n![A figure](fig.svg)\n\n" ^ cell "let x = 1"

let access_files =
  [
    ("fig.svg", "<svg xmlns=\"http://www.w3.org/2000/svg\"/>");
    ("secret.txt", "no");
  ]

let access =
  cases "Access"
    ~id:(fun r -> r.name)
    rows
    (fun r ->
      with_live ~files:access_files access_notebook @@ fun l ->
      ignore (page l);
      let response = exchange l.port (r.raw l) in
      equal ~msg:"status" int r.status response.status;
      equal ~msg:"referrer policy" (option string) (Some "no-referrer")
        (header response "referrer-policy");
      equal ~msg:"sniffing" (option string) (Some "nosniff")
        (header response "x-content-type-options");
      is_none ~msg:"CORS" (header response "access-control-allow-origin");
      is_none ~msg:"cookie" (header response "set-cookie");
      List.iter
        (fun (name, value) ->
          equal ~msg:name (option string) (Some value) (header response name))
        (r.fields l))

(* Limits *)

(* Limits small enough to reach with a few bytes. *)
let small =
  {
    Quill_cli.line = 64;
    fields = 4;
    body = 16;
    head = 0.5;
    send = 0.5;
    connections = 8;
    idle = 0.3;
  }

(* [received s ~within] is what [s] receives until the server closes it, which
   must happen within [within] seconds. *)
let received s ~within =
  let deadline = Unix.gettimeofday () +. within in
  let b = Buffer.create 256 and chunk = Bytes.create 4096 in
  let rec go () =
    let left = deadline -. Unix.gettimeofday () in
    if left <= 0. then failf "the server kept the connection past %gs" within;
    match Unix.select [ s ] [] [] left with
    | [], _, _ -> go ()
    | _ -> (
        match Unix.read s chunk 0 (Bytes.length chunk) with
        | 0 -> Buffer.contents b
        | n ->
            Buffer.add_subbytes b chunk 0 n;
            go ()
        | exception Unix.Unix_error (ECONNRESET, _, _) -> Buffer.contents b)
  in
  go ()

(* [answer l raw] is the status the server answers [raw] with, once it has
   closed the connection. *)
let answer l raw =
  let s = connect l.port in
  Fun.protect ~finally:(fun () -> Unix.close s) @@ fun () ->
  ignore (Unix.write_substring s raw 0 (String.length raw));
  (parse (received s ~within:10.)).status

let fields n = List.init n (fun i -> (strf "X-Field-%d" i, "v"))

let over_limits =
  cases "Requests over the limits are answered and closed"
    ~id:(fun (name, _, _) -> name)
    [
      ( "a request line over the limit",
        (fun l -> request l "GET" ("/" ^ String.make 64 'a')),
        414 );
      ( "a field over the limit",
        (fun l ->
          request l ~headers:[ ("X-Long", String.make 64 'a') ] "GET" "/"),
        431 );
      ( "more fields than the limit",
        (fun l -> request l ~headers:(fields 4) "GET" "/"),
        431 );
      ( "a body over the limit",
        (fun l ->
          request l ~headers:(post_headers l) ~body:(String.make 17 '1') "POST"
            "/run"),
        413 );
      ( "a length that is no number",
        (fun l ->
          request l
            ~headers:(("Content-Length", "one") :: post_headers l)
            "POST" "/run"),
        400 );
      ( "a negative length",
        (fun l ->
          request l
            ~headers:(("Content-Length", "-1") :: post_headers l)
            "POST" "/run"),
        400 );
      ( "a run without a length",
        (fun l -> request l ~headers:(post_headers l) "POST" "/run"),
        411 );
      ( "a head that stalls",
        (fun l -> strf "GET / HTTP/1.1\r\nHost: %s\r\n" (host l)),
        408 );
      ( "a body that stalls",
        (fun l ->
          request l
            ~headers:(("Content-Length", "8") :: post_headers l)
            "POST" "/run"
          ^ "1"),
        408 );
    ]
    (fun (_, raw, status) ->
      with_live ~limits:small (notebook [ "let x = 1" ]) @@ fun l ->
      equal int status (answer l (raw l)))

(* [refused l] is whether a new connection is refused. *)
let refused l = answer l (request l "GET" "/quill.js") = 503

let connections =
  test ~timeout:30. "Connections over the limit are refused" @@ fun () ->
  let limits = { small with head = 30.; connections = 2 } in
  with_live ~limits (notebook [ "let x = 1" ]) @@ fun l ->
  let a = connect l.port and b = connect l.port in
  Fun.protect ~finally:(fun () -> List.iter Unix.close [ a; b ]) @@ fun () ->
  eventually ~within:10. (fun () -> equal ~msg:"full" bool true (refused l));
  Unix.shutdown a SHUTDOWN_SEND;
  Quill_cli.await_connections l.live 1;
  equal ~msg:"freed" bool false (refused l)

let dropped =
  test ~timeout:30. "A page that does not read its events is dropped"
  @@ fun () ->
  let limits = { small with head = 30.; connections = 2 } in
  with_live ~limits
    (notebook [ "let () = print_string (String.make 2_000_000 'x')" ])
  @@ fun l ->
  let e = connect l.port in
  Unix.setsockopt_int e SO_RCVBUF 4096;
  Fun.protect ~finally:(fun () -> Unix.close e) @@ fun () ->
  let raw = request l "GET" (with_token l "/events") in
  ignore (Unix.write_substring e raw 0 (String.length raw));
  posted l "/run" "0";
  settle l;
  Quill_cli.await_connections l.live 0

(* Images *)

let secret_bytes = "secret bytes"

(* [image_page ~setup img] is the page of a notebook that shows the image [img],
   in a directory [setup] prepared beside [x.png], which holds
   [secret_bytes]. *)
let image_page ~setup img =
  let outer = temp_dir () in
  let dir = Filename.concat outer "nb" in
  Unix.mkdir dir 0o700;
  write (Filename.concat outer "x.png") secret_bytes;
  setup ~outer ~dir;
  with_live ~dir (strf "# Images\n\n![An image](%s)\n" img) page

let base64_of s =
  (* The test's own encoder, as RFC 4648 gives it. *)
  let alphabet =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
  in
  let n = String.length s in
  let b = Buffer.create 16 in
  let byte i = if i < n then Char.code s.[i] else 0 in
  let rec go i =
    if i < n then begin
      let v = (byte i lsl 16) lor (byte (i + 1) lsl 8) lor byte (i + 2) in
      let digit k =
        Buffer.add_char b alphabet.[(v lsr (18 - (6 * k))) land 63]
      in
      digit 0;
      digit 1;
      if i + 1 < n then digit 2 else Buffer.add_char b '=';
      if i + 2 < n then digit 3 else Buffer.add_char b '=';
      go (i + 3)
    end
  in
  go 0;
  Buffer.contents b

let images =
  cases "Images"
    ~id:(fun (name, _, _, _) -> name)
    [
      ( "an image in the directory is in the page",
        (fun ~outer:_ ~dir -> write (Filename.concat dir "in.png") secret_bytes),
        "in.png",
        true );
      ( "a link out of the directory",
        (fun ~outer ~dir ->
          Unix.symlink
            (Filename.concat outer "x.png")
            (Filename.concat dir "link.png")),
        "link.png",
        false );
      ( "a path out of the directory",
        (fun ~outer:_ ~dir:_ -> ()),
        "../x.png",
        false );
      ( "a FIFO",
        (fun ~outer:_ ~dir ->
          Unix.mkfifo (Filename.concat dir "pipe.png") 0o600),
        "pipe.png",
        false );
    ]
    (fun (_, setup, img, shown) ->
      let page = image_page ~setup img in
      let data = "data:image/png;base64," ^ base64_of secret_bytes in
      equal ~msg:"the image's bytes are in the page" bool shown
        (Option.is_some (find_from page 0 data)))

(* Events *)

type events = { socket : Unix.file_descr; mutable pending : string }

(* [events l] opens the stream of events and reads past its head. *)
let events l =
  let socket = connect l.port in
  let raw = request l "GET" (with_token l "/events") in
  ignore (Unix.write_substring socket raw 0 (String.length raw));
  { socket; pending = "" }

let close_events e = Unix.close e.socket
let chunk = Bytes.create 65536

(* [take e sep ~within] is what [e] streams up to the next [sep], waiting at
   most [within] seconds for it. *)
let take e sep ~within =
  let deadline = Unix.gettimeofday () +. within in
  let rec go () =
    match find_from e.pending 0 sep with
    | Some i ->
        let s = String.sub e.pending 0 i in
        let rest = i + String.length sep in
        e.pending <- String.sub e.pending rest (String.length e.pending - rest);
        s
    | None -> (
        let left = deadline -. Unix.gettimeofday () in
        if left <= 0. then failf "no %S within %gs; got %S" sep within e.pending;
        match Unix.select [ e.socket ] [] [] left with
        | [], _, _ -> go ()
        | _ ->
            let n = Unix.read e.socket chunk 0 (Bytes.length chunk) in
            if n = 0 then failf "the stream ended; got %S" e.pending;
            e.pending <- e.pending ^ Bytes.sub_string chunk 0 n;
            go ())
  in
  go ()

let event_wait = 30.

(* [event e] is the name and data of the next event. *)
let event e =
  let lines = String.split_on_char '\n' (take e "\n\n" ~within:event_wait) in
  let field prefix l =
    if String.starts_with ~prefix l then
      Some
        (String.sub l (String.length prefix)
           (String.length l - String.length prefix))
    else None
  in
  match List.filter_map (field "event: ") lines with
  | [ name ] ->
      (name, String.concat "\n" (List.filter_map (field "data: ") lines))
  | _ -> failf "%S is not one event" (String.concat "\n" lines)

(* [until e p] is the first event that [p] holds of, skipping the others. *)
let rec until e p =
  let ev = event e in
  if p ev then ev else until e p

let opened e =
  let head = take e "\r\n\r\n" ~within:event_wait in
  let status, headers = split_head head in
  equal ~msg:"status" int 200 status;
  equal ~msg:"type" (option string) (Some "text/event-stream")
    (List.assoc_opt "content-type" headers)

let stream_start =
  test "The stream starts with the page and the status" @@ fun () ->
  with_live (notebook [ "let x = 1" ]) @@ fun l ->
  let e = events l in
  Fun.protect ~finally:(fun () -> close_events e) @@ fun () ->
  opened e;
  let name, data = event e in
  equal string "page" name;
  contains ~sub:(cell_start 0) data;
  contains ~sub:"<script src=\"/quill.js?t=" data;
  equal (pair string string) ("status", "idle\nNothing has run.") (event e)

let stream_edit =
  test "A change to the file streams the page" @@ fun () ->
  with_live (notebook [ "let x = 1" ]) @@ fun l ->
  let e = events l in
  Fun.protect ~finally:(fun () -> close_events e) @@ fun () ->
  opened e;
  ignore (until e (fun (n, _) -> n = "status"));
  write (Filename.concat l.dir "nb.md") (notebook [ "let x = 1"; "let y = 2" ]);
  let _, data = until e (fun (n, _) -> n = "page") in
  contains ~sub:(cell_start 1) data

(* Streaming *)

(* A cell that prints, then blocks until the test writes to [gate]. *)
let gated gate =
  strf
    "let () = print_string \"before\\n\"; flush stdout; ignore (input_line \
     (open_in %S)); print_string \"after\\n\""
    gate

let open_gate gate = write gate "go\n"

(* [printed html (name, data)] holds of a [cell] event whose element holds
   [html], which outputs and not the cell's code hold. *)
let printed html (name, data) =
  name = "cell" && Option.is_some (find_from data 0 html)

let streaming =
  test "A running cell streams its outputs" @@ fun () ->
  let gate = Filename.concat (temp_dir ()) "gate" in
  Unix.mkfifo gate 0o600;
  with_live (notebook [ gated gate ]) @@ fun l ->
  let e = events l in
  Fun.protect ~finally:(fun () -> close_events e) @@ fun () ->
  opened e;
  posted l "/run" "0";
  let _, running = until e (printed "<samp>before") in
  contains ~sub:"data-mark=\"running\"" running;
  open_gate gate;
  let _, ran = until e (printed "after\n</samp>") in
  equal ~msg:"marked" bool false (marked ran);
  settle l

let display_text = "@{<quill.display\ntext/plain\nloss\nloss %d>loss@}@."

let replacing =
  test "A display replaces the one with its id" @@ fun () ->
  let source =
    strf "let () = for i = 1 to 3 do Format.printf %S i done" display_text
  in
  with_live (notebook [ source ]) @@ fun l ->
  posted l "/run" "0";
  settle l;
  match cells (page l) with
  | [ c ] ->
      contains ~sub:"loss 3" c;
      not_contains ~sub:"loss 1" c;
      not_contains ~sub:"loss 2" c
  | cs -> failf "the page has %d cells" (List.length cs)

(* A closed stream's connection is freed once a comment fails, the first or the
   second: the test waits on the server's own count. *)
let closed_streams =
  test ~timeout:30.
    "Streams closed while nothing changes free their connections"
  @@ fun () ->
  let limits = { small with head = 30.; connections = 2 } in
  with_live ~limits (notebook [ "let x = 1" ]) @@ fun l ->
  let streams = [ events l; events l ] in
  List.iter opened streams;
  equal ~msg:"held" int 2 (Quill_cli.connections l.live);
  List.iter close_events streams;
  Quill_cli.await_connections l.live 0;
  equal ~msg:"a connection is free" bool false (refused l)

(* Stopping *)

(* A cell that prints, then never ends. *)
let spin =
  "let () = print_string \"before\\n\"; flush stdout; while true do () done"

let stopping =
  test "Stop stops the running cell and marks the cells below it off the file"
  @@ fun () ->
  with_live (notebook [ "let x = 1"; spin; "let y = x" ]) @@ fun l ->
  let e = events l in
  Fun.protect ~finally:(fun () -> close_events e) @@ fun () ->
  opened e;
  posted l "/run" "0";
  ignore (until e (printed "<samp>before"));
  posted l "/stop" "";
  settle l;
  let stopped = cells (page l) in
  equal (list bool) [ false; true; true ] (List.map marked stopped);
  contains ~sub:"data-mark=\"off-file\"" (List.nth stopped 1);
  contains ~sub:"data-mark=\"stale\"" (List.nth stopped 2);
  posted l "/run" "2";
  settle l;
  let below = cells (page l) in
  contains ~sub:"cell 2 was stopped" (List.nth below 2)

(* [held hook f] runs [f] while the session is held at [hook], once. *)
let held hook f =
  let signal_out, signal_in = Unix.pipe ~cloexec:true ()
  and until_out, until_in = Unix.pipe ~cloexec:true () in
  let byte = Bytes.create 1 in
  (hook :=
     fun () ->
       hook := ignore;
       ignore (Unix.write_substring signal_in "x" 0 1);
       ignore (Unix.read until_out byte 0 1));
  Fun.protect ~finally:(fun () ->
      hook := ignore;
      List.iter Unix.close [ signal_out; signal_in; until_out; until_in ])
  @@ fun () ->
  f
    ~reached:(fun () ->
      match Unix.select [ signal_out ] [] [] 30. with
      | [], _, _ -> failf "the session did not reach the hook"
      | _ -> ignore (Unix.read signal_out byte 0 1))
    ~release:(fun () -> ignore (Unix.write_substring until_in "x" 0 1))

let stop_before =
  test "Stop as the session reaches a cell stops it before it runs" @@ fun () ->
  with_live (notebook [ "let () = print_string \"ran\"" ]) @@ fun l ->
  held Quill_cli.before_cell @@ fun ~reached ~release ->
  posted l "/run" "0";
  reached ();
  posted l "/stop" "";
  release ();
  settle l;
  match cells (page l) with
  | [ c ] ->
      equal ~msg:"the cell ran" bool false
        (Option.is_some (find_from c 0 "<samp>ran"))
  | cs -> failf "the page has %d cells" (List.length cs)

let stop_late =
  test "A Stop that lands as a cell ends does not stop a later run" @@ fun () ->
  with_live (notebook [ "let x = 1"; "let () = print_string \"ran\"" ])
  @@ fun l ->
  held Quill_cli.after_cell (fun ~reached ~release ->
      posted l "/run" "0";
      reached ();
      posted l "/stop" "";
      release ();
      settle l);
  posted l "/run" "1";
  settle l;
  match cells (page l) with
  | [ _; c ] ->
      equal ~msg:"the cell ran" bool true
        (Option.is_some (find_from c 0 "<samp>ran"))
  | cs -> failf "the page has %d cells" (List.length cs)

(* A cell that takes SIGINT from quill, as C code that does not return. *)
let deaf gate =
  strf
    "let () = Sys.set_signal Sys.sigint Sys.Signal_ignore; close_out (open_out \
     %S); while true do () done"
    gate

let second_stop =
  test "A second Stop kills the runner" @@ fun () ->
  let started = Filename.concat (temp_dir ()) "started" in
  with_live (notebook [ deaf started ]) @@ fun l ->
  posted l "/run" "0";
  eventually ~within:30. (fun () ->
      equal ~msg:"started" bool true (Sys.file_exists started));
  posted l "/stop" "";
  posted l "/stop" "";
  settle l;
  match cells (page l) with
  | [ c ] -> contains ~sub:"data-mark=\"off-file\"" c
  | cs -> failf "the page has %d cells" (List.length cs)

(* Runs *)

(* [stored dir source] is the page's cells for what [quill run] stores of the
   notebook [source], run as [nb.md] in [dir]. *)
let stored dir source =
  let file = Filename.concat dir "nb.md" in
  write file source;
  let pid =
    Unix.create_process runner
      [| runner; "run"; "--runner"; runner; file |]
      Unix.stdin Unix.stdout Unix.stderr
  in
  (match Unix.waitpid [] pid with
  | _, WEXITED 0 -> ()
  | _ -> failf "quill run of %S failed" source);
  let doc =
    require_ok
      ~pp:(Format.pp_print_list Quill_doc.pp_error)
      (Quill_doc.of_string ~file (read file))
  in
  match Quill_html.render ~link:(fun d -> Ok d.path) doc with
  | Ok p -> p.cells
  | Error _ -> failf "%s does not render" file

(* A run of the file stores what Run fresh shows. *)
let fresh_is_run =
  test "Run fresh shows what quill run stores" @@ fun () ->
  let source =
    notebook
      [
        "let x = ref 1";
        "let () = incr x; print_int !x";
        strf "let () = Format.printf %S 1" display_text;
        "let y = !x + 1";
      ]
  in
  let dir = temp_dir () in
  let live =
    with_live ~dir source @@ fun l ->
    posted l "/fresh" "";
    settle l;
    cells (page l)
  in
  equal (list string) (stored dir source) live

(* Law 1: an unmarked output is a fresh run's. Whatever was run, stopped or
   changed, each cell the page shows unmarked shows what [quill run] stores for
   the file. [quill run] stores nothing when a cell fails unexpectedly, so every
   drawn notebook runs: a first cell binds [x], and the failing cell has
   [.fails]. *)

let failing = "let () = failwith \"no\""

(* A cell that fails without [.fails]. A fresh run stops at it, so it is
   compared only above it, and the cells below it must be marked. *)
let breaking = "let () = failwith \"boom\""

let sources =
  [
    "let () = incr x; print_int !x";
    "let y = !x * 2";
    "!x + 1";
    "let _ = !x * 3";
    failing;
    breaking;
    "let x = ref 10";
    "let f a = let b = 1 in a";
  ]

(* A cell that reads an input. *)
let reading =
  "let () = x := !x + Quill2.Input.int ~min:0 ~max:9 ~default:1 \"n\""

(* A notebook as its cells, each with the paragraphs of prose above it, after a
   first cell that binds [x]. *)
type model = (int * string) list

let prose n = String.concat "" (List.init n (fun _ -> "Some prose.\n\n"))

let fence c =
  if c = failing then "```ocaml {.run .fails}\n" ^ c ^ "\n```\n" else cell c

let of_model (m : model) =
  "# Notebook\n\n" ^ cell "let x = ref 0" ^ "\n"
  ^ String.concat "\n" (List.map (fun (n, c) -> prose n ^ fence c) m)

type action =
  | Run of int
  | Edit of int * string
  | Prose of int
  | Fresh
  | Set of string

let pp_action ppf = function
  | Run i -> Format.fprintf ppf "run from %d" i
  | Edit (i, s) -> Format.fprintf ppf "edit %d to %S" i s
  | Prose i -> Format.fprintf ppf "add prose above %d" i
  | Fresh -> Format.fprintf ppf "run fresh"
  | Set v -> Format.fprintf ppf "set n to %s" v

let cell_count = 4

(* Cells that read an input and cells that break are drawn often enough that a
   value set reaches a reader, and a run blocks the cells below a break. *)
let source =
  Gen.with_pp Format.pp_print_string
    (Gen.frequency
       [
         (3, Gen.of_list sources);
         (2, Gen.constant reading);
         (1, Gen.constant breaking);
       ])

let index = Gen.int_range 0 (cell_count - 1)

let action =
  Gen.with_pp pp_action
    (Gen.frequency
       [
         (4, Gen.map (fun i -> Run i) index);
         (3, Gen.map (fun (i, s) -> Edit (i, s)) (Gen.pair index source));
         (2, Gen.map (fun i -> Prose i) index);
         (1, Gen.constant Fresh);
         ( 3,
           Gen.map
             (fun v -> Set v)
             (Gen.frequency [ (3, Gen.constant "5"); (1, Gen.constant "1") ]) );
       ])

let case =
  Gen.pair
    (Gen.list ~size:(Gen.constant cell_count) source)
    (Gen.list ~size:(Gen.int_range 1 4) action)

let update l i f = List.mapi (fun j y -> if j = i then f y else y) l

let save l m =
  write (Filename.concat l.dir "nb.md") (of_model m);
  settle l;
  m

let act l m = function
  | Run i ->
      posted l "/run" (string_of_int i);
      settle l;
      m
  | Fresh ->
      posted l "/fresh" "";
      settle l;
      m
  | Edit (i, s) -> save l (update m i (fun (n, _) -> (n, s)))
  | Prose i -> save l (update m i (fun (n, c) -> (n + 1, c)))
  | Set v ->
      set l "n" v;
      settle l;
      m

let unmarked_is_fresh =
  prop "An unmarked output is a fresh run's" ~count:25 case
  @@ fun (start, actions) ->
  (* A notebook that reads an input runs, then sets it, last. *)
  let actions =
    if List.mem reading start then actions @ [ Run 0; Set "5" ] else actions
  in
  let start = List.map (fun c -> (0, c)) start in
  let dir = temp_dir () in
  let final, live =
    with_live ~dir (of_model start) @@ fun l ->
    let final = List.fold_left (act l) start actions in
    (final, cells (page l))
  in
  (* The page's cell of the first breaking cell, after the cell binding [x]. *)
  let breaks =
    List.find_index (fun (_, c) -> c = breaking) final |> Option.map succ
  in
  let above =
    match breaks with
    | None -> final
    | Some k -> List.filteri (fun i _ -> i < k - 1) final
  in
  let fresh = stored dir (of_model above) in
  cover "a cell is marked" (List.exists marked live);
  cover "a set reached a cell that read it"
    (List.exists (fun c -> Option.is_some (find_from c 0 "n = 5 here")) live);
  cover "a cell that ran is unmarked"
    (List.exists
       (fun c -> (not (marked c)) && Option.is_some (find_from c 0 "<samp>"))
       live);
  let compared = List.filteri (fun i _ -> i < List.length fresh) live in
  List.iteri
    (fun i (live, fresh) ->
      if not (marked live) then
        equal ~msg:(strf "cell %d" i) string fresh (outputs live))
    (List.combine compared fresh);
  match breaks with
  | None -> ()
  | Some k ->
      let failed =
        Option.is_some (find_from (List.nth live k) 0 "Exception: Failure")
      in
      let below = List.filteri (fun i _ -> i > k) live in
      cover "a cell below a failure is blocked" (failed && below <> []);
      List.iteri
        (fun i c ->
          let msg = strf "cell %d, below the failing cell %d" (k + 1 + i) k in
          if failed then contains ~msg ~sub:"data-mark=\"blocked\"" c
          else equal ~msg bool true (marked c))
        below

(* Inputs *)

let lr = "let lr = Quill2.Input.float ~min:0. ~max:1. ~default:0.001 \"lr\""

(* A cell that counts its runs in the file [runs]. *)
let counting =
  "let () = Out_channel.with_open_gen [ Open_append; Open_creat ] 0o644 \
   \"runs\" (fun oc -> output_char oc 'x')"

let off_file = "data-mark=\"off-file\""

(* quill run gives every input its default, whatever the page set. *)
let run_defaults =
  test "quill run stores what defaults compute, and no input" @@ fun () ->
  let dir = temp_dir () in
  let source = notebook [ lr; "let y = lr *. 2." ] in
  with_live ~dir source (fun l ->
      posted l "/run" "0";
      settle l;
      set l "lr" "0.5";
      settle l);
  ignore (stored dir source);
  let file = read (Filename.concat dir "nb.md") in
  contains ~sub:"val lr : float = 0.001" file;
  contains ~sub:"val y : float = 0.002" file;
  not_contains ~sub:"quill.input" file;
  not_contains ~sub:"0.5" file

(* A value set runs from the first cell that read its input, keeps the cells
   above, and marks the outputs it reaches off the file, naming the input; its
   default clears the marks. *)
let input_runs =
  test "A value set runs from the first cell that read it" @@ fun () ->
  let dir = temp_dir () in
  with_live ~dir (notebook [ counting; lr; "let y = lr *. 2." ]) @@ fun l ->
  posted l "/run" "0";
  settle l;
  set l "lr" "0.5";
  settle l;
  equal ~msg:"runs of the cell above" string "x"
    (read (Filename.concat dir "runs"));
  (match cells (page l) with
  | [ above; read; below ] ->
      equal ~msg:"the cell above is marked" bool false (marked above);
      contains ~sub:"val lr : float = 0.5" read;
      contains ~sub:"val y : float = 1." below;
      List.iter
        (fun c ->
          contains ~sub:off_file c;
          contains ~sub:"lr = 0.5 here; the file has 0.001" c)
        [ read; below ]
  | cs -> failf "the page has %d cells" (List.length cs));
  set l "lr" "0.001";
  settle l;
  equal ~msg:"runs of the cell above" string "x"
    (read (Filename.concat dir "runs"));
  match cells (page l) with
  | [ _; read; below ] ->
      equal ~msg:"marked" (list bool) [ false; false ]
        (List.map marked [ read; below ]);
      contains ~sub:"val y : float = 0.002" below
  | cs -> failf "the page has %d cells" (List.length cs)

(* Values belong to the session: an edit and Run fresh read them. *)
let input_kept =
  test "A value set outlives an edit and Run fresh" @@ fun () ->
  let dir = temp_dir () in
  with_live ~dir (notebook [ lr; "let y = lr *. 2." ]) @@ fun l ->
  posted l "/run" "0";
  settle l;
  set l "lr" "0.5";
  settle l;
  write (Filename.concat dir "nb.md") (notebook [ lr; "let y = lr *. 3." ]);
  settle l;
  (match cells (page l) with
  | [ _; below ] ->
      contains ~sub:"val y : float = 1.5" below;
      contains ~sub:off_file below
  | cs -> failf "the page has %d cells" (List.length cs));
  posted l "/fresh" "";
  settle l;
  match cells (page l) with
  | [ read; below ] ->
      contains ~sub:"val lr : float = 0.5" read;
      contains ~sub:"val y : float = 1.5" below
  | cs -> failf "the page has %d cells" (List.length cs)

(* The page shows a control for each input a cell read, and a value posted from
   it runs the notebook. *)
let input_control =
  test "The page shows a control, a value set runs, and a value refused says so"
  @@ fun () ->
  with_live (notebook [ lr ]) @@ fun l ->
  let e = events l in
  Fun.protect ~finally:(fun () -> close_events e) @@ fun () ->
  opened e;
  posted l "/run" "0";
  let _, ran = until e (printed "val lr : float = 0.001") in
  contains ~sub:"data-input=\"lr\"" ran;
  contains ~sub:"type=\"range\"" ran;
  contains ~sub:"value=\"0.001\"" ran;
  set l "lr" "0.25";
  let _, again = until e (printed "val lr : float = 0.25") in
  contains ~sub:"value=\"0.25\"" again;
  set l "lr" "1.5";
  let _, refused = until e (printed "val lr : float = 0.001") in
  contains ~sub:"value=\"1.5\"" refused;
  contains ~sub:"1.5 is outside 0..1; using the default" refused;
  settle l

(* A cell whose runner dies after a read still shows the read, its control and
   its mark. *)
let input_died =
  test "A cell that exits after reading an input shows the read" @@ fun () ->
  let source =
    "let () = Printf.printf \"lr=%g\\n%!\" (Quill2.Input.float ~min:0. ~max:1. \
     ~default:0.001 \"lr\"); exit 0"
  in
  with_live (notebook [ source ]) @@ fun l ->
  set l "lr" "0.5";
  posted l "/run" "0";
  settle l;
  match cells (page l) with
  | [ c ] ->
      contains ~sub:"lr=0.5" c;
      contains ~sub:"data-input=\"lr\"" c;
      contains ~sub:"lr = 0.5 here; the file has 0.001" c
  | cs -> failf "the page has %d cells" (List.length cs)

(* A cell that read an input before a value was set, and that no run read again,
   says so, and its control shows the value set. *)
let input_stopped =
  test "A cell stopped after a value was set for what it read says so"
  @@ fun () ->
  let source =
    lr
    ^ "\n\
       let () = print_string \"before\\n\"; flush stdout; while true do () done"
  in
  with_live (notebook [ source ]) @@ fun l ->
  let e = events l in
  Fun.protect ~finally:(fun () -> close_events e) @@ fun () ->
  opened e;
  posted l "/run" "0";
  ignore (until e (printed "before\n</samp>"));
  set l "lr" "0.5";
  posted l "/stop" "";
  settle l;
  match cells (page l) with
  | [ c ] ->
      contains ~sub:"data-mark=\"stale\"" c;
      contains ~sub:"lr was set to 0.5" c;
      contains ~sub:"value=\"0.5\"" c
  | cs -> failf "the page has %d cells" (List.length cs)

(* An edit below a reader that a Stop left stale runs from the reader. The
   reader spins on its first run only. *)
let input_edit_below =
  test "An edit below a stale reader runs from the reader" @@ fun () ->
  let reader =
    lr
    ^ "\n\
       let () = print_string \"before\\n\"; flush stdout; if not \
       (Sys.file_exists \"ran\") then (close_out (open_out \"ran\"); while \
       true do () done)"
  in
  with_live (notebook [ reader; "let y = 1"; "let z = lr *. 2." ]) @@ fun l ->
  let e = events l in
  Fun.protect ~finally:(fun () -> close_events e) @@ fun () ->
  opened e;
  posted l "/run" "0";
  ignore (until e (printed "before\n</samp>"));
  set l "lr" "0.5";
  posted l "/stop" "";
  settle l;
  write
    (Filename.concat l.dir "nb.md")
    (notebook [ reader; "let y = 1"; "let z = lr *. 3." ]);
  settle l;
  match cells (page l) with
  | [ read; _; below ] ->
      contains ~sub:"val lr : float = 0.5" read;
      contains ~sub:"val z : float = 1.5" below;
      not_contains ~sub:"data-mark=\"stale\"" below
  | cs -> failf "the page has %d cells" (List.length cs)

(* A value set while its reader runs, before the read, runs the reader again
   once it ends. The cell blocks on [gate] its first time only. *)
let input_during =
  test "A value set while its reader runs, before it read, runs it again"
  @@ fun () ->
  let gate = Filename.concat (temp_dir ()) "gate" in
  Unix.mkfifo gate 0o600;
  let source =
    strf
      "let () = print_string \"before\\n\"; flush stdout; if Sys.file_exists \
       %S then (ignore (input_line (open_in %S)); Sys.remove %S)\n\
       %s"
      gate gate gate lr
  in
  with_live (notebook [ source ]) @@ fun l ->
  let e = events l in
  Fun.protect ~finally:(fun () -> close_events e) @@ fun () ->
  opened e;
  posted l "/run" "0";
  ignore (until e (printed "<samp>before"));
  set l "lr" "0.5";
  open_gate gate;
  settle l;
  match cells (page l) with
  | [ c ] ->
      contains ~sub:"val lr : float = 0.5" c;
      contains ~sub:"lr = 0.5 here; the file has 0.001" c
  | cs -> failf "the page has %d cells" (List.length cs)

(* A cell that counts its runs in the file [runs], and warns. *)
let counted =
  "let () = Out_channel.with_open_gen [ Open_append; Open_creat ] 0o644 \
   \"runs\" (fun oc -> output_char oc 'x')\n\
   let f a = let b = 1 in a"

let blocked =
  test "A cell that fails blocks the cells below it" @@ fun () ->
  with_live (notebook [ "let a = 1"; breaking; "let b = 2" ]) @@ fun l ->
  posted l "/run" "0";
  settle l;
  match cells (page l) with
  | [ a; _; b ] ->
      equal ~msg:"the first cell is marked" bool false (marked a);
      contains ~sub:"data-mark=\"blocked\"" b
  | cs -> failf "the page has %d cells" (List.length cs)

let prose_above =
  test "Prose added above a cell keeps it, as a fresh run shows it" @@ fun () ->
  let before = [ (0, "let y = 1"); (0, counted) ] in
  let dir = temp_dir () in
  let after, live =
    with_live ~dir (of_model before) @@ fun l ->
    posted l "/run" "0";
    settle l;
    let after = save l [ (0, "let y = 1"); (2, counted) ] in
    let live = cells (page l) in
    equal ~msg:"runs of cell 3" string "x" (read (Filename.concat dir "runs"));
    (after, live)
  in
  equal (list bool) [ false; false; false ] (List.map marked live);
  equal (list string) (stored dir (of_model after)) live

let () =
  exit
    (run "quill_live"
       [
         access;
         images;
         group "Limits" [ over_limits; connections; closed_streams; dropped ];
         group "Events" [ stream_start; stream_edit ];
         group "Streaming" [ streaming; replacing ];
         group "Stopping" [ stopping; stop_before; stop_late; second_stop ];
         group "Runs" [ fresh_is_run; blocked; prose_above; unmarked_is_fresh ];
         group "Inputs"
           [
             run_defaults;
             input_runs;
             input_kept;
             input_control;
             input_died;
             input_stopped;
             input_edit_below;
             input_during;
           ];
       ])
