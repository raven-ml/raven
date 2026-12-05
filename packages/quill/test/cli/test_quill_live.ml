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

(* [loopback ()] skips the test when the system refuses a socket on the
   loopback, the only place quill serves a page: opam's sandbox on macOS refuses
   every IP socket. Any other answer leaves the test to fail. *)
let loopback () =
  let s = Unix.socket ~cloexec:true PF_INET SOCK_STREAM 0 in
  Fun.protect ~finally:(fun () -> Unix.close s) @@ fun () ->
  match Unix.bind s (ADDR_INET (Unix.inet_addr_loopback, 0)) with
  | () -> ()
  | exception Unix.Unix_error (((EPERM | EACCES) as e), _, _) ->
      skip
        ~reason:
          ("the system refuses a socket on the loopback: "
         ^ Unix.error_message e)
        ()

(* [with_live ?dir ?files ?limits source f] serves the notebook [source] as
   [nb.md] in [dir], beside [files], under [limits], and closes it when [f]
   returns or raises. *)
let with_live ?(dir = temp_dir ()) ?(files = []) ?limits source f =
  loopback ();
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

let find_from s i sub =
  let n = String.length sub in
  let rec go i =
    if i + n > String.length s then None
    else if String.sub s i n = sub then Some i
    else go (i + 1)
  in
  go i

let at s i sub =
  i + String.length sub <= String.length s
  && String.sub s i (String.length sub) = sub

(* [element_end page a] is the end of the [<div>] that starts at [a], with the
   newline after it, or [None]. Outputs are escaped, so every [<div] in a cell
   opens an element. *)
let element_end page a =
  let close = "</div>\n" in
  let rec go i depth =
    if i >= String.length page then None
    else if at page i "<div" then go (i + 4) (depth + 1)
    else if at page i close then
      if depth = 1 then Some (i + String.length close)
      else go (i + String.length close) (depth - 1)
    else go (i + 1) depth
  in
  go a 0

(* [cells page] is the element of each cell in the HTML [page]. *)
let cells page =
  let rec go i acc =
    match find_from page 0 (cell_start i) with
    | None -> List.rev acc
    | Some a -> (
        match element_end page a with
        | None -> failf "cell %d of the page does not end" i
        | Some b -> go (i + 1) (String.sub page a (b - a) :: acc))
  in
  go 0 []

(* [cut element start stop] is [element] without each run from [start] to the
   next [stop]. *)
let rec cut element start stop =
  match find_from element 0 start with
  | None -> element
  | Some a -> (
      match find_from element a stop with
      | None -> failf "%S does not end in %S" start element
      | Some b ->
          let b = b + String.length stop in
          cut
            (String.sub element 0 a
            ^ String.sub element b (String.length element - b))
            start stop)

(* [cut_attr element start] is [element] without each attribute that starts with
   [start], such as an error's [id]. *)
let rec cut_attr element start =
  match find_from element 0 start with
  | None -> element
  | Some a ->
      let b = String.index_from element (a + String.length start) '"' + 1 in
      cut_attr
        (String.sub element 0 a
        ^ String.sub element b (String.length element - b))
        start

(* [text_of html] is the text of [html], its tags removed and its character
   references read. *)
let text_of html =
  let b = Buffer.create (String.length html) in
  let rec go i =
    if i < String.length html then
      match html.[i] with
      | '<' -> go (String.index_from html i '>' + 1)
      | '&' ->
          let j = String.index_from html i ';' in
          Buffer.add_string b
            (match String.sub html (i + 1) (j - i - 1) with
            | "amp" -> "&"
            | "lt" -> "<"
            | "gt" -> ">"
            | "quot" -> "\""
            | e -> failf "unexpected &%s;" e);
          go (j + 1)
      | c ->
          Buffer.add_char b c;
          go (i + 1)
  in
  go 0;
  Buffer.contents b

(* [plain_code element] is [element] with its code highlighted as a static page
   does, without the underline of its error. *)
let plain_code element =
  let open_code = "<pre class=\"code\"" and close = "</code></pre>" in
  match find_from element 0 open_code with
  | None -> element
  | Some a ->
      let b = Option.get (find_from element a close) in
      let start = String.index_from element a '>' + 1 in
      let code = String.sub element start (b - start) in
      let source = text_of code in
      String.sub element 0 a
      ^ "<pre class=\"code\"><code class=\"language-ocaml\">"
      ^ Quill_html.highlight source
      ^ String.sub element b (String.length element - b)

(* [outputs element] is [element] as a run's page shows it: without the controls
   of inputs, the time its run took, the cell's actions and the links to its
   error, which a live page shows and a run never stores, and with its code a
   tab stop. *)
let outputs element =
  let element = plain_code element in
  let element = cut_attr element " aria-describedby=\"" in
  let element = cut_attr element " id=\"error-" in
  let element = cut element "<div class=\"input\"" "</div>\n" in
  let element = cut element "<span class=\"tools\">" "</button></span>" in
  let element = cut element "<span class=\"time\">" "</span>" in
  let element = cut element "<p class=\"state\"></p>\n" "\n" in
  let element = cut element "<div class=\"insert\">" "</div>\n" in
  let group = " role=\"group\" aria-label=\"" in
  let element =
    match find_from element 0 group with
    | None -> element
    | Some i -> (
        match find_from element (i + String.length group) "\"" with
        | None -> element
        | Some j ->
            String.sub element 0 i
            ^ String.sub element (j + 1) (String.length element - j - 1))
  in
  let code = "<pre class=\"code\"" in
  match find_from element 0 code with
  | None -> element
  | Some i ->
      let j = i + String.length code in
      String.sub element 0 j ^ " tabindex=\"0\""
      ^ String.sub element j (String.length element - j)

let marked element =
  let head = String.sub element 0 (String.index element '\n') in
  Option.is_some (find_from head 0 "data-mark=")

(* [mark_of element] is the cell's [data-mark], or [""]. *)
let mark_of element =
  let head = String.sub element 0 (String.index element '\n') in
  let attr = "data-mark=\"" in
  match find_from head 0 attr with
  | None -> ""
  | Some i ->
      let i = i + String.length attr in
      String.sub head i (String.index_from head i '"' - i)

let page l =
  let r = get l "/" in
  equal ~msg:"the page is served" int 200 r.status;
  r.body

let settle l = Quill_cli.settle l.live
let nb l = Filename.concat l.dir "nb.md"

let parse_nb l =
  match Quill_doc.of_string ~file:(nb l) (read (nb l)) with
  | Ok t -> t
  | Error _ -> failf "%S does not read" (read (nb l))

(* The digest the page holds of the bytes it was shown. *)
let hex s = Digest.BLAKE128.to_hex (Digest.BLAKE128.string s)

(* [edit_raw l ?run ?digest i source] is the request that writes [source] as
   cell [i]'s, from 0, against the bytes [digest] names: those of the file now
   by default. *)
let edit_raw l ?(run = false) ?digest i source =
  let digest = match digest with Some d -> d | None -> hex (read (nb l)) in
  request l
    ~headers:[ ("Origin", origin l); ("X-Quill-Token", l.token) ]
    ~body:source "POST"
    (strf "/edit?cell=%d&digest=%s%s" i digest (if run then "&run" else ""))

let edit l ?run ?digest i source =
  exchange l.port (edit_raw l ?run ?digest i source)

(* [cell_op l ?digest ?above op i] adds an empty cell below cell [i], from 0, or
   above it when [above], when [op] is ["add"], and deletes cell [i] when it is
   ["delete"], against the bytes [digest] names: those of the file now by
   default. *)
let cell_op l ?digest ?(above = false) op i =
  let digest = match digest with Some d -> d | None -> hex (read (nb l)) in
  exchange l.port
    (request l
       ~headers:[ ("Origin", origin l); ("X-Quill-Token", l.token) ]
       ~body:"" "POST"
       (strf "/%s?cell=%d&digest=%s%s" op i digest
          (if above then "&above" else "")))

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
    send_buffer = None;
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

(* The buffers of a page's connection: its receive buffer, set before it
   connects so that the window it offers stays small, and the server's send
   buffer, large enough that loopback fills both at once. Linux doubles a buffer
   it is given, and macOS raises a loopback receive buffer to about 20 segments,
   320 KiB. *)
let receive_buffer = 4096
let send_buffer = 65_536

(* The bytes a server's channel holds before it writes. *)
let channel = 65_536

(* More bytes than the buffers and the channel hold. The stream sends fewer
   events the less often it wakes, but its last event alone holds the cell's
   whole output, so a write of it waits and the page is dropped however few
   events it sends. *)
let unbuffered = 1 lsl 20

let dropped =
  test ~timeout:30. "A page that does not read its events is dropped"
  @@ fun () ->
  let limits =
    { small with head = 30.; connections = 2; send_buffer = Some send_buffer }
  in
  with_live ~limits
    (notebook [ strf "let () = print_string (String.make %d 'x')" unbuffered ])
  @@ fun l ->
  let e = Unix.socket ~cloexec:true PF_INET SOCK_STREAM 0 in
  Unix.setsockopt_int e SO_RCVBUF receive_buffer;
  Unix.connect e (ADDR_INET (Unix.inet_addr_loopback, l.port));
  less ~msg:"the page's receive buffer" int
    ~than:(unbuffered - channel - (2 * send_buffer))
    (Unix.getsockopt_int e SO_RCVBUF);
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

(* [ran l] holds when the session ran anything, as the status a stream starts
   with says. *)
let ran l =
  let e = events l in
  Fun.protect ~finally:(fun () -> close_events e) @@ fun () ->
  opened e;
  ignore (event e : string * string);
  ignore (event e : string * string);
  let _, status = event e in
  not (String.ends_with ~suffix:"Nothing has run." status)

(* Descriptors. [inherited ()] is the descriptors above 2 that a process started
   now holds, as it lists them itself. *)
let fds = Filename.concat (Sys.getcwd ()) "fds.exe"

let inherited () =
  let ic = Unix.open_process_args_in fds [| fds |] in
  let out = In_channel.input_all ic in
  match Unix.close_process_in ic with
  | WEXITED 0 ->
      List.filter_map int_of_string_opt (String.split_on_char '\n' out)
  | _ -> failf "the process that lists its descriptors failed: %s" out

(* [leaked f] is the descriptors that a process started by the [probe] [f] calls
   holds, and one started before [f] did not. *)
let leaked f =
  if Sys.win32 then
    skip ~reason:"a Windows process inherits handles, not descriptors" ();
  let before = inherited () in
  f (fun () -> List.filter (fun n -> not (List.mem n before)) (inherited ()))

(* A page's connection, its stream of events, and the server's own socket and
   pipes stay out of a process started while they are open. *)
let descriptors =
  test "A page's descriptors stay out of the processes started meanwhile"
  @@ fun () ->
  let found =
    leaked @@ fun probe ->
    with_live (notebook [ "let x = 1" ]) @@ fun l ->
    let e = events l in
    Fun.protect ~finally:(fun () -> close_events e) @@ fun () ->
    opened e;
    ignore (until e (fun (n, _) -> n = "status"));
    probe ()
  in
  equal (list int) [] found

let stream_start =
  test "The stream starts with the digest, the page and the status" @@ fun () ->
  with_live (notebook [ "let x = 1" ]) @@ fun l ->
  let e = events l in
  Fun.protect ~finally:(fun () -> close_events e) @@ fun () ->
  opened e;
  equal ~msg:"the digest of the page's bytes" (pair string string)
    ("file", hex (read (nb l)))
    (event e);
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
  test
    "Stop stops the running cell, keeps what it printed, and marks the cells \
     below it off the file"
  @@ fun () ->
  with_live (notebook [ "let x = 1"; spin; "let y = x" ]) @@ fun l ->
  let e = events l in
  Fun.protect ~finally:(fun () -> close_events e) @@ fun () ->
  opened e;
  posted l "/run" "2";
  ignore (until e (printed "<samp>before"));
  posted l "/stop" "";
  settle l;
  let stopped = cells (page l) in
  equal (list string) [ ""; "stopped"; "stale" ] (List.map mark_of stopped);
  contains ~sub:"<samp>before" (List.nth stopped 1);
  not_contains ~sub:"class=\"error\"" (List.nth stopped 1);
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
  | [ c ] -> equal ~msg:"the mark" string "stopped" (mark_of c)
  | cs -> failf "the page has %d cells" (List.length cs)

(* Runs *)

(* [stored dir source] is the page's cells for what [quill run] stores of the
   notebook [source], run as [nb.md] in [dir], as a live page of [source] shows
   them: in [source], their locations at its lines. *)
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
  let parse text =
    require_ok
      ~pp:(Format.pp_print_list Quill_doc.pp_error)
      (Quill_doc.of_string ~file text)
  in
  let before = parse source in
  let regions =
    List.map
      (fun (c : Quill_doc.cell) -> Quill_doc.placed before c.region)
      (Quill_doc.cells (parse (read file)))
  in
  match
    Quill_html.render
      ~link:(fun d -> Ok { Quill_html.url = d.path; width = None })
      (Quill_doc.with_regions before regions)
  with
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
    List.map outputs (cells (page l))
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
  "let () = x := !x + Quill.Input.int ~min:0 ~max:9 ~default:1 \"n\""

(* A notebook as its cells, each with the paragraphs of prose above it, after a
   first cell that binds [x]. *)
type model = (int * string) list

let prose n = String.concat "" (List.init n (fun _ -> "Some prose.\n\n"))

(* A cell the page added has no line. *)
let fence c =
  if c = failing then "```ocaml {.run .fails}\n" ^ c ^ "\n```\n"
  else if c = "" then "```ocaml {.run}\n```\n"
  else cell c

let of_model (m : model) =
  "# Notebook\n\n" ^ cell "let x = ref 0" ^ "\n"
  ^ String.concat "\n" (List.map (fun (n, c) -> prose n ^ fence c) m)

type action =
  | Run of int
  | Run_all
  | All
  | Stop
  | Edit of int * string
  | Page of int * string * bool
  | Add of int
  | Delete of int
  | Prose of int
  | Fresh
  | Set of string

let pp_action ppf = function
  | Run i -> Format.fprintf ppf "run to %d" i
  | Run_all -> Format.fprintf ppf "run to the last cell"
  | All -> Format.fprintf ppf "run all"
  | Stop -> Format.fprintf ppf "run to the last cell and stop"
  | Edit (i, s) -> Format.fprintf ppf "edit %d to %S" i s
  | Page (i, s, run) ->
      Format.fprintf ppf "edit %d to %S in the page%s" i s
        (if run then ", Shift-Enter" else "")
  | Add i -> Format.fprintf ppf "add a cell below %d in the page" i
  | Delete i -> Format.fprintf ppf "delete %d in the page" i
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
         (3, Gen.map (fun i -> Run i) index);
         (2, Gen.constant Run_all);
         (2, Gen.constant All);
         (1, Gen.constant Stop);
         (3, Gen.map (fun (i, s) -> Edit (i, s)) (Gen.pair index source));
         ( 3,
           Gen.map
             (fun (i, s, run) -> Page (i, s, run))
             (Gen.triple index source Gen.bool) );
         (1, Gen.map (fun i -> Add i) index);
         (1, Gen.map (fun i -> Delete i) index);
         (2, Gen.map (fun i -> Prose i) index);
         (1, Gen.constant Fresh);
         ( 3,
           Gen.map
             (fun v -> Set v)
             (Gen.frequency [ (3, Gen.constant "5"); (1, Gen.constant "1") ]) );
       ])

(* A change the page writes and does not run, which leaves the cells below it
   showing their runs. *)
let unrun =
  Gen.with_pp pp_action
    (Gen.frequency
       [
         (2, Gen.map (fun (i, s) -> Page (i, s, false)) (Gen.pair index source));
         (1, Gen.map (fun i -> Add i) index);
         (1, Gen.map (fun i -> Delete i) index);
       ])

let case =
  Gen.quad
    (Gen.list ~size:(Gen.constant cell_count) source)
    (Gen.list ~size:(Gen.int_range 1 4) action)
    (Gen.option unrun) Gen.bool

(* [bare s] is the notebook [s] without the regions and the stamp a run
   stores. *)
let bare s =
  let rec go = function
    | "" :: ("```output" | "```error") :: rest -> go (region rest)
    | "" :: l :: rest when String.starts_with ~prefix:"<!-- quill " l -> go rest
    | l :: rest -> l :: go rest
    | [] -> []
  and region = function
    | "```" :: rest -> rest
    | _ :: rest -> region rest
    | [] -> []
  in
  String.concat "\n" (go (String.split_on_char '\n' s))

let update l i f = List.mapi (fun j y -> if j = i then f y else y) l

let save l m =
  write (Filename.concat l.dir "nb.md") (of_model m);
  settle l;
  m

(* [page_op l m op i] posts [op] on the page's cell of the model's cell [i], and
   checks that the file is then the model [m]. *)
let page_op l m op i =
  let r = cell_op l op (i + 1) in
  let ok = if op = "delete" then 200 else 204 in
  equal ~msg:(strf "%s is written: %s" op r.body) int ok r.status;
  equal ~msg:"the file" string (of_model m) (bare (read (nb l)));
  settle l;
  m

(* Actions name cells of the model they were drawn for; adds and deletes change
   its length, so an index wraps. *)
let rec act l m action =
  let wrap i = i mod List.length m in
  match action with
  | Run i ->
      posted l "/run" (string_of_int i);
      settle l;
      m
  | Run_all ->
      (* The page's last cell, after the one binding [x]. *)
      posted l "/run" (string_of_int (List.length m));
      settle l;
      m
  | Fresh ->
      posted l "/fresh" "";
      settle l;
      m
  | All ->
      posted l "/all" "";
      settle l;
      m
  | Stop ->
      posted l "/run" (string_of_int (List.length m));
      posted l "/stop" "";
      settle l;
      m
  | Edit (i, s) -> save l (update m i (fun (n, _) -> (n, s)))
  | Page (i, s, run) ->
      (* A page edit writes the source and keeps the info string, which the
         model derives from the source: a [.fails] change is a save. *)
      let i = wrap i in
      if s = failing || snd (List.nth m i) = failing then act l m (Edit (i, s))
      else begin
        let r = edit l ~run (i + 1) (s ^ "\n") in
        equal ~msg:(strf "the edit is written: %s" r.body) int 204 r.status;
        let m = update m i (fun (n, _) -> (n, s)) in
        equal ~msg:"the file" string (of_model m) (bare (read (nb l)));
        settle l;
        m
      end
  | Add i ->
      let i = wrap i in
      page_op l
        (List.concat
           (List.mapi (fun j c -> if j = i then [ c; (0, "") ] else [ c ]) m))
        "add" i
  | Delete i when wrap i = List.length m - 1 ->
      (* The model holds no prose below its last cell. *)
      act l m (Run 0)
  | Delete i ->
      (* The deleted cell's prose stays, above the next cell. *)
      let i = wrap i in
      let n, _ = List.nth m i in
      let m = List.filteri (fun j _ -> j <> i) m in
      page_op l (update m i (fun (k, c) -> (k + n, c))) "delete" i
  | Prose i -> save l (update m i (fun (n, c) -> (n + 1, c)))
  | Set v ->
      set l "n" v;
      settle l;
      m

let unmarked_is_fresh =
  prop "An unmarked output is a fresh run's" ~count:25 case
  @@ fun (start, actions, last, from_store) ->
  (* A notebook that reads an input runs, then sets it; a case may end on a run,
     then a change the page does not run. *)
  let actions =
    if List.mem reading start then actions @ [ Run_all; Set "5" ] else actions
  in
  let actions =
    match last with Some a -> actions @ [ Run_all; a ] | None -> actions
  in
  cover "the page ends on a change it did not run" (Option.is_some last);
  (* A file [quill run] stored, its stamp current, opens with its outputs. *)
  let from_store = from_store && not (List.mem breaking start) in
  cover "the page opens a file a run stored" from_store;
  let start = List.map (fun c -> (0, c)) start in
  let dir = temp_dir () in
  if from_store then ignore (stored dir (of_model start));
  let opened =
    if from_store then read (Filename.concat dir "nb.md") else of_model start
  in
  let final, live, ran =
    with_live ~dir opened @@ fun l ->
    let final = List.fold_left (act l) start actions in
    (final, cells (page l), ran l)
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
  (* Locations count the file's lines, stored outputs included: the reference
     runs the file the page left, up to its breaking cell. *)
  let reference =
    let file = Filename.concat dir "nb.md" in
    let text = read file in
    match (from_store, breaks) with
    | false, _ -> of_model above
    | true, None -> text
    | true, Some k ->
        let doc =
          require_ok
            ~pp:(Format.pp_print_list Quill_doc.pp_error)
            (Quill_doc.of_string ~file text)
        in
        String.sub text 0 (Quill_doc.cell_end doc (k - 1)) ^ "\n"
  in
  let fresh = stored dir reference in
  cover "a cell is marked" (List.exists marked live);
  cover "the page edited a cell"
    (List.exists
       (function Page (_, s, _) -> s <> failing | _ -> false)
       actions);
  cover "the page added or deleted a cell"
    (List.exists (function Add _ | Delete _ -> true | _ -> false) actions);
  cover "a set reached a cell that read it"
    (List.exists (fun c -> Option.is_some (find_from c 0 "n = 5 here")) live);
  cover "a cell that ran is unmarked"
    (List.exists
       (fun c -> (not (marked c)) && Option.is_some (find_from c 0 "<samp>"))
       live);
  (* Before any run, a cell without outputs shows none of a run's, and Law 1
     says nothing of it. *)
  let counts c =
    ran
    || Option.is_none (find_from (outputs c) 0 "<div class=\"outputs\"></div>")
  in
  let compared = List.filteri (fun i _ -> i < List.length fresh) live in
  List.iteri
    (fun i (live, fresh) ->
      if (not (marked live)) && counts live then
        equal ~msg:(strf "cell %d" i) string fresh (outputs live))
    (List.combine compared fresh);
  match breaks with
  | None -> ()
  | Some k ->
      (* A failure a change made stale blocks nothing: the cells below it are
         stale too. *)
      let failed =
        let c = List.nth live k in
        Option.is_some (find_from c 0 "Exception: Failure")
        && Option.is_none (find_from c 0 "data-mark=\"stale\"")
      in
      let below = List.filteri (fun i _ -> i > k) live in
      cover "a cell below a failure is blocked" (failed && below <> []);
      List.iteri
        (fun i c ->
          let msg = strf "cell %d, below the failing cell %d" (k + 1 + i) k in
          if failed then contains ~msg ~sub:"data-mark=\"blocked\"" c
          else equal ~msg bool true (marked c || not (counts c)))
        below

(* Signals. Interrupted, terminated or hung up, [quill open] kills the page's
   runner and exits with 130. *)

(* Code for a cell that writes the runner's pid to the file [pid] of the
   notebook's directory: the shell [Sys.command] starts is the runner's
   child. *)
let write_pid =
  "ignore (Sys.command \"echo $PPID > pid.tmp && mv pid.tmp pid\")"

(* [runner_pid dir] is the pid a cell wrote with [write_pid], once written. *)
let rec runner_pid dir =
  let path = Filename.concat dir "pid" in
  if Sys.file_exists path then int_of_string (String.trim (read path))
  else (
    Unix.sleepf 0.01;
    runner_pid dir)

(* [gone pid] is [true] when no process has the pid [pid]. *)
let gone pid =
  match Unix.kill pid 0 with
  | () -> false
  | exception Unix.Unix_error (ESRCH, _, _) -> true

let status =
  Testable.make
    ~pp:(fun ppf -> function
      | Unix.WEXITED n -> Format.fprintf ppf "exited %d" n
      | WSIGNALED s -> Format.fprintf ppf "killed by signal %d" s
      | WSTOPPED s -> Format.fprintf ppf "stopped by signal %d" s)
    ~equal:( = )

(* quill's exit code when told to stop. *)
let interrupted = 130

(* [quill_open dir f] starts [quill open] on [nb.md] in [dir] and calls [f] on
   its pid and the line it prints. If [f] leaves it running, quill is
   terminated, which kills its runner. *)
let quill_open dir f =
  let r, w = Unix.pipe ~cloexec:true () in
  let pid =
    Unix.create_process runner
      [| runner; "open"; Filename.concat dir "nb.md" |]
      Unix.stdin w Unix.stderr
  in
  Unix.close w;
  let ic = Unix.in_channel_of_descr r in
  let finally () =
    close_in_noerr ic;
    match Unix.waitpid [ WNOHANG ] pid with
    | 0, _ ->
        Unix.kill pid Sys.sigterm;
        ignore (Unix.waitpid [] pid)
    | _ -> ()
    | exception Unix.Unix_error (ECHILD, _, _) -> ()
  in
  Fun.protect ~finally @@ fun () ->
  match input_line ic with
  | line -> f pid line
  | exception End_of_file -> failf "quill open printed no address"

let signalled =
  cases "quill open, told to stop, kills the runner and exits" ~id:fst
    [
      ("interrupted", Sys.sigint);
      ("terminated", Sys.sigterm);
      ("hung up", Sys.sighup);
    ]
  @@ fun (_, signal) ->
  loopback ();
  let dir = temp_dir () in
  write
    (Filename.concat dir "nb.md")
    (notebook [ write_pid ^ "; while true do () done" ]);
  quill_open dir @@ fun pid line ->
  (* The token is 32 lowercase hex digits: [rest] is what follows them. *)
  let port, token, rest =
    Scanf.sscanf line "quill: http://127.0.0.1:%d/?t=%[0-9a-f]%s%!"
      (fun p t rest -> (p, t, rest))
  in
  equal ~msg:"the token's hex digits" int 32 (String.length token);
  equal ~msg:"after the token" string "" rest;
  let host = strf "127.0.0.1:%d" port in
  let run =
    exchange port
      (strf
         "POST /run HTTP/1.1\r\n\
          Host: %s\r\n\
          Origin: http://%s\r\n\
          X-Quill-Token: %s\r\n\
          Content-Length: 1\r\n\
          \r\n\
          0"
         host host token)
  in
  equal ~msg:"/run is accepted" int 204 run.status;
  let r = runner_pid dir in
  Fun.protect ~finally:(fun () -> if not (gone r) then Unix.kill r Sys.sigkill)
  @@ fun () ->
  Unix.kill pid signal;
  let _, ended = Unix.waitpid [] pid in
  equal status (WEXITED interrupted) ended;
  equal ~msg:"the runner is gone" bool true (gone r)

(* Inputs *)

let lr = "let lr = Quill.Input.float ~min:0. ~max:1. ~default:0.001 \"lr\""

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
      posted l "/run" "1";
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
  posted l "/run" "2";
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
  posted l "/run" "1";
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
    "let () = Printf.printf \"lr=%g\\n%!\" (Quill.Input.float ~min:0. ~max:1. \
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
  posted l "/run" "2";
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
  posted l "/run" "2";
  settle l;
  match cells (page l) with
  | [ a; _; b ] ->
      equal ~msg:"the first cell is marked" bool false (marked a);
      contains ~sub:"data-mark=\"blocked\"" b;
      contains ~sub:"<span class=\"why\" id=\"why-2\">Blocked by cell 2</span>"
        b
  | cs -> failf "the page has %d cells" (List.length cs)

let prose_above =
  test "Prose added above a cell keeps it, as a fresh run shows it" @@ fun () ->
  let before = [ (0, "let y = 1"); (0, counted) ] in
  let dir = temp_dir () in
  let after, live =
    with_live ~dir (of_model before) @@ fun l ->
    posted l "/run" "2";
    settle l;
    let after = save l [ (0, "let y = 1"); (2, counted) ] in
    let live = List.map outputs (cells (page l)) in
    equal ~msg:"runs of cell 3" string "x" (read (Filename.concat dir "runs"));
    (after, live)
  in
  equal (list bool) [ false; false; false ] (List.map marked live);
  equal (list string) (stored dir (of_model after)) live

(* Editing *)

(* A notebook as lines: prose, blank lines and cells, whose fences are of either
   character, 3 to 5 of it, indented 0 to 3 spaces, some with a region, some
   right after a cell or right before one, all in one line ending, with or
   without a final newline and a stamp. *)
type fenced = {
  indent : int;
  fence : string;
  lines : string list;  (** The source's lines. *)
  region : bool;
}

type item = Text of string | Cell of fenced
type shape = { nl : string; items : item list; final : bool }

(* The cell the page adds. *)
let added = { indent = 0; fence = "```"; lines = []; region = false }

let fenced_cells sh =
  List.filter_map (function Cell f -> Some f | Text _ -> None) sh.items

let lines_of = function
  | Text s -> [ s ]
  | Cell f ->
      let pad = String.make f.indent ' ' in
      let written l = if l = "" then "" else pad ^ l in
      ((pad ^ f.fence ^ "ocaml {.run}") :: List.map written f.lines)
      @ [ pad ^ f.fence ]
      @ if f.region then [ ""; "```output"; "1"; "```" ] else []

let render sh =
  String.concat sh.nl (List.concat_map lines_of sh.items)
  ^ if sh.final then sh.nl else ""

(* [prose s] is the HTML of the blocks of the notebook [s] other than its cells,
   if it reads. *)
let prose s =
  match Quill_doc.of_string ~file:"nb.md" s with
  | Error _ -> None
  | Ok t ->
      let doc = Quill_doc.doc t in
      let keep = function
        | Quill_doc.Cell _ | Cmarkit.Block.Blank_line _ -> false
        | _ -> true
      in
      let bs =
        match Cmarkit.Doc.block doc with
        | Cmarkit.Block.Blocks (bs, _) -> bs
        | b -> [ b ]
      in
      let block =
        Cmarkit.Block.Blocks (List.filter keep bs, Cmarkit.Meta.none)
      in
      let doc = Cmarkit.Doc.make ~defs:(Cmarkit.Doc.defs doc) block in
      Some (Cmarkit_html.of_doc ~safe:false doc)

(* [reads sh] holds when the bytes of [sh] read as its cells. *)
let reads sh =
  match Quill_doc.of_string ~file:"nb.md" (render sh) with
  | Error _ -> false
  | Ok t ->
      let as_read (c : Quill_doc.cell) = (c.source, List.length c.region.outputs)
      and as_drawn f =
        ( String.concat "" (List.map (fun l -> l ^ "\n") f.lines),
          if f.region then 1 else 0 )
      in
      List.equal ( = )
        (List.map as_read (Quill_doc.cells t))
        (List.map as_drawn (fenced_cells sh))

let pool =
  [
    "let x = 1";
    "";
    "  let y = 2";
    "(* ``` ~~~ *)";
    "\tlet z = 3";
    "``";
    "```";
    "~~~~";
    "   ```";
    "    ```";
    "```  ";
  ]

let lines = Gen.list ~size:(Gen.int_range 0 3) (Gen.of_list pool)

let fenced =
  Gen.map
    (fun ((indent, c, extra), (lines, region)) ->
      { indent; fence = String.make (3 + extra) c; lines; region })
    (Gen.pair
       (Gen.triple (Gen.int_range 0 3)
          (Gen.of_list [ '`'; '~' ])
          (Gen.int_range 0 2))
       (Gen.pair lines Gen.bool))

(* Prose that a cell between keeps apart: paragraphs, list items and their
   continuations, indented code and quotes. *)
let prose_lines =
  Gen.list ~size:(Gen.int_range 0 3)
    (Gen.of_list
       [ ""; ""; "Some prose."; "- item"; "  more"; "    code"; "> quote" ])

let stamp = "<!-- quill " ^ String.make 32 '0' ^ " -->"

let shape =
  Gen.such_that reads
    (Gen.map
       (fun ((nl, chunks, tail), (stamped, final)) ->
         let chunk (text, f) = List.map (fun s -> Text s) text @ [ Cell f ] in
         let items =
           (Text "# Notebook" :: List.concat_map chunk chunks)
           @ List.map (fun s -> Text s) tail
           @ if stamped then [ Text ""; Text stamp ] else []
         in
         { nl; items; final })
       (Gen.pair
          (Gen.triple
             (Gen.of_list [ "\n"; "\r\n" ])
             (Gen.list ~size:(Gen.int_range 1 4) (Gen.pair prose_lines fenced))
             prose_lines)
          (Gen.pair Gen.bool Gen.bool)))

(* Operations name a cell by an index that wraps, since adds and deletes change
   the count. *)
type op =
  | Source of int * string list
  | Add of int
  | Above of int
  | Delete of int

let pp_op ppf = function
  | Source (i, ls) ->
      Format.fprintf ppf "cell %d to %S" i (String.concat "\n" ls)
  | Add i -> Format.fprintf ppf "add below %d" i
  | Above i -> Format.fprintf ppf "add above %d" i
  | Delete i -> Format.fprintf ppf "delete %d" i

let op =
  let i = Gen.int_range 0 3 in
  Gen.frequency
    [
      (3, Gen.map (fun (i, ls) -> Source (i, ls)) (Gen.pair i lines));
      (1, Gen.map (fun i -> Add i) i);
      (1, Gen.map (fun i -> Above i) i);
      (2, Gen.map (fun i -> Delete i) i);
    ]

let splice_case =
  Gen.with_pp
    (fun ppf (sh, ops) ->
      Format.fprintf ppf "%S, then %a" (render sh)
        (Format.pp_print_list pp_op)
        ops)
    (Gen.pair shape (Gen.list ~size:(Gen.int_range 1 6) op))

(* [at sh i] is the position in [sh.items] of its cell [i], from 0. *)
let at sh i =
  let rec go p n = function
    | Cell _ :: _ when n = i -> p
    | Cell _ :: rest -> go (p + 1) (n + 1) rest
    | Text _ :: rest -> go (p + 1) n rest
    | [] -> invalid_arg "at"
  in
  go 0 0 sh.items

let blank = function Text "" -> true | _ -> false

(* [changed op sh] is [sh] with the change [op] makes to its lines. A deleted
   cell takes the blank lines above it when a blank line or the end follows it,
   and leaves them when a line of text does. *)
let changed op sh =
  let items = Array.of_list sh.items in
  let n = Array.length items in
  let keep first last =
    List.filteri (fun j _ -> j < first || j > last) sh.items
  in
  match op with
  | Source (i, lines) ->
      let p = at sh i in
      let items =
        List.mapi
          (fun j it ->
            match it with Cell f when j = p -> Cell { f with lines } | _ -> it)
          sh.items
      in
      { sh with items }
  | Add i ->
      let p = at sh i in
      let items =
        List.concat
          (List.mapi
             (fun j it -> if j = p then [ it; Text ""; Cell added ] else [ it ])
             sh.items)
      in
      { sh with items }
  | Above i ->
      let p = at sh i in
      let items =
        List.concat
          (List.mapi
             (fun j it -> if j = p then [ Cell added; Text ""; it ] else [ it ])
             sh.items)
      in
      { sh with items }
  | Delete i ->
      let p = at sh i in
      if p + 1 < n && not (blank items.(p + 1)) then
        { sh with items = keep p p }
      else
        let rec up q = if q > 0 && blank items.(q - 1) then up (q - 1) else q in
        { sh with items = keep (up p) p }

(* [step l sh op] applies [op] through the page: it is written when the cells
   then read as changed and every other block as before, and refused, the file
   untouched, otherwise. *)
let step l sh op =
  let n = List.length (fenced_cells sh) in
  if n = 0 then sh
  else
    let op =
      match op with
      | Source (i, ls) -> Source (i mod n, ls)
      | Add i -> Add (i mod n)
      | Above i -> Above (i mod n)
      | Delete i -> Delete (i mod n)
    in
    let r =
      match op with
      | Source (i, ls) ->
          edit l i (String.concat "" (List.map (fun l -> l ^ "\n") ls))
      | Add i -> cell_op l "add" i
      | Above i -> cell_op l "add" i ~above:true
      | Delete i -> cell_op l "delete" i
    in
    let sh' = changed op sh in
    let kept = reads sh' && prose (render sh') = prose (render sh) in
    let kind =
      match op with
      | Source _ -> "an edit"
      | Add _ | Above _ -> "an add"
      | Delete _ -> "a delete"
    in
    cover (kind ^ " is written") kept;
    cover "an edit is refused" ((not kept) && kind = "an edit");
    cover "a delete is refused" ((not kept) && kind = "a delete");
    cover "a change in CRLF is written" (kept && sh.nl = "\r\n");
    cover "a change without a final newline is written" (kept && not sh.final);
    if kept then begin
      let ok = if kind = "a delete" then 200 else 204 in
      equal ~msg:(strf "%s is written: %s" kind r.body) int ok r.status;
      equal ~msg:"the file" string (render sh') (read (nb l));
      sh'
    end
    else begin
      equal ~msg:(strf "%s is refused: %s" kind r.body) int 400 r.status;
      equal ~msg:"the file" string (render sh) (read (nb l));
      sh
    end

(* An add above the cell past the last follows the notebook's last block, a
   blank line between them, before the line breaks and the stamp after it. *)
let added_last =
  let empty = "```ocaml {.run}\n```" in
  let x = "# T\n\n```ocaml {.run}\nlet x = 1\n```\n" in
  let stamp = "<!-- quill " ^ String.make 32 '0' ^ " -->\n" in
  cases "An add past the last cell ends the notebook" ~id:fst
    [
      ("after text", (x ^ "\nEnd.\n", x ^ "\nEnd.\n\n" ^ empty ^ "\n"));
      ( "after text without a final newline",
        (x ^ "\nEnd.", x ^ "\nEnd.\n\n" ^ empty) );
      ("after the last cell", (x, x ^ "\n" ^ empty ^ "\n"));
      ( "after text and blank lines",
        (x ^ "\nEnd.\n\n\n\n", x ^ "\nEnd.\n\n" ^ empty ^ "\n\n\n\n") );
      ( "before a stamp",
        (x ^ "\nEnd.\n\n" ^ stamp, x ^ "\nEnd.\n\n" ^ empty ^ "\n\n" ^ stamp) );
    ]
  @@ fun (_, (before, after)) ->
  with_live before @@ fun l ->
  let r = cell_op l "add" 1 ~above:true in
  equal ~msg:(strf "the add: %s" r.body) int 204 r.status;
  equal ~msg:"the file" string after (read (nb l))

let splices =
  prop
    "An edit, an add or a delete splices the file and keeps every other block"
    ~count:100 splice_case
  @@ fun (sh, ops) ->
  with_live (render sh) @@ fun l -> ignore (List.fold_left (step l) sh ops)

(* [undo l r] posts, against the file's bytes now, the change that undoes the
   delete answered by [r]: its body is the index the cell had, the offset of the
   bytes it removed from the end of the cell above, a newline, and those
   bytes. *)
let undo l (r : response) =
  let i = String.index r.body '\n' in
  let cell, at =
    Scanf.sscanf (String.sub r.body 0 i) "%d %d" (fun c a -> (c, a))
  in
  let text = String.sub r.body (i + 1) (String.length r.body - i - 1) in
  exchange l.port
    (request l ~headers:(post_headers l) ~body:text "POST"
       (strf "/insert?cell=%d&at=%d&digest=%s" cell at (hex (read (nb l)))))

let undo_after_edit =
  test "A delete is undone after an edit of the cell above" @@ fun () ->
  let source =
    "# T\n\n" ^ cell "let a = 1" ^ "\nMiddle.\n\n" ^ cell "let b = 2"
    ^ "\nEnd.\n"
  in
  with_live source @@ fun l ->
  let r = cell_op l "delete" 1 in
  equal ~msg:(strf "the delete: %s" r.body) int 200 r.status;
  let e = edit l 0 "let a = 1\nlet a2 = 2\n" in
  equal ~msg:(strf "the edit: %s" e.body) int 204 e.status;
  let u = undo l r in
  equal ~msg:(strf "the undo: %s" u.body) int 204 u.status;
  equal ~msg:"the file" string
    ("# T\n\n"
    ^ cell "let a = 1\nlet a2 = 2"
    ^ "\nMiddle.\n\n" ^ cell "let b = 2" ^ "\nEnd.\n")
    (read (nb l))

let add_source =
  test "An add writes its body as the new cell's source" @@ fun () ->
  with_live (notebook [ "let x = 1" ]) @@ fun l ->
  let r =
    exchange l.port
      (request l ~headers:(post_headers l) ~body:"let k = 1\n" "POST"
         (strf "/add?cell=0&digest=%s" (hex (read (nb l)))))
  in
  equal ~msg:(strf "the add: %s" r.body) int 204 r.status;
  equal ~msg:"the file" string
    (notebook [ "let x = 1"; "let k = 1" ])
    (read (nb l))

let malformed_named =
  test "A refused change names the notebook by its name" @@ fun () ->
  with_live (notebook [ "let x = 1" ]) @@ fun l ->
  let r = edit l 0 "let x = 2" in
  equal ~msg:"refused" int 400 r.status;
  contains ~sub:"nb.md" r.body;
  not_contains ~sub:l.dir r.body

let first_cell =
  cases "A notebook without cells takes one at its end" ~id:String.escaped
    [ "# Notebook\n"; "# Notebook"; "# Notebook\r\n\nSome prose.\r\n" ]
  @@ fun source ->
  with_live source @@ fun l ->
  let r = cell_op l "add" 0 ~above:true in
  equal ~msg:(strf "the add: %s" r.body) int 204 r.status;
  let nl = if String.contains source '\r' then "\r\n" else "\n" in
  let lead = if String.ends_with ~suffix:nl source then nl else nl ^ nl in
  equal ~msg:"the file" string
    (source ^ lead ^ "```ocaml {.run}" ^ nl ^ "```" ^ nl)
    (read (nb l))

let undone =
  prop "Undoing a delete restores the file's bytes" ~count:50
    (Gen.pair shape (Gen.int_range 0 3))
  @@ fun (sh, i) ->
  let before = render sh in
  with_live before @@ fun l ->
  let i = i mod List.length (fenced_cells sh) in
  let r = cell_op l "delete" i in
  cover "a delete is undone" (r.status = 200);
  cover "a cell with a region is undone"
    (r.status = 200 && (List.nth (fenced_cells sh) i).region);
  cover "a CRLF file is undone" (r.status = 200 && sh.nl = "\r\n");
  if r.status = 200 then begin
    let u = undo l r in
    equal ~msg:(strf "the undo: %s" u.body) int 204 u.status;
    equal ~msg:"the file" string before (read (nb l))
  end
  else equal ~msg:(strf "the delete is refused: %s" r.body) int 400 r.status

(* [start_run file] starts [quill run] on [file] in another process, its output
   to a log. *)
let start_run file =
  let log = Filename.concat (temp_dir ()) "log" in
  let fd = Unix.openfile log [ O_WRONLY; O_CREAT; O_CLOEXEC ] 0o600 in
  let pid =
    Unix.create_process runner
      [| runner; "run"; "--runner"; runner; file |]
      Unix.stdin fd fd
  in
  Unix.close fd;
  (pid, log)

(* [finish run] waits for [run] to end, and is its exit code and its log. *)
let finish (pid, log) =
  match Unix.waitpid [] pid with
  | _, WEXITED code -> (code, read log)
  | _ -> failf "quill run was killed: %s" (read log)

let shift_enter =
  test "Shift-Enter after an edit runs to the edited cell" @@ fun () ->
  let dir = temp_dir () in
  with_live ~dir (notebook [ counting; "let y = 1"; "let z = y + 1" ])
  @@ fun l ->
  posted l "/run" "2";
  settle l;
  let r = edit l ~run:true 1 "let y = 10\n" in
  equal ~msg:"the edit is written" int 204 r.status;
  equal ~msg:"the file" string
    (notebook [ counting; "let y = 10"; "let z = y + 1" ])
    (read (nb l));
  settle l;
  equal ~msg:"runs of the cell above" string "x"
    (read (Filename.concat dir "runs"));
  match cells (page l) with
  | [ above; edited; below ] ->
      equal ~msg:"marked" (list bool) [ false; false; true ]
        (List.map marked [ above; edited; below ]);
      contains ~sub:"val y : int = 10" edited;
      contains ~sub:"val z : int = 2" below;
      contains
        ~sub:"<span class=\"why\" id=\"why-2\">Stale · cell 2 changed</span>"
        below
  | cs -> failf "the page has %d cells" (List.length cs)

let stale =
  cases "A change against bytes the file no longer holds is refused" ~id:fst
    [
      ("an edit", fun l digest -> edit l ~digest 1 "let y = 4\n");
      ("an add", fun l digest -> cell_op l ~digest "add" 1);
      ("a delete", fun l digest -> cell_op l ~digest "delete" 1);
    ]
  @@ fun (_, change) ->
  with_live (notebook [ "let x = 1"; "let y = 2 (* two *)" ]) @@ fun l ->
  let e = events l in
  Fun.protect ~finally:(fun () -> close_events e) @@ fun () ->
  opened e;
  let _, seen = until e (fun (n, _) -> n = "file") in
  let saved = notebook [ "let x = 1"; "let y = 3 (* three *)" ] in
  write (nb l) saved;
  let r = change l seen in
  equal ~msg:"refused" int 409 r.status;
  equal ~msg:"the file" string saved (read (nb l));
  ignore (until e (fun ev -> ev = ("file", hex saved)));
  let name, data = event e in
  equal ~msg:"pushed" string "page" name;
  contains ~sub:"(* three *)" (List.nth (cells data) 1)

(* Leaving a cell writes it and runs nothing: the cells from it down are stale
   until Shift-Enter. *)
let saved =
  test "An edit without Shift-Enter runs nothing" @@ fun () ->
  let dir = temp_dir () in
  with_live ~dir (notebook [ "let y = 1"; "let z = y + 1"; counting ])
  @@ fun l ->
  posted l "/run" "2";
  settle l;
  let r = edit l 0 "let y = 10\n" in
  equal ~msg:"the edit is written" int 204 r.status;
  settle l;
  equal ~msg:"runs of the cell below" string "x"
    (read (Filename.concat dir "runs"));
  List.iter (fun c -> contains ~sub:"data-mark=\"stale\"" c) (cells (page l))

(* A delete runs nothing, and the next run starts at the first changed cell,
   above the cell it was asked from: the deleted binding is gone. *)
let deleted =
  test "A run after a delete starts at the first changed cell" @@ fun () ->
  let dir = temp_dir () in
  with_live ~dir
    (notebook [ counting; "let y = 1"; "let w = 0"; "let z = y + 1" ])
  @@ fun l ->
  posted l "/run" "3";
  settle l;
  equal ~msg:"the delete" int 200 (cell_op l "delete" 1).status;
  settle l;
  equal ~msg:"runs of the first cell" string "x"
    (read (Filename.concat dir "runs"));
  posted l "/run" "2";
  settle l;
  equal ~msg:"runs of the first cell" string "x"
    (read (Filename.concat dir "runs"));
  match cells (page l) with
  | [ _; _; z ] ->
      equal ~msg:"marked" bool false (marked z);
      contains ~sub:"Unbound value y" z
  | cs -> failf "the page has %d cells" (List.length cs)

(* [gated gate] is a cell that prints, waits for [gate] its first time only, and
   prints again. *)
let gated gate =
  strf
    "let () = print_string \"before\\n\"; flush stdout; if Sys.file_exists %S \
     then (ignore (input_line (open_in %S)); Sys.remove %S); print_string \
     \"after\\n\""
    gate gate gate

let fifo () =
  let gate = Filename.concat (temp_dir ()) "gate" in
  Unix.mkfifo gate 0o600;
  gate

let has sub s = Option.is_some (find_from s 0 sub)

(* Running *)

(* A cell that counts its runs in the file [name]. *)
let count name =
  strf
    "let () = Out_channel.with_open_gen [ Open_append; Open_creat ] 0o644 %S \
     (fun oc -> output_char oc 'x')"
    name

let runs l name =
  let file = Filename.concat l.dir name in
  if Sys.file_exists file then read file else ""

let run_to =
  test "A run to a cell stops there, and the cells below stay stale"
  @@ fun () ->
  with_live (notebook [ count "a"; "let y = 1"; count "c" ]) @@ fun l ->
  posted l "/run" "2";
  settle l;
  equal ~msg:"the edit" int 204 (edit l 1 "let y = 2\n").status;
  posted l "/run" "1";
  settle l;
  equal ~msg:"runs of the first cell" string "x" (runs l "a");
  equal ~msg:"runs of the last cell" string "x" (runs l "c");
  match cells (page l) with
  | [ a; y; c ] ->
      equal ~msg:"marks" (list string) [ ""; ""; "stale" ]
        (List.map mark_of [ a; y; c ]);
      contains ~sub:"val y : int = 2" y;
      contains
        ~sub:"<span class=\"why\" id=\"why-2\">Stale · cell 2 changed</span>" c
  | cs -> failf "the page has %d cells" (List.length cs)

let past_placed =
  test "An earlier run's outputs stay at their cells when a cell is added above"
  @@ fun () ->
  let print s = strf "let () = print_string %S" s in
  with_live
    (notebook [ "let a = 1"; "let b = 2"; print "C-out"; print "D-out" ])
  @@ fun l ->
  posted l "/run" "3";
  settle l;
  posted l "/run" "1";
  settle l;
  let r = cell_op l "add" 1 in
  equal ~msg:(strf "the add: %s" r.body) int 204 r.status;
  settle l;
  posted l "/run" "2";
  settle l;
  match cells (page l) with
  | [ _; _; _; c; d ] ->
      contains ~sub:"C-out" c;
      not_contains ~sub:"D-out" c;
      not_contains ~sub:"edited since it ran" c;
      contains ~sub:"D-out" d
  | cs -> failf "the page has %d cells" (List.length cs)

let renumbered =
  test "A stale reason names its cell where the cell now is" @@ fun () ->
  with_live (notebook [ "let a = 1"; "let b = 2"; "let c = 3"; "let d = 4" ])
  @@ fun l ->
  posted l "/run" "3";
  settle l;
  equal ~msg:"the edit" int 204 (edit l ~run:true 1 "let b = 3\n").status;
  settle l;
  let r = cell_op l "delete" 0 in
  equal ~msg:(strf "the delete: %s" r.body) int 200 r.status;
  settle l;
  match cells (page l) with
  | [ b; c; d ] ->
      contains ~sub:"a cell above changed" b;
      List.iter
        (fun cell ->
          contains ~sub:"cell 1 changed" cell;
          not_contains ~sub:"cell 2 changed" cell)
        [ c; d ]
  | cs -> failf "the page has %d cells" (List.length cs)

let never_run =
  test "A notebook that never ran shows no marks" @@ fun () ->
  with_live (notebook [ "let x = 1"; "let y = 2" ]) @@ fun l ->
  List.iter
    (fun c -> equal ~msg:"marked" bool false (marked c))
    (cells (page l))

(* Once anything ran, a cell without outputs is one a run never reached: blank
   and unmarked, it would read as a run that printed nothing. *)
let unreached =
  test "A cell no run reached is marked once anything ran" @@ fun () ->
  with_live (notebook [ "let x = 1"; "let y = x"; "let z = y" ]) @@ fun l ->
  posted l "/run" "0";
  settle l;
  equal ~msg:"a run to the first cell" (list string) [ ""; "stale"; "stale" ]
    (List.map mark_of (cells (page l)));
  with_live (notebook [ "let x = 1"; "let y : string = x"; "let z = 3" ])
  @@ fun l ->
  posted l "/run" "2";
  settle l;
  equal ~msg:"a failure" (list string) [ ""; ""; "blocked" ]
    (List.map mark_of (cells (page l)));
  equal ~msg:"the edit" int 204 (edit l 0 "let x = 2\n").status;
  equal ~msg:"an edit above the failure" (list string)
    [ "stale"; "stale"; "stale" ]
    (List.map mark_of (cells (page l)))

(* Once anything ran, a cell of a file whose stamp does not hold says why it is
   stale: one that stores outputs was not run since the file changed, and one
   that stores none was not run yet. *)
let unrun_reasons =
  test "A cell no run reached says whether it stores outputs" @@ fun () ->
  let stored = cell "let y = x" ^ "\n```output\nval y : int = 1\n```\n" in
  with_live
    ("# Notebook\n\n" ^ cell "let x = 1" ^ "\n" ^ stored ^ "\n"
   ^ cell "let z = 3")
  @@ fun l ->
  posted l "/run" "0";
  settle l;
  match cells (page l) with
  | [ _; y; z ] ->
      contains ~msg:"outputs"
        ~sub:">Stale · not run since the file changed</span>" y;
      contains ~msg:"none" ~sub:">Stale · not run yet</span>" z
  | cs -> failf "the page has %d cells" (List.length cs)

let edited_reason =
  test "An edited cell is stale as edited, and the cells below by it"
  @@ fun () ->
  with_live (notebook [ "let x = 1"; "let y = x"; "let z = y" ]) @@ fun l ->
  posted l "/run" "2";
  settle l;
  equal ~msg:"the edit" int 204 (edit l 1 "let y = x + 1\n").status;
  match cells (page l) with
  | [ _; y; z ] ->
      contains
        ~sub:
          "<span class=\"why\" id=\"why-1\">Stale · edited since it ran</span>"
        y;
      contains
        ~sub:"<span class=\"why\" id=\"why-2\">Stale · cell 2 changed</span>" z
  | cs -> failf "the page has %d cells" (List.length cs)

(* A cell that runs for 0.15 s of processor time. *)
let slow =
  "let () = let t = Sys.time () in while Sys.time () -. t < 0.15 do () done"

let run_end =
  test "A run to the last cell runs each cell not yet run, once" @@ fun () ->
  with_live (notebook [ count "a"; slow; count "c" ]) @@ fun l ->
  posted l "/run" "0";
  settle l;
  equal ~msg:"runs of the last cell" string "" (runs l "c");
  posted l "/run" "2";
  settle l;
  equal ~msg:"runs of the first cell" string "x" (runs l "a");
  equal ~msg:"runs of the last cell" string "x" (runs l "c");
  let cells = cells (page l) in
  List.iteri
    (fun i c -> equal ~msg:(strf "cell %d's mark" i) string "" (mark_of c))
    cells;
  (* Only a run's lower bound is certain: a quick cell may take 0.1 s on a
     loaded machine, so only the slow cell's time is checked. *)
  contains ~msg:"the slow cell's duration" ~sub:"<span class=\"time\">"
    (List.nth cells 1)

(* A cell that counts its runs in [b], prints, then spins until the file [go]
   exists. *)
let until_go =
  count "b"
  ^ "\n\
     let () = print_string \"before\\n\"; flush stdout; while not \
     (Sys.file_exists \"go\") do () done"

let run_all =
  test "Run all reruns a stopped cell and the cells below it" @@ fun () ->
  with_live (notebook [ "let x = 1"; until_go; "let y = x" ]) @@ fun l ->
  let e = events l in
  Fun.protect ~finally:(fun () -> close_events e) @@ fun () ->
  opened e;
  posted l "/run" "2";
  ignore (until e (printed "<samp>before"));
  posted l "/stop" "";
  settle l;
  write (Filename.concat l.dir "go") "";
  posted l "/all" "";
  settle l;
  equal ~msg:"runs of the stopped cell" string "xx" (runs l "b");
  equal (list string) [ ""; ""; "" ] (List.map mark_of (cells (page l)))

let queued =
  test "A run marks the cells it has yet to reach as queued" @@ fun () ->
  let gate = fifo () in
  with_live (notebook [ gated gate; "let y = 1"; "let z = 2" ]) @@ fun l ->
  let e = events l in
  Fun.protect ~finally:(fun () -> close_events e) @@ fun () ->
  opened e;
  posted l "/run" "1";
  ignore (until e (printed "<samp>before"));
  let shown = cells (page l) in
  equal ~msg:"marks" (list string)
    [ "running"; "queued"; "stale" ]
    (List.map mark_of shown);
  contains ~sub:"<span class=\"why\" id=\"why-1\">Queued</span>"
    (List.nth shown 1);
  open_gate gate;
  settle l;
  equal ~msg:"marks" (list string) [ ""; ""; "stale" ]
    (List.map mark_of (cells (page l)))

(* [replace s a b] is [s] with its first [a] replaced by [b]. *)
let replace s a b =
  match find_from s 0 a with
  | None -> failf "%S holds no %S" s a
  | Some i ->
      let j = i + String.length a in
      String.sub s 0 i ^ b ^ String.sub s j (String.length s - j)

let initial =
  cases "An unopened page marks the stored outputs once the file changed"
    ~id:fst
    [ ("as its run stored it", false); ("changed since its run", true) ]
  @@ fun (_, change) ->
  let dir = temp_dir () in
  ignore (stored dir (notebook [ "let x = 1"; "let y = x + 1" ]));
  let ran = read (Filename.concat dir "nb.md") in
  let source = if change then replace ran "x + 1" "x + 2" else ran in
  with_live ~dir source @@ fun l ->
  let shown = cells (page l) in
  contains ~sub:"val y : int = 2" (List.nth shown 1);
  List.iter
    (fun c ->
      if change then contains ~sub:"\">Stale</span>" c
      else equal ~msg:"marked" bool false (marked c))
    shown

let ordered =
  test "A change names the bytes it wrote, so the next one can follow it"
  @@ fun () ->
  with_live (notebook [ "let x = 1"; "let y = 2" ]) @@ fun l ->
  let r = edit l 0 "let x = 10\n" in
  equal ~msg:"the edit" int 204 r.status;
  let written = header r "x-quill-digest" in
  equal ~msg:"the digest" (option string) (Some (hex (read (nb l)))) written;
  let r = cell_op l ?digest:written "add" 0 in
  equal ~msg:(strf "the add: %s" r.body) int 204 r.status;
  equal ~msg:"the file" string
    ("# Notebook\n\n"
    ^ String.concat "\n" [ cell "let x = 10"; fence ""; cell "let y = 2" ])
    (read (nb l))

let located =
  test "An error names the notebook by its name, the cell and its line"
  @@ fun () ->
  with_live (notebook [ "let x = 1"; "let y : string = x" ]) @@ fun l ->
  posted l "/run" "1";
  settle l;
  let c = List.nth (cells (page l)) 1 in
  contains
    ~sub:"File &quot;nb.md&quot;, line 8 (cell 2, line 1), characters 17-18:" c;
  not_contains ~sub:l.dir c

let underlined =
  test "An error underlines the characters it names" @@ fun () ->
  with_live (notebook [ "let x = 1"; "let y : string =\n  x" ]) @@ fun l ->
  posted l "/run" "1";
  settle l;
  let c = List.nth (cells (page l)) 1 in
  contains ~sub:"<pre class=\"code\" data-error=\"19-20\">" c;
  contains ~sub:"<span class=\"error-at\" aria-describedby=\"error-1\">x</span>"
    c;
  contains ~sub:"<pre class=\"error\" tabindex=\"0\" id=\"error-1\">" c

let fails_cell source = "```ocaml {.run .fails}\n" ^ source ^ "\n```\n"

let underlined_fails =
  test "A .fails cell's error underlines the characters it names" @@ fun () ->
  with_live ("# Notebook\n\n" ^ fails_cell "let y : string = 1") @@ fun l ->
  posted l "/run" "0";
  settle l;
  contains ~sub:"<pre class=\"code\" data-error=\"17-18\">"
    (List.hd (cells (page l)))

(* The span is the run's: code changed outside the page never shows the span of
   the code that ran before it. *)
let underline_outside =
  test "An error never underlines code changed outside the page by its old span"
  @@ fun () ->
  with_live (notebook [ "let x = 1"; "let y : string =\n  x" ]) @@ fun l ->
  posted l "/run" "1";
  settle l;
  write
    (Filename.concat l.dir "nb.md")
    (notebook [ "let x = 1"; "let y : string =\n  1 + x" ]);
  settle l;
  not_contains ~sub:"data-error=\"19-20\"" (List.nth (cells (page l)) 1)

(* Prose *)

let prose_raw l ?digest k text =
  let digest = match digest with Some d -> d | None -> hex (read (nb l)) in
  request l ~headers:(post_headers l) ~body:text "POST"
    (strf "/prose?block=%d&digest=%s" k digest)

let write_prose l ?digest k text = exchange l.port (prose_raw l ?digest k text)

let prose_source =
  "# Notebook\n\nIntro.\n\n" ^ cell counting ^ "\nMiddle.\n\n"
  ^ cell "let y = 2" ^ "\nEnd.\n"

let replaced s a b =
  match find_from s 0 a with
  | None -> failf "%S holds no %S" s a
  | Some i ->
      String.sub s 0 i ^ b
      ^ String.sub s
          (i + String.length a)
          (String.length s - i - String.length a)

(* A prose edit runs nothing and marks nothing, and the page shows the block as
   a static page renders it. *)
let prose_written =
  test "A prose edit writes its block and runs and marks nothing" @@ fun () ->
  with_live prose_source @@ fun l ->
  posted l "/run" "2";
  settle l;
  let ran = read (nb l) in
  let r = write_prose l 1 "Middle, *edited*.\n" in
  equal ~msg:(strf "the edit: %s" r.body) int 204 r.status;
  equal ~msg:"the digest" (option string)
    (Some (hex (read (nb l))))
    (header r "x-quill-digest");
  equal ~msg:"the file" string
    (replaced ran "Middle." "Middle, *edited*.")
    (read (nb l));
  settle l;
  equal ~msg:"runs" string "x" (runs l "runs");
  let shown = page l in
  equal ~msg:"marked" (list bool) [ false; false ]
    (List.map marked (cells shown));
  in_order
    ~subs:
      [
        "<div class=\"prose\" data-prose=\"1\"";
        "<p>Middle, <em>edited</em>.</p>";
        "<template>Middle, *edited*.</template>";
      ]
    shown

let prose_math =
  test "A prose edit shows its math as a static page does" @@ fun () ->
  with_live prose_source @@ fun l ->
  let text = "Middle, $`x^2`$.\n\n```math {#eq-y}\n\\sqrt{y}\n```\n" in
  let r = write_prose l 1 text in
  equal ~msg:(strf "the edit: %s" r.body) int 204 r.status;
  settle l;
  in_order
    ~subs:
      [
        "<div class=\"prose\" data-prose=\"1\"";
        "<p>Middle, <span \
         class=\"glue\"><math><msup><mi>x</mi><mn>2</mn></msup></math>.</span></p>";
        "<div class=\"equation\" id=\"eq-y\"><div class=\"eq-row\"><div \
         class=\"formula\"><math display=\"block\"><msqrt \
         class=\"surd-0\"><mi>y</mi></msqrt></math></div><span \
         class=\"eq-number\">(1)</span></div></div>";
      ]
    (page l)

(* A refusal leads with why, and names the line of the text that holds what it
   refuses, also as [X-Quill-Line], when the text read alone places it. *)
let refused_as l k text why line =
  let before = read (nb l) in
  let r = write_prose l k text in
  equal ~msg:(strf "the edit: %s" r.body) int 400 r.status;
  Option.iter (fun why -> equal ~msg:"why" string why r.body) why;
  equal ~msg:"the line" (option string) line (header r "x-quill-line");
  equal ~msg:"the file" string before (read (nb l))

let prose_refused =
  cases "A prose edit that changes a cell is refused, the file kept" ~id:fst
    [
      ( "a cell",
        ( 1,
          "Text.\n\n" ^ cell "let z = 3",
          Some
            "Text can't hold a code cell; add one with + Code (line 3 of this \
             text)",
          Some "3" ) );
      ("an open fence", (1, "```\nopen", None, None));
      ("a region", (1, "```output\n1\n```", None, None));
    ]
  @@ fun (_, (k, text, why, line)) ->
  with_live prose_source @@ fun l -> refused_as l k text why line

let prose_unrendered =
  cases "A prose edit the page cannot render is refused" ~id:fst
    [
      ( "no title",
        ( 0,
          "No title.",
          "A page starts with its title, a # heading (line 1 of this text)",
          "1" ) );
      ( "math",
        ( 1,
          "Some $x$.",
          "GitHub reads $…$ apart from quill: write math as $`…`$, and a \
           dollar as \\$ (line 1 of this text)",
          "1" ) );
      ( "a formula with an error",
        ( 1,
          "One.\n\nSome $`x^`$.",
          "^ needs an argument after it (line 3 of this text)",
          "3" ) );
      ( "math on a later line",
        ( 1,
          "One.\n\nSome $x$ and $y$.",
          "GitHub reads $…$ apart from quill: write math as $`…`$, and a \
           dollar as \\$ (line 3 of this text)",
          "3" ) );
    ]
  @@ fun (_, (k, text, why, line)) ->
  with_live prose_source @@ fun l -> refused_as l k text (Some why) (Some line)

let prose_stale =
  test "A prose edit against bytes the file moved past is refused" @@ fun () ->
  with_live prose_source @@ fun l ->
  let digest = hex (read (nb l)) in
  equal ~msg:"the first" int 204 (write_prose l ~digest 1 "One.").status;
  let r = write_prose l ~digest 2 "Two." in
  equal ~msg:(strf "the second: %s" r.body) int 409 r.status;
  contains ~sub:"One." (read (nb l));
  not_contains ~sub:"Two." (read (nb l))

let texts =
  Gen.of_list
    [
      "";
      "Some prose.";
      "Two\n\nparagraphs.";
      "- item\n  more";
      "    code";
      "> quote";
      "```ocaml\nlet listing = 1\n```";
      "```ocaml {.run}\nlet z = 3\n```";
      "<!-- open";
    ]

let prose_case =
  Gen.with_pp
    (fun ppf (sh, (k, s)) ->
      Format.fprintf ppf "%S in block %d of %S" s k (render sh))
    (Gen.pair shape (Gen.pair (Gen.int_range 0 5) texts))

let as_written (c : Quill_doc.cell) = (c.source, c.fails, c.hide, c.id)

(* An edit of one prose block through the page changes no other block and no
   cell, or is refused and changes nothing. *)
let own_block =
  prop "A prose edit changes only its own block" ~count:50 prose_case
  @@ fun (sh, (k, text)) ->
  with_live (render sh) @@ fun l ->
  let before = Quill_doc.prose (parse_nb l) in
  let cells_before = List.map as_written (Quill_doc.cells (parse_nb l)) in
  let k = k mod List.length before in
  let r = write_prose l k text in
  let after = parse_nb l in
  if r.status = 204 then begin
    cover "written" true;
    cover "written in CRLF" (sh.nl = "\r\n");
    let written = Quill_doc.prose after in
    List.iteri
      (fun j b ->
        if j <> k then
          equal ~msg:(strf "block %d" j) string b (List.nth written j))
      before;
    equal ~msg:"the cells"
      (list (quad string bool bool (option string)))
      cells_before
      (List.map as_written (Quill_doc.cells after))
  end
  else begin
    cover "refused" true;
    equal ~msg:(strf "refused: %s" r.body) int 400 r.status;
    equal ~msg:"the blocks" (list string) before (Quill_doc.prose after)
  end

(* An edit of a failed cell leaves its error naming bytes of the code that ran,
   which the cell no longer holds. *)
let underline_kept =
  test "An error is underlined only while its cell holds the code that ran"
  @@ fun () ->
  with_live (notebook [ "let x = 1"; "let y : string =\n  x" ]) @@ fun l ->
  posted l "/run" "1";
  settle l;
  equal ~msg:"the edit" int 204
    (edit l 1 "(* *) let y : string =\n  x\n").status;
  settle l;
  let c = List.nth (cells (page l)) 1 in
  contains ~sub:"<pre class=\"error\"" c;
  not_contains ~sub:"data-error" c;
  not_contains ~sub:"error-at" c

(* Highlighting *)

let highlight_raw l ?(query = "") body =
  request l ~headers:(post_headers l) ~body "POST" ("/highlight" ^ query)

let highlighted =
  cases "The page highlights code as static pages do" ~id:fst
    [
      ("code", ("", "let s = \"a\" (* <b> *)", None));
      ("an error's bytes", ("?error=4-5", "let s = 1", Some (4, 5)));
      ("an error past the code", ("?error=40-50", "let s = 1", Some (40, 50)));
    ]
  @@ fun (_, (query, code, error)) ->
  with_live (notebook [ "let x = 1" ]) @@ fun l ->
  let r = exchange l.port (highlight_raw l ~query code) in
  equal ~msg:"status" int 200 r.status;
  equal ~msg:"the code" string (Quill_html.highlight ?error code) r.body

(* A delete and an add keep the count of cells; each cell that ran shows its own
   outputs, and the added one none. *)
let placed =
  test "A cell's outputs follow it through a delete and an add" @@ fun () ->
  with_live (notebook [ "let a = 1"; "let b = 2"; "let c = 3"; "let d = 4" ])
  @@ fun l ->
  posted l "/run" "3";
  settle l;
  equal ~msg:"the delete" int 200 (cell_op l "delete" 1).status;
  equal ~msg:"the add" int 204 (cell_op l "add" 1).status;
  settle l;
  match cells (page l) with
  | [ a; c; e; d ] ->
      contains ~sub:"val a : int = 1" a;
      contains ~sub:"val c : int = 3" c;
      equal ~msg:"outputs of the added cell" bool false (has "<samp>" e);
      contains ~sub:"val d : int = 4" d
  | cs -> failf "the page has %d cells" (List.length cs)

let placed_running =
  test "A running cell stays marked where it moves" @@ fun () ->
  let gate = fifo () in
  with_live
    (notebook
       [ "let a = 1"; "let b = 2"; gated gate; "let d = 4"; "let e = 5" ])
  @@ fun l ->
  let e = events l in
  Fun.protect ~finally:(fun () -> close_events e) @@ fun () ->
  opened e;
  posted l "/run" "4";
  ignore (until e (printed "<samp>before"));
  equal ~msg:"the delete" int 200 (cell_op l "delete" 1).status;
  equal ~msg:"the add" int 204 (cell_op l "add" 2).status;
  let _, data =
    until e (fun (n, d) -> n = "page" && List.length (cells d) = 5)
  in
  let running = List.map (has "data-mark=\"running\"") (cells data) in
  equal ~msg:"running" (list bool) [ false; true; false; false; false ] running;
  contains ~sub:"<samp>before" (List.nth (cells data) 1);
  open_gate gate;
  settle l;
  match cells (page l) with
  | [ _; g; d; _; _ ] ->
      contains ~sub:"before\nafter\n</samp>" g;
      contains ~sub:"data-mark=\"stale\"" g;
      equal ~msg:"outputs of cell 3" bool false (has "<samp>" d)
  | cs -> failf "the page has %d cells" (List.length cs)

(* A notebook keeps its mode through an edit. *)
let mode =
  cases "An edit keeps the notebook's mode" ~id:(strf "0o%o")
    [ 0o644; 0o664; 0o600 ]
  @@ fun perm ->
  with_live (notebook [ "let x = 1" ]) @@ fun l ->
  Unix.chmod (nb l) perm;
  equal ~msg:"the edit" int 204 (edit l 0 "let x = 2\n").status;
  equal ~msg:"the mode" int perm (Unix.stat (nb l)).st_perm

(* A cell whose source changes while it runs shows its outputs as they come,
   then is stale; a save from the editor then runs it again. The cell blocks on
   [gate] its first time only. *)
let changed_while_running =
  cases "A cell changed while it runs shows its outputs" ~id:fst
    [
      ( "in the page",
        fun l source ->
          equal ~msg:"the edit is written" int 204
            (edit l 1 (source ^ "\n")).status );
      ( "in the editor",
        fun l source -> write (nb l) (notebook [ "let x = 1"; source ]) );
    ]
  @@ fun (how, change) ->
  let gate = fifo () in
  let source = gated gate in
  with_live (notebook [ "let x = 1"; source ]) @@ fun l ->
  let e = events l in
  Fun.protect ~finally:(fun () -> close_events e) @@ fun () ->
  opened e;
  posted l "/run" "1";
  ignore (until e (printed "<samp>before"));
  change l (source ^ " (* changed *)");
  let _, data =
    until e (fun (n, d) ->
        n = "page" && Option.is_some (find_from d 0 "(* changed *)"))
  in
  let running = List.nth (cells data) 1 in
  contains ~msg:"while it runs" ~sub:"data-mark=\"running\"" running;
  contains ~msg:"while it runs" ~sub:"<samp>before" running;
  open_gate gate;
  settle l;
  let ran = List.nth (cells (page l)) 1 in
  contains ~sub:"before\nafter\n</samp>" ran;
  if how = "in the page" then contains ~sub:"data-mark=\"stale\"" ran
  else equal ~msg:"ran again" bool false (marked ran)

let edit_during =
  test "An edit during a run waits for the running cell" @@ fun () ->
  let gate = Filename.concat (temp_dir ()) "gate" in
  Unix.mkfifo gate 0o600;
  let dir = temp_dir () in
  with_live ~dir (notebook [ counting; gated gate; "let z = 1" ]) @@ fun l ->
  let e = events l in
  Fun.protect ~finally:(fun () -> close_events e) @@ fun () ->
  opened e;
  posted l "/run" "2";
  ignore (until e (printed "<samp>before"));
  let r = edit l ~run:true 2 "let z = 2\n" in
  equal ~msg:"the edit is written" int 204 r.status;
  equal ~msg:"the file" string
    (notebook [ counting; gated gate; "let z = 2" ])
    (read (nb l));
  open_gate gate;
  settle l;
  equal ~msg:"runs of the first cell" string "x"
    (read (Filename.concat dir "runs"));
  match cells (page l) with
  | [ _; running; edited ] ->
      equal ~msg:"the running cell is marked" bool false (marked running);
      contains ~sub:"before\nafter\n</samp>" running;
      contains ~sub:"val z : int = 2" edited
  | cs -> failf "the page has %d cells" (List.length cs)

let edit_holds =
  test ~timeout:60. "A run's write is refused while an edit writes" @@ fun () ->
  with_live (notebook [ "let x = 1" ]) @@ fun l ->
  held Quill_cli.writing @@ fun ~reached ~release ->
  let s = connect l.port in
  let ic = Unix.in_channel_of_descr s in
  Fun.protect ~finally:(fun () -> close_in_noerr ic) @@ fun () ->
  let raw = edit_raw l 0 "let x = 2\n" in
  ignore (Unix.write_substring s raw 0 (String.length raw));
  reached ();
  let code, log = finish (start_run (nb l)) in
  equal ~msg:"quill run's exit" int 1 code;
  contains ~sub:"another quill is writing it" log;
  release ();
  equal ~msg:"the edit" int 204 (parse (In_channel.input_all ic)).status;
  equal ~msg:"the file" string (notebook [ "let x = 2" ]) (read (nb l))

let run_refused =
  test ~timeout:60. "A run's write is refused once an edit wrote" @@ fun () ->
  let gate = Filename.concat (temp_dir ()) "gate" in
  Unix.mkfifo gate 0o600;
  let waiting = strf "let () = ignore (input_line (open_in %S))" gate in
  with_live (notebook [ "let x = 1"; waiting ]) @@ fun l ->
  let run = start_run (nb l) in
  (* The open returns once the run's second cell opens the gate: the run has
     read the file. *)
  let fd = Unix.openfile gate [ O_WRONLY; O_CLOEXEC ] 0 in
  let r = edit l 0 "let x = 2\n" in
  ignore (Unix.write_substring fd "go\n" 0 3);
  Unix.close fd;
  let code, log = finish run in
  equal ~msg:"the edit" int 204 r.status;
  equal ~msg:"quill run's exit" int 1 code;
  contains ~sub:"the file changed during the run; nothing was written" log;
  equal ~msg:"the file" string (notebook [ "let x = 2"; waiting ]) (read (nb l))

(* Islands *)

let island_data = "[1, \"</script>\"]"
let island_svg = "<svg xmlns=\"http://www.w3.org/2000/svg\"/>"

(* A captioned cell whose stored region holds a figure and data, then an
   island. *)
let island_notebook =
  strf
    "# Islands\n\n\
     ```ocaml {.run caption=\"A box.\"}\n\
     let x = 1\n\
     ```\n\n\
     ![a box](nb.figures/%s.svg)\n\n\
     [data](nb.figures/%s.json)\n\n\
     ```html {.island}\n\
     <script>quill.ready.then(() => {});</script>\n\
     ```\n"
    (hex island_svg) (hex island_data)

let with_islands f =
  let dir = temp_dir () in
  Unix.mkdir (Filename.concat dir "nb.figures") 0o755;
  with_live ~dir
    ~files:
      [
        ("nb.figures/" ^ hex island_svg ^ ".svg", island_svg);
        ("nb.figures/" ^ hex island_data ^ ".json", island_data);
      ]
    island_notebook f

(* [served_island l] is the island of the notebook [l] serves. *)
let served_island l =
  let read path =
    match read (Filename.concat l.dir path) with
    | bytes -> Ok bytes
    | exception Sys_error e -> Error e
  in
  match Quill_html.islands ~read (parse_nb l) with
  | Ok [ i ] -> i
  | Ok is -> failf "%d islands" (List.length is)
  | Error _ -> fail "the island is refused"

let island_route =
  group "Islands"
    [
      test
        "An island of the notebook is served by its digest, without the token, \
         sandboxed under its own policy" (fun () ->
          with_islands @@ fun l ->
          let i = served_island l in
          let r = get l ("/island/" ^ i.digest) in
          equal ~msg:"status" int 200 r.status;
          equal ~msg:"type" (option string) (Some "text/html; charset=utf-8")
            (header r "content-type");
          equal ~msg:"policy" (option string)
            (Some (Quill_html.island_policy i))
            (header r "content-security-policy");
          starts_with ~msg:"the policy's sandbox"
            ~prefix:"sandbox allow-scripts;"
            (Option.get (header r "content-security-policy"));
          equal ~msg:"referrer policy" (option string) (Some "no-referrer")
            (header r "referrer-policy");
          is_none ~msg:"CORS" (header r "access-control-allow-origin");
          equal ~msg:"the document" string i.document r.body;
          not_contains ~msg:"the token" ~sub:l.token r.body);
      cases "A digest that names no island of the notebook is not found" ~id:fst
        [
          ("another digest", fun _ -> String.make 64 'a');
          ( "a digest in capitals",
            fun (i : Quill_html.island) -> String.uppercase_ascii i.digest );
          ( "a digest cut short",
            fun (i : Quill_html.island) -> String.sub i.digest 0 63 );
          ("a digest and a path", fun (i : Quill_html.island) -> i.digest ^ "/x");
          ("no digest", fun _ -> "");
        ]
        (fun (_, name) ->
          with_islands @@ fun l ->
          let r = get l ("/island/" ^ name (served_island l)) in
          equal int 404 r.status);
      test "An island's digest is not found once the island is gone" (fun () ->
          with_islands @@ fun l ->
          let i = served_island l in
          equal ~msg:"before" int 200 (get l ("/island/" ^ i.digest)).status;
          let e = events l in
          Fun.protect ~finally:(fun () -> close_events e) @@ fun () ->
          opened e;
          let without =
            String.sub island_notebook 0
              (Option.get (find_from island_notebook 0 "```html"))
          in
          write (nb l) without;
          ignore (until e (fun ev -> ev = ("file", hex without)));
          equal ~msg:"after" int 404 (get l ("/island/" ^ i.digest)).status);
      test
        "An edit below a cell keeps its data and its still as a fresh run left \
         them" (fun () ->
          let svg =
            {|<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"/>|}
          in
          let source =
            strf
              "# Kept\n\n\
               ```ocaml {.run caption=\"A box.\"}\n\
               let () =\n\
              \  Format.printf \"%%a@.\" (fun ppf () ->\n\
              \    Format.pp_open_stag ppf\n\
              \      (Format.String_tag \
               \"quill.display\\nimage/svg+xml\\n\\n%s\");\n\
              \    Format.pp_close_stag ppf ()) ();\n\
              \  Quill.data \"[1, 2]\"\n\
               ```\n\n\
               ```html {.island}\n\
               <p>\n\
               ```\n\n\
               ```ocaml {.run}\n\
               let y = 2\n\
               ```\n"
              (String.escaped svg)
          in
          with_live source @@ fun l ->
          (* The frame's name and the still, as cell 0's element shows them. *)
          let shown () =
            let p = page l in
            let from = Option.get (find_from p 0 (cell_start 0)) in
            let upto = Option.get (find_from p from (cell_start 1)) in
            let after key =
              match find_from p from key with
              | Some i when i < upto ->
                  let start = i + String.length key in
                  String.sub p start (String.index_from p start '"' - start)
              | _ -> failf "cell 0 has no %s" key
            in
            (after "data-island=\"", after "<img src=\"")
          in
          posted l "/run" "1";
          settle l;
          let ((name, _) as fresh) = shown () in
          let frame = (get l ("/island/" ^ name)).body in
          contains ~msg:"the frame's data" ~sub:"[[1, 2]]" frame;
          equal ~msg:"the edit" int 204
            (edit l ~run:true 1 "let y = 3\n").status;
          settle l;
          contains ~msg:"the edit ran" ~sub:"val y : int = 3" (page l);
          equal ~msg:"cell 0" (pair string string) fresh (shown ());
          let r = get l ("/island/" ^ name) in
          equal ~msg:"the frame is served" int 200 r.status;
          equal ~msg:"the frame" string frame r.body);
      test "The live page frames only its own origin" (fun () ->
          with_islands @@ fun l ->
          contains ~sub:"; frame-src 'self'\">" (page l));
    ]

let () =
  exit
    (run "quill_live"
       [
         access;
         island_route;
         images;
         group "Limits" [ over_limits; connections; closed_streams; dropped ];
         group "Events" [ stream_start; stream_edit; descriptors ];
         group "Streaming" [ streaming; replacing ];
         group "Stopping" [ stopping; stop_before; stop_late; second_stop ];
         group "Runs" [ fresh_is_run; blocked; prose_above; unmarked_is_fresh ];
         group "Signals" [ signalled ];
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
         group "Highlighting" [ highlighted ];
         group "Prose"
           [
             prose_written;
             prose_math;
             prose_refused;
             prose_unrendered;
             prose_stale;
             own_block;
           ];
         group "Running"
           [
             run_to;
             edited_reason;
             past_placed;
             never_run;
             unreached;
             unrun_reasons;
             renumbered;
             run_end;
             run_all;
             queued;
             initial;
             ordered;
             located;
             underlined;
             underline_kept;
             underlined_fails;
             underline_outside;
           ];
         group "Editing"
           [
             splices;
             added_last;
             first_cell;
             undone;
             undo_after_edit;
             add_source;
             malformed_named;
             shift_enter;
             saved;
             deleted;
             stale;
             changed_while_running;
             placed;
             placed_running;
             mode;
             edit_during;
             edit_holds;
             run_refused;
           ];
       ])
