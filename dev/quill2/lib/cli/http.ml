(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type request = {
  meth : string;
  path : string;
  query : (string * string) list;
  headers : (string * string) list;
}

type error = { status : int; why : string }

let ( let* ) = Result.bind
let fail status why = Error { status; why }

(* Reading *)

type reader = {
  fd : Unix.file_descr;
  deadline : float;
  buffer : Bytes.t;
  mutable start : int;
  mutable stop : int;
}

let reader fd ~deadline =
  { fd; deadline; buffer = Bytes.create 4096; start = 0; stop = 0 }

(* [refill r] reads what [r]'s descriptor holds once it holds a byte, and is [Ok
   false] at its end. *)
let rec refill r =
  let left = r.deadline -. Unix.gettimeofday () in
  if left <= 0. then fail 408 "the request did not arrive in time"
  else
    match Unix.select [ r.fd ] [] [] left with
    | [], _, _ -> refill r
    | _ -> (
        match Unix.read r.fd r.buffer 0 (Bytes.length r.buffer) with
        | n ->
            r.start <- 0;
            r.stop <- n;
            Ok (n > 0)
        | exception Unix.Unix_error ((EINTR | EAGAIN), _, _) -> refill r)
    | exception Unix.Unix_error (EINTR, _, _) -> refill r

let rec byte r =
  if r.start < r.stop then begin
    let c = Bytes.get r.buffer r.start in
    r.start <- r.start + 1;
    Ok (Some c)
  end
  else
    let* more = refill r in
    if more then byte r else Ok None

(* [line r ~max ~too_long] is a line without its CRLF, or its bare LF, which RFC
   9112 §2.2 lets a server accept, of at most [max] bytes. *)
let line r ~max ~too_long =
  let b = Buffer.create 64 in
  let rec go () =
    let* c = byte r in
    match c with
    | None -> fail 400 "the connection ended in the request's head"
    | Some '\n' ->
        let l = Buffer.contents b in
        let n = String.length l in
        Ok (if n > 0 && l.[n - 1] = '\r' then String.sub l 0 (n - 1) else l)
    | Some _ when Buffer.length b >= max -> fail too_long "a line is too long"
    | Some c ->
        Buffer.add_char b c;
        go ()
  in
  go ()

let hex c =
  match c with
  | '0' .. '9' -> Some (Char.code c - 48)
  | 'a' .. 'f' -> Some (Char.code c - 87)
  | 'A' .. 'F' -> Some (Char.code c - 55)
  | _ -> None

(* [decode ~plus s] percent-decodes [s], and reads [+] as a space when [plus],
   as a query does. *)
let decode ~plus s =
  let b = Buffer.create (String.length s) in
  let n = String.length s in
  let rec go i =
    if i < n then
      match s.[i] with
      | '%' when i + 2 < n -> (
          match (hex s.[i + 1], hex s.[i + 2]) with
          | Some h, Some l ->
              Buffer.add_char b (Char.chr ((h * 16) + l));
              go (i + 3)
          | _ ->
              Buffer.add_char b '%';
              go (i + 1))
      | '+' when plus ->
          Buffer.add_char b ' ';
          go (i + 1)
      | c ->
          Buffer.add_char b c;
          go (i + 1)
  in
  go 0;
  Buffer.contents b

let query s =
  String.split_on_char '&' s
  |> List.filter (( <> ) "")
  |> List.map (fun pair ->
      match String.index_opt pair '=' with
      | None -> (decode ~plus:true pair, "")
      | Some i ->
          ( decode ~plus:true (String.sub pair 0 i),
            decode ~plus:true
              (String.sub pair (i + 1) (String.length pair - i - 1)) ))

let field l =
  match String.index_opt l ':' with
  | Some i when i > 0 && l.[0] <> ' ' && l.[0] <> '\t' ->
      let name = String.lowercase_ascii (String.sub l 0 i) in
      let value = String.sub l (i + 1) (String.length l - i - 1) in
      Ok (name, String.trim value)
  | _ -> fail 400 (Printf.sprintf "%S is not a header field" l)

type limits = { line : int; fields : int; body : int }

let read r limits =
  let* request_line = line r ~max:limits.line ~too_long:414 in
  match String.split_on_char ' ' request_line with
  | [ meth; target; version ] when String.starts_with ~prefix:"HTTP/1." version
    ->
      let path, q =
        match String.index_opt target '?' with
        | None -> (target, "")
        | Some i ->
            ( String.sub target 0 i,
              String.sub target (i + 1) (String.length target - i - 1) )
      in
      let rec fields n acc =
        let* l = line r ~max:limits.line ~too_long:431 in
        if l = "" then Ok (List.rev acc)
        else if n >= limits.fields then fail 431 "the head has too many fields"
        else
          let* f = field l in
          fields (n + 1) (f :: acc)
      in
      let* headers = fields 0 [] in
      Ok { meth; path = decode ~plus:false path; query = query q; headers }
  | _ -> fail 400 (Printf.sprintf "%S is not a request line" request_line)

let header r name = List.assoc_opt name r.headers

(* A length is digits only, as RFC 9110 §8.6 gives it. *)
let length s =
  if s <> "" && String.for_all (fun c -> c >= '0' && c <= '9') s then
    int_of_string_opt s
  else None

let body r limits req =
  match Option.map length (header req "content-length") with
  | None -> fail 411 "the body's length is missing"
  | Some None -> fail 400 "the body's length is malformed"
  | Some (Some n) when n > limits.body -> fail 413 "the body is too long"
  | Some (Some n) ->
      let b = Buffer.create n in
      let rec go () =
        if Buffer.length b = n then Ok (Buffer.contents b)
        else
          let* c = byte r in
          match c with
          | None -> fail 400 "the connection ended in the body"
          | Some c ->
              Buffer.add_char b c;
              go ()
      in
      go ()

let reason = function
  | 200 -> "OK"
  | 204 -> "No Content"
  | 303 -> "See Other"
  | 400 -> "Bad Request"
  | 403 -> "Forbidden"
  | 404 -> "Not Found"
  | 405 -> "Method Not Allowed"
  | 408 -> "Request Timeout"
  | 411 -> "Length Required"
  | 413 -> "Content Too Large"
  | 414 -> "URI Too Long"
  | 431 -> "Request Header Fields Too Large"
  | 503 -> "Service Unavailable"
  | _ -> "Status"

let head oc status headers =
  Printf.fprintf oc "HTTP/1.1 %d %s\r\n" status (reason status);
  List.iter (fun (n, v) -> Printf.fprintf oc "%s: %s\r\n" n v) headers

let respond oc status ~headers body =
  head oc status
    (headers
    @ [
        ("Content-Length", string_of_int (String.length body));
        ("Connection", "close");
      ]);
  output_string oc "\r\n";
  output_string oc body;
  flush oc

let events oc ~headers =
  head oc 200
    (headers
    @ [
        ("Content-Type", "text/event-stream");
        ("Cache-Control", "no-store");
        ("Connection", "close");
      ]);
  output_string oc "\r\n";
  flush oc

let comment oc =
  output_string oc ": \n\n";
  flush oc

(* An event's lines end at CR, LF or CRLF. Data is HTML, whose parser reads CR
   and CRLF as LF, so each is sent as LF. *)
let event oc name data =
  let lines =
    String.split_on_char '\n' data
    |> List.concat_map (fun l ->
        let n = String.length l in
        let l =
          if n > 0 && l.[n - 1] = '\r' then String.sub l 0 (n - 1) else l
        in
        String.split_on_char '\r' l)
  in
  Printf.fprintf oc "event: %s\n" name;
  List.iter (Printf.fprintf oc "data: %s\n") lines;
  output_string oc "\n";
  flush oc
