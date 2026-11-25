(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The live page in headless Chrome: real keys and clicks on a page that quill
   serves, read back from the page and the file. Without Chrome every test
   skips. *)

open Windtrap
module Devtools = Quill_devtools
module J = Jsont.Json

let strf = Printf.sprintf
let runner = Filename.concat (Sys.getcwd ()) "../../bin/quill/main.bc.exe"
let cell source = "```ocaml {.run}\n" ^ source ^ "\n```\n"
let write file s = Out_channel.with_open_bin file (fun oc -> output_string oc s)
let read file = In_channel.with_open_bin file In_channel.input_all

(* A notebook of three cells and four blocks of text, the third empty. *)
let source =
  "# Notebook\n\nIntro, [here](#notebook).\n\n" ^ cell "let x = 1"
  ^ "\nMiddle text.\n\n" ^ cell "let y = x + 1" ^ "\n" ^ cell "let z = y + 1"
  ^ "\nEnd.\n"

let index_of sub s =
  let n = String.length sub in
  let rec go i =
    if i + n > String.length s then None
    else if String.sub s i n = sub then Some i
    else go (i + 1)
  in
  go 0

let has sub s = Option.is_some (index_of sub s)

(* The browser: one Chrome and one page for the run. *)

type browser = { chrome : Devtools.t; session : string }

let attach chrome =
  let target =
    Devtools.call chrome "Target.createTarget"
      [ ("url", J.string "about:blank") ]
  in
  let attached =
    Devtools.call chrome "Target.attachToTarget"
      [
        ("targetId", Devtools.member "targetId" target); ("flatten", J.bool true);
      ]
  in
  let session =
    match Devtools.member "sessionId" attached with
    | Jsont.String (s, _) -> s
    | v -> failf "Chrome attached no page: %s" (Devtools.show v)
  in
  let call meth params = ignore (Devtools.call ~session chrome meth params) in
  call "Runtime.enable" [];
  call "Emulation.setDeviceMetricsOverride"
    [
      ("width", J.number 1280.);
      ("height", J.number 900.);
      ("deviceScaleFactor", J.number 1.);
      ("mobile", J.bool false);
    ];
  { chrome; session }

let browser =
  fixture
    ~teardown:(fun b -> Devtools.close b.chrome)
    (fun () ->
      match Devtools.find () with
      | Error why -> skip ~reason:why ()
      | Ok file -> (
          let chrome = Devtools.start file in
          match attach chrome with
          | b -> b
          | exception e ->
              Devtools.close chrome;
              raise e))

(* A page *)

type page = { b : browser; live : Quill_cli.live; file : string }

let call_in b meth params =
  Devtools.call ~session:b.session b.chrome meth params

let call p = call_in p.b

let eval_in b expr =
  let r =
    call_in b "Runtime.evaluate"
      [
        ("expression", J.string expr);
        ("returnByValue", J.bool true);
        ("awaitPromise", J.bool true);
      ]
  in
  (match Devtools.member "exceptionDetails" r with
  | Jsont.Null _ -> ()
  | e -> failf "%s raised %s" expr (Devtools.show e));
  Devtools.member "value" (Devtools.member "result" r)

let eval p = eval_in p.b

let text p expr =
  match eval p expr with
  | Jsont.String (s, _) -> s
  | v -> failf "%s is %s, not text" expr (Devtools.show v)

let holds p expr =
  match eval p ("Boolean(" ^ expr ^ ")") with
  | Jsont.Bool (b, _) -> b
  | v -> failf "%s is %s, not a boolean" expr (Devtools.show v)

(* How long the page and the file may take to show a change, in seconds. *)
let show_wait = 10.

(* [eventually p what holds] waits for [holds], and else fails with what the
   page and the file show then. *)
let eventually p what holds =
  let deadline = Unix.gettimeofday () +. show_wait in
  let rec go () =
    if not (holds ()) then begin
      if Unix.gettimeofday () > deadline then
        failf "never %s\nthe page: %s\nthe file, of digest %s:\n%s" what
          (Devtools.show
             (eval p
                "({ bar: document.querySelector('.live-bar')?.textContent, \
                 cells: document.querySelectorAll('main .cell').length, focus: \
                 document.activeElement?.outerHTML.slice(0, 80), shown: \
                 shownDigest, next, last })"))
          (Digest.BLAKE128.to_hex (Digest.BLAKE128.string (read p.file)))
          (read p.file);
      Unix.sleepf 0.02;
      go ()
    end
  in
  go ()

let until p expr =
  eventually p ("did the page show " ^ expr) (fun () -> holds p expr)

let file p = read p.file
let until_file p what f = eventually p what (fun () -> f (file p))

(* The page's uncaught exceptions. *)
let exceptions p =
  ignore (eval p "0");
  List.filter_map
    (fun m ->
      match Devtools.member "method" m with
      | Jsont.String ("Runtime.exceptionThrown", _) ->
          let params = Devtools.member "params" m in
          let details = Devtools.member "exceptionDetails" params in
          Some (Devtools.show (Devtools.member "exception" details))
      | _ -> None)
    (Devtools.drain p.b.chrome)

(* [with_page ?hold source f] serves [source] and calls [f] on its page, which
   ends with no uncaught exception. With [hold], Chrome holds the page's stream
   of events until {!release}. *)
let with_page ?(hold = false) source f =
  let b = browser () in
  let file = Filename.concat (temp_dir ()) "nb.md" in
  write file source;
  let live =
    match Quill_cli.open_live ~runner file with
    | Ok l -> l
    | Error e -> failf "%s does not open: %s" file e
  in
  let p = { b; live; file } in
  let leave () =
    if hold then ignore (call p "Fetch.disable" []);
    ignore (call p "Page.navigate" [ ("url", J.string "about:blank") ]);
    Quill_cli.close_live live
  in
  Fun.protect ~finally:leave @@ fun () ->
  ignore (Devtools.drain b.chrome);
  if hold then begin
    let events =
      J.object' [ J.mem (J.name "urlPattern") (J.string "*/events?*") ]
    in
    ignore (call p "Fetch.enable" [ ("patterns", J.list [ events ]) ])
  end;
  ignore
    (call p "Page.navigate" [ ("url", J.string (Quill_cli.live_url live)) ]);
  (* The page script runs after the server's HTML shows, and makes the first
     cell a tab stop once its keys are bound: before, a cell takes no focus. *)
  until p
    "document.querySelector('main .cell')?.hasAttribute('tabindex') || \
     document.querySelector('main > pre.error')";
  let error =
    text p "document.querySelector('main > pre.error')?.textContent ?? ''"
  in
  if error <> "" then failf "the page is an error: %s" error;
  f p;
  equal ~msg:"uncaught exceptions" (list string) [] (exceptions p)

(* [release p] lets the stream of events Chrome holds go on, and is the uncaught
   exceptions until then. *)
let release p =
  let paused = ref None and thrown = ref [] in
  let seen m =
    match Devtools.member "method" m with
    | Jsont.String ("Fetch.requestPaused", _) ->
        paused :=
          Some (Devtools.member "requestId" (Devtools.member "params" m))
    | Jsont.String ("Runtime.exceptionThrown", _) ->
        thrown := Devtools.show (Devtools.member "params" m) :: !thrown
    | _ -> ()
  in
  eventually p "did Chrome hold the stream" (fun () ->
      List.iter seen (Devtools.drain p.b.chrome);
      Option.is_some !paused);
  ignore (call p "Fetch.continueRequest" [ ("requestId", Option.get !paused) ]);
  List.rev !thrown

(* Keys and the pointer *)

let keys =
  [
    ("Enter", ("Enter", 13, "\r"));
    ("Escape", ("Escape", 27, ""));
    ("Tab", ("Tab", 9, ""));
    ("ArrowDown", ("ArrowDown", 40, ""));
    ("ArrowUp", ("ArrowUp", 38, ""));
    ("ArrowRight", ("ArrowRight", 39, ""));
    ("Backspace", ("Backspace", 8, ""));
  ]

(* [press ?shift ?ctrl p key] presses and releases [key], a name of [keys] or a
   character. A key with Ctrl types nothing. *)
let press_in ?(shift = false) ?(ctrl = false) b key =
  let code, keycode, text =
    match List.assoc_opt key keys with
    | Some k -> k
    | None ->
        (* Only letters, digits and space have the key code of their character:
           the code of ( is Down's. *)
        let c = Char.uppercase_ascii key.[0] in
        let alnum =
          (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c = ' '
        in
        ("", (if alnum then Char.code c else 0), key)
  in
  let text = if ctrl then "" else text in
  let modifiers = (if ctrl then 2 else 0) + if shift then 8 else 0 in
  let event kind extra =
    ignore
      (call_in b "Input.dispatchKeyEvent"
         ([
            ("type", J.string kind);
            ("key", J.string key);
            ("code", J.string code);
            ("windowsVirtualKeyCode", J.number (float_of_int keycode));
            ("modifiers", J.number (float_of_int modifiers));
          ]
         @ extra))
  in
  if text = "" then event "rawKeyDown" []
  else event "keyDown" [ ("text", J.string text) ];
  event "keyUp" []

let press ?shift ?ctrl p key = press_in ?shift ?ctrl p.b key

(* [type_text p s] types [s] a key at a time, a newline by Enter. *)
let type_text p s =
  String.iter
    (fun c -> press p (if c = '\n' then "Enter" else String.make 1 c))
    s

let centre p selector =
  let expr =
    strf
      "(() => { const e = document.querySelector(%S); if (!e) return null; \
       e.scrollIntoView({ block: 'center' }); const r = \
       e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / \
       2]; })()"
      selector
  in
  match eval p expr with
  | Jsont.Array ([ Jsont.Number (x, _); Jsont.Number (y, _) ], _) -> (x, y)
  | _ -> failf "the page has no %s" selector

(* [click_at ?count p (x, y)] moves the pointer to [(x, y)] and clicks there
   [count] times, a double click when [count] is [2]. *)
let click_at ?(count = 1) p (x, y) =
  ignore
    (call p "Input.dispatchMouseEvent"
       [ ("type", J.string "mouseMoved"); ("x", J.number x); ("y", J.number y) ]);
  for n = 1 to count do
    List.iter
      (fun kind ->
        ignore
          (call p "Input.dispatchMouseEvent"
             [
               ("type", J.string kind);
               ("x", J.number x);
               ("y", J.number y);
               ("button", J.string "left");
               ("clickCount", J.number (float_of_int n));
             ]))
      [ "mousePressed"; "mouseReleased" ]
  done

(* [click ?count p selector] clicks the middle of [selector]. *)
let click ?count p selector = click_at ?count p (centre p selector)

(* [touching p f] calls [f] while [p] takes touches as a phone does. *)
let touching p f =
  let touch on =
    ignore
      (call p "Emulation.setTouchEmulationEnabled"
         [ ("enabled", J.bool on); ("maxTouchPoints", J.number 1.) ])
  in
  touch true;
  Fun.protect ~finally:(fun () -> touch false) f

(* [tap p selector] touches the middle of [selector] and lifts. *)
let tap p selector =
  let x, y = centre p selector in
  let point =
    J.object'
      [ J.mem (J.name "x") (J.number x); J.mem (J.name "y") (J.number y) ]
  in
  List.iter
    (fun (kind, points) ->
      ignore
        (call p "Input.dispatchTouchEvent"
           [ ("type", J.string kind); ("touchPoints", J.list points) ]))
    [ ("touchStart", [ point ]); ("touchEnd", []) ]

(* What the page shows *)

let cell_at i = strf "main .cell[data-cell=\"%d\"]" i
let prose_at k = strf "main .prose[data-prose=\"%d\"]" k

(* Test setup puts the focus where a test starts. *)
let focus p selector =
  ignore (eval p (strf "document.querySelector(%S).focus()" selector))

let caret_at_end p =
  ignore (eval p "document.activeElement.setSelectionRange(1e9, 1e9)")

(* [focused p] names the focus: ["cell 1"], ["prose 2"], or ["textarea in cell
   1"]. *)
let focused p =
  text p
    "(() => { const a = document.activeElement; const item = a.closest('main \
     .cell[data-cell], main .prose'); if (!item) return a.tagName; const name \
     = item.matches('.cell') ? 'cell ' + item.dataset.cell : 'prose ' + \
     item.dataset.prose; return a === item ? name : a.tagName.toLowerCase() + \
     ' in ' + name; })()"

let value p = text p "document.activeElement.value"

(* [picked p] is the text selected in the focused textarea. *)
let picked p =
  text p
    "(() => { const t = document.activeElement; return \
     t.value.slice(t.selectionStart, t.selectionEnd); })()"

let caret p = text p "String(document.activeElement.selectionStart)"

let shown p selector =
  text p (strf "document.querySelector(%S)?.textContent ?? ''" selector)

let cells_in s = List.length (String.split_on_char '`' s) / 6

(* Keyboard *)

let ran p i =
  until p (strf "document.querySelector('%s .outputs pre')" (cell_at i))

let keymap =
  cases "The keyboard" ~id:fst
    [
      ( "J and K visit cells and text in file order",
        fun p ->
          focus p (cell_at 0);
          let seen =
            List.map
              (fun k ->
                press p k;
                focused p)
              [ "j"; "j"; "j"; "j"; "j"; "k" ]
          in
          equal (list string)
            [ "prose 1"; "cell 1"; "cell 2"; "prose 3"; "prose 3"; "cell 2" ]
            seen );
      ( "Down and Up visit cells and text in file order",
        fun p ->
          focus p (cell_at 0);
          let seen =
            List.map
              (fun k ->
                press p k;
                focused p)
              [ "ArrowDown"; "ArrowDown"; "ArrowUp" ]
          in
          equal (list string) [ "prose 1"; "cell 1"; "prose 1" ] seen );
      ( "Enter edits the selected cell, and Esc returns to it",
        fun p ->
          focus p (cell_at 1);
          press p "Enter";
          equal string "textarea in cell 1" (focused p);
          press p "Escape";
          equal string "cell 1" (focused p) );
      ( "An edited cell draws its textarea's ring alone",
        fun p ->
          focus p (cell_at 1);
          press p "Enter";
          let outline e = text p (strf "getComputedStyle(%s).outlineStyle" e) in
          equal ~msg:"the cell" string "none"
            (outline (strf "document.querySelector('%s')" (cell_at 1)));
          equal ~msg:"the textarea" string "solid"
            (outline "document.activeElement") );
      ( "Esc writes a changed cell and runs nothing",
        fun p ->
          focus p (cell_at 1);
          press p "Enter";
          caret_at_end p;
          type_text p " + 0";
          press p "Escape";
          until_file p "the edit was written" (has "let y = x + 1 + 0\n");
          Quill_cli.settle p.live;
          equal ~msg:"outputs" bool false
            (holds p "document.querySelector('main .outputs pre')") );
      ( "Enter edits the selected text, and Esc writes it and returns to it",
        fun p ->
          focus p (prose_at 1);
          press p "Enter";
          equal string "textarea in prose 1" (focused p);
          type_text p " More.";
          press p "Escape";
          equal string "prose 1" (focused p);
          until_file p "the text was written" (has "\nMiddle text. More.\n") );
      ( "Shift-Enter in text writes it and selects what follows",
        fun p ->
          focus p (prose_at 1);
          press p "Enter";
          type_text p " More.";
          press ~shift:true p "Enter";
          equal string "cell 1" (focused p);
          until_file p "the text was written" (has "\nMiddle text. More.\n") );
      ( "Ctrl-Enter in text writes it and stays",
        fun p ->
          focus p (prose_at 1);
          press p "Enter";
          type_text p " More.";
          press ~ctrl:true p "Enter";
          until_file p "the text was written" (has "\nMiddle text. More.\n");
          equal string "textarea in prose 1" (focused p) );
      ( "A click selects text, and a double click edits it",
        fun p ->
          click p (prose_at 1 ^ " p");
          equal string "prose 1" (focused p);
          click ~count:2 p (prose_at 1 ^ " p");
          equal string "textarea in prose 1" (focused p) );
      ( "A click on a link in text follows it",
        fun p ->
          click p (prose_at 0 ^ " a");
          equal ~msg:"location" string "#notebook" (text p "location.hash");
          equal ~msg:"editing" bool false
            (holds p "document.querySelector('main .prose textarea')") );
      ( "B on the text after the last cell adds a cell below it",
        fun p ->
          focus p (prose_at 3);
          press p "b";
          until p
            (strf "document.activeElement.matches('%s textarea')" (cell_at 3));
          equal ~msg:"cells" int 4 (cells_in (file p));
          contains ~msg:"below the text" ~sub:"End.\n\n```ocaml {.run}\n```"
            (file p) );
      ( "T on a cell edits the text below it, on a new first paragraph",
        fun p ->
          focus p (cell_at 0);
          press p "t";
          equal string "textarea in prose 1" (focused p);
          equal ~msg:"caret" string "0" (caret p);
          equal ~msg:"the sheet lists T" bool true
            (holds p
               "[...document.querySelectorAll('dialog.sheet th')].some(t => \
                t.textContent === 'T')") );
      ( "T on text edits it, on a new first paragraph",
        fun p ->
          focus p (prose_at 1);
          press p "t";
          equal string "textarea in prose 1" (focused p);
          equal ~msg:"caret" string "0" (caret p);
          type_text p "New.";
          press p "Escape";
          until_file p "the text was written" (has "\nNew.\n\nMiddle text.\n")
      );
      ( "A on the text before the first cell adds a cell above it",
        fun p ->
          focus p (prose_at 0);
          press p "a";
          until p
            (strf "document.activeElement.matches('%s textarea')" (cell_at 0));
          equal ~msg:"cells" int 4 (cells_in (file p));
          contains ~msg:"first"
            ~sub:"```ocaml {.run}\n```\n\n```ocaml {.run}\nlet x" (file p) );
      ( "B adds a cell below and edits it",
        fun p ->
          focus p (cell_at 1);
          press p "b";
          until p
            (strf "document.activeElement.matches('%s textarea')" (cell_at 2));
          let f = file p in
          equal ~msg:"cells" int 4 (cells_in f);
          contains ~msg:"below"
            ~sub:"let y = x + 1\n```\n\n```ocaml {.run}\n```" f );
      ( "A adds a cell above and edits it",
        fun p ->
          focus p (cell_at 1);
          press p "a";
          until p
            (strf "document.activeElement.matches('%s textarea')" (cell_at 1));
          equal ~msg:"cells" int 4 (cells_in (file p));
          contains ~msg:"above"
            ~sub:"```ocaml {.run}\n```\n\n```ocaml {.run}\nlet y" (file p) );
      ( "D D deletes the cell, and Z restores it",
        fun p ->
          focus p (cell_at 1);
          press p "d";
          press p "d";
          until_file p "the cell was deleted" (fun f -> not (has "let y" f));
          press p "z";
          until_file p "the cell was restored" (String.equal source) );
      ( "Z restores each deleted cell, the last first",
        fun p ->
          focus p (cell_at 1);
          press p "d";
          press p "d";
          until_file p "the first was deleted" (fun f -> not (has "let y" f));
          until p (strf "!document.querySelector('%s')" (cell_at 2));
          focus p (cell_at 1);
          press p "d";
          press p "d";
          until_file p "the second was deleted" (fun f -> not (has "let z" f));
          until p (strf "!document.querySelector('%s')" (cell_at 1));
          until p "document.activeElement.matches('main .cell')";
          press p "z";
          press p "z";
          until_file p "both were restored" (String.equal source) );
      ( "A delete selects the cell above, and a second click where Delete was \
         deletes nothing",
        fun p ->
          let at = centre p (cell_at 1 ^ " .tools .delete") in
          click_at p at;
          until_file p "the cell was deleted" (fun f -> not (has "let y" f));
          until p (strf "!document.querySelector('%s')" (cell_at 2));
          until p
            (strf "document.activeElement === document.querySelector('%s')"
               (cell_at 0));
          click_at p at;
          Quill_cli.settle p.live;
          equal ~msg:"cells" int 2 (cells_in (file p)) );
      ( "Shift-Enter runs to the cell and selects the next code cell",
        fun p ->
          focus p (cell_at 0);
          press ~shift:true p "Enter";
          equal string "cell 1" (focused p);
          ran p 0;
          contains ~sub:"val x : int = 1" (shown p (cell_at 0)) );
      ( "Shift-Enter on the last cell runs it, selects it and adds nothing",
        fun p ->
          focus p (cell_at 2);
          press ~shift:true p "Enter";
          ran p 2;
          Quill_cli.settle p.live;
          equal string "cell 2" (focused p);
          equal ~msg:"cells in the file" int 3 (cells_in (file p));
          equal ~msg:"cells on the page" bool false
            (holds p (strf "document.querySelector('%s')" (cell_at 3))) );
    ]
    (fun (_, f) -> with_page source f)

(* Runs *)

let runs =
  cases "Runs" ~id:fst
    [
      ( "Ctrl-Enter runs to the cell and no cell below it",
        fun p ->
          focus p (cell_at 1);
          press ~ctrl:true p "Enter";
          ran p 1;
          Quill_cli.settle p.live;
          contains ~msg:"cell 0" ~sub:"val x : int = 1" (shown p (cell_at 0));
          contains ~msg:"cell 1" ~sub:"val y : int = 2" (shown p (cell_at 1));
          equal ~msg:"cell 2 ran" bool false
            (holds p
               (strf "document.querySelector('%s .outputs pre')" (cell_at 2)))
      );
      ( "Run all runs every cell",
        fun p ->
          click p ".live-bar button.primary";
          ran p 2;
          contains ~sub:"val z : int = 3" (shown p (cell_at 2)) );
    ]
    (fun (_, f) -> with_page source f)

(* A key pressed before the page's first event acts on the page the server's
   HTML showed. *)
let early =
  test "A key pressed before the stream's first page adds where it was pressed"
  @@ fun () ->
  with_page ~hold:true source @@ fun p ->
  focus p (cell_at 2);
  press p "b";
  equal ~msg:"uncaught exceptions" (list string) [] (release p);
  until p (strf "document.activeElement.matches('%s textarea')" (cell_at 3));
  contains ~msg:"below" ~sub:"let z = y + 1\n```\n\n```ocaml {.run}\n```"
    (file p)

(* On a phone, which has no Z, Undo stays in the bar through taps and runs,
   until the reader dismisses it or the file changes again. *)
let undo_on_touch =
  cases "Undo on a touch screen" ~id:fst
    [
      ( "Undo outlives taps and runs",
        fun p ->
          focus p (cell_at 1);
          tap p (cell_at 1 ^ " .tools .delete");
          until_file p "the cell was deleted" (fun f -> not (has "let y" f));
          until p "document.querySelector('.live-bar .notice button')";
          tap p (prose_at 1 ^ " p");
          contains ~msg:"after a tap" ~sub:"Undo" (shown p ".live-bar .notice");
          tap p ".live-bar button.primary";
          until p (strf "document.querySelector('%s .outputs pre')" (cell_at 1));
          Quill_cli.settle p.live;
          contains ~msg:"after a run" ~sub:"Undo" (shown p ".live-bar .notice");
          tap p ".live-bar .notice button";
          until_file p "the cell was restored" (String.equal source) );
      ( "Dismiss ends Undo",
        fun p ->
          focus p (cell_at 1);
          tap p (cell_at 1 ^ " .tools .delete");
          until p "document.querySelector('.live-bar .notice button')";
          tap p ".live-bar .notice button:last-of-type";
          equal ~msg:"the bar" string "" (shown p ".live-bar .notice");
          focus p (cell_at 0);
          press p "z";
          Quill_cli.settle p.live;
          equal ~msg:"cells" int 2 (cells_in (file p)) );
      ( "A change to the file ends Undo",
        fun p ->
          focus p (cell_at 1);
          tap p (cell_at 1 ^ " .tools .delete");
          until p "document.querySelector('.live-bar .notice button')";
          focus p (cell_at 0);
          press p "b";
          until p
            (strf "document.activeElement.matches('%s textarea')" (cell_at 1));
          equal ~msg:"the bar" string "" (shown p ".live-bar .notice") );
    ]
    (fun (_, f) -> with_page source (fun p -> touching p (fun () -> f p)))

(* Text *)

let edit_text p k =
  click ~count:2 p (prose_at k ^ " p");
  caret_at_end p

let note p k = shown p (prose_at k ^ " .note")

(* [refused why line typed p] types [typed] at the end of the last text: the
   page refuses it, leads its note with [why], and selects the [line] that holds
   what it refuses. *)
let refused why line typed p =
  edit_text p 3;
  type_text p typed;
  press p "Escape";
  until p (strf "document.querySelector('%s .note')" (prose_at 3));
  let n = note p 3 in
  equal ~msg:"the note leads with why" string why
    (String.sub n 0 (min (String.length why) (String.length n)));
  equal ~msg:"the line selected" string line
    (text p
       (strf
          "(() => { const t = document.querySelector('%s textarea'); return \
           t.value.slice(t.selectionStart, t.selectionEnd); })()"
          (prose_at 3)));
  equal ~msg:"the text" string ("End." ^ typed)
    (text p (strf "document.querySelector('%s textarea').value" (prose_at 3)));
  equal ~msg:"the file" string source (file p)

let text_edits =
  cases "Text" ~id:fst
    [
      ( "An edit of text writes its block's bytes alone",
        fun p ->
          edit_text p 1;
          type_text p " More.";
          press p "Escape";
          until_file p "the text was written" (has "Middle text. More.");
          let before, after = ("\nMiddle text.\n", "\nMiddle text. More.\n") in
          let i = Option.get (index_of before source) in
          let expected =
            String.sub source 0 i ^ after
            ^ String.sub source
                (i + String.length before)
                (String.length source - i - String.length before)
          in
          equal string expected (file p) );
      ( "A code cell in text is refused, and the text kept",
        refused
          "Text can't hold a code cell; add one with + Code (line 3 of this \
           text)"
          "```ocaml {.run}" "\n\n```ocaml {.run}\nlet w = 1\n```" );
      ( "Math in text is refused, and the text kept",
        refused
          "Math is not rendered yet; put it in backquotes for now (line 1 of \
           this text)"
          "End. $x$" " $x$" );
      ( "+ Text puts the caret on a new first paragraph of the text below",
        fun p ->
          focus p (cell_at 0);
          click p (cell_at 0 ^ " .insert .text");
          equal string "textarea in prose 1" (focused p);
          equal ~msg:"caret" string "0"
            (text p "String(document.activeElement.selectionStart)");
          type_text p "New.";
          press p "Escape";
          until_file p "the text was written" (has "\nNew.\n\nMiddle text.\n")
      );
      ( "+ Text between two cells opens an empty block, written only with text",
        fun p ->
          focus p (cell_at 1);
          click p (cell_at 1 ^ " .insert .text");
          equal string "textarea in prose 2" (focused p);
          press p "Escape";
          until p (strf "document.querySelector('%s').hidden" (prose_at 2));
          equal ~msg:"the file" string source (file p);
          focus p (cell_at 1);
          click p (cell_at 1 ^ " .insert .text");
          type_text p "Between.";
          press p "Escape";
          until_file p "the text was written"
            (has "let y = x + 1\n```\n\nBetween.\n\n```ocaml") );
    ]
    (fun (_, f) -> with_page source f)

(* A notebook whose text has emphasis and a link to another site. *)
let linked =
  "# Notebook\n\nOne two *three* four, [a site](https://example.org/).\n\n"
  ^ cell "let x = 1"

let text_pointer =
  cases "Text and the pointer" ~id:fst
    [
      ( "A double click on text puts the caret where it was clicked",
        fun p ->
          click ~count:2 p (prose_at 0 ^ " em");
          equal string "textarea in prose 0" (focused p);
          let v = value p and at = int_of_string (caret p) in
          let i = Option.get (index_of "three" v) in
          if at < i || at > i + 5 then
            failf "the caret is at %d of %S, outside three" at v );
      ( "A link to another site opens in a new tab",
        fun p ->
          equal string "_blank noopener"
            (text p
               "(() => { const a = document.querySelector('main .prose \
                a[href^=\"https\"]'); return a.target + ' ' + a.rel; })()") );
    ]
    (fun (_, f) -> with_page linked f)

(* The code editor: what typing a key at a time leaves in a new cell. *)

let typed p keys =
  focus p (cell_at 2);
  press p "b";
  until p (strf "document.activeElement.matches('%s textarea')" (cell_at 3));
  type_text p keys;
  value p

(* [coded p code keys] is the text of a new cell that holds [code], after [keys]
   typed at its end. *)
let coded p code keys =
  ignore (typed p "");
  ignore
    (eval p
       (strf
          "(() => { const t = document.activeElement; t.value = %S; \
           t.setSelectionRange(1e9, 1e9); })()"
          code));
  type_text p keys;
  value p

let shapes =
  cases "Indentation"
    ~id:(fun (name, _, _) -> name)
    [
      ( "let … in",
        "let g x =\nlet y = x + 1 in\ny",
        "let g x =\n  let y = x + 1 in\n  y" );
      ( "in on its own line",
        "let k =\nlet a = 1\nin\na",
        "let k =\n  let a = 1\n  in\n  a" );
      ( "match … with | …",
        "let f x =\nmatch x with\n| 0 -> 1\n| n -> n",
        "let f x =\n  match x with\n  | 0 -> 1\n  | n -> n" );
      ( "match at a line's end",
        "let f x =\nmatch\nx\nwith\n| 0 -> 1",
        "let f x =\n  match\n    x\n  with\n  | 0 -> 1" );
      ( "if … then … else",
        "let h x =\nif x then\n1\nelse\n2",
        "let h x =\n  if x then\n    1\n  else\n    2" );
      ( "else under a then that starts its line",
        "let e x =\nif x\nthen 1\nelse 2",
        "let e x =\n  if x\n  then 1\n  else 2" );
      ( "else if",
        "let c x =\nif a then 1\nelse if b then 2\nelse 3",
        "let c x =\n  if a then 1\n  else if b then 2\n  else 3" );
      ( "try … with",
        "let t () =\ntry\nf ()\nwith _ -> 0",
        "let t () =\n  try\n    f ()\n  with _ -> 0" );
      ( "begin … end",
        "let () =\nbegin\nf ()\nend\n",
        "let () =\n  begin\n    f ()\n  end\n  " );
      ( "for … done",
        "let () =\nfor i = 1 to 2 do\nf i\ndone\n",
        "let () =\n  for i = 1 to 2 do\n    f i\n  done\n  " );
      ( "a closer that starts its line goes under its opener's line",
        "let a = [|\n1;\n|]",
        "let a = [|\n  1;\n|]" );
      ( "| aligns with its function",
        "let f = function\n| 0 -> 1\n| n -> n",
        "let f = function\n  | 0 -> 1\n  | n -> n" );
      ( "|> at a line's start is no case",
        "let f x =\nmatch x with\n| 0 ->\na\n|> g",
        "let f x =\n  match x with\n  | 0 ->\n    a\n    |> g" );
      ( "|| at a line's start is no case",
        "let f x =\nmatch x with\n| 0 ->\na\n|| b",
        "let f x =\n  match x with\n  | 0 ->\n    a\n    || b" );
      ( "Enter leaves no spaces on a blank line",
        "let f x =\n\nx",
        "let f x =\n\n  x" );
    ]
    (fun (_, keys, expected) ->
      with_page source (fun p -> equal string expected (typed p keys)))

(* A closer's opener is found past what OCaml reads as one token: strings,
   quoted strings, character literals and comments. *)
let lexed =
  cases "Indentation past literals and comments"
    ~id:(fun (name, _, _) -> name)
    [
      ( ") that starts its line goes under its opener's line",
        "let p = f (\n  1",
        "let p = f (\n  1\n)" );
      ("a ) in a string", "let p = f (\n  \")\";", "let p = f (\n  \")\";\n)");
      ( "a ) in a quoted string",
        "let p = f (\n  {|)|};",
        "let p = f (\n  {|)|};\n)" );
      ( "a ) in a quoted string with an id",
        "let p = f (\n  {id|)|}|id};",
        "let p = f (\n  {id|)|}|id};\n)" );
      ("a ) in a character", "let p = f (\n  ')';", "let p = f (\n  ')';\n)");
      ( "a quote in a character",
        "let p = f (\n  '\"' ^ \")\";",
        "let p = f (\n  '\"' ^ \")\";\n)" );
      ( "an escaped quote in a character",
        "let p = f (\n  '\\'' ^ \")\";",
        "let p = f (\n  '\\'' ^ \")\";\n)" );
      ("a ) in a comment", "let p = f (\n  (* ) *)", "let p = f (\n  (* ) *)\n)");
      ( "a string in a comment",
        "let p = f (\n  (* \"*)\" ) *)",
        "let p = f (\n  (* \"*)\" ) *)\n)" );
      ( "a type variable",
        "let p : 'a list = f (\n  ')';",
        "let p : 'a list = f (\n  ')';\n)" );
      ("a record", "let r = {\n  a = '}';", "let r = {\n  a = '}';\n}");
    ]
    (fun (_, code, expected) ->
      let closer = String.make 1 expected.[String.length expected - 1] in
      with_page source (fun p ->
          equal string expected (coded p code ("\n" ^ closer))))

let closing =
  cases "Closing words" ~id:fst
    [
      ( "A closing word on the last line goes under its opener on Esc",
        fun p ->
          ignore (typed p "let () =\nbegin\nf ()\nend");
          press p "Escape";
          until_file p "the cell was written"
            (has "let () =\n  begin\n    f ()\n  end\n```") );
    ]
    (fun (_, f) -> with_page source f)

let brackets =
  cases "Brackets"
    ~id:(fun (name, _, _) -> name)
    [
      ("( closes at a line's end", "f (", "f ()");
      ( "a typed closer steps over the one the page typed",
        "f (x) + 1",
        "f (x) + 1" );
      ("[ and { close before a space or a closer", "[1] {a}", "[1] {a}");
      ("a quote closes and steps over", "\"ab\" ^ s", "\"ab\" ^ s");
      ("' closes nothing", "'a", "'a");
      ("Backspace in an empty pair deletes both halves", "f (\b", "f ");
      ( "Enter in a pair puts the closer on its own line",
        "let r = {\na = 1;\nb = 2",
        "let r = {\n  a = 1;\n  b = 2\n}" );
    ]
    (fun (_, keys, expected) ->
      with_page source (fun p ->
          let typed p keys =
            match String.split_on_char '\b' keys with
            | [ before; after ] ->
                ignore (typed p before);
                press p "Backspace";
                type_text p after;
                value p
            | _ -> typed p keys
          in
          equal string expected (typed p keys)))

(* One highlight request goes at a time, and the copy under the text shows the
   last text highlighted. *)
let highlighting =
  test "One highlight request is in flight at a time" @@ fun () ->
  with_page source @@ fun p ->
  ignore
    (eval p
       "(() => { window.inflight = 0; window.most = 0; const f = window.fetch; \
        window.fetch = async (...a) => { const h = \
        String(a[0]).startsWith('/highlight'); if (h) { inflight++; most = \
        Math.max(most, inflight); } try { return await f(...a); } finally { if \
        (h) inflight--; } }; })()");
  let v = typed p "let a = 1 + 2 + 3 + 4 + 5" in
  until p
    (strf
       "inflight === 0 && document.querySelector('%s .editor code \
        span')?.closest('code').textContent === %S"
       (cell_at 3) (v ^ "\n"));
  equal ~msg:"requests in flight at most" string "1" (text p "String(most)")

(* While an input method composes, the textarea shows its own text. *)
let composing =
  test "Text being composed shows" @@ fun () ->
  with_page source @@ fun p ->
  ignore (typed p "");
  let colour () = text p "getComputedStyle(document.activeElement).color" in
  let transparent = colour () in
  ignore
    (call p "Input.imeSetComposition"
       [
         ("text", J.string "ni");
         ("selectionStart", J.number 2.);
         ("selectionEnd", J.number 2.);
       ]);
  if colour () = transparent then failf "the composition is %s" transparent;
  ignore (call p "Input.insertText" [ ("text", J.string "ni") ]);
  equal ~msg:"after" string transparent (colour ());
  equal ~msg:"the text" string "ni" (value p)

let comments =
  cases "Comments" ~id:fst
    [
      ( "Ctrl-/ wraps the selected lines in one comment",
        fun p ->
          ignore (coded p "let a = 1\nlet b = 2" "");
          ignore (eval p "document.activeElement.select()");
          press ~ctrl:true p "/";
          equal string "(* let a = 1\nlet b = 2 *)" (value p) );
      ( "Ctrl-/ on one comment unwraps it",
        fun p ->
          ignore (coded p "let a = 1\nlet b = 2" "");
          ignore (eval p "document.activeElement.select()");
          press ~ctrl:true p "/";
          press ~ctrl:true p "/";
          equal string "let a = 1\nlet b = 2" (value p) );
      ( "Ctrl-/ wraps comments in one, and unwraps only the outer pair",
        fun p ->
          ignore (coded p "(* a *) x (* b *)" "");
          ignore (eval p "document.activeElement.select()");
          press ~ctrl:true p "/";
          equal ~msg:"wrapped" string "(* (* a *) x (* b *) *)" (value p);
          press ~ctrl:true p "/";
          equal ~msg:"unwrapped" string "(* a *) x (* b *)" (value p) );
      ( "Ctrl-/ keeps the lines' indentation",
        fun p ->
          ignore (coded p "let f =\n  a\n  b" "");
          ignore (eval p "document.activeElement.setSelectionRange(8, 1e9)");
          press ~ctrl:true p "/";
          equal string "let f =\n  (* a\n  b *)" (value p) );
      ( "Ctrl-/ with a caret alone comments its line",
        fun p ->
          ignore (coded p "let a = 1\nlet b = 2" "");
          press ~ctrl:true p "/";
          equal string "let a = 1\n(* let b = 2 *)" (value p) );
      ( "( before a letter closes nothing",
        fun p ->
          ignore (typed p "x");
          ignore (eval p "document.activeElement.setSelectionRange(0, 0)");
          type_text p "(";
          equal string "(x" (value p) );
    ]
    (fun (_, f) -> with_page source f)

(* The state rail *)

let three =
  "# Notebook\n\n" ^ cell "let x = 1" ^ "\n" ^ cell "let y = x + 1"
  ^ "\nBetween.\n\n" ^ cell "let z = y + 1"

let failing =
  "# Notebook\n\n" ^ cell "let x = 1" ^ "\n" ^ cell "let y : string = x"
  ^ "\nBetween.\n\n" ^ cell "let z = 3"

(* As [failing], with text of two bytes a character before the error. *)
let failing_wide =
  "# Notebook\n\n" ^ cell "let x = 1" ^ "\n"
  ^ cell "let y : string = (* \xc3\xa9t\xc3\xa9 *) x"
  ^ "\nBetween.\n\n" ^ cell "let z = 3"

(* A notebook whose second cell runs until stopped. *)
let looping =
  "# Notebook\n\n" ^ cell "let x = 1" ^ "\n"
  ^ cell
      "let () = let t = Sys.time () in while Sys.time () -. t < 60. do () done"
  ^ "\n" ^ cell "let z = 3"

(* A notebook of an input and a cell that reads it. *)
let reading =
  "# Notebook\n\n"
  ^ cell "let lr = Quill2.Input.float ~min:0. ~max:1. ~default:0.001 \"lr\""
  ^ "\n" ^ cell "let y = lr *. 2."

let marks p =
  text p
    "[...document.querySelectorAll('main .cell')].map(c => c.dataset.mark ?? \
     '-').join(' ')"

(* [rails p] says which cells and blocks of text draw a rail, in file order. *)
let rails p =
  text p
    "[...document.querySelectorAll('main .cell, main .prose')].filter(e => \
     e.checkVisibility() && getComputedStyle(e, '::before').content !== \
     'none').map(e => e.matches('.cell') ? 'cell ' + e.dataset.cell : 'prose ' \
     + e.dataset.prose).join(', ')"

let reasons p =
  text p
    "[...document.querySelectorAll('main .why')].filter(w => \
     getComputedStyle(w).display !== 'none').map(w => \
     w.closest('.cell').dataset.cell + ': ' + w.textContent).join('; ')"

(* [run_all p] runs every cell and waits for the last to show it ran, or to be
   blocked. *)
let run_all p =
  click p ".live-bar button.primary";
  until p
    (strf
       "document.querySelector('%s .outputs pre') || \
        document.querySelector('%s[data-mark=blocked]')"
       (cell_at 2) (cell_at 2));
  Quill_cli.settle p.live

(* A run of every cell, then an edit of the first and a run to it: the cells
   below it are stale. *)
let stale p =
  run_all p;
  focus p (cell_at 0);
  press p "Enter";
  caret_at_end p;
  type_text p " + 0";
  press ~ctrl:true p "Enter";
  (* The edit first marks the cells from the edited one stale, then the run
     takes the edited one out of the range: the range starts at cell 1 once the
     run ended. *)
  until p
    (strf
       "!document.querySelector('%s').dataset.mark && \
        document.querySelector('%s .to')"
       (cell_at 0) (cell_at 1));
  Quill_cli.settle p.live;
  focus p "main .prose[data-prose=\"0\"]"

let rail_cases =
  cases "The state rail" ~id:fst
    [
      ( "A notebook that never ran draws no rail",
        fun p -> equal string "" (rails p) );
      ( "A stale range draws one rail, with its reason once, at its head",
        fun p ->
          stale p;
          equal ~msg:"marks" string "- stale stale" (marks p);
          equal ~msg:"rails" string "cell 1, prose 2, cell 2" (rails p);
          equal ~msg:"reasons" string "1: Stale · cell 1 changed" (reasons p);
          equal ~msg:"Run to here" string "1:2"
            (text p
               "[...document.querySelectorAll('main .to')].map(b => \
                b.closest('.cell').dataset.cell + ':' + b.dataset.to).join()")
      );
      ( "Each cell of a range describes its state",
        fun p ->
          stale p;
          equal string "Stale · cell 1 changed"
            (text p
               (strf
                  "document.getElementById(document.querySelector('%s').getAttribute('aria-describedby')).textContent"
                  (cell_at 2))) );
      ( "A selected cell of a range shows its reason",
        fun p ->
          stale p;
          focus p (cell_at 2);
          equal string "1: Stale · cell 1 changed; 2: Stale · cell 1 changed"
            (reasons p) );
      ( "Run to here runs to the range's last cell",
        fun p ->
          stale p;
          click p (cell_at 1 ^ " .to");
          until p (strf "!document.querySelector('main .cell[data-mark]')");
          equal string "" (rails p) );
      ( "A failing cell draws no rail, and the cells below one blocked rail",
        fun p ->
          run_all p;
          equal ~msg:"marks" string "- - blocked" (marks p);
          equal ~msg:"rails" string "cell 2" (rails p);
          equal ~msg:"reasons" string "2: Blocked by cell 2" (reasons p) );
      ( "Editing a range's head shows its reason on the next cell",
        fun p ->
          stale p;
          click p (cell_at 1 ^ " pre.code");
          caret_at_end p;
          type_text p " ";
          equal string "1: Edited; 2: Stale · cell 1 changed" (reasons p) );
      ( "A blocked range's head edits the failing cell at its error",
        fun p ->
          run_all p;
          equal ~msg:"the action" string "Edit cell 2"
            (shown p (cell_at 2 ^ " .to"));
          equal ~msg:"no time" string "" (shown p (cell_at 2 ^ " .time"));
          click p (cell_at 2 ^ " .to");
          equal ~msg:"focus" string "textarea in cell 1" (focused p);
          equal ~msg:"selection" string "x" (picked p) );
      ( "An error's link selects the characters the error names",
        fun p ->
          run_all p;
          click p (cell_at 1 ^ " .outputs a[data-line]");
          equal ~msg:"focus" string "textarea in cell 1" (focused p);
          equal ~msg:"selection" string "x" (picked p) );
      ( "After multi-byte text, an error's underline and link name its \
         characters",
        fun p ->
          run_all p;
          equal ~msg:"underline" string "x"
            (shown p (cell_at 1 ^ " pre.code .error-at"));
          click p (cell_at 1 ^ " .outputs a[data-line]");
          equal ~msg:"selection" string "x" (picked p) );
      ( "A run draws the running cell's rail with its timer, the queued \
         cells', and Stop a stopped rail with its time",
        fun p ->
          click p ".live-bar button.primary";
          until p
            (strf "%S === document.querySelector('%s')?.dataset.mark" "running"
               (cell_at 1));
          equal ~msg:"marks" string "- running queued" (marks p);
          equal ~msg:"rails" string "cell 1, cell 2" (rails p);
          equal ~msg:"queued" string "Queued" (shown p (cell_at 2 ^ " .why"));
          until p
            (strf
               "/^Running · [1-9]\\d* s$/.test(document.querySelector('%s \
                .why').textContent)"
               (cell_at 1));
          ignore
            (eval p
               "[...document.querySelectorAll('.live-bar button')].find(b => \
                b.textContent === 'Stop').click()");
          until p
            (strf "%S === document.querySelector('%s')?.dataset.mark" "stopped"
               (cell_at 1));
          Quill_cli.settle p.live;
          contains ~msg:"rails" ~sub:"cell 1" (rails p);
          let why = shown p (cell_at 1 ^ " .why") in
          if not (has "Stopped after " why) then failf "the reason is %S" why );
      ( "An input set off the file's value draws an off-file rail",
        fun p ->
          click p ".live-bar button.primary";
          until p (strf "document.querySelector('%s .outputs pre')" (cell_at 1));
          Quill_cli.settle p.live;
          ignore
            (eval p
               "(() => { const i = document.querySelector('main [data-input] \
                input'); i.value = '0.5'; i.dispatchEvent(new Event('change', \
                { bubbles: true })); })()");
          until p
            (strf "%S === document.querySelector('%s')?.dataset.mark" "off-file"
               (cell_at 1));
          Quill_cli.settle p.live;
          equal ~msg:"marks" string "off-file off-file" (marks p);
          equal ~msg:"rails" string "cell 0, cell 1" (rails p);
          equal ~msg:"reasons" string
            "0: Off the file · lr = 0.5 here; the file has 0.001" (reasons p) );
      ( "An error underlines the characters it names",
        fun p ->
          run_all p;
          equal string "x" (shown p (cell_at 1 ^ " pre.code .error-at")) );
      ( "The underline stays while editing, until the code before it changes",
        fun p ->
          run_all p;
          click p (cell_at 1 ^ " pre.code");
          caret_at_end p;
          type_text p " ";
          until p
            (strf "document.querySelector('%s .editor .error-at')" (cell_at 1));
          equal ~msg:"after the error" string "x"
            (shown p (cell_at 1 ^ " .editor .error-at"));
          ignore (eval p "document.activeElement.setSelectionRange(0, 0)");
          type_text p "(* *) ";
          until p
            (strf "!document.querySelector('%s .editor .error-at')" (cell_at 1))
      );
    ]
    (fun (name, f) ->
      let source =
        if has "run draws" name then looping
        else if has "multi-byte" name then failing_wide
        else if has "input" name then reading
        else if
          has "fail" name || has "underline" name || has "rror" name
          || has "blocked" name
        then failing
        else three
      in
      with_page source f)

(* A static page *)

(* A cell that shows an image 640 px wide, whose floor is 480 px. *)
let band =
  {|let band = {svg|<svg xmlns="http://www.w3.org/2000/svg" width="640" height="80"><rect width="640" height="80" fill="#888"/></svg>|svg}
let show ppf () =
  Format.pp_open_stag ppf
    (Format.String_tag ("quill.display\nimage/svg+xml\n\n" ^ band));
  Format.pp_print_string ppf "a band";
  Format.pp_close_stag ppf ()
let () = Format.printf "%a@." show ()|}

let wide =
  "# Wide\n\nA figure alone, then one with a caption.\n\n" ^ cell band
  ^ "\n\
     ```ocaml {.run #band caption=\"A band.\"}\n\
     let () = Format.printf \"%a@.\" show ()\n\
     ```\n"

(* [static source] is the file of the static page of the notebook [source], once
   [quill run] has stored its outputs. *)
let static source =
  let file = Filename.concat (temp_dir ()) "nb.md" in
  write file source;
  let pid =
    Unix.create_process runner
      [| runner; "run"; "--runner"; runner; file |]
      Unix.stdin Unix.stdout Unix.stderr
  in
  (match Unix.waitpid [] pid with
  | _, WEXITED 0 -> ()
  | _ -> failf "quill run of %S failed" source);
  match Quill_cli.export_page file with
  | Ok page -> page
  | Error e -> failf "%s does not export: %s" file e

let viewport b ~width ~mobile =
  ignore
    (call_in b "Emulation.setDeviceMetricsOverride"
       [
         ("width", J.number (Float.of_int width));
         ("height", J.number 800.);
         ("deviceScaleFactor", J.number 1.);
         ("mobile", J.bool mobile);
       ])

(* [settled b expr] waits for [expr] to be [true] on [b]'s page. *)
let settled b expr =
  let deadline = Unix.gettimeofday () +. show_wait in
  let rec go () =
    match eval_in b ("Boolean(" ^ expr ^ ")") with
    | Jsont.Bool (true, _) -> ()
    | _ when Unix.gettimeofday () > deadline -> failf "never %s" expr
    | _ ->
        Unix.sleepf 0.02;
        go ()
  in
  go ()

let frames b =
  match
    eval_in b
      "JSON.stringify([...document.querySelectorAll('main .frame')].map(f => \
       [f.scrollWidth > f.clientWidth, \
       getComputedStyle(f).getPropertyValue('--fade')]))"
  with
  | Jsont.String (s, _) -> s
  | v -> failf "the frames are %s" (Devtools.show v)

(* Two figures, 640 and 300 px wide: on a 320 px screen, whose column is 288 px,
   the first's floor of 480 px is cut and the second's of 225 px fits. *)
let cut_and_whole =
  "# Two\n\nA cut figure, then a whole one.\n\n"
  ^ cell
      {|let band w = Printf.sprintf {svg|<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="80"><rect width="%d" height="80" fill="#888"/></svg>|svg} w w
let show w ppf () =
  Format.pp_open_stag ppf
    (Format.String_tag ("quill.display\nimage/svg+xml\n\n" ^ band w));
  Format.pp_print_string ppf "a band";
  Format.pp_close_stag ppf ()
let () = Format.printf "%a@." (show 640) ()|}
  ^ "\n"
  ^ cell {|let () = Format.printf "%a@." (show 300) ()|}

(* [cues b] is, for each frame of the page, whether it shows that it is cut:
   "scroll →" under it, with height. *)
let cues b =
  match
    eval_in b
      "JSON.stringify([...document.querySelectorAll('main .frame')].map(f => { \
       const a = getComputedStyle(f, '::after'); return \
       a.content.startsWith('\"scroll') && parseFloat(a.height) > 0 }))"
  with
  | Jsont.String (s, _) -> s
  | v -> failf "the cues are %s" (Devtools.show v)

(* A result of one line of 200 characters, wider than any column. *)
let long_row =
  "# Long\n\nA long result.\n\n"
  ^ cell "let () = print_string (String.make 200 'x')"

(* [open_static b ~width ~mobile page] shows the static [page] on a screen
   [width] wide, and waits for its images. *)
let open_static b ~width ~mobile page =
  viewport b ~width ~mobile;
  ignore (call_in b "Page.navigate" [ ("url", J.string ("file://" ^ page)) ]);
  settled b
    "document.readyState === 'complete' && document.querySelector('main') && \
     [...document.images].every(i => i.complete)"

let leave_static b =
  viewport b ~width:1280 ~mobile:false;
  ignore (call_in b "Page.navigate" [ ("url", J.string "about:blank") ])

let focused b =
  match eval_in b "document.activeElement.className" with
  | Jsont.String (s, _) -> s
  | v -> failf "the focus is on %s" (Devtools.show v)

let page_width b =
  match eval_in b "document.documentElement.scrollWidth" with
  | Jsont.Number (w, _) -> int_of_float w
  | v -> failf "the page's width is %s" (Devtools.show v)

let static_page =
  group "A static page"
    [
      test
        "A wide figure scrolls in its frame, faded until its end, and the page \
         keeps the screen's width" (fun () ->
          let b = browser () in
          let page = static wide in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          open_static b ~width:320 ~mobile:true page;
          equal ~msg:"frames" int 2
            (match
               eval_in b "document.querySelectorAll('main .frame img').length"
             with
            | Jsont.Number (n, _) -> int_of_float n
            | v -> failf "the frames are %s" (Devtools.show v));
          equal ~msg:"the page's width at 320 px" int 320 (page_width b);
          settled b
            "[...document.querySelectorAll('main .frame')].every(f => \
             getComputedStyle(f).getPropertyValue('--fade') === '0')";
          equal ~msg:"each frame scrolls, faded" string
            {|[[true,"0"],[true,"0"]]|} (frames b);
          ignore
            (eval_in b
               "document.querySelectorAll('main .frame').forEach(f => \
                f.scrollLeft = f.scrollWidth)");
          settled b
            "[...document.querySelectorAll('main .frame')].every(f => \
             getComputedStyle(f).getPropertyValue('--fade') === '1')");
      test "A cut frame shows it under its image, and a whole one shows nothing"
        (fun () ->
          let b = browser () in
          let page = static cut_and_whole in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          open_static b ~width:320 ~mobile:true page;
          equal ~msg:"cut, whole" string "[true,false]" (cues b);
          viewport b ~width:1280 ~mobile:false;
          settled b
            "[...document.querySelectorAll('main .frame')].every(f => \
             f.scrollWidth <= f.clientWidth)";
          equal ~msg:"both whole at 1280 px" string "[false,false]" (cues b));
      test "Tab reaches a one-line result, and the arrow keys scroll it"
        (fun () ->
          let b = browser () in
          let page = static long_row in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          open_static b ~width:1280 ~mobile:false page;
          (* The code's box comes first, then the result's. *)
          press_in b "Tab";
          equal ~msg:"the first stop" string "code" (focused b);
          press_in b "Tab";
          equal ~msg:"the second stop" string "result" (focused b);
          for _ = 1 to 3 do
            press_in b "ArrowRight"
          done;
          settled b "document.activeElement.scrollLeft > 0");
      test "Tab reaches a frame that scrolls, and the arrow keys scroll it"
        (fun () ->
          let b = browser () in
          let page = static wide in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          open_static b ~width:320 ~mobile:true page;
          (* The code's box, the cell's other output, then the frame. *)
          let stops =
            List.init 3 (fun _ ->
                press_in b "Tab";
                focused b)
          in
          equal ~msg:"the stops" (list string)
            [ "code"; "result"; "frame" ]
            stops;
          for _ = 1 to 3 do
            press_in b "ArrowRight"
          done;
          settled b "document.activeElement.scrollLeft > 0");
    ]

let () =
  exit
    (run "quill_page"
       [
         keymap;
         early;
         undo_on_touch;
         runs;
         text_edits;
         text_pointer;
         shapes;
         lexed;
         closing;
         brackets;
         highlighting;
         composing;
         comments;
         rail_cases;
         static_page;
       ])
