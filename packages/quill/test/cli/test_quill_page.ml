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

let text_in b expr =
  match eval_in b expr with
  | Jsont.String (s, _) -> s
  | v -> failf "%s is %s, not text" expr (Devtools.show v)

let text p = text_in p.b

let holds p expr =
  match eval p ("Boolean(" ^ expr ^ ")") with
  | Jsont.Bool (b, _) -> b
  | v -> failf "%s is %s, not a boolean" expr (Devtools.show v)

(* [poll holds] returns once [holds ()]. It waits as long as that takes: the
   test's timeout bounds a change that never shows. *)
let rec poll holds =
  if not (holds ()) then begin
    Unix.sleepf 0.02;
    poll holds
  end

(* [waiting ?state what f] is [f ()]. When an exception ends [f], the test's
   timeout among them, the test writes [state ()] and a last line, "never"
   [what], which its failure shows. *)
let waiting ?(state = fun () -> "") what f =
  match f () with
  | v -> v
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      Printf.printf "%snever %s\n%!" (state ()) what;
      Printexc.raise_with_backtrace e bt

(* [eventually p what holds] waits for [holds], and else shows what the page and
   the file show then. *)
let eventually p what holds =
  let state () =
    strf "the file, of digest %s:\n%s\nthe page: %s\n"
      (Digest.BLAKE128.to_hex (Digest.BLAKE128.string (read p.file)))
      (read p.file)
      (Devtools.show
         (eval p
            "({ bar: document.querySelector('.live-bar')?.textContent, cells: \
             document.querySelectorAll('main .cell').length, focus: \
             document.activeElement?.outerHTML.slice(0, 80), shown: \
             shownDigest, next, last })"))
  in
  waiting ~state what (fun () -> poll holds)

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
    ("ArrowLeft", ("ArrowLeft", 37, ""));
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

let centre_in b selector =
  let expr =
    strf
      "(() => { const e = document.querySelector(%S); if (!e) return null; \
       e.scrollIntoView({ block: 'center' }); const r = \
       e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / \
       2]; })()"
      selector
  in
  match eval_in b expr with
  | Jsont.Array ([ Jsont.Number (x, _); Jsont.Number (y, _) ], _) -> (x, y)
  | _ -> failf "the page has no %s" selector

let centre p = centre_in p.b

(* [click_at_in ?count b (x, y)] moves the pointer of [b]'s page to [(x, y)] and
   clicks there [count] times, a double click when [count] is [2]. *)
let click_at_in ?(count = 1) b (x, y) =
  ignore
    (call_in b "Input.dispatchMouseEvent"
       [ ("type", J.string "mouseMoved"); ("x", J.number x); ("y", J.number y) ]);
  for n = 1 to count do
    List.iter
      (fun kind ->
        ignore
          (call_in b "Input.dispatchMouseEvent"
             [
               ("type", J.string kind);
               ("x", J.number x);
               ("y", J.number y);
               ("button", J.string "left");
               ("clickCount", J.number (float_of_int n));
             ]))
      [ "mousePressed"; "mouseReleased" ]
  done

let click_at ?count p = click_at_in ?count p.b

(* [click ?count p selector] clicks the middle of [selector]. *)
let click ?count p selector = click_at ?count p (centre p selector)
let click_in b selector = click_at_in b (centre_in b selector)

(* [touching_in b f] calls [f] while [b] takes touches as a phone does. *)
let touching_in b f =
  let touch on =
    ignore
      (call_in b "Emulation.setTouchEmulationEnabled"
         [ ("enabled", J.bool on); ("maxTouchPoints", J.number 1.) ])
  in
  touch true;
  Fun.protect ~finally:(fun () -> touch false) f

let touching p = touching_in p.b

(* [tap_at_in b (x, y)] touches [(x, y)] on [b]'s page and lifts. *)
let tap_at_in b (x, y) =
  let point =
    J.object'
      [ J.mem (J.name "x") (J.number x); J.mem (J.name "y") (J.number y) ]
  in
  List.iter
    (fun (kind, points) ->
      ignore
        (call_in b "Input.dispatchTouchEvent"
           [ ("type", J.string kind); ("touchPoints", J.list points) ]))
    [ ("touchStart", [ point ]); ("touchEnd", []) ]

(* [tap p selector] touches the middle of [selector] and lifts. *)
let tap p selector = tap_at_in p.b (centre p selector)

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
          (* The page selects the cell above once it has both the page without
             the cell and the delete's answer, which come in either order. *)
          until p
            (strf "document.activeElement === document.querySelector('%s')"
               (cell_at 0));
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
          "GitHub reads $…$ apart from quill: write math as $`…`$, and a \
           dollar as \\$ (line 1 of this text)"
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
  ^ cell "let lr = Quill.Input.float ~min:0. ~max:1. ~default:0.001 \"lr\""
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

(* [static ?files source] is the file of the static page of the notebook
   [source], beside each [(name, bytes)] of [files], once [quill run] has stored
   its outputs. *)
let static ?(files = []) source =
  let dir = temp_dir () in
  let file = Filename.concat dir "nb.md" in
  write file source;
  List.iter (fun (name, bytes) -> write (Filename.concat dir name) bytes) files;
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

(* [viewport ?scale b ~width ~mobile] makes [b]'s screen [width] wide, of
   [scale] device pixels a CSS pixel, 1 by default. *)
let viewport ?(scale = 1.) b ~width ~mobile =
  ignore
    (call_in b "Emulation.setDeviceMetricsOverride"
       [
         ("width", J.number (Float.of_int width));
         ("height", J.number 800.);
         ("deviceScaleFactor", J.number scale);
         ("mobile", J.bool mobile);
       ])

(* [settled b expr] waits for [expr] to be [true] on [b]'s page. *)
let settled b expr =
  waiting expr @@ fun () ->
  poll (fun () ->
      match eval_in b ("Boolean(" ^ expr ^ ")") with
      | Jsont.Bool (v, _) -> v
      | _ -> false)

let frames b =
  match
    eval_in b
      "JSON.stringify([...document.querySelectorAll('main .frame')].map(f => \
       [f.scrollWidth > f.clientWidth, \
       getComputedStyle(f).getPropertyValue('--fade')]))"
  with
  | Jsont.String (s, _) -> s
  | v -> failf "the frames are %s" (Devtools.show v)

(* Two figures, 640 and 300 px wide: on a 320 px screen, whose column is 290 px,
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

(* [open_static ?scale b ~width ~mobile page] shows the static [page] on a
   screen [width] wide, and waits for its images. *)
let open_static ?scale b ~width ~mobile page =
  viewport ?scale b ~width ~mobile;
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

(* A fraction, a radical, and a fraction between parentheses that grow, beside
   one between parentheses that do not. *)
let formulas =
  "# Math\n\n\
   A fraction, $`\\frac{a}{b}`$, and a radical, $`\\sqrt{x^2}`$.\n\n\
   ```math\n\
   \\left( \\frac{a}{b} \\right) = ( \\frac{a}{b} )\n\
   ```\n"

let long_sum = String.concat " + " (List.init 30 (fun k -> strf "a_{%d}" k))

(* A short formula; a long one, which breaks; and a fraction as wide, which
   cannot. *)
let long_inline =
  "# Long\n\nA lede.\n\nA short $`x^2`$ formula.\n\nA long one, $`" ^ long_sum
  ^ "`$, in a sentence.\n\nA fraction, $`\\frac{" ^ long_sum
  ^ "}{2}`$, in a sentence.\n"

(* Formulas to measure, each in its own paragraph after the lede: a cut one, a
   sum with scripts, a line with and without math, radicals, ℓ; then a narrow
   and a wide displayed equation. *)
let math_layout =
  "# Layout\n\n\
   A lede.\n\n\
   Cut $`a = b + c - \\frac{1}{n}`$ here.\n\n\
   Sum $`\\sum_{i=1}^n x_{t+1}`$ and $`i = 1`$.\n\n\
   A word $`\\theta`$ here.\n\n\
   A word here.\n\n\
   Roots $`\\sqrt{2\\pi}\\sigma`$, $`\\sqrt{\\frac12}y`$, $`\\sqrt[3]{x}y`$, \
   $`\\sqrt{\\sqrt{x}}y`$, $`\\sqrt{x}`$.\n\n\
   Loss $`\\partial\\ell_i`$.\n\n\
   ```math\n\
   x = 1\n\
   ```\n\n\
   ```math\n\
   \\sum_{i=1}^n i^2 = \\frac{n(n+1)(2n+1)}{6} \\qquad \\int_0^\\infty \
   e^{-x^2}dx = \\frac{\\sqrt\\pi}{2} \\qquad \\prod_{k=1}^K p_k \\quad \
   \\bigcup_{i\\in I} A_i\n\
   ```\n"

(* Two formulas at 390 px, whose formula box holds 350 px: the first, 333 px
   wide, fits; the second, 368 px wide, does not. *)
let shades =
  let formula quads =
    "```math\nx"
    ^ String.concat "" (List.init quads (fun _ -> "\\quad"))
    ^ " x\n```\n"
  in
  "# Shades\n\nA lede.\n\n" ^ formula 18 ^ "\n" ^ formula 20

(* Displayed equations of many kinds, each narrower than the column at 1280 px,
   after a paragraph that holds attention's fraction inline. *)
let equations =
  let fence tex = "```math\n" ^ tex ^ "\n```\n\n" in
  "# Equations\n\nAttention, $`\\frac{QK^\\top}{\\sqrt{d_k}}`$, inline.\n\n"
  ^ String.concat ""
      (List.map fence
         [
           {|\forall\epsilon>0,\ \exists\delta>0: |x-y|<\delta \implies |f(x)-f(y)|<\epsilon|};
           {|A\subseteq B,\ x\in A\cap B,\ a\le b\ne c\approx d,\ f:X\to Y,\ x\mapsto x^2|};
           {|\left( x \right) \quad \left( \frac{a}{b} \right)|};
           {|\sqrt[3]{22} \quad \sqrt[n]{x^2+y^2}|};
           {|\sqrt{f_c} \quad \sqrt{x} \quad \sqrt{b^2-4ac}|};
           {|\sqrt{\frac{\sum (x_i-\bar x)^2}{\int_0^1 \frac{f(t)}{1+t^2}\,dt}}|};
           {|\hat{a} \quad \hat{A} \quad \hat{\imath} \quad \widehat{ABC}|};
           {|f'(x) + f''(x) + g'''(t)|};
           {|x_{i,j}^{(k)} \quad e^{-\frac{x^2}{2\sigma^2}} \quad a^{b^c} \quad W_{ij}^\top|};
           {|\frac{\partial\mathcal{L}}{\partial\theta} = \frac{1}{n}\sum_{i=1}^n \frac{\partial \ell_i}{\partial\theta}|};
           {|\sum_{i=1}^n i^2 = \frac{n(n+1)(2n+1)}{6} \qquad \int_0^\infty e^{-x^2}dx = \frac{\sqrt\pi}{2} \qquad \prod_{k=1}^K p_k|};
           {|\left\{\frac ab\right\} \left[\frac12\right] \left|\frac xy\right| \left\langle\frac uv\right\rangle \left\lfloor\frac n2\right\rfloor \left(\sum_{k=0}^\infty \frac{x^k}{k!}\right)|};
           {|\mathbf y = \mathbf W\mathbf x + \mathbf b,\ \mathbb E[X],\ \mathcal N(\mu,\sigma^2)|};
           {|\hat x\ \bar x\ \tilde x\ \vec v\ \dot x\ \ddot x\ \check x\ \breve x\ \widetilde{abc}\ \overline{AB}\ \hat\theta\ \bar X|};
           {|\begin{pmatrix}a&b\\c&d\end{pmatrix} \begin{vmatrix}\frac12&x\\y&\frac34\end{vmatrix} \begin{Bmatrix}a\\b\\c\end{Bmatrix}|};
           {||x| = \begin{cases} x & \text{if } x\ge0, \\ -x & \text{otherwise.}\end{cases}|};
           {|\begin{aligned}(x+1)^2 &= (x+1)(x+1) \\ &= x^2+2x+1\end{aligned}|};
           {|\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V|};
         ])

(* [measure b] names, on [b]'s page, the boxes of the formulas' parts. *)
let measure b =
  ignore
    (eval_in b
       "window.box = (s, i = 0) => document.querySelectorAll('main ' + \
        s)[i].getBoundingClientRect(); true")

(* [math_font b] waits for quill's math font on [b]'s page. *)
let math_font b =
  settled b
    "[...document.fonts].some(f => f.family.includes('Quill Math') && f.status \
     === 'loaded')"

(* Lengths in CSS pixels, compared to a hundredth of one. *)
let px_float = float 0.01

let px b expr =
  match eval_in b expr with
  | Jsont.Number (n, _) -> n
  | v -> failf "%s is %s" expr (Devtools.show v)

(* [formula i] is the box of the page's [i]th displayed formula. *)
let formula i =
  strf "document.querySelectorAll('main .equation .formula')[%d]" i

(* [picture b ~x ~y ~width ~height] is a picture of the region of [b]'s viewport
   at [x], [y], in CSS pixels. *)
let picture b ~x ~y ~width ~height =
  let clip =
    J.object'
      [
        J.mem (J.name "x") (J.number (x +. px b "scrollX"));
        J.mem (J.name "y") (J.number (y +. px b "scrollY"));
        J.mem (J.name "width") (J.number width);
        J.mem (J.name "height") (J.number height);
        J.mem (J.name "scale") (J.number 1.);
      ]
  in
  match
    Devtools.member "data"
      (call_in b "Page.captureScreenshot"
         [ ("format", J.string "png"); ("clip", clip) ])
  with
  | Jsont.String (s, _) -> s
  | v -> failf "the picture is %s" (Devtools.show v)

(* [strip ?width ?inset b e] is a picture of a strip [width] wide, 1rem by
   default, that ends [inset] left of the right edge of the element [e], 0 by
   default. *)
let strip ?(width = 16.) ?(inset = 0.) b e =
  let r side = px b (strf "%s.getBoundingClientRect().%s" e side) in
  picture b
    ~x:(r "right" -. inset -. width)
    ~y:(r "top") ~width ~height:(r "height")

(* [shaded ?bare ?width ?inset b e] is whether the element [e] shows a shade in
   the strip of [strip ?width ?inset]: whether the strip changes when its
   background becomes [bare], none by default. *)
let shaded ?(bare = "none") ?width ?inset b e =
  let shown = strip ?width ?inset b e in
  ignore (eval_in b (strf "%s.style.background = %S; true" e bare));
  let bare = strip ?width ?inset b e in
  ignore (eval_in b (e ^ ".style.background = ''; true"));
  shown <> bare

(* Figure groups and quill's script *)

(* A cell that defines [show title], which displays a figure whose text body,
   and the text drawn in it, is [title]. *)
let titled =
  {|let show title =
  let svg = Printf.sprintf {svg|<svg xmlns="http://www.w3.org/2000/svg" width="200" height="60"><text x="4" y="30">%s</text></svg>|svg} title in
  Format.printf "%a@."
    (fun ppf () ->
      Format.pp_open_stag ppf
        (Format.String_tag ("quill.display\nimage/svg+xml\n\n" ^ svg));
      Format.pp_print_string ppf title;
      Format.pp_close_stag ppf ())
    ()|}

(* A notebook whose second cell draws a group of three figures. *)
let rates =
  "# Rates\n\nThree rates, one at a time.\n\n" ^ cell titled
  ^ "\n\
     ```ocaml {.run .states #fig-rates caption=\"The fit for each rate.\"}\n\
     let () = List.iter (fun lr -> show (Printf.sprintf \"lr = %g\" lr)) [ \
     0.05; 0.5; 0.85 ]\n\
     ```\n"

let titles = [ "lr = 0.05"; "lr = 0.5"; "lr = 0.85" ]

(* [texts b expr] is the value of [expr], an array of strings, on [b]'s page. *)
let texts b expr =
  let text = function
    | Jsont.String (s, _) -> s
    | v -> failf "%s holds %s" expr (Devtools.show v)
  in
  match eval_in b expr with
  | Jsont.Array (vs, _) -> List.map text vs
  | v -> failf "%s is %s" expr (Devtools.show v)

(* [shown_figures b] is the titles of the figures that show on [b]'s page. *)
let shown_figures b =
  texts b
    "[...document.querySelectorAll('main figure img')].filter(i => \
     getComputedStyle(i).display !== 'none').map(i => i.alt)"

(* [checked b] is the titles of the checked radios on [b]'s page. *)
let checked b =
  texts b
    "[...document.querySelectorAll('main .switch [role=radio]')].filter(b => \
     b.getAttribute('aria-checked') === 'true').map(b => b.textContent)"

(* [stops b] is the tab index of each of the group's radios on [b]'s page. *)
let stops b =
  texts b
    "[...document.querySelectorAll('main .switch [role=radio]')].map(b => \
     String(b.tabIndex))"

let display b selector =
  match
    eval_in b
      (strf
         "[...document.querySelectorAll(%S)].map(e => \
          getComputedStyle(e).display).join(' ')"
         selector)
  with
  | Jsont.String (s, _) -> s
  | v -> failf "%s shows as %s" selector (Devtools.show v)

let button i = strf "main .switch button:nth-child(%d)" (i + 1)

(* [without_script b f] calls [f] while [b]'s pages run no script. *)
let without_script b f =
  let set off =
    ignore
      (call_in b "Emulation.setScriptExecutionDisabled"
         [ ("value", J.bool off) ])
  in
  set true;
  Fun.protect ~finally:(fun () -> set false) f

(* [printed b f] calls [f] while [b]'s page shows as printed. *)
let printed b f =
  let media m =
    ignore (call_in b "Emulation.setEmulatedMedia" [ ("media", J.string m) ])
  in
  media "print";
  Fun.protect ~finally:(fun () -> media "") f

(* A book of two chapters, the first with a listing. *)
let two_chapters () =
  let dir = temp_dir () in
  Unix.mkdir (Filename.concat dir "chapters") 0o755;
  let put path s = write (Filename.concat dir path) s in
  put "index.md"
    "# Book\n\n\
     Two chapters.\n\n\
     1. [One](chapters/one.md)\n\
     2. [Two](chapters/two.md)\n";
  put "chapters/one.md"
    ("# One\n\n\
      The first.\n\n\
      ```ocaml\n\
      let one = 1\n\
      ```\n\n\
      ```ocaml\n\
      let long = \"" ^ String.make 200 'x' ^ "\"\n```\n");
  put "chapters/two.md" "# Two\n\nThe second.\n";
  let site = Filename.concat dir "site" in
  (match Quill_cli.export_site ~dir:site (Filename.concat dir "index.md") with
  | Ok _ -> ()
  | Error e -> failf "the book does not export: %s" e);
  site

let path b =
  match eval_in b "location.pathname" with
  | Jsont.String (s, _) -> s
  | v -> failf "the page is at %s" (Devtools.show v)

let groups =
  group "Figure groups and keys"
    [
      test "A group shows one figure, and a chosen title shows its own"
        (fun () ->
          let b = browser () in
          let page = static rates in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          open_static b ~width:1280 ~mobile:false page;
          equal ~msg:"the buttons" (list string) titles
            (texts b
               "[...document.querySelectorAll('main .switch button')].map(b => \
                b.textContent)");
          equal ~msg:"shown first" (list string) [ "lr = 0.05" ]
            (shown_figures b);
          equal ~msg:"checked first" (list string) [ "lr = 0.05" ] (checked b);
          click_in b (button 2);
          equal ~msg:"shown" (list string) [ "lr = 0.85" ] (shown_figures b);
          equal ~msg:"checked" (list string) [ "lr = 0.85" ] (checked b);
          open_static b ~width:320 ~mobile:true page;
          equal ~msg:"the page's width at 320 px" int 320 (page_width b);
          click_in b (button 1);
          equal ~msg:"shown at 320 px" (list string) [ "lr = 0.5" ]
            (shown_figures b));
      test
        "A group's titles are one radio group, one tab stop, whose arrows \
         choose the figure" (fun () ->
          let b = browser () in
          let page = static rates in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          open_static b ~width:1280 ~mobile:false page;
          equal ~msg:"the group's role" string "radiogroup"
            (text_in b
               "document.querySelector('main .switch').getAttribute('role')");
          equal ~msg:"the tab stops" (list string) [ "0"; "-1"; "-1" ] (stops b);
          ignore
            (eval_in b
               "document.querySelector('main .cell[data-cell=\"1\"] \
                .copy').focus()");
          press_in b "Tab";
          equal ~msg:"the focus" string "lr = 0.05"
            (text_in b "document.activeElement.textContent");
          equal ~msg:"its outline" string "solid"
            (text_in b
               "document.activeElement.matches(':focus-visible') && \
                getComputedStyle(document.activeElement).outlineStyle");
          let key k title =
            press_in b k;
            equal ~msg:k (list string) [ title ] (shown_figures b);
            equal ~msg:(k ^ ", checked") (list string) [ title ] (checked b);
            equal ~msg:(k ^ ", the focus") string title
              (text_in b "document.activeElement.textContent")
          in
          key "ArrowRight" "lr = 0.5";
          key "ArrowDown" "lr = 0.85";
          key "ArrowRight" "lr = 0.05";
          key "ArrowLeft" "lr = 0.85";
          key "ArrowUp" "lr = 0.5";
          equal ~msg:"the tab stops after" (list string) [ "-1"; "0"; "-1" ]
            (stops b);
          press_in b "Tab";
          equal ~msg:"Tab leaves the group" bool false
            (match
               eval_in b "document.activeElement.matches('.switch > *')"
             with
            | Jsont.Bool (v, _) -> v
            | v -> failf "%s" (Devtools.show v));
          press_in ~shift:true b "Tab";
          equal ~msg:"Shift-Tab returns to the checked one" string "lr = 0.5"
            (text_in b "document.activeElement.textContent");
          click_in b (button 2);
          press_in b " ";
          equal ~msg:"Space keeps it checked" (list string) [ "lr = 0.85" ]
            (checked b));
      test
        "Without script and in print, a group shows every figure under its \
         caption" (fun () ->
          let b = browser () in
          let page = static rates in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          without_script b (fun () ->
              open_static b ~width:1280 ~mobile:false page;
              equal ~msg:"shown without script" (list string) titles
                (shown_figures b);
              equal ~msg:"the buttons without script" string "none"
                (display b "main .switch");
              equal ~msg:"copy buttons" string "" (display b "main .copy");
              in_order ~msg:"the figure"
                ~subs:(titles @ [ "The fit for each rate." ])
                (text_in b
                   "[...document.querySelectorAll('main figure :is(img, \
                    figcaption)')].map(e => e.alt ?? e.textContent).join(' ')"));
          open_static b ~width:1280 ~mobile:false page;
          click_in b (button 2);
          printed b (fun () ->
              equal ~msg:"shown in print" (list string) titles (shown_figures b);
              equal ~msg:"the buttons in print" string "none"
                (display b "main .switch");
              equal ~msg:"copy buttons in print" string "none none"
                (display b "main .copy")));
      test "A block's copy button copies its code" (fun () ->
          let b = browser () in
          let page = static rates in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          ignore
            (Devtools.call b.chrome "Browser.grantPermissions"
               [
                 ( "permissions",
                   J.list
                     [
                       J.string "clipboardReadWrite";
                       J.string "clipboardSanitizedWrite";
                     ] );
               ]);
          open_static b ~width:1280 ~mobile:false page;
          ignore
            (call_in b "Input.dispatchMouseEvent"
               [
                 ("type", J.string "mouseMoved");
                 ("x", J.number 1.);
                 ("y", J.number 1.);
               ]);
          equal ~msg:"hidden away from the pointer" string "0"
            (text_in b
               "getComputedStyle(document.querySelector('main .copy')).opacity");
          click_in b "main .cell[data-cell=\"1\"] .copy";
          settled b
            "document.querySelector('main .cell[data-cell=\"1\"] \
             .copy').textContent === 'Copied'";
          equal ~msg:"said politely" string "Copied"
            (text_in b
               "[...document.querySelectorAll('[role=status]')].map(s => \
                s.textContent).join('|')");
          equal ~msg:"the clipboard" string
            "let () = List.iter (fun lr -> show (Printf.sprintf \"lr = %g\" \
             lr)) [ 0.05; 0.5; 0.85 ]\n"
            (text_in b "navigator.clipboard.readText()"));
      test
        "Left and Right follow a book's pages while the page, or a box that \
         does not scroll, has the focus" (fun () ->
          let b = browser () in
          let site = two_chapters () in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          open_static b ~width:1280 ~mobile:false
            (Filename.concat site "chapters/one.html");
          press_in b "ArrowRight";
          settled b
            "location.pathname.endsWith('/chapters/two.html') && \
             document.readyState === 'complete'";
          press_in b "ArrowLeft";
          settled b
            "location.pathname.endsWith('/chapters/one.html') && \
             document.readyState === 'complete'";
          (* A box that scrolls keeps its keys, and so does a key with a
             modifier: the link is not followed. *)
          ignore
            (eval_in b
               "window.followed = 0; document.querySelectorAll('.pager \
                a').forEach(a => a.addEventListener('click', e => { \
                followed++; e.preventDefault() })); true");
          ignore
            (eval_in b "document.querySelectorAll('main pre.code')[1].focus()");
          press_in b "ArrowRight";
          ignore (eval_in b "document.activeElement.blur()");
          press_in ~shift:true b "ArrowRight";
          equal ~msg:"followed" int 0
            (match eval_in b "followed" with
            | Jsont.Number (n, _) -> int_of_float n
            | v -> failf "followed is %s" (Devtools.show v));
          equal ~msg:"the page" bool true
            (String.ends_with ~suffix:"/chapters/one.html" (path b));
          (* A box that does not scroll across leaves them to the page. *)
          ignore
            (eval_in b "document.querySelectorAll('main pre.code')[0].focus()");
          press_in b "ArrowRight";
          equal ~msg:"followed from a box that fits" int 1
            (match eval_in b "followed" with
            | Jsont.Number (n, _) -> int_of_float n
            | v -> failf "followed is %s" (Devtools.show v)));
      test
        "On a phone, a tap where a hidden copy button lies focuses the code, \
         and the button then shows, inside a one-line box, over none of its \
         text, with a 44 px target" (fun () ->
          let b = browser () in
          let page =
            static "# One\n\nOne line.\n\n```ocaml\nlet x = 1\n```\n"
          in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          open_static b ~width:390 ~mobile:true page;
          touching_in b @@ fun () ->
          let rect e =
            match
              eval_in b
                (strf
                   "(() => { const r = %s.getBoundingClientRect(); return \
                    [r.left, r.top, r.right, r.bottom]; })()"
                   e)
            with
            | Jsont.Array
                ( [
                    Jsont.Number (l, _);
                    Jsont.Number (t, _);
                    Jsont.Number (r, _);
                    Jsont.Number (b, _);
                  ],
                  _ ) ->
                (l, t, r, b)
            | v -> failf "%s is at %s" e (Devtools.show v)
          in
          let button = "document.querySelector('main .copy')" in
          let l, t, r, bottom = rect button in
          tap_at_in b ((l +. r) /. 2., (t +. bottom) /. 2.);
          equal ~msg:"the focus" string "code" (focused b);
          equal ~msg:"the button" string "Copy"
            (text_in b (button ^ ".textContent"));
          equal ~msg:"shown" string "1"
            (text_in b (strf "getComputedStyle(%s).opacity" button));
          let bl, bt, br, bb = rect "document.querySelector('main pre.code')" in
          let l, t, r, bottom = rect button in
          at_least ~msg:"its top" px_float ~than:(bt +. 1.) t;
          at_most ~msg:"its bottom" px_float ~than:(bb -. 1.) bottom;
          at_least ~msg:"its left" px_float ~than:(bl +. 1.) l;
          at_most ~msg:"its right" px_float ~than:(br -. 1.) r;
          let range =
            "(() => { const r = document.createRange(); \
             r.selectNodeContents(document.querySelector('main pre.code \
             code')); return r; })()"
          in
          let _, _, text_right, _ = rect range in
          less ~msg:"the text's end" px_float ~than:l text_right;
          let target x y =
            text_in b (strf "document.elementFromPoint(%g, %g).className" x y)
          in
          equal ~msg:"its target, 10 px above" string "copy"
            (target ((l +. r) /. 2.) (t -. 9.));
          equal ~msg:"its target, 10 px below" string "copy"
            (target ((l +. r) /. 2.) (bottom +. 9.));
          equal ~msg:"its height" (float 0.01) 24. (bottom -. t);
          at_least ~msg:"its target's height" px_float ~than:44.
            (px b
               (strf "parseFloat(getComputedStyle(%s, '::before').height)"
                  button)));
      test "The live page switches a group its run shows" (fun () ->
          with_page rates @@ fun p ->
          click p ".live-bar button.primary";
          until p
            "document.querySelectorAll('main .switch button').length === 3";
          click p (button 1);
          equal ~msg:"shown" (list string) [ "lr = 0.5" ] (shown_figures p.b);
          equal ~msg:"checked" (list string) [ "lr = 0.5" ] (checked p.b));
    ]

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
      test "A 480 px figure, as hugin draws by default, fits a 390 px phone"
        (fun () ->
          let b = browser () in
          let page =
            static
              ("# One\n\nA figure.\n\n"
              ^ cell
                  {|let band = {svg|<svg xmlns="http://www.w3.org/2000/svg" width="480" height="80"><rect width="480" height="80" fill="#888"/></svg>|svg}
let show ppf () =
  Format.pp_open_stag ppf
    (Format.String_tag ("quill.display\nimage/svg+xml\n\n" ^ band));
  Format.pp_print_string ppf "a band";
  Format.pp_close_stag ppf ()
let () = Format.printf "%a@." show ()|}
              )
          in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          open_static b ~width:390 ~mobile:true page;
          equal ~msg:"cut" string "[false]" (cues b);
          equal ~msg:"scrolls" string {|[[false,"0"]]|} (frames b));
      test
        "A PNG shows as wide as its density states, at 96 CSS pixels to the \
         inch, and one without a density one CSS pixel a pixel" (fun () ->
          let b = browser () in
          (* 720 pixels at 144 to the inch are 5 inches, 480 CSS pixels, to
             within the rounding of 144 to a whole number of pixels a metre. *)
          let png ?dpi w =
            Nx_io.to_string
              (Nx_io.Image.encode_png ?dpi (Nx.zeros Nx.uint8 [| 1; w; 1 |]))
          in
          let page =
            static
              ~files:
                [ ("dense.png", png ~dpi:144. 720); ("plain.png", png 300) ]
              "# Two\n\n![dense](dense.png)\n\n![plain](plain.png)\n"
          in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          open_static b ~width:1280 ~mobile:false page;
          match
            eval_in b
              "JSON.stringify([...document.querySelectorAll('main img')].map(i \
               => Math.round(i.getBoundingClientRect().width)))"
          with
          | Jsont.String (s, _) -> equal ~msg:"widths" string "[480,300]" s
          | v -> failf "the widths are %s" (Devtools.show v));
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
          (* The code's box comes first, its copy button, then the result's. *)
          let stops =
            List.init 3 (fun _ ->
                press_in b "Tab";
                focused b)
          in
          equal ~msg:"the stops" (list string)
            [ "code"; "copy"; "result" ]
            stops;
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
          (* The code's box, its copy button, the cell's other output, then the
             frame. *)
          let stops =
            List.init 4 (fun _ ->
                press_in b "Tab";
                focused b)
          in
          equal ~msg:"the stops" (list string)
            [ "code"; "copy"; "result"; "frame" ]
            stops;
          for _ = 1 to 3 do
            press_in b "ArrowRight"
          done;
          settled b "document.activeElement.scrollLeft > 0");
      test
        "Inline math breaks between its pieces, and a piece wider than the \
         column scrolls in its own box, a tab stop, on the line's baseline; \
         assistive technology reads the whole formula" (fun () ->
          let b = browser () in
          let page = static long_inline in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          open_static b ~width:320 ~mobile:true page;
          math_font b;
          equal ~msg:"the page's width at 320 px" int 320 (page_width b);
          let pieces =
            "[...document.querySelectorAll('main \
             p')[2].querySelectorAll('math:not(.whole)')]"
          in
          equal ~msg:"pieces hidden from assistive technology" bool true
            (match
               eval_in b
                 (pieces
                ^ ".every(m => m.getAttribute('aria-hidden') === 'true')")
             with
            | Jsont.Bool (v, _) -> v
            | v -> failf "%s" (Devtools.show v));
          equal ~msg:"the whole formula, read in their place" string
            (match eval_in b (pieces ^ ".map(m => m.textContent).join('')") with
            | Jsont.String (v, _) -> v
            | v -> failf "%s" (Devtools.show v))
            (match
               eval_in b
                 "[...document.querySelectorAll('main \
                  p')[2].querySelectorAll('math.whole')].map(m => \
                  m.getAttribute('aria-hidden') === null ? m.textContent : \
                  '').join('|')"
             with
            | Jsont.String (v, _) -> v
            | v -> failf "%s" (Devtools.show v));
          greater ~msg:"lines of the long formula" int ~than:1
            (int_of_float
               (px b
                  (pieces
                 ^ ".reduce((s, m) => \
                    s.add(Math.round(m.getBoundingClientRect().top)), new \
                    Set()).size")));
          at_most ~msg:"the long formula's right edge" px_float
            ~than:
              (px b
                 "document.querySelectorAll('main \
                  p')[2].getBoundingClientRect().right")
            (px b
               (pieces
              ^ ".reduce((r, m) => Math.max(r, \
                 m.getBoundingClientRect().right), 0)"));
          let fraction =
            "document.querySelectorAll('main p')[3].querySelector('.scroll')"
          in
          equal ~msg:"the fraction's tab stop" float_exact 0.
            (px b (fraction ^ ".tabIndex"));
          let low =
            px b
              (fraction ^ ".querySelector('mn').getBoundingClientRect().bottom")
          in
          greater ~msg:"the fraction scrolls" px_float
            ~than:(px b (fraction ^ ".clientWidth"))
            (px b (fraction ^ ".scrollWidth"));
          at_most ~msg:"the fraction ends in the column" px_float
            ~than:
              (px b
                 "document.querySelectorAll('main \
                  p')[3].getBoundingClientRect().right")
            (px b (fraction ^ ".getBoundingClientRect().right"));
          (* A formula laid out as MathML lays it out, without a box, sits on
             the baseline. *)
          let short = "document.querySelectorAll('main p math')[0]" in
          let boxed = px b (short ^ ".getBoundingClientRect().top") in
          ignore
            (eval_in b
               (short
              ^ ".style.cssText = 'display: math; overflow: visible; \
                 max-width: none'; true"));
          equal ~msg:"the short formula's top" (float 0.5)
            (px b (short ^ ".getBoundingClientRect().top"))
            boxed;
          ignore (eval_in b (fraction ^ ".style.display = 'contents'; true"));
          equal ~msg:"the fraction's baseline in its box" (float 0.5)
            (px b
               (fraction ^ ".querySelector('mn').getBoundingClientRect().bottom"))
            low);
      test
        "Inline math set in pieces spaces and aligns as the whole formula, \
         takes no space around a script's operators, and keeps the line's \
         height" (fun () ->
          let b = browser () in
          let page = static math_layout in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          open_static b ~width:1280 ~mobile:false page;
          math_font b;
          ignore
            (eval_in b
               "window.para = i => document.querySelectorAll('main p')[i]; \
                window.cut = (() => { const ms = \
                [...para(1).querySelectorAll('math:not(.whole)')]; const w = \
                document.createElementNS('http://www.w3.org/1998/Math/MathML', \
                'math'); for (const m of ms) for (const c of m.children) { \
                const k = c.cloneNode(true); k.removeAttribute('form'); \
                w.appendChild(k) } para(1).appendChild(w); const r = e => \
                e.getBoundingClientRect(); return { pieces: ms.length, width: \
                r(ms[ms.length - 1]).right - r(ms[0]).left, whole: r(w).width, \
                bottom: r(ms[0].firstElementChild).bottom, whole_bottom: \
                r(w.firstElementChild).bottom } })(); true");
          equal ~msg:"pieces" float_exact 4. (px b "cut.pieces");
          equal ~msg:"the pieces' width" (float 0.5) (px b "cut.whole")
            (px b "cut.width");
          equal ~msg:"the pieces' baseline" (float 0.5)
            (px b "cut.whole_bottom") (px b "cut.bottom");
          let gap a z =
            px b
              (strf
                 "%s.getBoundingClientRect().left - \
                  %s.getBoundingClientRect().right"
                 z a)
          in
          let sub = "para(2).querySelector('msubsup > mrow')" in
          equal ~msg:"around = in a script" (float 0.5) 0.
            (gap (sub ^ ".children[0]") (sub ^ ".children[1]"));
          let top = "para(2).querySelectorAll('math')[1]" in
          greater ~msg:"around = in the line" px_float ~than:3.
            (gap (top ^ ".children[0]") (top ^ ".children[1]"));
          let size e =
            px b (strf "parseFloat(getComputedStyle(%s).fontSize)" e)
          in
          equal ~msg:"math's size, of the text's" (float 0.001) 1.09
            (size "para(3).querySelector('math')" /. size "para(3)");
          equal ~msg:"a line's height with math" (float 0.5)
            (px b "para(4).getBoundingClientRect().height")
            (px b "para(3).getBoundingClientRect().height"));
      test
        "A radical ends where its radicand ends, and a subscript of ℓ starts \
         under its foot" (fun () ->
          let b = browser () in
          let page = static math_layout in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          open_static b ~width:1280 ~mobile:false page;
          math_font b;
          let roots =
            "document.querySelectorAll('main p')[5].querySelectorAll('math')"
          in
          List.iter
            (fun i ->
              let m = strf "%s[%d]" roots i in
              let radical = m ^ ".firstElementChild" in
              (* The last atom under the radical, inside any radical it
                 holds. *)
              let radicand =
                strf
                  "(e => { while (e.tagName === 'msqrt' || e.tagName === \
                   'mroot') e = e.tagName === 'mroot' ? e.firstElementChild : \
                   e.lastElementChild; return e })(%s)"
                  radical
              in
              equal
                ~msg:(strf "after radical %d" i)
                (float 0.5)
                (px b (radicand ^ ".getBoundingClientRect().right"))
                (px b
                   (radical ^ ".nextElementSibling.getBoundingClientRect().left")))
            [ 0; 1; 2; 3 ];
          (* Inline math that ends with a radical ends where its radicand
             does. *)
          let last = strf "%s[4]" roots in
          equal ~msg:"after the last radical" (float 0.5)
            (px b
               (last
              ^ ".firstElementChild.lastElementChild.getBoundingClientRect().right"
               ))
            (px b
               (strf
                  "(m => { const r = document.createRange(); \
                   r.setStartAfter(m); r.setEnd(m.nextSibling, 1); return \
                   r.getBoundingClientRect().left })(%s)"
                  last));
          let ell =
            "document.querySelectorAll('main p')[6].querySelector('msub')"
          in
          let em =
            px b (strf "parseFloat(getComputedStyle(%s).fontSize)" ell)
          in
          at_most ~msg:"the subscript under ℓ's foot" px_float
            ~than:
              (px b (ell ^ ".children[0].getBoundingClientRect().right")
              -. (0.1 *. em))
            (px b (ell ^ ".children[1].getBoundingClientRect().left")));
      test
        "A displayed equation is centred on the measure, takes the wide column \
         when wider, and scrolls with a shade, as a tab stop, when wider than \
         that" (fun () ->
          let b = browser () in
          let page = static math_layout in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          open_static b ~width:1280 ~mobile:false page;
          math_font b;
          let rect e side =
            px b (strf "%s.getBoundingClientRect().%s" e side)
          in
          let centre e = (rect e "left" +. rect e "right") /. 2. in
          equal ~msg:"the narrow one's centre" (float 1.)
            (centre "document.querySelector('main p')")
            (centre (formula 0 ^ ".firstElementChild"));
          greater ~msg:"the wide one's right edge" px_float
            ~than:(rect "document.querySelector('main p')" "right")
            (rect (formula 1) "right");
          at_most ~msg:"the wide one whole at 1280 px" px_float
            ~than:(px b (formula 1 ^ ".clientWidth"))
            (px b (formula 1 ^ ".scrollWidth"));
          equal ~msg:"its shade at 1280 px" bool false (shaded b (formula 1));
          open_static b ~width:390 ~mobile:true page;
          math_font b;
          equal ~msg:"the page's width at 390 px" int 390 (page_width b);
          greater ~msg:"the wide one scrolls at 390 px" px_float
            ~than:(px b (formula 1 ^ ".clientWidth"))
            (px b (formula 1 ^ ".scrollWidth"));
          equal ~msg:"its shade at 390 px" bool true (shaded b (formula 1));
          equal ~msg:"tab stops" string "[-1,0]"
            (match
               eval_in b
                 "JSON.stringify([...document.querySelectorAll('main .equation \
                  .formula')].map(f => f.tabIndex))"
             with
            | Jsont.String (s, _) -> s
            | v -> failf "the tab stops are %s" (Devtools.show v)));
      test
        "A formula just wider than its column shows a shade, and one just \
         narrower none" (fun () ->
          let b = browser () in
          let page = static shades in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          open_static b ~width:390 ~mobile:true page;
          math_font b;
          let overflow i =
            px b (formula i ^ ".scrollWidth")
            -. px b (formula i ^ ".clientWidth")
          in
          equal ~msg:"the narrow one's overflow" (float 0.5) 0. (overflow 0);
          greater ~msg:"the wide one's overflow" px_float ~than:0.5 (overflow 1);
          less ~msg:"the wide one's overflow" px_float ~than:20. (overflow 1);
          equal ~msg:"the narrow one's shade" bool false (shaded b (formula 0));
          equal ~msg:"the wide one's shade" bool true (shaded b (formula 1)));
      test
        "A code box that fits shows no shade at twice the pixels, off the \
         pixel grid, and one that scrolls shows its shade up to its border"
        (fun () ->
          let b = browser () in
          let page = static long_row in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          (* At 1279 px the column starts half a pixel off the grid. *)
          open_static ~scale:2. b ~width:1279 ~mobile:false page;
          equal ~msg:"the column's left" (float 0.01) 149.5
            (px b
               "document.querySelector('main \
                pre.code').getBoundingClientRect().left");
          let box ?width ?inset kind =
            shaded ~bare:"var(--box)" ?width ?inset b
              (strf "document.querySelector('main pre.%s')" kind)
          in
          equal ~msg:"the code's shade" bool false (box "code");
          equal ~msg:"the result's shade" bool true (box "result");
          (* The shade meets the border: the pixel inside it is shaded, on and
             off the grid. *)
          equal ~msg:"the result's shade at its border, off the grid" bool true
            (box ~width:1. ~inset:1. "result");
          viewport ~scale:2. b ~width:1280 ~mobile:false;
          equal ~msg:"the result's shade at its border" bool true
            (box ~width:1. ~inset:1. "result"));
      test "A fraction centres a radical under its bar, inline and displayed"
        (fun () ->
          let b = browser () in
          let page = static equations in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          open_static b ~width:1280 ~mobile:false page;
          math_font b;
          (* The bar spans the fraction's box less its even padding. The
             radical's ink runs from the start of its box to the end of its
             radicand. *)
          List.iter
            (fun (where, frac) ->
              let bar =
                px b
                  (strf
                     "(r => (r.left + r.right) / 2)(%s.getBoundingClientRect())"
                     frac)
              and radical =
                px b
                  (strf
                     "(e => (e.getBoundingClientRect().left + \
                      e.lastElementChild.getBoundingClientRect().right) / \
                      2)(%s.lastElementChild)"
                     frac)
              in
              equal
                ~msg:(where ^ ", the radical's centre")
                (float 0.5) bar radical)
            [
              ("inline", "document.querySelector('main p mfrac')");
              ("displayed", formula 17 ^ ".querySelector('mfrac')");
            ]);
      test
        "A displayed equation's box holds all of its ink, and a wheel over it \
         scrolls the page" (fun () ->
          let b = browser () in
          let page = static equations in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          open_static b ~width:1280 ~mobile:false page;
          math_font b;
          let count =
            px b "document.querySelectorAll('main .equation .formula').length"
          in
          (* Each equation, and 1rem above and below it, pictured as its box
             clips it and as it would be drawn without clipping. *)
          for i = 0 to int_of_float count - 1 do
            let f = formula i in
            ignore
              (eval_in b
                 (strf
                    "%s.scrollIntoView({block: 'center'}); %s.style.background \
                     = 'none'; true"
                    f f));
            at_most
              ~msg:(strf "equation %d's width" i)
              px_float
              ~than:(px b (f ^ ".clientWidth"))
              (px b (f ^ ".scrollWidth"));
            let r side = px b (strf "%s.getBoundingClientRect().%s" f side) in
            let shot () =
              picture b ~x:(r "left")
                ~y:(r "top" -. 16.)
                ~width:(r "width")
                ~height:(r "height" +. 32.)
            in
            let clipped = shot () in
            ignore (eval_in b (f ^ ".style.overflow = 'visible'; true"));
            let drawn = shot () in
            ignore
              (eval_in b
                 (strf "%s.style.overflow = ''; %s.style.background = ''; true"
                    f f));
            equal ~msg:(strf "equation %d's ink" i) bool true (clipped = drawn)
          done;
          (* The relations' boxes reach a few pixels past their ink. *)
          let f = formula 1 in
          ignore (eval_in b (f ^ ".scrollIntoView({block: 'center'}); true"));
          let top = px b "scrollY" in
          let centre axis =
            px b
              (strf "(r => r.%s + r.%s / 2)(%s.getBoundingClientRect())"
                 (if axis = "x" then "left" else "top")
                 (if axis = "x" then "width" else "height")
                 f)
          in
          ignore
            (call_in b "Input.dispatchMouseEvent"
               [
                 ("type", J.string "mouseWheel");
                 ("x", J.number (centre "x"));
                 ("y", J.number (centre "y"));
                 ("deltaX", J.number 0.);
                 ("deltaY", J.number 100.);
               ]);
          settled b (strf "scrollY !== %g || %s.scrollTop !== 0" top f);
          equal ~msg:"the formula's scroll" px_float 0.
            (px b (f ^ ".scrollTop"));
          greater ~msg:"the page's scroll" px_float ~than:top (px b "scrollY"));
      test
        "Math lays out in quill's math font: a fraction stacked, a radical \
         over its radicand, and parentheses that grow around a fraction"
        (fun () ->
          let b = browser () in
          let page = static formulas in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          open_static b ~width:1280 ~mobile:false page;
          math_font b;
          measure b;
          let numerator = "box('mfrac > :first-child')"
          and denominator = "box('mfrac > :last-child')" in
          at_most ~msg:"the numerator above the denominator" px_float
            ~than:(px b (denominator ^ ".top"))
            (px b (numerator ^ ".bottom"));
          let centre side = px b (strf "%s.left + %s.width / 2" side side) in
          equal ~msg:"the numerator centred on the denominator" (float 0.5)
            (centre denominator) (centre numerator);
          let radical = "box('msqrt')"
          and radicand = "box('msqrt > :first-child')" in
          greater ~msg:"the surd before the radicand" px_float
            ~than:(px b (radical ^ ".left") +. 5.)
            (px b (radicand ^ ".left"));
          less ~msg:"the bar above the radicand" px_float
            ~than:(px b (radicand ^ ".top"))
            (px b (radical ^ ".top"));
          let grown = "box('.equation mo[fence]')"
          and fraction = "box('.equation mfrac')"
          and plain = "box('.equation mo[stretchy=\"false\"]')" in
          at_most ~msg:"the grown ( reaches above the fraction" px_float
            ~than:(px b (fraction ^ ".top") +. 1.)
            (px b (grown ^ ".top"));
          at_least ~msg:"the grown ( reaches below the fraction" px_float
            ~than:(px b (fraction ^ ".bottom") -. 1.)
            (px b (grown ^ ".bottom"));
          greater ~msg:"the grown ( taller than a plain one" px_float
            ~than:(1.5 *. px b (plain ^ ".height"))
            (px b (grown ^ ".height")));
    ]

(* Islands *)

(* Two captioned cells, each with an island after it: the first sets its height
   from its cell's data, the second throws once ready. *)
let islands =
  "# Islands\n\nTwo islands.\n\n```ocaml {.run #one caption=\"One.\"}\n" ^ band
  ^ "\n\
     let () = Quill.data \"[3]\"\n\
     ```\n\n\
     ```html {.island .hide}\n\
     <script>\n\
     quill.ready.then(() => {\n\
    \  document.body.style.height = quill.data()[0] * 41 + \"px\";\n\
     });\n\
     </script>\n\
     ```\n\n\
     ```ocaml {.run #two caption=\"Two.\"}\n\
     let () = Format.printf \"%a@.\" show ()\n\
     let () = Quill.data \"{}\"\n\
     ```\n\n\
     ```html {.island .hide}\n\
     <script>quill.ready.then(() => { throw new Error(\"no\"); });</script>\n\
     ```\n"

(* Two islands: the first resizes, from its observer, the box the observer
   watches, three times, which the browser reports as an observer loop, and once
   it has seen that report tells the page every 50 ms; the second throws null on
   a message from the page, whose error event carries a null error as the loop's
   does. *)
let observer_islands =
  "# Observers\n\nTwo islands.\n\n```ocaml {.run #one caption=\"One.\"}\n"
  ^ band
  ^ "\n\
     let () = Quill.data \"[]\"\n\
     ```\n\n\
     ```html {.island .hide}\n\
     <div id=\"box\" style=\"height: 40px\"></div>\n\
     <script>\n\
     addEventListener(\"error\", (e) => {\n\
    \  if (e.message === \"ResizeObserver loop completed with undelivered \
     notifications.\")\n\
    \    setInterval(() => parent.postMessage(\"loop\", \"*\"), 50);\n\
     });\n\
     quill.ready.then(() => {\n\
    \  const box = document.getElementById(\"box\");\n\
    \  let n = 0;\n\
    \  new ResizeObserver(() => {\n\
    \    if (n < 3) box.style.height = `${50 + 10 * n++}px`;\n\
    \  }).observe(box);\n\
     });\n\
     </script>\n\
     ```\n\n\
     ```ocaml {.run #two caption=\"Two.\"}\n\
     let () = Format.printf \"%a@.\" show ()\n\
     let () = Quill.data \"{}\"\n\
     ```\n\n\
     ```html {.island .hide}\n\
     <div style=\"height: 30px\"></div>\n\
     <script>\n\
     addEventListener(\"message\", () => { throw null; });\n\
     </script>\n\
     ```\n"

(* Three islands that keep their stills: the first loads an image from the
   page's directory, which its frame's policy blocks, and says so to the page
   every 50 ms; the second adds a script its policy does not allow; the third
   shows a line, then hides it, and reports a height of 0. *)
let refused_islands =
  let island k html =
    strf
      "```ocaml {.run #c%d caption=\"Cell %d.\"}\n\
       let () = Format.printf \"%%a@.\" show ()\n\
       let () = Quill.data \"[]\"\n\
       ```\n\n\
       ```html {.island .hide}\n\
       %s\n\
       ```\n"
      k k html
  in
  "# Refused\n\nThree islands.\n\n```ocaml {.run}\n" ^ band ^ "\n```\n\n"
  ^ island 1
      "<script>\n\
       addEventListener(\"securitypolicyviolation\", (e) =>\n\
      \  setInterval(() =>\n\
      \    parent.postMessage(`violation ${e.violatedDirective}`, \"*\"), 50));\n\
       quill.ready.then(() => { new Image().src = \"x.png\"; });\n\
       </script>\n\
       <p>Shown.</p>"
  ^ "\n"
  ^ island 2
      "<script>\n\
       quill.ready.then(() => {\n\
      \  const s = document.createElement(\"script\");\n\
      \  s.textContent = \"document.body.style.height = '50px'\";\n\
      \  document.body.append(s);\n\
       });\n\
       </script>\n\
       <p>Shown.</p>"
  ^ "\n"
  ^ island 3
      "<p id=\"shown\">Shown, then hidden.</p>\n\
       <script>\n\
       quill.ready.then(() =>\n\
      \  setTimeout(() => { document.getElementById(\"shown\").hidden = true; \
       }, 100));\n\
       </script>"

let base64 s =
  let alphabet =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
  in
  let n = String.length s in
  let b = Buffer.create ((n + 2) / 3 * 4) in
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

(* The origin under which {!over_http} serves a page, which Chrome never
   reaches. *)
let test_origin = "http://quill.test"

(* [over_http b file holds] shows the page [file] on [b] from
   [test_origin/page.html], answering every other request of the origin with
   404, until half a second after [holds] is true on the page, by when its
   frames' helpers have reported, and is the paths of the requests besides the
   page's and the icon Chrome asks for itself. *)
let over_http b file holds =
  let page = In_channel.with_open_bin file In_channel.input_all in
  let pattern =
    J.object' [ J.mem (J.name "urlPattern") (J.string (test_origin ^ "/*")) ]
  in
  ignore (call_in b "Fetch.enable" [ ("patterns", J.list [ pattern ]) ]);
  Fun.protect ~finally:(fun () -> ignore (call_in b "Fetch.disable" []))
  @@ fun () ->
  ignore (Devtools.drain b.chrome);
  ignore (eval_in b (strf "location.href = %S; 0" (test_origin ^ "/page.html")));
  let others = ref [] and served = ref false in
  let answer m =
    match Devtools.member "method" m with
    | Jsont.String ("Fetch.requestPaused", _) ->
        let params = Devtools.member "params" m in
        let url =
          match Devtools.member "url" (Devtools.member "request" params) with
          | Jsont.String (u, _) -> u
          | v -> failf "a request of %s" (Devtools.show v)
        in
        let path =
          String.sub url
            (String.length test_origin)
            (String.length url - String.length test_origin)
        in
        let status, body =
          if path = "/page.html" then begin
            served := true;
            (200, page)
          end
          else if path = "/favicon.ico" then (404, "")
          else begin
            others := path :: !others;
            (404, "")
          end
        in
        ignore
          (call_in b "Fetch.fulfillRequest"
             [
               ("requestId", Devtools.member "requestId" params);
               ("responseCode", J.number (Float.of_int status));
               ( "responseHeaders",
                 J.list
                   [
                     J.object'
                       [
                         J.mem (J.name "name") (J.string "Content-Type");
                         J.mem (J.name "value")
                           (J.string "text/html; charset=utf-8");
                       ];
                   ] );
               ("body", J.string (base64 body));
             ])
    | _ -> ()
  in
  (* Chrome answers no evaluation while it waits for the page, and its events
     are read with the answer to a command: a command of the browser's own
     brings them. *)
  let pump () =
    ignore (Devtools.call b.chrome "Browser.getVersion" []);
    List.iter answer (Devtools.drain b.chrome)
  in
  waiting "did Chrome ask for the page" (fun () ->
      poll (fun () ->
          pump ();
          !served));
  waiting holds (fun () ->
      poll (fun () ->
          pump ();
          match
            eval_in b
              (strf "Boolean(location.origin === %S && (%s))" test_origin holds)
          with
          | Jsont.Bool (v, _) -> v
          | _ -> false
          | exception Failure _ -> false));
  let until = Unix.gettimeofday () +. 0.5 in
  while Unix.gettimeofday () < until do
    pump ();
    Unix.sleepf 0.02
  done;
  List.rev !others

let frame_states b =
  texts b
    "[...document.querySelectorAll('main iframe.island')].map(f => \
     `${f.classList.contains('shown')} ${f.style.height} \
     ${getComputedStyle(f.previousElementSibling).display}`)"

let island_cases =
  group "Islands"
    [
      test
        "An island's frame takes its still's place at the height it reports; \
         one that throws keeps its still" (fun () ->
          let b = browser () in
          let page = static islands in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          open_static b ~width:1280 ~mobile:false page;
          settled b "document.querySelector('main iframe.island.shown')";
          (* The second frame's helper would have reported by now. *)
          Unix.sleepf 0.5;
          equal ~msg:"the frames and their stills" (list string)
            [ "true 123px none"; "false  flex" ]
            (frame_states b);
          ignore (eval_in b "window.postMessage(4000, '*')");
          Unix.sleepf 0.2;
          equal ~msg:"after the page's own message" (list string)
            [ "true 123px none"; "false  flex" ]
            (frame_states b));
      test
        "On the live page, an island runs on its Run, below its source, at the \
         height it reports" (fun () ->
          with_page islands @@ fun p ->
          click p ".live-bar button.primary";
          until p "document.querySelectorAll('main figure img').length === 2";
          Quill_cli.settle p.live;
          equal ~msg:"frames before the Run" int 0
            (match
               eval p "document.querySelectorAll('main .island iframe').length"
             with
            | Jsont.Number (n, _) -> Float.to_int n
            | v -> failf "%s" (Devtools.show v));
          click p "main .island .run-island";
          until p "document.querySelector('main .island iframe.island.shown')";
          equal ~msg:"the frame" string "123px /island/"
            (text p
               "(f => `${f.style.height} ${new URL(f.src).pathname.slice(0, \
                8)}`)(document.querySelector('main .island iframe'))");
          equal ~msg:"the source above it" bool true
            (holds p
               "document.querySelector('main .island pre.code + p.state + \
                iframe, main .island pre.code ~ iframe')"));
      test
        "An island whose observer loops keeps its frame; one that throws null \
         once shown gives its still back" (fun () ->
          let b = browser () in
          let page = static observer_islands in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          open_static b ~width:1280 ~mobile:false page;
          ignore
            (eval_in b
               "window.heard = new Set(); addEventListener('message', (e) => \
                typeof e.data === 'string' && heard.add(e.data)); 0");
          (* Chrome runs no animation frame in a frame off the screen: a screen
             as tall as the page shows every frame. *)
          ignore
            (call_in b "Emulation.setDeviceMetricsOverride"
               [
                 ("width", J.number 1280.);
                 ("height", J.number 4000.);
                 ("deviceScaleFactor", J.number 1.);
                 ("mobile", J.bool false);
               ]);
          settled b "heard.has('loop')";
          let frames = "[...document.querySelectorAll('main iframe.island')]" in
          settled b
            (frames ^ ".map(f => f.style.height).join(' ') === '70px 30px'");
          equal ~msg:"the frames and their stills" (list string)
            [ "true 70px none"; "true 30px none" ]
            (frame_states b);
          ignore
            (eval_in b (frames ^ "[1].contentWindow.postMessage('throw', '*')"));
          settled b ("!" ^ frames ^ "[1].classList.contains('shown')");
          equal ~msg:"after the second throws" (list string)
            [ "true 70px none"; "false  flex" ]
            (frame_states b));
      test
        "An island that breaks its frame's policy or shows nothing keeps its \
         still, and its frame reaches no file" (fun () ->
          let b = browser () in
          let page = static refused_islands in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          (* Chrome runs no animation frame in a frame off the screen: a screen
             as tall as the page shows every frame. *)
          ignore
            (call_in b "Emulation.setDeviceMetricsOverride"
               [
                 ("width", J.number 1280.);
                 ("height", J.number 4000.);
                 ("deviceScaleFactor", J.number 1.);
                 ("mobile", J.bool false);
               ]);
          let requests =
            over_http b page
              "document.readyState === 'complete' && (window.heard ?? \
               (window.heard = [], addEventListener('message', (e) => typeof \
               e.data === 'string' && heard.push(e.data)), heard)).length > 0"
          in
          equal ~msg:"the requests besides the page" (list string) [] requests;
          equal ~msg:"the frames and their stills" (list string)
            [ "false  flex"; "false  flex"; "false  flex" ]
            (frame_states b);
          equal ~msg:"what the page heard" (list string) [ "violation img-src" ]
            (texts b "[...new Set(window.heard)]"));
      test "Without script and in print, an island's still shows" (fun () ->
          let b = browser () in
          let page = static islands in
          Fun.protect ~finally:(fun () -> leave_static b) @@ fun () ->
          without_script b (fun () ->
              open_static b ~width:1280 ~mobile:false page;
              Unix.sleepf 0.5;
              equal ~msg:"without script" (list string)
                [ "false  flex"; "false  flex" ]
                (frame_states b);
              equal ~msg:"the frames' opacity" string "0 0"
                (text_in b
                   "[...document.querySelectorAll('main iframe.island')].map(f \
                    => getComputedStyle(f).opacity).join(' ')"));
          open_static b ~width:1280 ~mobile:false page;
          settled b "document.querySelector('main iframe.island.shown')";
          printed b (fun () ->
              equal ~msg:"the frames in print" string "none none"
                (display b "main iframe.island");
              equal ~msg:"the stills in print" string "flex flex"
                (display b "main .with-island > .frame")));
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
         groups;
         island_cases;
       ])
