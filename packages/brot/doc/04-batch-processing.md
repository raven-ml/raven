# Batch processing

Real-world usage requires encoding multiple texts into uniform-length
sequences for model input. This guide covers encoding metadata, sentence
pairs, batch encoding, padding, truncation, and offset alignment.

## Encoding metadata

`Encoding.t` carries parallel arrays that all share the same length. Each
field serves a specific purpose in model input preparation:

| Field                 | Type                | Description                                     |
| --------------------- | ------------------- | ----------------------------------------------- |
| `ids`                 | `int array`         | Token IDs for model input                       |
| `tokens`              | `string array`      | String representation of each token             |
| `offsets`             | `(int * int) array` | `(start, end)` byte positions in the text as given, before normalization |
| `type_ids`            | `int array`         | Segment IDs: 0 for sentence A, 1 for sentence B |
| `attention_mask`      | `int array`         | 1 for real tokens, 0 for padding                |
| `special_tokens_mask` | `int array`         | 1 for special tokens, 0 for content             |
| `word_ids`            | `int option array`  | Source word index, or `None` for special tokens |

```ocaml {.run}
#require "brot"
#require "threads.posix"
#require "unix"
```

```ocaml {.run}
open Brot

let tokenizer =
  wordpiece
    ~vocab:
      [ ("[UNK]", 0); ("[CLS]", 1); ("[SEP]", 2);
        ("the", 3); ("cat", 4); ("play", 5); ("##ing", 6) ]
    ~added_tokens:(List.map added_token [ "[UNK]"; "[CLS]"; "[SEP]" ])
    ~pre:(Pre_tokenizer.whitespace)
    ~post:(Post_processor.bert ~cls:("[CLS]", 1) ~sep:("[SEP]", 2))
    ~decoder:(Decoder.wordpiece ())
    ~unk_token:"[UNK]" ()

let enc = encode tokenizer "the cat playing"
let tokens = Encoding.tokens enc
let ids = Encoding.ids enc
let type_ids = Encoding.type_ids enc
let attention_mask = Encoding.attention_mask enc
let special_tokens_mask = Encoding.special_tokens_mask enc
let offsets = Encoding.offsets enc
let word_ids = Encoding.word_ids enc
(* word_ids: [| None; Some 0; Some 1; Some 2; Some 2; None |]
   "play" and "##ing" share word index 2 *)
```

```output
val tokenizer : Brot.t = <abstr>
val enc : Brot.Encoding.t = <abstr>
val tokens : string array =
  [|"[CLS]"; "the"; "cat"; "play"; "##ing"; "[SEP]"|]
val ids : int array = [|1; 3; 4; 5; 6; 2|]
val type_ids : int array = [|0; 0; 0; 0; 0; 0|]
val attention_mask : int array = [|1; 1; 1; 1; 1; 1|]
val special_tokens_mask : int array = [|1; 0; 0; 0; 0; 1|]
val offsets : (int * int) array =
  [|(0, 0); (0, 3); (4, 7); (8, 12); (12, 15); (0, 0)|]
val word_ids : int option array =
  [|None; Some 0; Some 1; Some 2; Some 2; None|]
```

## Sentence pairs

Many NLP tasks (question answering, natural language inference, sentence
similarity) operate on pairs of sentences. Use `encode ~pair` to encode
both sequences together:

```ocaml {.run}
open Brot

let tokenizer =
  wordpiece
    ~vocab:
      [ ("[UNK]", 0); ("[CLS]", 1); ("[SEP]", 2);
        ("the", 3); ("cat", 4); ("sat", 5); ("how", 6);
        ("are", 7); ("you", 8) ]
    ~added_tokens:(List.map added_token [ "[UNK]"; "[CLS]"; "[SEP]" ])
    ~pre:(Pre_tokenizer.whitespace)
    ~post:(Post_processor.bert ~cls:("[CLS]", 1) ~sep:("[SEP]", 2))
    ~decoder:(Decoder.wordpiece ())
    ~unk_token:"[UNK]" ()

let enc = encode tokenizer ~pair:"how are you" "the cat sat"
let tokens = Encoding.tokens enc
let type_ids = Encoding.type_ids enc
(* [| 0; 0; 0; 0; 0; 1; 1; 1; 1 |] *)
```

```output
val tokenizer : Brot.t = <abstr>
val enc : Brot.Encoding.t = <abstr>
val tokens : string array =
  [|"[CLS]"; "the"; "cat"; "sat"; "[SEP]"; "how"; "are"; "you"; "[SEP]"|]
val type_ids : int array = [|0; 0; 0; 0; 0; 1; 1; 1; 1|]
```

Type IDs distinguish the two sentences: 0 for the first sequence
(including `[CLS]` and first `[SEP]`), 1 for the second (including
final `[SEP]`).

## Batch encoding

Encode multiple texts at once with `encode_batch`, or multiple sentence
pairs with `encode_batch_pairs`:

```ocaml {.run}
open Brot

let tokenizer =
  wordpiece
    ~vocab:
      [ ("[UNK]", 0); ("[CLS]", 1); ("[SEP]", 2);
        ("the", 3); ("cat", 4); ("sat", 5);
        ("how", 6); ("are", 7); ("you", 8); ("good", 9) ]
    ~added_tokens:(List.map added_token [ "[UNK]"; "[CLS]"; "[SEP]" ])
    ~pre:(Pre_tokenizer.whitespace)
    ~post:(Post_processor.bert ~cls:("[CLS]", 1) ~sep:("[SEP]", 2))
    ~decoder:(Decoder.wordpiece ())
    ~unk_token:"[UNK]" ()

(* Batch of single sentences *)
let encodings =
  encode_batch tokenizer [ "the cat"; "the cat sat"; "good" ]
let lengths = List.map Encoding.length encodings
(* [4; 5; 3] — each includes [CLS] and [SEP] *)

(* Batch of sentence pairs *)
let pairs =
  encode_batch_pairs tokenizer
    [ ("the cat sat", "how are you"); ("good", "the cat") ]
```

```output
val tokenizer : Brot.t = <abstr>
val encodings : Brot.Encoding.t list = [<abstr>; <abstr>; <abstr>]
val lengths : int list = [4; 5; 3]
val pairs : Brot.Encoding.t list = [<abstr>; <abstr>]
```

Both encode the batch on the calling domain. Where a program's work
runs is the program's decision, so a batch reaches other domains only
through an executor it is given: `exec n task` calls `task i` for each
`i` below `n`, on any domains, and returns once every call has returned.
The batch splits the work by bytes, so that one long text does not leave
the other domains idle, and hands it out to the tasks largest first. A
batch holding under 64 KB is encoded on the calling domain without the
executor. The ids never depend on it.

A program with a pool of domains passes an executor over that pool, so
that no batch starts a domain. One over domains started for the call
must mind signals: a domain runs the program's signal handlers, and a
handler that raises on a new domain before the runtime has set it up
crashes the program. So it blocks the signals the program handles while
it starts its domains, which keep that mask. That takes the
`threads.posix` and `unix` libraries; on Windows, which has no signal
masks, `signals` is `[]`.

```ocaml {.run}
let spawn ~signals d n task =
  let next = Atomic.make 0 in
  let rec pull () =
    let i = Atomic.fetch_and_add next 1 in
    if i < n then (task i; pull ())
  in
  let start () = List.init (min d n - 1) (fun _ -> Domain.spawn pull) in
  let others =
    if signals = [] then start ()
    else
      let mask = Thread.sigmask Unix.SIG_BLOCK signals in
      let restore () = ignore (Thread.sigmask Unix.SIG_SETMASK mask) in
      Fun.protect ~finally:restore start
  in
  pull ();
  List.iter Domain.join others

let encodings =
  encode_batch tokenizer
    ~exec:(spawn ~signals:(if Sys.win32 then [] else [ Sys.sigint ]) 4)
    [ "the cat"; "the cat sat"; "good" ]
```

```output
val spawn : signals:int list -> int -> int -> (int -> 'a) -> unit = <fun>
val encodings : Brot.Encoding.t list = [<abstr>; <abstr>; <abstr>]
```

A tokenizer keeps the pretoken caches and buffers its encodings use, up
to `Domain.recommended_domain_count ()` sets, so a batch starts warm on
any domain; an encoding that finds them all in use runs without one.
They are freed with the tokenizer.

## Flat ID buffers

`encode_batch` builds one `Encoding.t` per text, carrying tokens,
offsets and masks. When the IDs are all you need — feeding a model, or
tokenizing a training corpus — `encode_batch_ids` writes the whole batch
into a single `int32` buffer and reports how long each row is. It builds
no encodings and allocates nothing per token.

```ocaml {.run}
open Brot

let tokenizer =
  word_level
    ~vocab:[ ("[PAD]", 0); ("[UNK]", 1); ("the", 2); ("cat", 3); ("sat", 4) ]
    ~added_tokens:(List.map added_token [ "[PAD]"; "[UNK]" ])
    ~pre:(Pre_tokenizer.whitespace)
    ~unk_token:"[UNK]" ~pad_token:"[PAD]" ()

let ids, lengths =
  encode_batch_ids tokenizer
    ~padding:(padding `Batch_longest)
    [ "the cat"; "the cat sat" ]
(* lengths: [| 3; 3 |] — both rows padded to the longest of the batch *)

let first_row_first_id = Int32.to_int (Bigarray.Array1.get ids 0) (* 2 *)
let second_row_first_id = Int32.to_int (Bigarray.Array1.get ids 3) (* 2 *)
```

```output
val tokenizer : Brot.t = <abstr>
val ids : Brot.ids = <abstr>
val lengths : int array = [|3; 3|]
val first_row_first_id : int = 2
val second_row_first_id : int = 2
```

Row `i` starts at the sum of the lengths before it. Under a padding that
makes the rows equal the buffer is rectangular, so it reaches `Nx`
in one copy:

```ocaml
let x =
  Nx.reshape
    [| Array.length lengths; lengths.(0) |]
    (Nx.of_bigarray (Bigarray.genarray_of_array1 ids))
```

A row of the buffer is what `encode_ids` gives for that text, so padding
and truncation behave as they do everywhere else. The one thing an
`ids` buffer cannot hold is the overflowing windows truncation produces:
they are dropped, and `encode_batch` is the way to keep them.

A single long text is spread through the executor as well: when the
pipeline has no normalizer and its pre-tokenizer splits on spaces, the
text is cut at spaces the pipeline cannot tell were cut, and the pieces
are encoded side by side. A pipeline that could tell — one with a
normalizer, or one that keeps its spaces, like Metaspace — encodes each
text in one piece.

## Padding

Models require uniform sequence lengths within a batch. Padding extends
shorter sequences with padding tokens. Three strategies are available:

- **`Batch_longest`** — pad to the longest sequence in the batch
- **`Fixed n`** — pad every sequence to exactly `n` tokens
- **`To_multiple n`** — pad to the smallest multiple of `n` that fits

Padding tokens have `attention_mask = 0` and `special_tokens_mask = 1`.

```ocaml {.run}
open Brot

let tokenizer =
  word_level
    ~vocab:
      [ ("[PAD]", 0); ("[UNK]", 1); ("the", 2); ("cat", 3);
        ("sat", 4); ("on", 5); ("a", 6); ("mat", 7) ]
    ~added_tokens:(List.map added_token [ "[PAD]"; "[UNK]" ])
    ~pre:(Pre_tokenizer.whitespace)
    ~unk_token:"[UNK]" ~pad_token:"[PAD]" ()

let texts = [ "the cat"; "the cat sat on a mat"; "cat" ]

(* Pad to longest in batch — all encodings have length 6 *)
let batch1 =
  encode_batch tokenizer ~padding:(padding `Batch_longest) texts

(* Pad to fixed length — all encodings have length 8 *)
let batch2 =
  encode_batch tokenizer ~padding:(padding (`Fixed 8)) texts

(* Pad to multiple of 4 — lengths rounded up to nearest multiple *)
let batch3 =
  encode_batch tokenizer ~padding:(padding (`To_multiple 4)) texts

let lengths = List.map (List.map Encoding.length) [ batch1; batch2; batch3 ]
```

```output
val tokenizer : Brot.t = <abstr>
val texts : string list = ["the cat"; "the cat sat on a mat"; "cat"]
val batch1 : Brot.Encoding.t list = [<abstr>; <abstr>; <abstr>]
val batch2 : Brot.Encoding.t list = [<abstr>; <abstr>; <abstr>]
val batch3 : Brot.Encoding.t list = [<abstr>; <abstr>; <abstr>]
val lengths : int list list = [[6; 6; 6]; [8; 8; 8]; [4; 8; 4]]
```

By default, padding is applied to the right. Use `` ~direction:`Left ``
for left-padding, which is common for autoregressive generation:

```ocaml {.run}
open Brot

let tokenizer =
  word_level
    ~vocab:
      [ ("[PAD]", 0); ("[UNK]", 1); ("the", 2); ("cat", 3); ("sat", 4) ]
    ~added_tokens:(List.map added_token [ "[PAD]"; "[UNK]" ])
    ~pre:(Pre_tokenizer.whitespace)
    ~unk_token:"[UNK]" ~pad_token:"[PAD]" ()

let encodings =
  encode_batch tokenizer
    ~padding:(padding ~direction:`Left (`Fixed 5))
    [ "the cat"; "the cat sat" ]

let tokens = List.map Encoding.tokens encodings
```

```output
val tokenizer : Brot.t = <abstr>
val encodings : Brot.Encoding.t list = [<abstr>; <abstr>]
val tokens : string array list =
  [[|"[PAD]"; "[PAD]"; "[PAD]"; "the"; "cat"|];
   [|"[PAD]"; "[PAD]"; "the"; "cat"; "sat"|]]
```

## Truncation

Truncation limits sequences to a maximum length. Excess tokens are
trimmed from the specified direction:

```ocaml {.run}
open Brot

let tokenizer =
  word_level
    ~vocab:
      [ ("[UNK]", 0); ("the", 1); ("quick", 2); ("brown", 3);
        ("fox", 4); ("jumps", 5); ("over", 6) ]
    ~added_tokens:(List.map added_token [ "[UNK]" ])
    ~pre:(Pre_tokenizer.whitespace)
    ~unk_token:"[UNK]" ()

let text = "the quick brown fox jumps over"

(* Truncate from the right (default) *)
let enc_right = encode tokenizer ~truncation:(truncation 4) text
let tokens_right = Encoding.tokens enc_right
(* [| "the"; "quick"; "brown"; "fox" |] *)

(* Truncate from the left *)
let enc_left =
  encode tokenizer ~truncation:(truncation ~direction:`Left 4) text
let tokens_left = Encoding.tokens enc_left
(* [| "brown"; "fox"; "jumps"; "over" |] *)
```

```output
val tokenizer : Brot.t = <abstr>
val text : string = "the quick brown fox jumps over"
val enc_right : Brot.Encoding.t = <abstr>
val tokens_right : string array = [|"the"; "quick"; "brown"; "fox"|]
val enc_left : Brot.Encoding.t = <abstr>
val tokens_left : string array = [|"brown"; "fox"; "jumps"; "over"|]
```

When using a post-processor that adds special tokens, account for the
tokens it adds. Use `Post_processor.added_tokens` to calculate the
budget:

```ocaml {.run}
open Brot

let post = Post_processor.bert ~cls:("[CLS]", 1) ~sep:("[SEP]", 2)
let added_single = Post_processor.added_tokens post ~is_pair:false (* 2 *)
let added_pair = Post_processor.added_tokens post ~is_pair:true    (* 3 *)
```

```output
val post : Brot.Post_processor.t = <abstr>
val added_single : int = 2
val added_pair : int = 3
```

## Padding and truncation together

The common pattern for model input: truncate long sequences and pad short
ones to a uniform length:

```ocaml {.run}
open Brot

let tokenizer =
  word_level
    ~vocab:
      [ ("[PAD]", 0); ("[UNK]", 1); ("the", 2); ("cat", 3);
        ("sat", 4); ("on", 5); ("a", 6); ("mat", 7);
        ("dog", 8); ("ran", 9); ("fast", 10) ]
    ~added_tokens:(List.map added_token [ "[PAD]"; "[UNK]" ])
    ~pre:(Pre_tokenizer.whitespace)
    ~unk_token:"[UNK]" ~pad_token:"[PAD]" ()

let encodings =
  encode_batch tokenizer
    ~truncation:(truncation 4)
    ~padding:(padding (`Fixed 4))
    [ "the cat sat on a mat"; "the dog ran"; "cat" ]
(* All encodings have exactly 4 tokens.
   Long sequences are truncated, short ones are padded.
   attention_mask distinguishes real tokens (1) from padding (0). *)
let masks = List.map Encoding.attention_mask encodings
```

```output
val tokenizer : Brot.t = <abstr>
val encodings : Brot.Encoding.t list = [<abstr>; <abstr>; <abstr>]
val masks : int array list = [[|1; 1; 1; 1|]; [|1; 1; 1; 0|]; [|1; 0; 0; 0|]]
```

## Offsets and alignment

`Encoding.offsets` maps each token back to its `(start, end)` byte span
in the original text. This is useful for tasks like named entity
recognition where you need to extract the source text for each token:

```ocaml {.run}
open Brot

let tokenizer =
  wordpiece
    ~vocab:
      [ ("[UNK]", 0); ("hello", 1); ("world", 2);
        ("play", 3); ("##ing", 4) ]
    ~pre:(Pre_tokenizer.whitespace)
    ~decoder:(Decoder.wordpiece ())
    ~unk_token:"[UNK]" ()

let text = "hello playing world"
let enc = encode tokenizer text
let offsets = Encoding.offsets enc
(* offsets.(0) = (0, 5)   -> "hello"
   offsets.(1) = (6, 10)  -> "play"
   offsets.(2) = (10, 13) -> "ing"
   offsets.(3) = (14, 19) -> "world" *)

(* Extract source span for a token *)
let start, end_ = offsets.(0)
let source = String.sub text start (end_ - start) (* "hello" *)
```

```output
val tokenizer : Brot.t = <abstr>
val text : string = "hello playing world"
val enc : Brot.Encoding.t = <abstr>
val offsets : (int * int) array = [|(0, 5); (6, 10); (10, 13); (14, 19)|]
val start : int = 0
val end_ : int = 5
val source : string = "hello"
```

`Encoding.word_ids` groups subword tokens back to their source word.
Tokens that belong to the same word share the same word index:

```ocaml {.run}
open Brot

let tokenizer =
  wordpiece
    ~vocab:
      [ ("[UNK]", 0); ("the", 1); ("cat", 2);
        ("play", 3); ("##ing", 4); ("##s", 5) ]
    ~pre:(Pre_tokenizer.whitespace)
    ~decoder:(Decoder.wordpiece ())
    ~unk_token:"[UNK]" ()

let enc = encode tokenizer "the cat playing"
let word_ids = Encoding.word_ids enc
(* [| Some 0; Some 1; Some 2; Some 2 |]
   "play" and "##ing" share word index 2,
   indicating they come from the same source word *)
```

```output
val tokenizer : Brot.t = <abstr>
val enc : Brot.Encoding.t = <abstr>
val word_ids : int option array = [|Some 0; Some 1; Some 2; Some 2|]
```

<!-- quill 531818f17720b7c6329bae298e468d15 -->
