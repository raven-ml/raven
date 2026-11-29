# Choosing a tokenization algorithm

Brot supports 5 tokenization algorithms. The three subword algorithms
(BPE, WordPiece, Unigram) handle open vocabulary by splitting rare words
into smaller pieces. Word-level and character-level are simpler
alternatives.

## BPE (byte pair encoding)

BPE starts with individual characters and iteratively merges the most
frequent adjacent pairs. The merge rules, learned during training, define
how text is split. Used by GPT-2, GPT-3/4, RoBERTa, and LLaMA.

On native code, a byte-level BPE pipeline (GPT-2, RoBERTa) encodes through
a fused C kernel: the byte-level pre-tokenization pattern, the pretoken
cache probe and the merging of short pretokens run in one pass over the
text. Everything rare stays in OCaml — Unicode classification, pretokens
over 15 bytes, unknown-token and byte-fallback handling, dropout, offsets —
and bytecode runs the OCaml implementation of the whole path, which
produces identical results and is the reference the kernel is tested
against.

Constructor: `Brot.bpe`. Trainer: `Brot.train_bpe`.

Key parameters:
- `vocab_size` — target vocabulary size (default: 30000)
- `min_frequency` — minimum pair frequency for merging (default: 0)
- `dropout` — probability of skipping merges for data augmentation
- `byte_fallback` — use `<0x00>` byte tokens instead of unknown token
- `continuing_subword_prefix` — prefix for non-initial subwords
- `end_of_word_suffix` — suffix marking word boundaries (e.g., `</w>`)

```ocaml {.run}
#require "brot"
```

```ocaml {.run}
open Brot

let tokenizer =
  bpe
    ~vocab:
      [ ("h", 0); ("e", 1); ("l", 2); ("o", 3); (" ", 4); ("w", 5);
        ("r", 6); ("d", 7); ("he", 8); ("ll", 9); ("llo", 10);
        ("hello", 11); ("wo", 12); ("rl", 13); ("rld", 14); ("world", 15) ]
    ~merges:
      [ ("h", "e"); ("l", "l"); ("ll", "o"); ("he", "llo");
        ("w", "o"); ("r", "l"); ("rl", "d"); ("wo", "rld") ]
    ()

let enc = encode tokenizer "hello world"
let tokens = Encoding.tokens enc (* [| "hello"; " "; "world" |] *)
```

```output
val tokenizer : Brot.t = <abstr>
val enc : Brot.Encoding.t = <abstr>
val tokens : string array = [|"hello"; " "; "world"|]
```

Training BPE:

```ocaml {.run}
open Brot

let tokenizer =
  train_bpe ~vocab_size:80 ~min_frequency:1
    ~pre:(Pre_tokenizer.whitespace)
    (`Seq (List.to_seq
       [ "The quick brown fox jumps over the lazy dog";
         "The dog barked at the brown fox";
         "Quick brown foxes are rare and beautiful" ]))

let size = vocab_size tokenizer
let enc = encode tokenizer "The brown fox"
```

```output
val tokenizer : Brot.t = <abstr>
val size : int = 74
val enc : Brot.Encoding.t = <abstr>
```

## WordPiece

WordPiece uses a greedy longest-match-first algorithm. For each word, it
finds the longest prefix in the vocabulary, then continues with the
remainder prefixed by a continuation marker (default: `##`). Used by BERT,
DistilBERT, and Electra.

Constructor: `Brot.wordpiece`. Trainer: `Brot.train_wordpiece`.

Key parameters:
- `vocab_size` — target vocabulary size (default: 30000)
- `continuing_subword_prefix` — prefix for non-initial subwords (default: `##`)
- `max_input_chars_per_word` — words longer than this become unknown (default: 100)

```ocaml {.run}
open Brot

let tokenizer =
  wordpiece
    ~vocab:
      [ ("[UNK]", 0); ("the", 1); ("cat", 2); ("play", 3);
        ("##ing", 4); ("##ed", 5); ("##s", 6); ("un", 7);
        ("##happi", 8); ("##ly", 9) ]
    ~pre:(Pre_tokenizer.whitespace)
    ~decoder:(Decoder.wordpiece ())
    ~unk_token:"[UNK]" ()

let enc = encode tokenizer "the cat playing unhappily"
let tokens = Encoding.tokens enc
(* [| "the"; "cat"; "play"; "##ing"; "un"; "##happi"; "##ly" |] *)
let decoded = decode tokenizer (Encoding.ids enc)
(* "the cat playing unhappily" *)
```

```output
val tokenizer : Brot.t = <abstr>
val enc : Brot.Encoding.t = <abstr>
val tokens : string array =
  [|"the"; "cat"; "play"; "##ing"; "un"; "##happi"; "##ly"|]
val decoded : string = "the cat playing unhappily"
```

Training WordPiece:

```ocaml {.run}
open Brot

let tokenizer =
  train_wordpiece ~vocab_size:80
    ~pre:(Pre_tokenizer.whitespace)
    (`Seq (List.to_seq
       [ "The quick brown fox jumps over the lazy dog";
         "The dog barked at the brown fox";
         "Quick brown foxes are rare and beautiful" ]))

let size = vocab_size tokenizer
let enc = encode tokenizer "The brown fox"
```

```output
val tokenizer : Brot.t = <abstr>
val size : int = 80
val enc : Brot.Encoding.t = <abstr>
```

## Unigram

Unigram uses probabilistic segmentation: given a vocabulary of subwords
with log-probabilities, it finds the segmentation that maximizes the
total likelihood. Used by T5, ALBERT, mBART, and XLNet.

Constructor: `Brot.unigram`. Brot has no Unigram trainer: load a model
trained elsewhere with `Brot.from_file`.

Vocabulary entries are `(token, score)` pairs where scores are
log-probabilities (negative numbers). An entry is identified by its
position in the list, and `unk_token` names the one that stands in for a
run of characters the vocabulary does not hold (`unk_id` names it by
position, as a `tokenizer.json` does) — without one, meeting such a
character is an error:

```ocaml {.run}
open Brot

let tokenizer =
  unigram
    ~vocab:
      [ ("<unk>", 0.0); ("the", -5.0); ("cat", -1.5);
        ("th", -2.0); ("e", -2.5); ("c", -3.0); ("a", -3.0);
        ("t", -3.0); ("at", -2.0); ("he", -2.0);
        ("sat", -1.8); ("on", -1.5) ]
    ~unk_token:"<unk>" ()

let enc = encode tokenizer "the cat sat on"
```

```output
val tokenizer : Brot.t = <abstr>
val enc : Brot.Encoding.t = <abstr>
```

The segmentation maximizes the total score rather than taking the longest
match at each position: `"the"` comes out as `"th"` plus `"e"` at `-4.5`,
not as the whole entry at `-5.0`.

## Word-level

Word-level tokenization maps each word directly to a token ID. No
subword splitting is performed — words not in the vocabulary are replaced
by the unknown token.

Constructor: `Brot.word_level`. Trainer: `Brot.train_word_level`.

Best suited for small controlled vocabularies and prototyping. For
production use with open vocabulary, prefer a subword algorithm.

When no pre-tokenizer is specified, `word_level` defaults to
`Pre_tokenizer.whitespace`.

```ocaml {.run}
open Brot

let tokenizer =
  word_level
    ~vocab:
      [ ("[UNK]", 0); ("the", 1); ("cat", 2); ("sat", 3);
        ("on", 4); ("a", 5); ("mat", 6) ]
    ~unk_token:"[UNK]" ()

(* Known words get their IDs, unknown words become [UNK] *)
let enc = encode tokenizer "the cat sat on a rug"
let tokens = Encoding.tokens enc
(* [| "the"; "cat"; "sat"; "on"; "a"; "[UNK]" |] *)
let ids = Encoding.ids enc
(* [| 1; 2; 3; 4; 5; 0 |] *)
```

```output
val tokenizer : Brot.t = <abstr>
val enc : Brot.Encoding.t = <abstr>
val tokens : string array = [|"the"; "cat"; "sat"; "on"; "a"; "[UNK]"|]
val ids : int array = [|1; 2; 3; 4; 5; 0|]
```

## Character-level

Character-level tokenization maps each byte to a token with ID equal to
its ordinal value. No vocabulary or training is needed.

Constructor: `Brot.chars`.

Useful as a byte-level fallback or for models that operate directly on
characters:

```ocaml {.run}
open Brot

let tokenizer = chars ()

let enc = encode tokenizer "Hi!"
let tokens = Encoding.tokens enc (* [| "H"; "i"; "!" |] *)
let ids = Encoding.ids enc       (* [| 72; 105; 33 |] *)
```

```output
val tokenizer : Brot.t = <abstr>
val enc : Brot.Encoding.t = <abstr>
val tokens : string array = [|"H"; "i"; "!"|]
val ids : int array = [|72; 105; 33|]
```

## Quick reference

| Algorithm       | Splitting strategy                        | Typical vocab | Notable models            | Constructor  | Trainer           |
| --------------- | ----------------------------------------- | ------------- | ------------------------- | ------------ | ----------------- |
| BPE             | Iterative merge of frequent pairs         | 30K-50K       | GPT-2, RoBERTa, LLaMA     | `bpe`        | `train_bpe`       |
| WordPiece       | Greedy longest-match with `##` prefix     | 30K           | BERT, DistilBERT, Electra | `wordpiece`  | `train_wordpiece` |
| Unigram         | Probabilistic max-likelihood segmentation | 8K-32K        | T5, ALBERT, mBART, XLNet  | `unigram`    | —                 |
| Word-level      | Whole words, no splitting                 | Varies        | Simple models             | `word_level` | `train_word_level` |
| Character-level | Each byte is a token                      | 256           | Byte-level models         | `chars`      | —                 |

<!-- quill 0f87bca7ae50848e10c9b12f11bbfd69 -->
