(* The figures of 2026-11-19-gpt-oss-in-ocaml.md, drawn from the post's numbers
   for docs/assets. Each is an SVG in hugin's dark theme on its own paper, as
   the site is dark: it reads the same wherever it shows, whatever scheme a
   viewer gives an image. *)

open Hugin

(* The width of the post's prose column, in points: 496 CSS pixels. *)
let width = 372.

(* A bar's height and a group's title, in points, for the figure's height. *)
let bar_height = 22.
let group_height = 44.
let header_height = 64.

(* Room past the longest bar for its label. *)
let headroom = 1.3
let label_gap = 4.

type bar = { who : string; value : float; label : string; ours : bool }
type group = { title : string; bars : bar list }

let ours who value label = { who; value; label; ours = true }
let theirs who value label = { who; value; label; ours = false }

(* A row without a quantity, as a library the driver brings: its label alone,
   where bars start. *)
let note who label = { who; value = Float.nan; label; ours = false }

let text_width s =
  let t = Theme.dark in
  let l =
    Text.Layout.v ~fonts:(Theme.fonts t) ~size:(Theme.size t) (Text.v s)
  in
  Box2.w (Text.Layout.box l)

(* Each group is a panel of horizontal bars on its own x scale, from zero to
   [top], each bar labelled at its end. *)
let panel ~other ~top g =
  let bars = Array.of_list g.bars in
  let kinds =
    Scale.band ~name:"kind" ~domain:(Labels [| "raven"; other |]) ()
  in
  let x = Scale.linear ~domain:(0., top *. headroom) ~nice:false () in
  let who = strings (Array.map (fun b -> b.who) bars) in
  let bar =
    rect ~y:who
      ~x:(floats ~scale:x (Array.map (fun b -> b.value) bars))
      ~fill:
        (strings ~scale:kinds
           (Array.map (fun b -> if b.ours then "raven" else other) bars))
      ()
  in
  (* [text] centres its text, so each label moves right by half its width. *)
  let label b =
    let at = if Float.is_nan b.value then 0. else b.value in
    text ~y:(strings [| b.who |]) ~x:(floats ~scale:x [| at |])
      ~text:(strings [| b.label |])
      ~dx:((text_width b.label /. 2.) +. label_gap)
      ()
  in
  layer ((bar :: List.map label g.bars) @ [ axis ~show:false "x" ])
  |> title g.title

(* A figure of [groups] with a title and a legend above, or neither, its height
   that of its bars, their groups' titles and its header. *)
let figure ?title:t ~other ~top groups =
  let rows = List.map (fun g -> [ panel ~other ~top:(top g) g ]) groups in
  let heights = List.map (fun g -> float (List.length g.bars)) groups in
  let titled = Option.is_some t in
  let f = layer [ grid ~heights rows; legend ~show:titled ~side:`Top "kind" ] in
  let bars = List.fold_left (fun n g -> n + List.length g.bars) 0 groups in
  let height =
    (if titled then header_height else 0.)
    +. (float (List.length groups) *. group_height)
    +. (float bars *. bar_height)
  in
  (Option.fold ~none:f ~some:(fun t -> title t f) t, height)

(* The longest bar of [g]; a note has none. *)
let group_top g =
  List.fold_left
    (fun m b -> if Float.is_nan b.value then m else Float.max m b.value)
    0. g.bars

let save file (f, height) =
  let r = resolve f in
  let theme = Theme.dark in
  let d = draw ~density:2. (layout ~theme (Size.figure width height) r) in
  if Drawing.warnings d <> [] then begin
    List.iter (Format.eprintf "%s: %a@." file pp_warning) (Drawing.warnings d);
    exit 1
  end;
  let svg = Hugin_vg_svg.render (Drawing.renderable d) in
  Out_channel.with_open_bin file (fun oc -> output_string oc svg)

let decode =
  figure ~other:"other stacks" ~top:group_top
    ~title:"Tokens a second, one sequence\nlonger is better"
    [
      {
        title = "Decode, weights as the checkpoint stores them\n3% ahead of vLLM";
        bars =
          [
            ours "raven" 126.1 "126";
            theirs "vLLM" 122.2 "122";
            theirs "transformers" 35.7 "35.7";
          ];
      };
      {
        title = "Decode, attention packed as Q8_0\nlevel with llama.cpp";
        bars =
          [
            ours "raven, CUDA" 168.9 "169";
            ours "raven, NV" 174.8 "175";
            theirs "llama.cpp" 168.9 "169";
          ];
      };
      {
        title = "Prefill, a 512-token prompt\n1% ahead of vLLM";
        bars =
          [
            ours "raven" 12_160. "12,160";
            theirs "vLLM" 12_020. "12,020";
            theirs "llama.cpp" 9_710. "9,710";
            theirs "transformers" 5_540. "5,540";
          ];
      };
    ]

let tokenizers =
  figure ~other:"other tokenizers" ~top:group_top
    ~title:"Megabytes of text a second, one thread\nlonger is better"
    [
      {
        title = "o200k, gpt-oss\n8.4× tiktoken, gigatoken 1.8× faster";
        bars =
          [
            ours "brot" 228. "228";
            theirs "gigatoken" 404. "404";
            theirs "tiktoken" 27.2 "27.2";
          ];
      };
      {
        title = "LLaMA\n2.7× gigatoken";
        bars = [ ours "brot" 190. "190"; theirs "gigatoken" 71.4 "71.4" ];
      };
      {
        title = "Mistral\n1.4× gigatoken";
        bars = [ ours "brot" 204. "204"; theirs "gigatoken" 145. "145" ];
      };
      {
        title = "GPT-2\ngigatoken 1.7× faster";
        bars = [ ours "brot" 474. "474"; theirs "gigatoken" 817. "817" ];
      };
      {
        title = "BERT-base\n23× HF tokenizers";
        bars = [ ours "brot" 62.7 "62.7"; theirs "HF tokenizers" 2.7 "2.7" ];
      };
    ]

(* One scale for both installs, in GB, so their bars compare. The caption titles
   it. *)
let install =
  let vllm =
    {
      title = "vLLM · 9.32 GB to install";
      bars =
        [
          theirs "Python 3.12" 0.1 "0.1 GB";
          theirs "PyTorch 2.14" 1.1 "1.1 GB";
          theirs "CUDA 13’s libraries" 4.4 "4.4 GB";
          theirs "vLLM 0.34" 0.5 "0.5 GB";
          theirs "165 other Python packages" 3.2 "3.2 GB";
          note "NVIDIA’s libcuda" "driver";
        ];
    }
  in
  let raven =
    {
      title = "raven · 166 MB to install";
      bars =
        [
          ours "main.exe" 0.032 "32 MB";
          ours "NVRTC, only for kernels not yet cached" 0.134 "134 MB";
          note "NVIDIA’s libcuda" "optional";
        ];
    }
  in
  figure ~other:"vLLM" ~top:(fun _ -> group_top vllm) [ vllm; raven ]

let () =
  save "gpt-oss-decode.svg" decode;
  save "gpt-oss-tokenizers.svg" tokenizers;
  save "gpt-oss-install.svg" install
