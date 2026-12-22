(* Grouped scores: a bar per class and metric, a class's bars side by side. *)

open Hugin

let () =
  let classes = strings ~title:"class" [| "cat"; "dog"; "bird"; "fish" |] in
  let metric () = dim ~labels:[| "precision"; "recall" |] 0 in
  let scores =
    Nx.create Nx.float64 [| 2; 4 |]
      [| 0.92; 0.88; 0.71; 0.64; 0.95; 0.81; 0.78; 0.49 |]
  in
  rect
    ~x:(within (metric ()) classes)
    ~y:(num ~title:"score" scores)
    ~fill:(metric ()) ()
  |> save "bars.png"
