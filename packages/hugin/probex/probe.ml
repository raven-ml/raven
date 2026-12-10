open Hugin

let bump ~k ~cx ~cy =
  let at i = Float.of_int i /. 59. in
  Nx.init Nx.float64 [| 60; 60 |] (fun i ->
      let x = at i.(1) -. cx and y = at i.(0) -. cy in
      Float.exp (-.k *. ((x *. x) +. (y *. y))))

let () =
  let ticks = Array.init 39 (fun k -> Float.of_int (k + 1) /. 40.) in
  let scale = Scale.linear ~domain:(0., 1.) ~ticks () in
  let f =
    layer
      [
        contour ~fill:(num ~scale (bump ~k:4. ~cx:0. ~cy:0.)) ();
        axis ~show:false "x";
        axis ~show:false "y";
      ]
  in
  let l = layout (Size.figure 300. 240.) (resolve f) in
  Format.printf "%a@." Layout.pp l
