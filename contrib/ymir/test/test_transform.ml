(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Transforms: FITS celestial maps agree with WCSLIB, inverses invert, [about]
   agrees with the frames' measures, domains raise or mask, and gradients are
   finite and match differences. *)

open Windtrap
open Ymir
open Ymir_test.Frames
module Reference = Ymir_test.Grids_reference

let f64 = Nx.float64

(* [others first n] is the components below [n] that [first] does not list. *)
let others first n =
  Array.of_list (List.filter (fun k -> not (Array.mem k first)) (List.init n Fun.id))
let tensor shape xs = Nx.create f64 shape xs
let deg x = Quantity.v Unit.degree x
let one x = Quantity.v Unit.one x
let pixels xs = one (tensor [| Array.length xs / 2; 2 |] xs)
let values q u = Nx.to_array (Quantity.value u q)

(* [covers t x] is the mask of a transform with a stage. *)
let covers t x = Option.get (Transform.covers t x)

let max_abs a b =
  Array.fold_left max 0. (Array.map2 (fun x y -> Float.abs (x -. y)) a b)

let no_pv = Nx.zeros f64 [| 0 |]

let code = function
  | "AZP" -> Transform.Azp
  | "SZP" -> Transform.Szp
  | "TAN" -> Transform.Tan
  | "STG" -> Transform.Stg
  | "SIN" -> Transform.Sin
  | "ARC" -> Transform.Arc
  | "ZPN" -> Transform.Zpn
  | "ZEA" -> Transform.Zea
  | "AIR" -> Transform.Air
  | "CYP" -> Transform.Cyp
  | "CEA" -> Transform.Cea
  | "CAR" -> Transform.Car
  | "MER" -> Transform.Mer
  | c -> invalid_arg c

(* [fits c] is the transform a FITS header with [c]'s keywords reads as. *)
let fits (c : Reference.wcs) =
  Transform.(
    axes [| 1; 0 |] ~origin:1
    >> shift (one (tensor [| 2 |] c.crpix))
    >> linear (deg (tensor [| 2; 2 |] c.cd))
    >> celestial (code c.code) Frame.icrs ~pv:no_pv
         ~native:(deg (tensor [| 2 |] [| 0.; 90. |]))
         ~crval:(deg (tensor [| 2 |] c.crval))
         ~lonpole:(deg (scalar 180.))
         ~latpole:(deg (scalar 90.)))

let lonlat_deg xs =
  let n = Array.length xs / 2 in
  let t = tensor [| n; 2 |] xs in
  Direction.lonlat Frame.icrs
    ~lon:(deg (Nx.slice [ Nx.A; Nx.I 0 ] t))
    ~lat:(deg (Nx.slice [ Nx.A; Nx.I 1 ] t))

(* WCSLIB *)

let wcslib =
  cases
    "WCSLIB" ~id:(fun (c : Reference.wcs) -> c.code) Reference.wcs
    (fun c ->
      let t = fits c in
      let world = Transform.apply t (pixels c.pixels) in
      let off =
        Array.fold_left max 0. (separation world (lonlat_deg c.world))
      in
      less float_exact ~than:2e-13 off;
      let back = Transform.apply (Transform.inverse t) (lonlat_deg c.sky) in
      less float_exact ~than:1e-8 (max_abs (values back Unit.one) c.sky_pixels))

let central f x h = (f (x +. h) -. f (x -. h)) /. (2. *. h)

(* Projections *)

let projection (p : Reference.projection) =
  Transform.(
    axes [| 1; 0 |] ~origin:1
    >> shift (one (tensor [| 2 |] p.crpix))
    >> linear (deg (tensor [| 2; 2 |] p.cd))
    >> celestial (code p.code) Frame.icrs
         ~pv:(tensor [| Array.length p.pv |] p.pv)
         ~native:(deg (tensor [| 2 |] p.native))
         ~crval:(deg (tensor [| 2 |] p.crval))
         ~lonpole:(deg (scalar p.lonpole))
         ~latpole:(deg (scalar p.latpole)))

let all_equal b mask = Array.for_all (Bool.equal b) (Nx.to_array mask)

let projections =
  let name (p : Reference.projection) = p.name in
  group "Projections"
    [
      (* WCSLIB solves ZPN's and AIR's deprojections to 1e-13 and 1e-12 in
         the radial function, which moves a direction by a few 1e-12. *)
      cases "map pixels as WCSLIB does" ~id:name Reference.projections (fun p ->
          let world = Transform.apply (projection p) (pixels p.pixels) in
          let off =
            Array.fold_left max 0. (separation world (lonlat_deg p.world))
          in
          let tol = if p.code = "ZPN" || p.code = "AIR" then 5e-12 else 2e-13 in
          less float_exact ~than:tol off);
      cases "map directions as WCSLIB does" ~id:name Reference.projections
        (fun p ->
          let t = Transform.inverse (projection p) in
          let back = values (Transform.apply t (lonlat_deg p.sky)) Unit.one in
          let worst =
            Array.fold_left max 0.
              (Array.map2
                 (fun x y -> Float.abs (x -. y) /. Float.max 1. (Float.abs y))
                 back p.sky_pixels)
          in
          less float_exact ~than:1e-12 worst);
      cases "cover what WCSLIB maps" ~id:name Reference.projections (fun p ->
          let t = projection p in
          equal bool true (all_equal true (covers t (pixels p.pixels)));
          equal bool true
            (all_equal true
               (covers (Transform.inverse t) (lonlat_deg p.sky))));
      prop "map pixels back where they cover"
        Gen.(
          pair
            (int_range 0 (List.length Reference.projections - 1))
            (pair (float_range (-1.) 1.) (float_range (-1.) 1.)))
        (fun (k, (a, b)) ->
          let p = List.nth Reference.projections k in
          (* A point among the fixture's pixels, which span the plane. *)
          let n = Array.length p.pixels / 2 in
          let i = abs (int_of_float (a *. 1e6)) mod n in
          let px =
            [| p.pixels.(2 * i) +. (b *. 3.); p.pixels.((2 * i) + 1) -. (a *. 3.) |]
          in
          let t = projection p in
          let covered = Nx.item [ 0 ] (covers t (pixels px)) in
          cover "covered" covered;
          if covered then begin
            let back = Transform.(apply (inverse t) (apply t (pixels px))) in
            let back = values back Unit.one in
            let scale = Array.fold_left (fun m x -> Float.max m (Float.abs x)) 1. px in
            less float_exact ~than:(1e-12 *. scale) (max_abs back px)
          end);
      cases "do not cover what WCSLIB leaves out" ~id:name Reference.projections
        (fun p ->
          let t = projection p in
          if Array.length p.outside > 0 then
            equal bool true
              (all_equal false (covers t (pixels p.outside)));
          if Array.length p.sky_outside > 0 then
            equal bool true
              (all_equal false
                 (covers (Transform.inverse t)
                    (lonlat_deg p.sky_outside))));
    ]

(* Distortions *)

let distorted (d : Reference.distorted) =
  let square a =
    let n = int_of_float (Float.sqrt (float_of_int (Array.length a))) in
    tensor [| n; n |] a
  in
  let middle =
    match d.kind with
    | "SIP" ->
        let seed =
          match (d.ap, d.bp) with
          | Some ap, Some bp -> Some (square ap, square bp)
          | _ -> None
        in
        Transform.(
          sip ?seed (square d.a, square d.b)
          >> linear (deg (tensor [| 2; 2 |] d.cd)))
    | _ ->
        Transform.(
          linear (deg (tensor [| 2; 2 |] d.cd)) >> tpv (tensor [| 2; 40 |] d.pv))
  in
  Transform.(
    axes [| 1; 0 |] ~origin:1
    >> shift (one (tensor [| 2 |] d.crpix))
    >> middle
    >> celestial Tan Frame.icrs ~pv:no_pv
         ~native:(deg (tensor [| 2 |] [| 0.; 90. |]))
         ~crval:(deg (tensor [| 2 |] d.crval))
         ~lonpole:(deg (scalar 180.))
         ~latpole:(deg (scalar 90.)))

let distortions =
  let name (d : Reference.distorted) = d.name in
  group "Distortions"
    [
      cases "map pixels as astropy does" ~id:name Reference.distorted (fun d ->
          let world = Transform.apply (distorted d) (pixels d.pixels) in
          less float_exact ~than:2e-13
            (Array.fold_left max 0. (separation world (lonlat_deg d.world))));
      cases "map directions as astropy does" ~id:name Reference.distorted
        (fun d ->
          let t = Transform.inverse (distorted d) in
          let back = Transform.apply t (lonlat_deg d.sky) in
          (* A unit in the last place of a longitude in degrees is 2e-9 of
             these 0.05″ pixels. *)
          less float_exact ~than:1e-8
            (max_abs (values back Unit.one) d.sky_pixels));
      cases "cover the image both ways" ~id:name Reference.distorted (fun d ->
          let t = distorted d in
          equal bool true (all_equal true (covers t (pixels d.pixels)));
          equal bool true
            (all_equal true
               (covers (Transform.inverse t) (lonlat_deg d.sky))));
      prop "an inverted distortion round-trips its pixels"
        Gen.(
          pair
            (int_range 0 (List.length Reference.distorted - 1))
            (pair (float_range (-100.) 2150.) (float_range (-100.) 2150.)))
        (fun (k, (r, c)) ->
          let t = distorted (List.nth Reference.distorted k) in
          let back = Transform.(apply (inverse t) (apply t (pixels [| r; c |]))) in
          less float_exact ~than:1e-9 (max_abs (values back Unit.one) [| r; c |]));
      cases "the inverse SIP differentiates in the direction" ~id:name
        (List.filter
           (fun (d : Reference.distorted) -> d.kind = "SIP")
           Reference.distorted)
        (fun d ->
          let t = Transform.inverse (distorted d) in
          let column lon =
            let s =
              Direction.lonlat Frame.icrs ~lon:(Quantity.v Unit.degree lon)
                ~lat:(Quantity.v Unit.degree (scalar 2.205))
            in
            Nx.slice [ Nx.I 1 ] (Quantity.value Unit.one (Transform.apply t s))
          in
          let g = Nx.item [] (Rune.grad' column (scalar 150.1004)) in
          let fd =
            central (fun x -> Nx.item [] (column (scalar x))) 150.1004 1e-7
          in
          equal (float (1e-5 *. Float.abs fd)) fd g);
      test "a fold is outside the domain" (fun () ->
          let a = tensor [| 3; 3 |] [| 0.; 0.; 0.; 0.; 0.; 0.; -0.01; 0.; 0. |] in
          let b = Nx.zeros f64 [| 3; 3 |] in
          let t = Transform.sip (a, b) in
          (* [x = u − 0.01 u²] folds at u = 50. *)
          let p = one (tensor [| 2; 2 |] [| 10.; 0.; 80.; 0. |]) in
          equal (array bool) [| true; false |]
            (Nx.to_array (covers t p));
          raises_match
            (Exn.invalid_arg ~sub:"point 1 is where the SIP distortion folds")
            (fun () -> Transform.apply t p));
    ]

(* Rotations *)

let rotations =
  group "Rotations"
    [
      test "a rotation stage rotates as Direction.rotate does" (fun () ->
          let d = lonlat_deg [| 10.; 20.; 266.4; -29.; 0.; 89.9 |] in
          let t = Transform.rotation Frame.icrs Frame.galactic in
          equal (array float_exact)
            (Nx.to_array (Direction.xyz (Direction.rotate Frame.galactic d)))
            (Nx.to_array (Direction.xyz (Transform.apply t d))));
      test "its inverse swaps the frames" (fun () ->
          let d = lonlat_deg [| 10.; 20.; 266.4; -29. |] in
          let t = Transform.rotation Frame.icrs Frame.galactic in
          let back = Transform.(apply (inverse t) (apply t d)) in
          less float_exact ~than:1e-15
            (Array.fold_left max 0. (separation d back));
          expect (Format.asprintf "%a" Transform.pp (Transform.inverse t))
          @@ __POS_OF__ {|rotation galactic icrs|});
    ]

(* Inverses *)

let random_points =
  Gen.(
    map
      (fun (x, y) -> [| x; y |])
      (pair (float_range (-3000.) 3000.) (float_range (-3000.) 3000.)))

let inverses =
  group "Inverses"
    [
      test "inverse (inverse t) has t's stages" (fun () ->
          let t = fits (List.hd Reference.wcs) in
          let s = Nx.Ptree.visits (Nx.Ptree.v Transform.walk) in
          let pp = Format.asprintf "%a" in
          equal string (pp Transform.pp t)
            (pp Transform.pp Transform.(inverse (inverse t)));
          equal int
            (List.length (s t))
            (List.length (s Transform.(inverse (inverse t)))));
      prop "a TAN chain round-trips its pixels" random_points (fun p ->
          let t = fits (List.hd Reference.wcs) in
          let back = Transform.(apply (inverse t) (apply t (pixels p))) in
          less float_exact ~than:1e-7 (max_abs (values back Unit.one) p));
      prop "an ARC chain round-trips its pixels" random_points (fun p ->
          let c = List.nth Reference.wcs 1 in
          let p = Array.map (fun x -> x /. 20.) p in
          let t = fits c in
          let back = Transform.(apply (inverse t) (apply t (pixels p))) in
          less float_exact ~than:1e-9 (max_abs (values back Unit.one) p));
      prop "a planar chain round-trips"
        Gen.(pair random_points (float_range 0.1 10.))
        (fun (p, s) ->
          let t =
            Transform.(
              axes [| 1; 0 |] ~origin:1
              >> shift (one (tensor [| 2 |] [| 3.5; -2. |]))
              >> linear (one (tensor [| 2; 2 |] [| 0.8; 0.1; -0.3; 1.2 |]))
              >> scale (deg (tensor [| 2 |] [| s; -1. /. s |])))
          in
          let back = Transform.(apply (inverse t) (apply t (pixels p))) in
          let scale =
            Array.fold_left (fun m x -> Float.max m (Float.abs x)) 1. p
          in
          less float_exact ~than:(1e-12 *. scale)
            (max_abs (values back Unit.one) p));
    ]

(* About *)

let directions =
  Gen.(
    map
      (fun (l, b) -> (l, b))
      (pair (float_range 0. 6.28) (float_range (-1.5707963) 1.5707963)))

let at (l, b) = lonlat_deg [| l *. 180. /. Float.pi; b *. 180. /. Float.pi |]

let about_law =
  group "about"
    [
      (* The bounds, from the rounding of each side, u = 2⁻⁵³ and r the offset's
         length. [about a] rotates [b'] into [a]'s native frame by a matrix
         whose entries are products of faithfully rounded sines and cosines of
         a's longitude and latitude, each read from [a]'s vector by [atan2]:
         the reference point is off by at most 7u, and each entry by at most
         9u, so each native component carries at most 7u + 9√3 u + 3u ≤ 26u
         of absolute error. The offset is that native vector's (u₁, u₂), of
         length r: its norm moves by at most 26√2 u ≤ 37u and its bearing by
         at most 37u / r. [separation] and [position_angle] work on [b' − a],
         exact where it cancels, and are within 4u·r and 4u; the final
         [hypot] and [atan2] add u each. The separation, from 1e-9 to 2, is
         drawn half the time by its exponent, so that a sixth of the cases
         lie closer than 1e-6. *)
      prop "the norm is the separation and the bearing the position angle"
        Gen.(
          pair directions
            (pair (float_range (-1.) 1.)
               (frequency
                  [
                    (1, float_range 1e-9 2.);
                    ( 1,
                      map (Float.pow 10.)
                        (float_range (-9.) (Float.log10 2.)) );
                  ])))
        (fun ((l, b), (pa, r)) ->
          let u = Float.epsilon /. 2. in
          let a = at (l, b) in
          let b' =
            (* [b] at separation [r] and bearing [pa] from [a]. *)
            Transform.(apply (inverse (about a)))
              (Quantity.v Unit.radian
                 (tensor [| 1; 2 |] [| r *. Float.sin pa; r *. Float.cos pa |]))
          in
          cover "close" (r < 1e-6);
          cover "far" (r > 1.);
          let x = values (Transform.apply (Transform.about a) b') Unit.radian in
          let sep = (separation a b').(0)
          and bearing = (position_angle a b').(0) in
          less ~msg:"norm" float_exact
            ~than:((37. +. (4. *. r) +. 1.) *. u)
            (Float.abs (Float.hypot x.(0) x.(1) -. sep));
          let d = Float.atan2 x.(0) x.(1) -. bearing in
          let d =
            if d > Float.pi then d -. (2. *. Float.pi)
            else if d < -.Float.pi then d +. (2. *. Float.pi)
            else d
          in
          less ~msg:"bearing" float_exact
            ~than:(((37. /. r) +. 4. +. 1.) *. u)
            (Float.abs d));
      test "at the poles" (fun () ->
          List.iter
            (fun b ->
              let a = at (0.3, b) and c = at (1.1, b *. 0.999) in
              let x =
                values (Transform.apply (Transform.about a) c) Unit.radian
              in
              less float_exact ~than:1e-14
                (Float.abs (Float.hypot x.(0) x.(1) -. (separation a c).(0))))
            [ Float.pi /. 2.; -.Float.pi /. 2. ]);
      test "x is east and y north" (fun () ->
          let a = at (1., 0.2) in
          let east = at (1.001, 0.2) and north = at (1., 0.201) in
          let x =
            values (Transform.apply (Transform.about a) east) Unit.radian
          in
          let y =
            values (Transform.apply (Transform.about a) north) Unit.radian
          in
          greater float_exact ~than:0. x.(0);
          less float_exact ~than:1e-6 (Float.abs x.(1));
          greater float_exact ~than:0. y.(1);
          less float_exact ~than:1e-12 (Float.abs y.(0)));
      test "the centre maps to the origin" (fun () ->
          let a = at (2., -0.4) in
          equal
            (array (float 1e-16))
            [| 0.; 0. |]
            (values (Transform.apply (Transform.about a) a) Unit.radian));
    ]

(* Domains *)

let tan_about c = Transform.inverse (Transform.gnomonic c)

let domains =
  group "Domains"
    [
      test "TAN's projection raises beyond 90 degrees, naming the point"
        (fun () ->
          let a = at (1.9344, -1.282) in
          let pts = lonlat_deg [| 110.; -73.; 10.; 50. |] in
          raises_match
            (Exn.invalid_arg ~sub:"Transform.apply: point 1 is")
            (fun () -> Transform.apply (Transform.gnomonic a) pts));
      test "covers masks TAN's projection" (fun () ->
          let a = at (0., 0.) in
          let pts = lonlat_deg [| 10.; 0.; 95.; 0.; 180.; 0.; -89.; 0. |] in
          equal (array bool)
            [| true; false; false; true |]
            (Nx.to_array (covers (Transform.gnomonic a) pts)));
      test "covers is false at NaN, and apply maps NaN to NaN" (fun () ->
          let p =
            Quantity.v Unit.radian
              (tensor [| 2; 2 |] [| 0.1; Float.nan; 0.; 0. |])
          in
          let t = tan_about (at (0.5, 0.5)) in
          equal (array bool) [| false; true |]
            (Nx.to_array (covers t p));
          let d = Direction.xyz (Transform.apply t p) in
          equal float_exact Float.nan (Nx.item [ 0; 0 ] d));
      test "ARC's deprojection raises beyond 180 degrees" (fun () ->
          let t = Transform.inverse (Transform.about (at (0., 0.))) in
          let p =
            Quantity.v Unit.degree (tensor [| 2; 2 |] [| 10.; 0.; 150.; 150. |])
          in
          equal (array bool) [| true; false |]
            (Nx.to_array (covers t p));
          raises
            (Invalid_argument
               "Transform.apply: point 1 is 212.1320343559643 deg from the ARC \
                plane's origin, outside the projection's domain; \
                Transform.covers gives the mask") (fun () ->
              Transform.apply t p));
      test "a transform with no stage covers everything" (fun () ->
          equal bool true
            (Option.is_none
               (Transform.covers Transform.id (pixels [| 1.; 2. |]))));
    ]

(* Constructors *)

let constructors =
  group "Constructors"
    [
      test "axes raises on a non-permutation" (fun () ->
          raises
            (Invalid_argument "Transform.axes: [0; 0] is not a permutation")
            (fun () -> Transform.axes [| 0; 0 |] ~origin:0));
      test "axes permutes and adds the origin" (fun () ->
          equal (array float_exact) [| 3.; 2. |]
            (values
               Transform.(
                 apply (axes [| 1; 0 |] ~origin:1) (pixels [| 1.; 2. |]))
               Unit.one));
      test "a misordered list raises where a stage reads the wrong unit"
        (fun () ->
          let cd = deg (tensor [| 2; 2 |] [| 1.; 0.; 0.; 1. |]) in
          raises_match (Exn.invalid_arg ~sub:"Quantity.value") (fun () ->
              Transform.(apply (linear cd >> linear cd) (pixels [| 1.; 2. |]))));
      test "celestial refuses pv of the wrong size" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"TAN takes 0 parameters")
            (fun () ->
              Transform.celestial Transform.Tan Frame.icrs
                ~pv:(Nx.zeros f64 [| 3 |])
                ~native:(deg (tensor [| 2 |] [| 0.; 90. |]))
                ~crval:(deg (tensor [| 2 |] [| 0.; 0. |]))
                ~lonpole:(deg (scalar 180.))
                ~latpole:(deg (scalar 90.))));
      test "LONPOLE 90 with CRVAL off the equator has no pole for θ₀ = 0"
        (fun () ->
          let t =
            Transform.celestial Transform.Car Frame.icrs ~pv:no_pv
              ~native:(deg (tensor [| 2 |] [| 0.; 0. |]))
              ~crval:(deg (tensor [| 2 |] [| 10.; 20. |]))
              ~lonpole:(deg (scalar 90.))
              ~latpole:(deg (scalar 90.))
          in
          let p = Quantity.v Unit.degree (tensor [| 2 |] [| 0.; 0. |]) in
          equal (array bool) [| false |]
            (Nx.to_array (Nx.reshape [| 1 |] (covers t p)));
          raises_match (Exn.invalid_arg ~sub:"place no celestial pole")
            (fun () -> Transform.apply t p));
      test "a LATPOLE as near both poles takes eq. (8)'s minus sign"
        (fun () ->
          (* θ₀ = 30° and δ₀ = 60° solve δ_p = 30° ± 30°, both 30° from
             LATPOLE; WCSLIB, through astropy, takes 0°. The native pole, the
             plane's (0°, 90°), is the celestial pole. *)
          let t =
            Transform.celestial Transform.Car Frame.icrs ~pv:no_pv
              ~native:(deg (tensor [| 2 |] [| 0.; 30. |]))
              ~crval:(deg (tensor [| 2 |] [| 0.; 60. |]))
              ~lonpole:(deg (scalar 0.))
              ~latpole:(deg (scalar 30.))
          in
          let p = Quantity.v Unit.degree (tensor [| 1; 2 |] [| 0.; 90. |]) in
          let off =
            separation (Transform.apply t p) (lonlat_deg [| 0.; 0. |])
          in
          less float_exact ~than:1e-12 (Array.fold_left max 0. off));
      test "parameters that define no projection raise when applied"
        (fun () ->
          let t =
            Transform.celestial Transform.Cea Frame.icrs
              ~pv:(tensor [| 1 |] [| 1.5 |])
              ~native:(deg (tensor [| 2 |] [| 0.; 0. |]))
              ~crval:(deg (tensor [| 2 |] [| 0.; 0. |]))
              ~lonpole:(deg (scalar 0.))
              ~latpole:(deg (scalar 90.))
          in
          raises
            (Invalid_argument
               "Transform.apply: the CEA stage's parameters (1.5) do not \
                define a projection: it needs 0 < λ ≤ 1")
            (fun () ->
              Transform.apply t
                (Quantity.v Unit.degree (tensor [| 2 |] [| 0.; 0. |]))));
    ]

(* Batches *)

let batches =
  group "Batches"
    [
      test "parameters and points broadcast" (fun () ->
          let centres = lonlat_deg [| 10.; 20.; 30.; -40.; 200.; 85. |] in
          let pts =
            Transform.apply
              (Transform.inverse (Transform.about centres))
              (Quantity.v Unit.arcsecond
                 (tensor [| 3; 2 |] [| 1.; 0.; 0.; 2.; -3.; 0. |]))
          in
          equal
            (array (float 1e-9))
            [| 1.; 2.; 3. |]
            (Array.map
               (fun r -> r *. 180. /. Float.pi *. 3600.)
               (separation centres pts)));
    ]

(* Gradients and compilation *)


let gradients =
  group "Gradients"
    [
      test "about's offsets differentiate in the centre" (fun () ->
          let b = at (1.2, 0.3) in
          let f lat =
            let a =
              Direction.lonlat Frame.icrs
                ~lon:(Quantity.v Unit.radian (scalar 1.2001))
                ~lat:(Quantity.v Unit.radian lat)
            in
            Nx.sum
              (Quantity.value Unit.radian
                 (Transform.apply (Transform.about a) b))
          in
          let g = Nx.item [] (Rune.grad' f (scalar 0.3002)) in
          let fd = central (fun x -> Nx.item [] (f (scalar x))) 0.3002 1e-6 in
          equal (float 1e-7) fd g);
      test "the derivative at the centre is finite" (fun () ->
          let f lat =
            let a =
              Direction.lonlat Frame.icrs
                ~lon:(Quantity.v Unit.radian (scalar 1.))
                ~lat:(Quantity.v Unit.radian (scalar 0.3))
            in
            let b =
              Direction.lonlat Frame.icrs
                ~lon:(Quantity.v Unit.radian (scalar 1.))
                ~lat:(Quantity.v Unit.radian lat)
            in
            Nx.sum
              (Quantity.value Unit.radian
                 (Transform.apply (Transform.about a) b))
          in
          equal (float 1e-12) 1. (Nx.item [] (Rune.grad' f (scalar 0.3))));
      test "ZPN's solved deprojection differentiates in the point and P3"
        (fun () ->
          let p =
            List.find
              (fun (p : Reference.projection) -> p.name = "ZPN cubic")
              Reference.projections
          in
          let lat_of pv x =
            let t =
              Transform.celestial Transform.Zpn Frame.icrs ~pv
                ~native:(deg (tensor [| 2 |] p.native))
                ~crval:(deg (tensor [| 2 |] p.crval))
                ~lonpole:(deg (scalar p.lonpole))
                ~latpole:(deg (scalar p.latpole))
            in
            Quantity.value Unit.degree
              (Direction.lat (Transform.apply t (Quantity.v Unit.degree x)))
          in
          let pv = tensor [| 30 |] p.pv in
          let x0 = tensor [| 2 |] [| 12.5; -20.25 |] in
          let gx = Rune.grad' (lat_of pv) x0 in
          let fd =
            central
              (fun h ->
                Nx.item [] (lat_of pv (tensor [| 2 |] [| 12.5; -20.25 +. h |])))
              0. 1e-5
          in
          equal (float 1e-8) fd (Nx.item [ 1 ] gx);
          let with_p3 c =
            Nx.item []
              (lat_of
                 (Nx.add pv
                    (Nx.mul_s (Nx.cast f64 (Nx.equal_s (Nx.cast f64 (Nx.arange Nx.int32 0 30 1)) 3.)) c))
                 x0)
          in
          let g3 =
            Rune.grad'
              (fun c ->
                lat_of
                  (Nx.add pv
                     (Nx.mul c (Nx.cast f64 (Nx.equal_s (Nx.cast f64 (Nx.arange Nx.int32 0 30 1)) 3.))))
                  x0)
              (scalar 0.)
          in
          equal (float 1e-6) (central with_p3 0. 1e-6) (Nx.item [] g3));
      test "the pole differentiates in CRVAL off the native pole" (fun () ->
          let lat_of b =
            let t =
              Transform.celestial Transform.Car Frame.icrs ~pv:no_pv
                ~native:(deg (tensor [| 2 |] [| 0.; 0. |]))
                ~crval:(deg (Nx.stack [ scalar 120.; b ]))
                ~lonpole:(deg (scalar 0.))
                ~latpole:(deg (scalar 90.))
            in
            Quantity.value Unit.degree
              (Direction.lat
                 (Transform.apply t
                    (Quantity.v Unit.degree (tensor [| 2 |] [| 15.; 7. |]))))
          in
          let g = Nx.item [] (Rune.grad' lat_of (scalar 30.)) in
          let fd = central (fun b -> Nx.item [] (lat_of (scalar b))) 30. 1e-6 in
          equal (float 1e-7) fd g);
      test "compiled equals eager" (fun () ->
          Compiled.here ();
          let t = fits (List.hd Reference.wcs) in
          let f p = Direction.xyz (Transform.apply t (one p)) in
          let p = tensor [| 3; 2 |] [| 0.; 0.; 100.5; 7.25; 1000.; -30. |] in
          equal (array float_exact)
            (Nx.to_array (f p))
            (Nx.to_array (Rune.jit' f p)));
    ]

(* Structure *)

let structure =
  group "Structure"
    [
      test "a FITS chain's visits" (fun () ->
          let t = fits (List.hd Reference.wcs) in
          let visits = Nx.Ptree.visits (Nx.Ptree.v Transform.walk) t in
          expect
            (String.concat "\n"
               (List.map (Format.asprintf "%a" Nx.Ptree.pp_visit) visits))
          @@ __POS_OF__
               {|
            the root: int 4
            0: case "axes"
            0: case "forward"
            0.perm: int 2
            0.perm: int 1
            0.perm: int 0
            0.origin: int 1
            1: case "shift"
            1: case "forward"
            1.offset: case "1"
            1.offset: a leaf
            2: case "linear"
            2: case "forward"
            2.matrix: case "1/180 pi rad"
            2.matrix: a leaf
            3: case "celestial"
            3: case "forward"
            3: case "TAN"
            3.frame: case "icrs"
            3.stated: int 0
            3.pv: a leaf
            3.native: case "1/180 pi rad"
            3.native: a leaf
            3.crval: case "1/180 pi rad"
            3.crval: a leaf
            3.lonpole: case "1/180 pi rad"
            3.lonpole: a leaf
            3.latpole: case "1/180 pi rad"
            3.latpole: a leaf
            |});
      test "pp" (fun () ->
          expect
            (Format.asprintf "%a" Transform.pp (Transform.about (at (0., 0.))))
          @@ __POS_OF__
               {|
            inverse (celestial ARC icrs
                       ~crval:float64 [1; 2]
                              [[0, 0]] rad
                       ~lonpole:float64 [] 180 1/180 pi rad)
            |});
    ]

(* Products *)

(* [subset n bits] is the components below [n] whose bit is set. *)
let subset n bits =
  Array.of_list (List.filter (fun k -> bits land (1 lsl k) <> 0) (List.init n Fun.id))

let points n = one (tensor [| 3; n |] (Array.init (3 * n) (fun i -> (float_of_int i *. 1.25) -. 3.)))

let products =
  group "Products"
    [
      prop "split takes its components to each side and its inverse puts them back, bit for bit"
        Gen.(pair (int_range 2 5) (int_range 0 1023))
        (fun (n, seed) ->
          let first = subset n ((seed mod ((1 lsl n) - 2)) + 1) in
          let contiguous =
            first.(Array.length first - 1) - first.(0) = Array.length first - 1
          in
          cover "interleaved" (not contiguous);
          cover "one component on a side"
            (Array.length first = 1 || Array.length first = n - 1);
          let x = points n in
          let t = Transform.split first in
          let a, b = Transform.apply t x in
          let take ks =
            let ks = Nx.create Nx.int64 [| Array.length ks |] (Array.map Int64.of_int ks) in
            Nx.to_array (Nx.take ~axis:(-1) ks (Quantity.value Unit.one x))
          in
          equal (array float_exact) (take first) (values a Unit.one);
          equal (array float_exact) (take (others first n)) (values b Unit.one);
          equal (array float_exact) (values x Unit.one)
            (values (Transform.apply (Transform.inverse t) (a, b)) Unit.one));
      test "both maps each side through its own transform" (fun () ->
          let x = deg (Quantity.value Unit.one (points 3)) in
          let u = Transform.shift (deg (tensor [| 2 |] [| 1.; 2. |]))
          and v = Transform.shift (deg (tensor [| 1 |] [| 3. |])) in
          let t = Transform.(split [| 0; 2 |] >> both u v) in
          let a, b = Transform.apply t x in
          let a', b' = Transform.apply (Transform.split [| 0; 2 |]) x in
          equal (array float_exact)
            (values (Transform.apply u a') Unit.degree)
            (values a Unit.degree);
          equal (array float_exact)
            (values (Transform.apply v b') Unit.degree)
            (values b Unit.degree);
          equal (array float_exact) (values x Unit.degree)
            (values (Transform.apply (Transform.inverse t) (a, b)) Unit.degree));
      test "a split that leaves a side empty or lacks a component raises" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"Transform.split") (fun () -> Transform.split [||]);
          raises_match (Exn.invalid_arg ~sub:"Transform.split") (fun () -> Transform.split [| 1; 0 |]);
          raises_match (Exn.invalid_arg ~sub:"split [0; 1] takes points of at least 3 components, got 2")
            (fun () -> Transform.apply (Transform.split [| 0; 1 |]) (points 2));
          raises_match (Exn.invalid_arg ~sub:"split [3] takes points of at least 4 components, got 3")
            (fun () -> Transform.apply (Transform.split [| 3 |]) (points 3)));
      test "split and its inverse keep NaN and zero-size batches" (fun () ->
          let t = Transform.split [| 1 |] in
          let x = one (tensor [| 2; 3 |] [| 1.; Float.nan; 3.; 4.; 5.; Float.nan |]) in
          let a, b = Transform.apply t x in
          equal (array float_exact) [| Float.nan; 5. |] (values a Unit.one);
          equal (array float_exact) [| 1.; 3.; 4.; Float.nan |] (values b Unit.one);
          equal (array float_exact) (values x Unit.one)
            (values (Transform.apply (Transform.inverse t) (a, b)) Unit.one);
          equal (array bool) [| false; false |] (Nx.to_array (covers t x));
          let empty = one (tensor [| 0; 3 |] [||]) in
          let a, b = Transform.apply t empty in
          equal (array int) [| 0; 1 |] (Nx.shape (Quantity.value Unit.one a));
          equal (array int) [| 0; 2 |] (Nx.shape (Quantity.value Unit.one b));
          equal (array int) [| 0; 3 |]
            (Nx.shape
               (Quantity.value Unit.one (Transform.apply (Transform.inverse t) (a, b)))));
      test "a pair is covered where both sides are" (fun () ->
          let arc =
            Transform.(
              scale (deg (tensor [| 2 |] [| 1.; 1. |]))
              >> celestial Arc Frame.icrs ~pv:no_pv
                   ~native:(deg (tensor [| 2 |] [| 0.; 90. |]))
                   ~crval:(deg (tensor [| 2 |] [| 10.; 20. |]))
                   ~lonpole:(deg (scalar 180.)) ~latpole:(deg (scalar 90.)))
          in
          let t = Transform.(split [| 0; 1 |] >> both arc id) in
          let x =
            one (tensor [| 3; 3 |] [| 1.; 2.; 3.; 200.; 0.; 3.; Float.nan; 0.; 1. |])
          in
          equal (array bool) [| true; false; false |] (Nx.to_array (covers t x)));
    ]

let () =
  exit
    (run "Transform"
       [
         wcslib;
         products;
         projections;
         distortions;
         rotations;
         inverses;
         about_law;
         domains;
         constructors;
         batches;
         gradients;
         structure;
       ])
