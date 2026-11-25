(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* FIPS 180-4, section 6.2, on 32-bit words held in [int]s and masked after each
   addition. Section 4.2.2's constants are the first 32 bits of the fractional
   parts of the cube roots of the first 64 primes, and section 5.3.3's initial
   hash those of the square roots of the first 8. *)

let k =
  [|
    0x428a2f98;
    0x71374491;
    0xb5c0fbcf;
    0xe9b5dba5;
    0x3956c25b;
    0x59f111f1;
    0x923f82a4;
    0xab1c5ed5;
    0xd807aa98;
    0x12835b01;
    0x243185be;
    0x550c7dc3;
    0x72be5d74;
    0x80deb1fe;
    0x9bdc06a7;
    0xc19bf174;
    0xe49b69c1;
    0xefbe4786;
    0x0fc19dc6;
    0x240ca1cc;
    0x2de92c6f;
    0x4a7484aa;
    0x5cb0a9dc;
    0x76f988da;
    0x983e5152;
    0xa831c66d;
    0xb00327c8;
    0xbf597fc7;
    0xc6e00bf3;
    0xd5a79147;
    0x06ca6351;
    0x14292967;
    0x27b70a85;
    0x2e1b2138;
    0x4d2c6dfc;
    0x53380d13;
    0x650a7354;
    0x766a0abb;
    0x81c2c92e;
    0x92722c85;
    0xa2bfe8a1;
    0xa81a664b;
    0xc24b8b70;
    0xc76c51a3;
    0xd192e819;
    0xd6990624;
    0xf40e3585;
    0x106aa070;
    0x19a4c116;
    0x1e376c08;
    0x2748774c;
    0x34b0bcb5;
    0x391c0cb3;
    0x4ed8aa4a;
    0x5b9cca4f;
    0x682e6ff3;
    0x748f82ee;
    0x78a5636f;
    0x84c87814;
    0x8cc70208;
    0x90befffa;
    0xa4506ceb;
    0xbef9a3f7;
    0xc67178f2;
  |]

let initial =
  [|
    0x6a09e667;
    0xbb67ae85;
    0x3c6ef372;
    0xa54ff53a;
    0x510e527f;
    0x9b05688c;
    0x1f83d9ab;
    0x5be0cd19;
  |]

let mask = 0xffffffff
let rotr x n = (x lsr n) lor (x lsl (32 - n)) land mask

(* [pad s] is [s], a 1 bit, zeros, and the length of [s] in bits as 64 bits,
   whose length is a multiple of 64 bytes (section 5.1.1). *)
let pad s =
  let n = String.length s in
  let total = (n + 9 + 63) / 64 * 64 in
  let b = Bytes.make total '\x00' in
  Bytes.blit_string s 0 b 0 n;
  Bytes.set b n '\x80';
  Bytes.set_int64_be b (total - 8) (Int64.mul (Int64.of_int n) 8L);
  b

let string s =
  let m = pad s in
  let h = Array.copy initial in
  let w = Array.make 64 0 in
  for block = 0 to (Bytes.length m / 64) - 1 do
    for t = 0 to 15 do
      w.(t) <-
        Int32.to_int (Bytes.get_int32_be m ((block * 64) + (4 * t))) land mask
    done;
    for t = 16 to 63 do
      let x = w.(t - 15) and y = w.(t - 2) in
      let s0 = rotr x 7 lxor rotr x 18 lxor (x lsr 3) in
      let s1 = rotr y 17 lxor rotr y 19 lxor (y lsr 10) in
      w.(t) <- (w.(t - 16) + s0 + w.(t - 7) + s1) land mask
    done;
    let a = ref h.(0) and b = ref h.(1) and c = ref h.(2) and d = ref h.(3) in
    let e = ref h.(4) and f = ref h.(5) and g = ref h.(6) and hh = ref h.(7) in
    for t = 0 to 63 do
      let s1 = rotr !e 6 lxor rotr !e 11 lxor rotr !e 25 in
      let ch = !e land !f lxor (lnot !e land mask land !g) in
      let t1 = (!hh + s1 + ch + k.(t) + w.(t)) land mask in
      let s0 = rotr !a 2 lxor rotr !a 13 lxor rotr !a 22 in
      let maj = !a land !b lxor (!a land !c) lxor (!b land !c) in
      let t2 = (s0 + maj) land mask in
      hh := !g;
      g := !f;
      f := !e;
      e := (!d + t1) land mask;
      d := !c;
      c := !b;
      b := !a;
      a := (t1 + t2) land mask
    done;
    let add i v = h.(i) <- (h.(i) + v) land mask in
    add 0 !a;
    add 1 !b;
    add 2 !c;
    add 3 !d;
    add 4 !e;
    add 5 !f;
    add 6 !g;
    add 7 !hh
  done;
  let out = Bytes.create 32 in
  Array.iteri (fun i v -> Bytes.set_int32_be out (4 * i) (Int32.of_int v)) h;
  Bytes.unsafe_to_string out
