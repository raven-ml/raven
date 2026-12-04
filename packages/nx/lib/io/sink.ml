(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Bigarray

type t = Lz.bigbytes -> unit

let string s x =
  let n = String.length x in
  if n > 0 then begin
    let b = Array1.create int8_unsigned c_layout n in
    for i = 0 to n - 1 do
      Array1.unsafe_set b i (Char.code (String.unsafe_get x i))
    done;
    s b
  end
