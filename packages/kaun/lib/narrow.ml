(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type 'd at = { f : 'c. (float, 'c) Nx.dtype -> (float, 'c, 'd) Nx.t }

let wide dt { f } =
  if Nx.Dtype.bits dt < 32 then Nx.cast dt (f Nx.float32) else f dt
