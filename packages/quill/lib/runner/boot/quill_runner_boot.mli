(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Runner initialization from linked data.

    Linking this library calls {!Quill_runner.init} as it initializes, with the
    interfaces and the offered libraries of the C file
    {!Quill_runner.interfaces_c} generates, and no printers. A runner links that
    file as a foreign stub and lists this library first among its libraries, so
    that it initializes before every [LIB.top]. A program that does not link the
    file fails to link: its primitive [quill_runner_boot_data] is missing. The
    library has no values. *)
