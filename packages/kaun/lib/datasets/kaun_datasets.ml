(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let tensors ~normalize ~channels_last (train, test) =
  let split (images, labels) =
    let x = Nx.of_bigarray images |> Nx.cast Nx.float32 in
    let x = if normalize then Nx.div_s x 255.0 else x in
    let y =
      Nx.of_bigarray (Bigarray.genarray_of_array1 labels) |> Nx.cast Nx.int64
    in
    (channels_last x, y)
  in
  let train_x, train_y = split train in
  let test_x, test_y = split test in
  (train_x, train_y, test_x, test_y)

let mnist ?(fashion = false) ?(normalize = true) () =
  Mnist.load ~fashion_mnist:fashion
  |> tensors ~normalize ~channels_last:(Nx.unsqueeze ~axes:[ -1 ])

let cifar10 ?(normalize = true) () =
  Cifar10.load ()
  |> tensors ~normalize ~channels_last:(Nx.transpose ~axes:[ 0; 2; 3; 1 ])

let read_tar_gz = Dataset_utils.read_tar_gz
