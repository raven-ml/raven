A figure answers as its summary, with no tag.

  $ ./toplevel.exe -noinit -no-version -noprompt <<'END'
  > #load "../../lib/top/hugin_top.cma";;
  > let fig = Hugin.line ~y:(Hugin.num (Nx.create Nx.float64 [| 3 |] [| 1.; 3.; 2. |])) ();;
  > END
  val fig : Hugin.t = Figure of line marks
  
