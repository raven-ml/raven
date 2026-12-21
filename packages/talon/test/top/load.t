A table answers as Talon.pp formats it, and a query as Talon.Query.pp does.

  $ ./toplevel.exe -noinit -no-version -noprompt <<'END'
  > #load "../../lib/top/talon_top.cma";;
  > let t = Talon.v [ ("n", Talon.Column.v Talon.Type.int64 [| 1; 2 |]) ];;
  > let q = Talon.Query.of_table t;;
  > END
  val t : Talon.t = table 2 rows × 1 column
                     n
                     int64
                         1
                         2
  val q : Talon.Query.t = query → n int64
                          table (1 column, 2 rows)
  
