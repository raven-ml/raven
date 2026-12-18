# tolk D73
0 Ops.CONST dtypes.weakint [] 4
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.CONST dtypes.weakint [] 32
3 Ops.EXTERN dtypes.f32 [2] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
4 Ops.CONST dtypes.weakint [] 8
5 Ops.STACK dtypes.weakint [4, 0]
6 Ops.RESHAPE dtypes.f32 [3, 5]
7 Ops.CONST dtypes.weakint [] 3
8 Ops.EXTERN dtypes.i32 [7] ParamArg(slot=2, dtype=dtypes.i32, device="CPU")
9 Ops.CONST dtypes.weakint [] 0
10 Ops.MAX dtypes.i32 [8, 9]
11 Ops.CONST dtypes.weakint [] -1
12 Ops.XOR dtypes.i32 [10, 11]
13 Ops.CONST dtypes.weakint [] 7
14 Ops.XOR dtypes.weakint [13, 11]
15 Ops.MAX dtypes.i32 [12, 14]
16 Ops.XOR dtypes.i32 [15, 11]
17 Ops.CAST dtypes.weakint [16] dtypes.weakint
18 Ops.INDEX dtypes.f32 [6, 17]
19 Ops.CONST dtypes.weakint [] 12
20 Ops.EXTERN dtypes.f32 [19] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
21 Ops.STACK dtypes.weakint [7, 0]
22 Ops.RESHAPE dtypes.f32 [20, 21]
23 Ops.MUL dtypes.f32 [18, 22]
24 Ops.REDUCE dtypes.f32 [23] (Ops.ADD, 1)
25 Ops.STORE dtypes.void [1, 24]
26 Ops.AFTER dtypes.f32 [1, 25]
27 Ops.SINK dtypes.void [26]

