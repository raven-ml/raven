# tolk D73
0 Ops.CONST dtypes.weakint [] 12
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.CONST dtypes.weakint [] 3
3 Ops.CONST dtypes.weakint [] 4
4 Ops.STACK dtypes.weakint [2, 3]
5 Ops.RESHAPE dtypes.f32 [1, 4]
6 Ops.CONST dtypes.weakint [] 32
7 Ops.EXTERN dtypes.f32 [6] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
8 Ops.CONST dtypes.weakint [] 8
9 Ops.STACK dtypes.weakint [8, 3]
10 Ops.RESHAPE dtypes.f32 [7, 9]
11 Ops.EXTERN dtypes.i32 [2] ParamArg(slot=2, dtype=dtypes.i32, device="CPU")
12 Ops.CONST dtypes.weakint [] 0
13 Ops.MAX dtypes.i32 [11, 12]
14 Ops.CONST dtypes.weakint [] -1
15 Ops.XOR dtypes.i32 [13, 14]
16 Ops.CONST dtypes.weakint [] 7
17 Ops.XOR dtypes.weakint [16, 14]
18 Ops.MAX dtypes.i32 [15, 17]
19 Ops.XOR dtypes.i32 [18, 14]
20 Ops.CAST dtypes.weakint [19] dtypes.weakint
21 Ops.INDEX dtypes.f32 [10, 20]
22 Ops.CONST dtypes.weakint [] 1
23 Ops.STACK dtypes.weakint [22, 12]
24 Ops.PERMUTE dtypes.f32 [21, 23]
25 Ops.REDUCE dtypes.f32 [24] (Ops.ADD, 1)
26 Ops.EXPAND dtypes.f32 [25, 3]
27 Ops.PERMUTE dtypes.f32 [26, 23]
28 Ops.MUL dtypes.f32 [27, 21]
29 Ops.STORE dtypes.void [5, 28]
30 Ops.AFTER dtypes.f32 [1, 29]
31 Ops.SINK dtypes.void [30]

