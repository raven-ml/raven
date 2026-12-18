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
9 Ops.STACK dtypes.weakint [3, 8]
10 Ops.RESHAPE dtypes.f32 [7, 9]
11 Ops.CONST dtypes.weakint [] 1
12 Ops.CONST dtypes.weakint [] 0
13 Ops.STACK dtypes.weakint [11, 12]
14 Ops.PERMUTE dtypes.f32 [10, 13]
15 Ops.EXTERN dtypes.i32 [2] ParamArg(slot=2, dtype=dtypes.i32, device="CPU")
16 Ops.MAX dtypes.i32 [15, 12]
17 Ops.CONST dtypes.weakint [] -1
18 Ops.XOR dtypes.i32 [16, 17]
19 Ops.CONST dtypes.weakint [] 7
20 Ops.XOR dtypes.weakint [19, 17]
21 Ops.MAX dtypes.i32 [18, 20]
22 Ops.XOR dtypes.i32 [21, 17]
23 Ops.CAST dtypes.weakint [22] dtypes.weakint
24 Ops.INDEX dtypes.f32 [14, 23]
25 Ops.STORE dtypes.void [5, 24]
26 Ops.AFTER dtypes.f32 [1, 25]
27 Ops.SINK dtypes.void [26]

