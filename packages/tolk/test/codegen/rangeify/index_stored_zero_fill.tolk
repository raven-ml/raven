# tolk D73
0 Ops.CONST dtypes.weakint [] 12
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.CONST dtypes.weakint [] 3
3 Ops.CONST dtypes.weakint [] 4
4 Ops.STACK dtypes.weakint [2, 3]
5 Ops.RESHAPE dtypes.f32 [1, 4]
6 Ops.CONST dtypes.weakint [] 15
7 Ops.EXTERN dtypes.i32 [6] ParamArg(slot=2, dtype=dtypes.i32, device="CPU")
8 Ops.CONST dtypes.weakint [] 5
9 Ops.STACK dtypes.weakint [2, 8]
10 Ops.RESHAPE dtypes.i32 [7, 9]
11 Ops.CONST dtypes.weakint [] 1
12 Ops.CONST dtypes.weakint [] 0
13 Ops.STACK dtypes.weakint [11, 12]
14 Ops.PERMUTE dtypes.i32 [10, 13]
15 Ops.REDUCE dtypes.i32 [14] (Ops.MAX, 1)
16 Ops.MAX dtypes.i32 [15, 12]
17 Ops.CONST dtypes.weakint [] -1
18 Ops.XOR dtypes.i32 [16, 17]
19 Ops.CONST dtypes.weakint [] 7
20 Ops.XOR dtypes.weakint [19, 17]
21 Ops.MAX dtypes.i32 [18, 20]
22 Ops.XOR dtypes.i32 [21, 17]
23 Ops.BITCAST dtypes.u32 [22] dtypes.u32
24 Ops.CONST dtypes.weakint [] 8
25 Ops.CMPLT dtypes.bool [23, 24]
26 Ops.EXPAND dtypes.bool [25, 3]
27 Ops.PERMUTE dtypes.bool [26, 13]
28 Ops.CONST dtypes.weakint [] 32
29 Ops.EXTERN dtypes.f32 [28] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
30 Ops.STACK dtypes.weakint [24, 3]
31 Ops.RESHAPE dtypes.f32 [29, 30]
32 Ops.CAST dtypes.weakint [22] dtypes.weakint
33 Ops.INDEX dtypes.f32 [31, 32]
34 Ops.CONST dtypes.weakfloat [] 0.0
35 Ops.WHERE dtypes.f32 [27, 33, 34]
36 Ops.STORE dtypes.void [5, 35]
37 Ops.AFTER dtypes.f32 [1, 36]
38 Ops.SINK dtypes.void [37]

