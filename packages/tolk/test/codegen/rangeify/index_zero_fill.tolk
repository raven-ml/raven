# tolk D73
0 Ops.CONST dtypes.weakint [] 12
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.CONST dtypes.weakint [] 3
3 Ops.CONST dtypes.weakint [] 4
4 Ops.STACK dtypes.weakint [2, 3]
5 Ops.RESHAPE dtypes.f32 [1, 4]
6 Ops.EXTERN dtypes.i32 [2] ParamArg(slot=2, dtype=dtypes.i32, device="CPU")
7 Ops.CONST dtypes.weakint [] 0
8 Ops.CMPLT dtypes.bool [6, 7]
9 Ops.CONST dtypes.bool [] False
10 Ops.CMPEQ dtypes.bool [8, 9]
11 Ops.CONST dtypes.weakint [] 8
12 Ops.CMPLT dtypes.bool [6, 11]
13 Ops.AND dtypes.bool [10, 12]
14 Ops.EXPAND dtypes.bool [13, 3]
15 Ops.CONST dtypes.weakint [] 1
16 Ops.STACK dtypes.weakint [15, 7]
17 Ops.PERMUTE dtypes.bool [14, 16]
18 Ops.CONST dtypes.weakint [] 32
19 Ops.EXTERN dtypes.f32 [18] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
20 Ops.STACK dtypes.weakint [11, 3]
21 Ops.RESHAPE dtypes.f32 [19, 20]
22 Ops.MAX dtypes.i32 [6, 7]
23 Ops.CONST dtypes.weakint [] -1
24 Ops.XOR dtypes.i32 [22, 23]
25 Ops.CONST dtypes.weakint [] 7
26 Ops.XOR dtypes.weakint [25, 23]
27 Ops.MAX dtypes.i32 [24, 26]
28 Ops.XOR dtypes.i32 [27, 23]
29 Ops.CAST dtypes.weakint [28] dtypes.weakint
30 Ops.INDEX dtypes.f32 [21, 29]
31 Ops.CONST dtypes.weakfloat [] 0.0
32 Ops.WHERE dtypes.f32 [17, 30, 31]
33 Ops.STORE dtypes.void [5, 32]
34 Ops.AFTER dtypes.f32 [1, 33]
35 Ops.SINK dtypes.void [34]

