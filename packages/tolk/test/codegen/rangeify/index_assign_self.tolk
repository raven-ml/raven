# tolk D73
0 Ops.CONST dtypes.weakint [] 32
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
2 Ops.CONST dtypes.weakint [] 8
3 Ops.CONST dtypes.weakint [] 4
4 Ops.STACK dtypes.weakint [2, 3]
5 Ops.RESHAPE dtypes.f32 [1, 4]
6 Ops.CONST dtypes.weakint [] 6
7 Ops.EXTERN dtypes.i32 [6] ParamArg(slot=2, dtype=dtypes.i32, device="CPU")
8 Ops.CONST dtypes.weakint [] 0
9 Ops.MAX dtypes.i32 [7, 8]
10 Ops.CONST dtypes.weakint [] -1
11 Ops.XOR dtypes.i32 [9, 10]
12 Ops.CONST dtypes.weakint [] 7
13 Ops.XOR dtypes.weakint [12, 10]
14 Ops.MAX dtypes.i32 [11, 13]
15 Ops.XOR dtypes.i32 [14, 10]
16 Ops.CAST dtypes.weakint [15] dtypes.weakint
17 Ops.PAD dtypes.weakint [16, 8, 2]
18 Ops.CONST dtypes.weakint [] 2
19 Ops.SHRINK dtypes.i32 [7, 8, 18]
20 Ops.MAX dtypes.i32 [19, 8]
21 Ops.XOR dtypes.i32 [20, 10]
22 Ops.MAX dtypes.i32 [21, 13]
23 Ops.XOR dtypes.i32 [22, 10]
24 Ops.CAST dtypes.weakint [23] dtypes.weakint
25 Ops.PAD dtypes.weakint [24, 6, 2]
26 Ops.ADD dtypes.weakint [17, 25]
27 Ops.INDEX dtypes.f32 [5, 26]
28 Ops.STORE dtypes.void [5, 27]
29 Ops.AFTER dtypes.f32 [1, 28]
30 Ops.SINK dtypes.void [29]

