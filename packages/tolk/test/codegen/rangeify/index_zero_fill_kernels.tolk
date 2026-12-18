# tolk D73
0 Ops.CONST dtypes.weakint [] 12
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 3
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 0)
5 Ops.CONST dtypes.weakint [] 4
6 Ops.MUL dtypes.weakint [4, 5]
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 1)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.INDEX dtypes.f32 [2, 8]
10 Ops.PARAM dtypes.i32 [3] ParamArg(slot=1, dtype=dtypes.i32)
11 Ops.INDEX dtypes.i32 [10, 4]
12 Ops.CONST dtypes.weakint [] 0
13 Ops.CMPLT dtypes.bool [11, 12]
14 Ops.CONST dtypes.bool [] False
15 Ops.CMPEQ dtypes.bool [13, 14]
16 Ops.CONST dtypes.weakint [] 8
17 Ops.CMPLT dtypes.bool [11, 16]
18 Ops.AND dtypes.bool [15, 17]
19 Ops.CONST dtypes.weakint [] 32
20 Ops.PARAM dtypes.f32 [19] ParamArg(slot=2, dtype=dtypes.f32)
21 Ops.MAX dtypes.i32 [11, 12]
22 Ops.CONST dtypes.weakint [] -1
23 Ops.XOR dtypes.i32 [21, 22]
24 Ops.CONST dtypes.weakint [] -8
25 Ops.MAX dtypes.i32 [23, 24]
26 Ops.XOR dtypes.i32 [25, 22]
27 Ops.CAST dtypes.weakint [26] dtypes.weakint
28 Ops.MUL dtypes.weakint [27, 5]
29 Ops.ADD dtypes.weakint [28, 7]
30 Ops.INDEX dtypes.f32 [20, 29]
31 Ops.CONST dtypes.weakfloat [] 0.0
32 Ops.WHERE dtypes.f32 [18, 30, 31]
33 Ops.STORE dtypes.void [9, 32]
34 Ops.END dtypes.void [33, 4, 7]
35 Ops.SINK dtypes.void [34] KernelInfo()
36 Ops.EXTERN dtypes.i32 [3] ParamArg(slot=2, dtype=dtypes.i32, device="CPU")
37 Ops.EXTERN dtypes.f32 [19] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
38 Ops.CALL dtypes.void [35, 1, 36, 37] CallInfo()
39 Ops.AFTER dtypes.f32 [1, 38]
40 Ops.SINK dtypes.void [39]

