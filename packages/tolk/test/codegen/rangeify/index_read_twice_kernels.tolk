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
10 Ops.CONST dtypes.weakint [] 32
11 Ops.PARAM dtypes.f32 [10] ParamArg(slot=1, dtype=dtypes.f32)
12 Ops.PARAM dtypes.i32 [3] ParamArg(slot=2, dtype=dtypes.i32)
13 Ops.INDEX dtypes.i32 [12, 4]
14 Ops.CONST dtypes.weakint [] 0
15 Ops.MAX dtypes.i32 [13, 14]
16 Ops.CONST dtypes.weakint [] -1
17 Ops.XOR dtypes.i32 [15, 16]
18 Ops.CONST dtypes.weakint [] -8
19 Ops.MAX dtypes.i32 [17, 18]
20 Ops.XOR dtypes.i32 [19, 16]
21 Ops.CAST dtypes.weakint [20] dtypes.weakint
22 Ops.MUL dtypes.weakint [21, 5]
23 Ops.ADD dtypes.weakint [22, 7]
24 Ops.INDEX dtypes.f32 [11, 23]
25 Ops.CONST dtypes.weakfloat [] 2.0
26 Ops.MUL dtypes.f32 [24, 25]
27 Ops.STORE dtypes.void [9, 26]
28 Ops.END dtypes.void [27, 4, 7]
29 Ops.SINK dtypes.void [28] KernelInfo()
30 Ops.EXTERN dtypes.f32 [10] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
31 Ops.EXTERN dtypes.i32 [3] ParamArg(slot=2, dtype=dtypes.i32, device="CPU")
32 Ops.CALL dtypes.void [29, 1, 30, 31] CallInfo()
33 Ops.AFTER dtypes.f32 [1, 32]
34 Ops.SINK dtypes.void [33]

