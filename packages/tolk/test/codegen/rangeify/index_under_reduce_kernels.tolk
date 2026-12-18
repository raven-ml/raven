# tolk D73
0 Ops.CONST dtypes.weakint [] 4
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 1)
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.CONST dtypes.weakint [] 32
6 Ops.PARAM dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32)
7 Ops.CONST dtypes.weakint [] 3
8 Ops.PARAM dtypes.i32 [7] ParamArg(slot=2, dtype=dtypes.i32)
9 Ops.RANGE dtypes.weakint [7] (AxisType.WEAK, 0)
10 Ops.INDEX dtypes.i32 [8, 9]
11 Ops.CONST dtypes.weakint [] 0
12 Ops.MAX dtypes.i32 [10, 11]
13 Ops.CONST dtypes.weakint [] -1
14 Ops.XOR dtypes.i32 [12, 13]
15 Ops.CONST dtypes.weakint [] -8
16 Ops.MAX dtypes.i32 [14, 15]
17 Ops.XOR dtypes.i32 [16, 13]
18 Ops.CAST dtypes.weakint [17] dtypes.weakint
19 Ops.MUL dtypes.weakint [18, 0]
20 Ops.ADD dtypes.weakint [19, 3]
21 Ops.INDEX dtypes.f32 [6, 20]
22 Ops.CONST dtypes.weakint [] 12
23 Ops.PARAM dtypes.f32 [22] ParamArg(slot=3, dtype=dtypes.f32)
24 Ops.MUL dtypes.weakint [9, 0]
25 Ops.ADD dtypes.weakint [24, 3]
26 Ops.INDEX dtypes.f32 [23, 25]
27 Ops.MUL dtypes.f32 [21, 26]
28 Ops.REDUCE dtypes.f32 [27, 9] (Ops.ADD, 0)
29 Ops.STORE dtypes.void [4, 28]
30 Ops.END dtypes.void [29, 3]
31 Ops.SINK dtypes.void [30] KernelInfo()
32 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
33 Ops.EXTERN dtypes.i32 [7] ParamArg(slot=2, dtype=dtypes.i32, device="CPU")
34 Ops.EXTERN dtypes.f32 [22] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
35 Ops.CALL dtypes.void [31, 1, 32, 33, 34] CallInfo()
36 Ops.AFTER dtypes.f32 [1, 35]
37 Ops.SINK dtypes.void [36]

