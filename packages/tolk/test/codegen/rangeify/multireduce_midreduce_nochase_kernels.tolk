# tolk D137 golden=4d3a4d8ce30ad90c909ae59f2b7f9ad2
0 Ops.CONST dtypes.weakint [] 16
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 1)
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.CONST dtypes.weakint [] 256
6 Ops.PARAM dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32)
7 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 0)
8 Ops.MUL dtypes.weakint [7, 0]
9 Ops.ADD dtypes.weakint [8, 3]
10 Ops.INDEX dtypes.f32 [6, 9]
11 Ops.REDUCE dtypes.f32 [10, 7] (Ops.ADD, 0)
12 Ops.REDUCE dtypes.f32 [10, 7] (Ops.MAX, 0)
13 Ops.ADD dtypes.f32 [11, 12]
14 Ops.MUL dtypes.weakint [3, 0]
15 Ops.ADD dtypes.weakint [14, 7]
16 Ops.INDEX dtypes.f32 [6, 15]
17 Ops.REDUCE dtypes.f32 [16, 7] (Ops.MAX, 0)
18 Ops.ADD dtypes.f32 [13, 17]
19 Ops.REDUCE dtypes.f32 [16, 7] (Ops.ADD, 0)
20 Ops.ADD dtypes.f32 [18, 19]
21 Ops.CONST dtypes.weakfloat [] 2.0
22 Ops.ADD dtypes.f32 [20, 21]
23 Ops.STORE dtypes.void [4, 22]
24 Ops.END dtypes.void [23, 3]
25 Ops.SINK dtypes.void [24] KernelInfo()
26 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
27 Ops.CALL dtypes.void [25, 1, 26] CallInfo()
28 Ops.AFTER dtypes.f32 [1, 27]
29 Ops.SINK dtypes.void [28]

