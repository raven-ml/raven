# tolk D60
0 Ops.CONST dtypes.weakint [] 8
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 2
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 0)
5 Ops.CONST dtypes.weakint [] 4
6 Ops.MUL dtypes.weakint [4, 5]
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 1)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.INDEX dtypes.f32 [2, 8]
10 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
11 Ops.INDEX dtypes.f32 [10, 8]
12 Ops.CONST dtypes.weakfloat [] 2.0
13 Ops.MUL dtypes.f32 [11, 12]
14 Ops.CONST dtypes.weakfloat [] 1.0
15 Ops.ADD dtypes.f32 [13, 14]
16 Ops.STORE dtypes.void [9, 15]
17 Ops.END dtypes.void [16, 4, 7]
18 Ops.SINK dtypes.void [17] KernelInfo()
19 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
20 Ops.CALL dtypes.void [18, 1, 19] CallInfo()
21 Ops.AFTER dtypes.f32 [1, 20]
22 Ops.SINK dtypes.void [21]

