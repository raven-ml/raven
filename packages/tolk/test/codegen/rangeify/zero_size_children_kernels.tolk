# tolk D24 golden=a85412c3c49ab33410e184ae58c6ef70
0 Ops.CONST dtypes.weakint [] 1
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 0
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.CONST dtypes.weakint [] 2
6 Ops.PARAM dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32)
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 0)
8 Ops.INDEX dtypes.f32 [6, 7]
9 Ops.REDUCE dtypes.f32 [8, 7] (Ops.ADD, 0)
10 Ops.CONST dtypes.weakfloat [] 2.0
11 Ops.MUL dtypes.f32 [9, 10]
12 Ops.CONST dtypes.weakfloat [] 0.0
13 Ops.ADD dtypes.f32 [11, 12]
14 Ops.STORE dtypes.void [4, 13]
15 Ops.SINK dtypes.void [14] KernelInfo()
16 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
17 Ops.CALL dtypes.void [15, 1, 16] CallInfo()
18 Ops.AFTER dtypes.f32 [1, 17]
19 Ops.SINK dtypes.void [18]

