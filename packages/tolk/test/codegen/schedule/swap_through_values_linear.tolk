# tolk D160
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 0)
3 Ops.INDEX dtypes.f32 [1, 2]
4 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
5 Ops.INDEX dtypes.f32 [4, 2]
6 Ops.STORE dtypes.void [3, 5]
7 Ops.END dtypes.void [6, 2]
8 Ops.SINK dtypes.void [7] KernelInfo()
9 Ops.CONST dtypes.weakint [] 256
10 Ops.ALLOC dtypes.i8 [9] ParamArg(slot=219, dtype=dtypes.i8, device="CPU")
11 Ops.CONST dtypes.weakint [] 0
12 Ops.CONST dtypes.weakint [] 16
13 Ops.SHRINK dtypes.i8 [10, 11, 12]
14 Ops.BITCAST dtypes.f32 [13] dtypes.f32
15 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
16 Ops.CALL dtypes.void [8, 14, 15] CallInfo()
17 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
18 Ops.CALL dtypes.void [8, 15, 17] CallInfo()
19 Ops.CALL dtypes.void [8, 17, 14] CallInfo()
20 Ops.LINEAR dtypes.void [16, 18, 19]

