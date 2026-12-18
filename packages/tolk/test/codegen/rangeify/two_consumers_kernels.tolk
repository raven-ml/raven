# tolk D137 golden=358f982c65a7073a6c1e91f5645805c9
0 Ops.CONST dtypes.weakint [] 4
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 1)
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.CONST dtypes.weakint [] 16
6 Ops.PARAM dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32)
7 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 0)
8 Ops.MUL dtypes.weakint [7, 0]
9 Ops.ADD dtypes.weakint [8, 3]
10 Ops.INDEX dtypes.f32 [6, 9]
11 Ops.CONST dtypes.weakfloat [] 1.4426950408889634
12 Ops.MUL dtypes.f32 [10, 11]
13 Ops.EXP2 dtypes.f32 [12]
14 Ops.REDUCE dtypes.f32 [13, 7] (Ops.ADD, 0)
15 Ops.MUL dtypes.weakint [3, 0]
16 Ops.ADD dtypes.weakint [15, 7]
17 Ops.INDEX dtypes.f32 [6, 16]
18 Ops.MUL dtypes.f32 [17, 11]
19 Ops.EXP2 dtypes.f32 [18]
20 Ops.REDUCE dtypes.f32 [19, 7] (Ops.ADD, 0)
21 Ops.ADD dtypes.f32 [14, 20]
22 Ops.STORE dtypes.void [4, 21]
23 Ops.END dtypes.void [22, 3]
24 Ops.SINK dtypes.void [23] KernelInfo()
25 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
26 Ops.CALL dtypes.void [24, 1, 25] CallInfo()
27 Ops.AFTER dtypes.f32 [1, 26]
28 Ops.SINK dtypes.void [27]

