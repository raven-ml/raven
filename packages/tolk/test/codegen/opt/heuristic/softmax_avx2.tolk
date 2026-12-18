# tolk D141 golden=375282d2b902987e8c641e8e3fbb842c
0 Ops.CONST dtypes.weakint [] 8192
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 32
3 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 0)
4 Ops.CONST dtypes.weakint [] 256
5 Ops.MUL dtypes.weakint [3, 4]
6 Ops.CONST dtypes.weakint [] 16
7 Ops.RANGE dtypes.weakint [6] (AxisType.WEAK, 1)
8 Ops.MUL dtypes.weakint [7, 6]
9 Ops.RANGE dtypes.weakint [6] (AxisType.UPCAST, 2)
10 Ops.ADD dtypes.weakint [8, 9]
11 Ops.ADD dtypes.weakint [5, 10]
12 Ops.INDEX dtypes.f32 [1, 11]
13 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
14 Ops.INDEX dtypes.f32 [13, 11]
15 Ops.PARAM dtypes.f32 [2] ParamArg(slot=2, dtype=dtypes.f32)
16 Ops.INDEX dtypes.f32 [15, 3]
17 Ops.ADD dtypes.f32 [14, 16]
18 Ops.CONST dtypes.weakfloat [] 1.4426950408889634
19 Ops.MUL dtypes.f32 [17, 18]
20 Ops.EXP2 dtypes.f32 [19]
21 Ops.PARAM dtypes.f32 [2] ParamArg(slot=3, dtype=dtypes.f32)
22 Ops.INDEX dtypes.f32 [21, 3]
23 Ops.MUL dtypes.f32 [20, 22]
24 Ops.STORE dtypes.void [12, 23]
25 Ops.END dtypes.void [24, 3, 7, 9]
26 Ops.SINK dtypes.void [25] KernelInfo(name="E_32_16_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.UPCAST)),), optimized=True)

