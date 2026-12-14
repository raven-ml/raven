# tolk D501 golden=bf339aaaa1de28d8f22d511ba15c9a67
0 Ops.CONST dtypes.weakint [] 105
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 7
3 Ops.RANGE dtypes.weakint [2] (AxisType.GLOBAL, 0)
4 Ops.CONST dtypes.weakint [] 16
5 Ops.MUL dtypes.weakint [3, 4]
6 Ops.RANGE dtypes.weakint [4] (AxisType.LOCAL, 1)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.CMPLT dtypes.bool [7, 0]
9 Ops.CONST dtypes.bool [] True
10 Ops.AND dtypes.bool [8, 9]
11 Ops.CONST dtypes.bool [] Invalid
12 Ops.WHERE dtypes.weakint [10, 7, 11]
13 Ops.INDEX dtypes.f32 [1, 12]
14 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
15 Ops.INDEX dtypes.f32 [14, 12]
16 Ops.CONST dtypes.weakfloat [] 1.0
17 Ops.ADD dtypes.f32 [15, 16]
18 Ops.STORE dtypes.void [13, 17]
19 Ops.END dtypes.void [18, 3, 6]
20 Ops.SINK dtypes.void [19] KernelInfo(name="E_7_16", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=16), Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL))), optimized=True)

