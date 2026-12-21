# tolk D490 golden=f7737b25923a59e7214533a9d1b3ea99
0 Ops.CONST dtypes.weakint [] 289
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 17
3 Ops.RANGE dtypes.weakint [2] (AxisType.GLOBAL, 1)
4 Ops.MUL dtypes.weakint [3, 2]
5 Ops.RANGE dtypes.weakint [2] (AxisType.GLOBAL, 2)
6 Ops.ADD dtypes.weakint [4, 5]
7 Ops.INDEX dtypes.f32 [1, 6]
8 Ops.CONST dtypes.weakint [] 2
9 Ops.RANGE dtypes.weakint [8] (AxisType.WEAK, 0)
10 Ops.CONST dtypes.weakint [] 16
11 Ops.MUL dtypes.weakint [9, 10]
12 Ops.RANGE dtypes.weakint [10] (AxisType.LOCAL, 3)
13 Ops.ADD dtypes.weakint [11, 12]
14 Ops.CMPLT dtypes.bool [13, 2]
15 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
16 Ops.CONST dtypes.bool [] True
17 Ops.AND dtypes.bool [14, 16]
18 Ops.ADD dtypes.weakint [4, 13]
19 Ops.CONST dtypes.bool [] Invalid
20 Ops.WHERE dtypes.weakint [17, 18, 19]
21 Ops.INDEX dtypes.f32 [15, 20]
22 Ops.CONST dtypes.weakfloat [] 0.0
23 Ops.CAST dtypes.f32 [22] dtypes.f32
24 Ops.WHERE dtypes.f32 [14, 21, 23]
25 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
26 Ops.MUL dtypes.weakint [13, 2]
27 Ops.ADD dtypes.weakint [26, 5]
28 Ops.WHERE dtypes.weakint [17, 27, 19]
29 Ops.INDEX dtypes.f32 [25, 28]
30 Ops.WHERE dtypes.f32 [14, 29, 23]
31 Ops.MUL dtypes.f32 [24, 30]
32 Ops.REDUCE dtypes.f32 [31, 9, 12] (Ops.ADD, 0)
33 Ops.STORE dtypes.void [7, 32]
34 Ops.END dtypes.void [33, 3, 5]
35 Ops.SINK dtypes.void [34] KernelInfo(name="r_17_17_16_2", applied_opts=(Opt(op=OptOps.PADTO, axis=2, arg=32), Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL))), optimized=True)

