# tolk D89 golden=40ec7e81a6a6be3b410a24a4ab752398
0 Ops.CONST dtypes.weakint [] 1024
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.RANGE dtypes.weakint [0] (AxisType.GLOBAL, 1)
3 Ops.INDEX dtypes.f32 [1, 2]
4 Ops.CONST dtypes.weakint [] 4194304
5 Ops.PARAM dtypes.f32 [4] ParamArg(slot=1, dtype=dtypes.f32)
6 Ops.CONST dtypes.weakint [] 4096
7 Ops.MUL dtypes.weakint [2, 6]
8 Ops.CONST dtypes.weakint [] 4
9 Ops.RANGE dtypes.weakint [8] (AxisType.WEAK, 0)
10 Ops.CONST dtypes.weakint [] 8
11 Ops.MUL dtypes.weakint [9, 10]
12 Ops.RANGE dtypes.weakint [10] (AxisType.UPCAST, 4)
13 Ops.ADD dtypes.weakint [11, 12]
14 Ops.MUL dtypes.weakint [13, 8]
15 Ops.RANGE dtypes.weakint [8] (AxisType.LOCAL, 3)
16 Ops.ADD dtypes.weakint [14, 15]
17 Ops.CONST dtypes.weakint [] 32
18 Ops.MUL dtypes.weakint [16, 17]
19 Ops.RANGE dtypes.weakint [17] (AxisType.LOCAL, 2)
20 Ops.ADD dtypes.weakint [18, 19]
21 Ops.ADD dtypes.weakint [7, 20]
22 Ops.INDEX dtypes.f32 [5, 21]
23 Ops.PARAM dtypes.f32 [6] ParamArg(slot=2, dtype=dtypes.f32)
24 Ops.INDEX dtypes.f32 [23, 20]
25 Ops.MUL dtypes.f32 [22, 24]
26 Ops.REDUCE dtypes.f32 [25, 9, 12, 15, 19] (Ops.ADD, 0)
27 Ops.STORE dtypes.void [3, 26]
28 Ops.END dtypes.void [27, 2]
29 Ops.SINK dtypes.void [28] KernelInfo(name="r_1024_32_4_4_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(8, AxisType.UPCAST))), optimized=True)

