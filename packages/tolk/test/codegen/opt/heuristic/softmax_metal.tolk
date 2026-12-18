# tolk D486 golden=5d389c23c8939bf59836a3bbb8a7076f
0 Ops.CONST dtypes.weakint [] 8192
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 4
3 Ops.RANGE dtypes.weakint [2] (AxisType.GLOBAL, 0)
4 Ops.CONST dtypes.weakint [] 8
5 Ops.MUL dtypes.weakint [3, 4]
6 Ops.RANGE dtypes.weakint [4] (AxisType.LOCAL, 4)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.CONST dtypes.weakint [] 256
9 Ops.MUL dtypes.weakint [7, 8]
10 Ops.RANGE dtypes.weakint [2] (AxisType.GLOBAL, 1)
11 Ops.CONST dtypes.weakint [] 16
12 Ops.MUL dtypes.weakint [10, 11]
13 Ops.RANGE dtypes.weakint [11] (AxisType.LOCAL, 3)
14 Ops.ADD dtypes.weakint [12, 13]
15 Ops.MUL dtypes.weakint [14, 2]
16 Ops.RANGE dtypes.weakint [2] (AxisType.UPCAST, 2)
17 Ops.ADD dtypes.weakint [15, 16]
18 Ops.ADD dtypes.weakint [9, 17]
19 Ops.INDEX dtypes.f32 [1, 18]
20 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
21 Ops.INDEX dtypes.f32 [20, 18]
22 Ops.CONST dtypes.weakint [] 32
23 Ops.PARAM dtypes.f32 [22] ParamArg(slot=2, dtype=dtypes.f32)
24 Ops.INDEX dtypes.f32 [23, 7]
25 Ops.ADD dtypes.f32 [21, 24]
26 Ops.CONST dtypes.weakfloat [] 1.4426950408889634
27 Ops.MUL dtypes.f32 [25, 26]
28 Ops.EXP2 dtypes.f32 [27]
29 Ops.PARAM dtypes.f32 [22] ParamArg(slot=3, dtype=dtypes.f32)
30 Ops.INDEX dtypes.f32 [29, 7]
31 Ops.MUL dtypes.f32 [28, 30]
32 Ops.STORE dtypes.void [19, 31]
33 Ops.END dtypes.void [32, 3, 6, 10, 13, 16]
34 Ops.SINK dtypes.void [33] KernelInfo(name="E_4_4_16_8_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL))), optimized=True)

