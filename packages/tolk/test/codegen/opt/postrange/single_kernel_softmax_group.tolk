# tolk D101 golden=c19d01d085681016def940b02cea44b3
0 Ops.CONST dtypes.weakint [] 1024
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 32
3 Ops.RANGE dtypes.weakint [2] (AxisType.GLOBAL, 3)
4 Ops.MUL dtypes.weakint [3, 2]
5 Ops.CONST dtypes.weakint [] 8
6 Ops.RANGE dtypes.weakint [5] (AxisType.GLOBAL, 4)
7 Ops.CONST dtypes.weakint [] 4
8 Ops.MUL dtypes.weakint [6, 7]
9 Ops.RANGE dtypes.weakint [7] (AxisType.LOCAL, 5)
10 Ops.ADD dtypes.weakint [8, 9]
11 Ops.ADD dtypes.weakint [4, 10]
12 Ops.INDEX dtypes.f32 [1, 11]
13 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
14 Ops.INDEX dtypes.f32 [13, 11]
15 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 0)
16 Ops.MUL dtypes.weakint [15, 7]
17 Ops.ADD dtypes.weakint [16, 9]
18 Ops.ADD dtypes.weakint [4, 17]
19 Ops.INDEX dtypes.f32 [13, 18]
20 Ops.REDUCE dtypes.f32 [19, 15, 9] (Ops.MAX, 0)
21 Ops.CONST dtypes.weakfloat [] -1.0
22 Ops.MUL dtypes.f32 [20, 21]
23 Ops.ADD dtypes.f32 [14, 22]
24 Ops.CONST dtypes.weakfloat [] 1.4426950408889634
25 Ops.MUL dtypes.f32 [23, 24]
26 Ops.EXP2 dtypes.f32 [25]
27 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 2)
28 Ops.MUL dtypes.weakint [27, 7]
29 Ops.ADD dtypes.weakint [28, 9]
30 Ops.ADD dtypes.weakint [4, 29]
31 Ops.INDEX dtypes.f32 [13, 30]
32 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 1)
33 Ops.MUL dtypes.weakint [32, 7]
34 Ops.ADD dtypes.weakint [33, 9]
35 Ops.ADD dtypes.weakint [4, 34]
36 Ops.INDEX dtypes.f32 [13, 35]
37 Ops.REDUCE dtypes.f32 [36, 32, 9] (Ops.MAX, 0)
38 Ops.MUL dtypes.f32 [37, 21]
39 Ops.ADD dtypes.f32 [31, 38]
40 Ops.MUL dtypes.f32 [39, 24]
41 Ops.EXP2 dtypes.f32 [40]
42 Ops.REDUCE dtypes.f32 [41, 27, 9] (Ops.ADD, 0)
43 Ops.RECIP dtypes.f32 [42]
44 Ops.MUL dtypes.f32 [26, 43]
45 Ops.STORE dtypes.void [12, 44]
46 Ops.END dtypes.void [45, 3, 6, 9]
47 Ops.SINK dtypes.void [46] KernelInfo(name="r_32_8_4_8_8_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL)),), optimized=True)

