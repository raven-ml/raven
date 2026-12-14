# tolk D501 golden=b66f5d99e0201c8afa341a6b16dcef26
0 Ops.CONST dtypes.weakint [] 3584
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 1
3 Ops.RANGE dtypes.weakint [2] (AxisType.GLOBAL, 3)
4 Ops.CONST dtypes.weakint [] 8
5 Ops.MUL dtypes.weakint [3, 4]
6 Ops.RANGE dtypes.weakint [4] (AxisType.LOCAL, 5)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.CONST dtypes.weakint [] 7
9 Ops.CMPLT dtypes.bool [7, 8]
10 Ops.CONST dtypes.bool [] True
11 Ops.AND dtypes.bool [9, 10]
12 Ops.CONST dtypes.weakint [] 32
13 Ops.RANGE dtypes.weakint [12] (AxisType.GLOBAL, 2)
14 Ops.CONST dtypes.weakint [] 16
15 Ops.MUL dtypes.weakint [13, 14]
16 Ops.RANGE dtypes.weakint [14] (AxisType.LOCAL, 6)
17 Ops.ADD dtypes.weakint [15, 16]
18 Ops.MUL dtypes.weakint [17, 8]
19 Ops.ADD dtypes.weakint [18, 7]
20 Ops.CONST dtypes.bool [] Invalid
21 Ops.WHERE dtypes.weakint [11, 19, 20]
22 Ops.INDEX dtypes.f32 [1, 21]
23 Ops.CONST dtypes.weakint [] 53760
24 Ops.PARAM dtypes.f32 [23] ParamArg(slot=1, dtype=dtypes.f32)
25 Ops.CONST dtypes.weakint [] 3
26 Ops.MUL dtypes.weakint [7, 25]
27 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 1)
28 Ops.MUL dtypes.weakint [27, 25]
29 Ops.RANGE dtypes.weakint [25] (AxisType.UPCAST, 4)
30 Ops.ADD dtypes.weakint [28, 29]
31 Ops.ADD dtypes.weakint [26, 30]
32 Ops.CONST dtypes.weakint [] 5
33 Ops.RANGE dtypes.weakint [32] (AxisType.WEAK, 0)
34 Ops.CONST dtypes.weakint [] 21
35 Ops.MUL dtypes.weakint [33, 34]
36 Ops.ADD dtypes.weakint [31, 35]
37 Ops.CONST dtypes.weakint [] 105
38 Ops.MUL dtypes.weakint [17, 37]
39 Ops.ADD dtypes.weakint [36, 38]
40 Ops.WHERE dtypes.weakint [11, 39, 20]
41 Ops.INDEX dtypes.f32 [24, 40]
42 Ops.REDUCE dtypes.f32 [41, 33, 27, 29] (Ops.ADD, 0)
43 Ops.STORE dtypes.void [22, 42]
44 Ops.END dtypes.void [43, 13, 16, 3, 6]
45 Ops.SINK dtypes.void [44] KernelInfo(name="r_32_8_16_5_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=3, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=1, arg=8), Opt(op=OptOps.SPLIT, axis=1, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL))), optimized=True)

