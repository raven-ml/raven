# tolk D73
0 Ops.CONST dtypes.weakint [] 1024
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.RANGE dtypes.weakint [0] (AxisType.GLOBAL, 1)
3 Ops.AFTER dtypes.f32 [1, 2]
4 Ops.INDEX dtypes.f32 [3, 2]
5 Ops.CONST dtypes.weakint [] 4096
6 Ops.PARAM dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32)
7 Ops.CONST dtypes.weakint [] 2
8 Ops.RANGE dtypes.weakint [7] (AxisType.WEAK, 0, 0)
9 Ops.CONST dtypes.weakint [] 8
10 Ops.MUL dtypes.weakint [8, 9]
11 Ops.RANGE dtypes.weakint [9] (AxisType.UPCAST, 4)
12 Ops.ADD dtypes.weakint [10, 11]
13 Ops.CONST dtypes.weakint [] 4
14 Ops.MUL dtypes.weakint [12, 13]
15 Ops.RANGE dtypes.weakint [13] (AxisType.LOCAL, 3)
16 Ops.ADD dtypes.weakint [14, 15]
17 Ops.CONST dtypes.weakint [] 32
18 Ops.MUL dtypes.weakint [16, 17]
19 Ops.RANGE dtypes.weakint [17] (AxisType.LOCAL, 2)
20 Ops.ADD dtypes.weakint [18, 19]
21 Ops.MUL dtypes.weakint [20, 7]
22 Ops.CONST dtypes.weakint [] 1
23 Ops.RANGE dtypes.weakint [22] (AxisType.WEAK, 0, 1)
24 Ops.MUL dtypes.weakint [23, 7]
25 Ops.RANGE dtypes.weakint [7] (AxisType.UPCAST, 5)
26 Ops.ADD dtypes.weakint [24, 25]
27 Ops.ADD dtypes.weakint [21, 26]
28 Ops.INDEX dtypes.f32 [6, 27]
29 Ops.CONST dtypes.weakint [] 512
30 Ops.PARAM dtypes.f32 [29] ParamArg(slot=2, dtype=dtypes.f32)
31 Ops.CONST dtypes.weakint [] 2097152
32 Ops.PARAM dtypes.u8 [31] ParamArg(slot=3, dtype=dtypes.u8)
33 Ops.CONST dtypes.weakint [] 2048
34 Ops.MUL dtypes.weakint [2, 33]
35 Ops.ADD dtypes.weakint [34, 20]
36 Ops.INDEX dtypes.u8 [32, 35]
37 Ops.CAST dtypes.weakint [36] dtypes.weakint
38 Ops.MUL dtypes.weakint [37, 7]
39 Ops.ADD dtypes.weakint [38, 26]
40 Ops.INDEX dtypes.f32 [30, 39]
41 Ops.CONST dtypes.weakint [] 131072
42 Ops.PARAM dtypes.f32 [41] ParamArg(slot=4, dtype=dtypes.f32)
43 Ops.CONST dtypes.weakint [] 128
44 Ops.MUL dtypes.weakint [2, 43]
45 Ops.CONST dtypes.weakint [] 16
46 Ops.DIV dtypes.weakint [20, 45]
47 Ops.ADD dtypes.weakint [44, 46]
48 Ops.INDEX dtypes.f32 [42, 47]
49 Ops.MUL dtypes.f32 [40, 48]
50 Ops.MUL dtypes.f32 [28, 49]
51 Ops.REDUCE dtypes.f32 [50, 8, 11, 15, 19, 23, 25] (Ops.ADD, 0)
52 Ops.STORE dtypes.void [4, 51]
53 Ops.END dtypes.void [52, 2]
54 Ops.SINK dtypes.void [53] KernelInfo(name="r_1024_32_4_2_8_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(8, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=4, arg=(0, AxisType.UPCAST))), optimized=True)

