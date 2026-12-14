# tolk D89 D491 D501 golden=6f19a37dee9145884da12efb11744083
0 Ops.CONST dtypes.weakint [] 493
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 5
3 Ops.RANGE dtypes.weakint [2] (AxisType.GLOBAL, 1)
4 Ops.CONST dtypes.weakint [] 4
5 Ops.MUL dtypes.weakint [3, 4]
6 Ops.RANGE dtypes.weakint [4] (AxisType.LOCAL, 5)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.CONST dtypes.weakint [] 17
9 Ops.CMPLT dtypes.bool [7, 8]
10 Ops.CONST dtypes.weakint [] 2
11 Ops.RANGE dtypes.weakint [10] (AxisType.GLOBAL, 2)
12 Ops.CONST dtypes.weakint [] 16
13 Ops.MUL dtypes.weakint [11, 12]
14 Ops.RANGE dtypes.weakint [12] (AxisType.LOCAL, 4)
15 Ops.ADD dtypes.weakint [13, 14]
16 Ops.CONST dtypes.weakint [] 29
17 Ops.CMPLT dtypes.bool [15, 16]
18 Ops.CONST dtypes.bool [] True
19 Ops.AND dtypes.bool [17, 18]
20 Ops.AND dtypes.bool [9, 19]
21 Ops.MUL dtypes.weakint [7, 16]
22 Ops.ADD dtypes.weakint [21, 15]
23 Ops.CONST dtypes.bool [] Invalid
24 Ops.WHERE dtypes.weakint [20, 22, 23]
25 Ops.INDEX dtypes.f32 [1, 24]
26 Ops.CONST dtypes.weakint [] 391
27 Ops.PARAM dtypes.f16 [26] ParamArg(slot=1, dtype=dtypes.f16)
28 Ops.AND dtypes.bool [9, 18]
29 Ops.CONST dtypes.weakint [] 23
30 Ops.MUL dtypes.weakint [7, 29]
31 Ops.CONST dtypes.weakint [] 1
32 Ops.RANGE dtypes.weakint [31] (AxisType.WEAK, 0)
33 Ops.MUL dtypes.weakint [32, 29]
34 Ops.RANGE dtypes.weakint [29] (AxisType.UPCAST, 3)
35 Ops.ADD dtypes.weakint [33, 34]
36 Ops.ADD dtypes.weakint [30, 35]
37 Ops.WHERE dtypes.weakint [28, 36, 23]
38 Ops.INDEX dtypes.f16 [27, 37]
39 Ops.CONST dtypes.weakint [] 667
40 Ops.PARAM dtypes.f16 [39] ParamArg(slot=2, dtype=dtypes.f16)
41 Ops.MUL dtypes.weakint [35, 16]
42 Ops.ADD dtypes.weakint [41, 15]
43 Ops.WHERE dtypes.weakint [19, 42, 23]
44 Ops.INDEX dtypes.f16 [40, 43]
45 Ops.MUL dtypes.f16 [38, 44]
46 Ops.CAST dtypes.f32 [45] dtypes.f32
47 Ops.REDUCE dtypes.f32 [46, 32, 34] (Ops.ADD, 0)
48 Ops.STORE dtypes.void [25, 47]
49 Ops.END dtypes.void [48, 3, 6, 11, 14]
50 Ops.SINK dtypes.void [49] KernelInfo(name="r_5_2_16_4_23", applied_opts=(Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=1, arg=16), Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.PADTO, axis=0, arg=4), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), optimized=True)

