# tolk D501 D503 golden=6b5ab781f83221fc229411dce494bf83
0 Ops.CONST dtypes.weakint [] 3136
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 1
3 Ops.RANGE dtypes.weakint [2] (AxisType.GLOBAL, 1)
4 Ops.CONST dtypes.weakint [] 8
5 Ops.MUL dtypes.weakint [3, 4]
6 Ops.RANGE dtypes.weakint [4] (AxisType.LOCAL, 4)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.CONST dtypes.weakint [] 7
9 Ops.CMPLT dtypes.bool [7, 8]
10 Ops.CONST dtypes.bool [] True
11 Ops.AND dtypes.bool [9, 10]
12 Ops.MUL dtypes.weakint [7, 8]
13 Ops.RANGE dtypes.weakint [2] (AxisType.GLOBAL, 2)
14 Ops.MUL dtypes.weakint [13, 8]
15 Ops.RANGE dtypes.weakint [8] (AxisType.UPCAST, 3)
16 Ops.ADD dtypes.weakint [14, 15]
17 Ops.ADD dtypes.weakint [12, 16]
18 Ops.CONST dtypes.weakint [] 4
19 Ops.RANGE dtypes.weakint [18] (AxisType.GLOBAL, 0)
20 Ops.CONST dtypes.weakint [] 16
21 Ops.MUL dtypes.weakint [19, 20]
22 Ops.RANGE dtypes.weakint [20] (AxisType.LOCAL, 5)
23 Ops.ADD dtypes.weakint [21, 22]
24 Ops.CONST dtypes.weakint [] 49
25 Ops.MUL dtypes.weakint [23, 24]
26 Ops.ADD dtypes.weakint [17, 25]
27 Ops.CONST dtypes.bool [] Invalid
28 Ops.WHERE dtypes.weakint [11, 26, 27]
29 Ops.INDEX dtypes.f32 [1, 28]
30 Ops.CMPLT dtypes.bool [7, 2]
31 Ops.CONST dtypes.bool [] False
32 Ops.CMPEQ dtypes.bool [30, 31]
33 Ops.CONST dtypes.weakint [] 6
34 Ops.CMPLT dtypes.bool [7, 33]
35 Ops.AND dtypes.bool [32, 34]
36 Ops.CMPLT dtypes.bool [16, 2]
37 Ops.CMPEQ dtypes.bool [36, 31]
38 Ops.CMPLT dtypes.bool [16, 33]
39 Ops.AND dtypes.bool [37, 38]
40 Ops.AND dtypes.bool [35, 39]
41 Ops.CONST dtypes.weakint [] 1600
42 Ops.PARAM dtypes.f32 [41] ParamArg(slot=1, dtype=dtypes.f32)
43 Ops.AND dtypes.bool [39, 35]
44 Ops.AND dtypes.bool [9, 43]
45 Ops.CONST dtypes.weakint [] 5
46 Ops.MUL dtypes.weakint [7, 45]
47 Ops.ADD dtypes.weakint [46, 16]
48 Ops.CONST dtypes.weakint [] 25
49 Ops.MUL dtypes.weakint [23, 48]
50 Ops.ADD dtypes.weakint [47, 49]
51 Ops.CONST dtypes.weakint [] -6
52 Ops.ADD dtypes.weakint [50, 51]
53 Ops.WHERE dtypes.weakint [44, 52, 27]
54 Ops.INDEX dtypes.f32 [42, 53]
55 Ops.CONST dtypes.weakfloat [] 0.0
56 Ops.WHERE dtypes.f32 [40, 54, 55]
57 Ops.CONST dtypes.weakfloat [] 1.0
58 Ops.ADD dtypes.f32 [56, 57]
59 Ops.STORE dtypes.void [29, 58]
60 Ops.END dtypes.void [59, 19, 22, 3, 6, 13, 15]
61 Ops.SINK dtypes.void [60] KernelInfo(name="E_4_8_16_7", applied_opts=(Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=1, arg=8), Opt(op=OptOps.SPLIT, axis=1, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL))), optimized=True)

