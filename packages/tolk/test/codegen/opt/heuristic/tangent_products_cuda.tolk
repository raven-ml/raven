# tolk D89 D486 golden=231956efd2c5bd04498993fd2c0b47fc
0 Ops.CONST dtypes.weakint [] 204800
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 1
3 Ops.RANGE dtypes.weakint [2] (AxisType.GLOBAL, 2)
4 Ops.CONST dtypes.weakint [] 8
5 Ops.MUL dtypes.weakint [3, 4]
6 Ops.RANGE dtypes.weakint [4] (AxisType.LOCAL, 10)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.CONST dtypes.weakint [] 2
9 Ops.MUL dtypes.weakint [7, 8]
10 Ops.RANGE dtypes.weakint [8] (AxisType.UPCAST, 7)
11 Ops.ADD dtypes.weakint [9, 10]
12 Ops.CONST dtypes.weakint [] 4
13 Ops.MUL dtypes.weakint [11, 12]
14 Ops.RANGE dtypes.weakint [12] (AxisType.UPCAST, 5)
15 Ops.ADD dtypes.weakint [13, 14]
16 Ops.RANGE dtypes.weakint [8] (AxisType.GLOBAL, 3)
17 Ops.CONST dtypes.weakint [] 16
18 Ops.MUL dtypes.weakint [16, 17]
19 Ops.RANGE dtypes.weakint [17] (AxisType.LOCAL, 9)
20 Ops.ADD dtypes.weakint [18, 19]
21 Ops.MUL dtypes.weakint [20, 12]
22 Ops.RANGE dtypes.weakint [12] (AxisType.UPCAST, 4)
23 Ops.ADD dtypes.weakint [21, 22]
24 Ops.RANGE dtypes.weakint [17] (AxisType.GLOBAL, 1)
25 Ops.MUL dtypes.weakint [24, 8]
26 Ops.RANGE dtypes.weakint [8] (AxisType.UPCAST, 6)
27 Ops.ADD dtypes.weakint [25, 26]
28 Ops.AFTER dtypes.f32 [1, 15, 23, 27]
29 Ops.CONST dtypes.weakint [] 25
30 Ops.CMPLT dtypes.bool [20, 29]
31 Ops.CONST dtypes.bool [] True
32 Ops.AND dtypes.bool [30, 31]
33 Ops.CONST dtypes.weakint [] 100
34 Ops.MUL dtypes.weakint [15, 33]
35 Ops.ADD dtypes.weakint [34, 23]
36 Ops.CONST dtypes.weakint [] 6400
37 Ops.MUL dtypes.weakint [27, 36]
38 Ops.ADD dtypes.weakint [35, 37]
39 Ops.CONST dtypes.bool [] Invalid
40 Ops.WHERE dtypes.weakint [32, 38, 39]
41 Ops.INDEX dtypes.f32 [28, 40]
42 Ops.CONST dtypes.weakint [] 8192
43 Ops.PARAM dtypes.f32 [42] ParamArg(slot=1, dtype=dtypes.f32)
44 Ops.MUL dtypes.weakint [15, 12]
45 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 0)
46 Ops.MUL dtypes.weakint [45, 12]
47 Ops.RANGE dtypes.weakint [12] (AxisType.UPCAST, 8)
48 Ops.ADD dtypes.weakint [46, 47]
49 Ops.ADD dtypes.weakint [44, 48]
50 Ops.CONST dtypes.weakint [] 256
51 Ops.MUL dtypes.weakint [27, 50]
52 Ops.ADD dtypes.weakint [49, 51]
53 Ops.INDEX dtypes.f32 [43, 52]
54 Ops.CONST dtypes.weakint [] 400
55 Ops.PARAM dtypes.f32 [54] ParamArg(slot=2, dtype=dtypes.f32)
56 Ops.MUL dtypes.weakint [23, 12]
57 Ops.ADD dtypes.weakint [56, 48]
58 Ops.WHERE dtypes.weakint [32, 57, 39]
59 Ops.INDEX dtypes.f32 [55, 58]
60 Ops.MUL dtypes.f32 [53, 59]
61 Ops.REDUCE dtypes.f32 [60, 45, 47] (Ops.ADD, 0)
62 Ops.PARAM dtypes.f32 [50] ParamArg(slot=3, dtype=dtypes.f32)
63 Ops.INDEX dtypes.f32 [62, 49]
64 Ops.CONST dtypes.weakint [] 12800
65 Ops.PARAM dtypes.f32 [64] ParamArg(slot=4, dtype=dtypes.f32)
66 Ops.MUL dtypes.weakint [27, 54]
67 Ops.ADD dtypes.weakint [57, 66]
68 Ops.WHERE dtypes.weakint [32, 67, 39]
69 Ops.INDEX dtypes.f32 [65, 68]
70 Ops.MUL dtypes.f32 [63, 69]
71 Ops.REDUCE dtypes.f32 [70, 45, 47] (Ops.ADD, 0)
72 Ops.ADD dtypes.f32 [61, 71]
73 Ops.STORE dtypes.void [41, 72]
74 Ops.END dtypes.void [73, 24, 26, 3, 6, 10, 14, 16, 19, 22]
75 Ops.SINK dtypes.void [74] KernelInfo(name="r_16_2_16_8_4_4_2_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=7, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=2, arg=16), Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(8, AxisType.LOCAL))), optimized=True)

