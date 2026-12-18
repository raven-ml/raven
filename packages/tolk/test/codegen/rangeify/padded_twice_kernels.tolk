# tolk D525 golden=35bc8fd7dc1e1ab7d969ded6fca3ce1f
0 Ops.CONST dtypes.weakint [] 36
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 6
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 0)
5 Ops.MUL dtypes.weakint [4, 3]
6 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 1)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.INDEX dtypes.f32 [2, 7]
9 Ops.CONST dtypes.weakint [] 1
10 Ops.CMPLT dtypes.bool [4, 9]
11 Ops.CONST dtypes.bool [] False
12 Ops.CMPEQ dtypes.bool [10, 11]
13 Ops.CONST dtypes.weakint [] 5
14 Ops.CMPLT dtypes.bool [4, 13]
15 Ops.AND dtypes.bool [12, 14]
16 Ops.CMPLT dtypes.bool [6, 9]
17 Ops.CMPEQ dtypes.bool [16, 11]
18 Ops.CMPLT dtypes.bool [6, 13]
19 Ops.AND dtypes.bool [17, 18]
20 Ops.AND dtypes.bool [15, 19]
21 Ops.CONST dtypes.weakint [] 16
22 Ops.PARAM dtypes.f32 [21] ParamArg(slot=1, dtype=dtypes.f32)
23 Ops.CONST dtypes.weakint [] 4
24 Ops.MUL dtypes.weakint [4, 23]
25 Ops.ADD dtypes.weakint [24, 6]
26 Ops.CONST dtypes.weakint [] -5
27 Ops.ADD dtypes.weakint [25, 26]
28 Ops.CONST dtypes.bool [] Invalid
29 Ops.WHERE dtypes.weakint [20, 27, 28]
30 Ops.INDEX dtypes.f32 [22, 29]
31 Ops.EXP2 dtypes.f32 [30]
32 Ops.CONST dtypes.weakfloat [] 0.0
33 Ops.WHERE dtypes.f32 [20, 31, 32]
34 Ops.CMPLT dtypes.bool [23, 4]
35 Ops.CMPEQ dtypes.bool [34, 11]
36 Ops.CONST dtypes.weakint [] 0
37 Ops.CMPLT dtypes.bool [36, 4]
38 Ops.AND dtypes.bool [35, 37]
39 Ops.AND dtypes.bool [38, 19]
40 Ops.CONST dtypes.weakint [] -4
41 Ops.MUL dtypes.weakint [4, 40]
42 Ops.ADD dtypes.weakint [41, 6]
43 Ops.CONST dtypes.weakint [] 15
44 Ops.ADD dtypes.weakint [42, 43]
45 Ops.WHERE dtypes.weakint [39, 44, 28]
46 Ops.INDEX dtypes.f32 [22, 45]
47 Ops.EXP2 dtypes.f32 [46]
48 Ops.WHERE dtypes.f32 [39, 47, 32]
49 Ops.ADD dtypes.f32 [33, 48]
50 Ops.STORE dtypes.void [8, 49]
51 Ops.END dtypes.void [50, 4, 6]
52 Ops.SINK dtypes.void [51] KernelInfo()
53 Ops.EXTERN dtypes.f32 [21] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
54 Ops.CALL dtypes.void [52, 1, 53] CallInfo()
55 Ops.AFTER dtypes.f32 [1, 54]
56 Ops.SINK dtypes.void [55]

