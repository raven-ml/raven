# tolk D137 golden=c27893807497021cd20dec646f830cb1
0 Ops.CONST dtypes.weakint [] 64
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 8
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 1)
5 Ops.MUL dtypes.weakint [4, 3]
6 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 2)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.INDEX dtypes.f32 [2, 7]
9 Ops.CONST dtypes.weakint [] 48
10 Ops.CAST dtypes.i32 [4] dtypes.i32
11 Ops.CONST dtypes.weakint [] 2
12 Ops.MUL dtypes.i32 [10, 11]
13 Ops.CONST dtypes.weakint [] 1
14 Ops.ADD dtypes.i32 [12, 13]
15 Ops.CONST dtypes.weakint [] 4
16 Ops.MUL dtypes.i32 [14, 15]
17 Ops.CONST dtypes.weakint [] -8
18 Ops.ADD dtypes.i32 [16, 17]
19 Ops.CONST dtypes.weakint [] 0
20 Ops.MAX dtypes.i32 [18, 19]
21 Ops.CMPLT dtypes.bool [9, 20]
22 Ops.WHERE dtypes.i32 [21, 9, 20]
23 Ops.CONST dtypes.weakint [] 16
24 Ops.DIV dtypes.i32 [22, 23]
25 Ops.RANGE dtypes.weakint [15] (AxisType.WEAK, 0)
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.CMPEQ dtypes.bool [24, 26]
28 Ops.CONST dtypes.weakint [] 32
29 Ops.PARAM dtypes.f32 [28] ParamArg(slot=1, dtype=dtypes.f32)
30 Ops.MUL dtypes.weakint [25, 3]
31 Ops.ADD dtypes.weakint [30, 6]
32 Ops.INDEX dtypes.f32 [29, 31]
33 Ops.CONST dtypes.weakfloat [] 0.0
34 Ops.WHERE dtypes.f32 [27, 32, 33]
35 Ops.REDUCE dtypes.f32 [34, 25] (Ops.ADD, 0)
36 Ops.CONST dtypes.weakint [] 15
37 Ops.ADD dtypes.i32 [22, 36]
38 Ops.DIV dtypes.i32 [37, 23]
39 Ops.CMPEQ dtypes.bool [38, 26]
40 Ops.WHERE dtypes.f32 [39, 32, 33]
41 Ops.REDUCE dtypes.f32 [40, 25] (Ops.ADD, 0)
42 Ops.CONST dtypes.weakfloat [] -1.0
43 Ops.MUL dtypes.f32 [35, 42]
44 Ops.ADD dtypes.f32 [41, 43]
45 Ops.MOD dtypes.i32 [22, 23]
46 Ops.CAST dtypes.f32 [45] dtypes.f32
47 Ops.CONST dtypes.weakfloat [] 0.0625
48 Ops.MUL dtypes.f32 [46, 47]
49 Ops.MUL dtypes.f32 [44, 48]
50 Ops.ADD dtypes.f32 [35, 49]
51 Ops.STORE dtypes.void [8, 50]
52 Ops.END dtypes.void [51, 4, 6]
53 Ops.SINK dtypes.void [52] KernelInfo()
54 Ops.ALLOC dtypes.f32 [28] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
55 Ops.PARAM dtypes.f32 [28] ParamArg(slot=0, dtype=dtypes.f32)
56 Ops.RANGE dtypes.weakint [15] (AxisType.WEAK, 1)
57 Ops.MUL dtypes.weakint [56, 3]
58 Ops.ADD dtypes.weakint [57, 6]
59 Ops.INDEX dtypes.f32 [55, 58]
60 Ops.CAST dtypes.i32 [6] dtypes.i32
61 Ops.MUL dtypes.i32 [60, 11]
62 Ops.ADD dtypes.i32 [61, 13]
63 Ops.MUL dtypes.i32 [62, 15]
64 Ops.ADD dtypes.i32 [63, 17]
65 Ops.MAX dtypes.i32 [64, 19]
66 Ops.CMPLT dtypes.bool [9, 65]
67 Ops.WHERE dtypes.i32 [66, 9, 65]
68 Ops.DIV dtypes.i32 [67, 23]
69 Ops.CMPEQ dtypes.bool [68, 26]
70 Ops.PARAM dtypes.f32 [23] ParamArg(slot=1, dtype=dtypes.f32)
71 Ops.MUL dtypes.weakint [56, 15]
72 Ops.ADD dtypes.weakint [71, 25]
73 Ops.INDEX dtypes.f32 [70, 72]
74 Ops.WHERE dtypes.f32 [69, 73, 33]
75 Ops.REDUCE dtypes.f32 [74, 25] (Ops.ADD, 0)
76 Ops.ADD dtypes.i32 [67, 36]
77 Ops.DIV dtypes.i32 [76, 23]
78 Ops.CMPEQ dtypes.bool [77, 26]
79 Ops.WHERE dtypes.f32 [78, 73, 33]
80 Ops.REDUCE dtypes.f32 [79, 25] (Ops.ADD, 0)
81 Ops.MUL dtypes.f32 [75, 42]
82 Ops.ADD dtypes.f32 [80, 81]
83 Ops.MOD dtypes.i32 [67, 23]
84 Ops.CAST dtypes.f32 [83] dtypes.f32
85 Ops.MUL dtypes.f32 [84, 47]
86 Ops.MUL dtypes.f32 [82, 85]
87 Ops.ADD dtypes.f32 [75, 86]
88 Ops.STORE dtypes.void [59, 87]
89 Ops.END dtypes.void [88, 56, 6]
90 Ops.SINK dtypes.void [89] KernelInfo()
91 Ops.EXTERN dtypes.f32 [23] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
92 Ops.CALL dtypes.void [90, 54, 91] CallInfo()
93 Ops.AFTER dtypes.f32 [54, 92]
94 Ops.CALL dtypes.void [53, 1, 93] CallInfo()
95 Ops.AFTER dtypes.f32 [1, 94]
96 Ops.SINK dtypes.void [95]

