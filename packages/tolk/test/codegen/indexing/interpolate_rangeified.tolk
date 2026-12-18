# tolk D77 D137 golden=cc9d74493a78bb5fddf660653eac8158
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.CONST dtypes.weakint [] 8
3 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 0)
4 Ops.MUL dtypes.weakint [3, 2]
5 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 1)
6 Ops.ADD dtypes.weakint [4, 5]
7 Ops.INDEX dtypes.f32 [1, 6]
8 Ops.CONST dtypes.weakint [] 48
9 Ops.CONST dtypes.bool [] True
10 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 15)
11 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 16)
12 Ops.ADD dtypes.weakint [10, 11]
13 Ops.CONST dtypes.weakint [] 7
14 Ops.CMPLT dtypes.bool [12, 13]
15 Ops.CONST dtypes.bool [] False
16 Ops.CMPEQ dtypes.bool [14, 15]
17 Ops.AND dtypes.bool [9, 16]
18 Ops.CONST dtypes.weakint [] 1
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.CONST dtypes.weakint [] 0
21 Ops.WHERE dtypes.i32 [17, 19, 20]
22 Ops.REDUCE dtypes.i32 [21, 11] (Ops.ADD, 0)
23 Ops.CONST dtypes.weakint [] -1
24 Ops.ADD dtypes.i32 [22, 23]
25 Ops.CONST dtypes.weakint [] 2
26 Ops.MUL dtypes.i32 [24, 25]
27 Ops.ADD dtypes.i32 [26, 18]
28 Ops.CONST dtypes.weakint [] 4
29 Ops.MUL dtypes.i32 [27, 28]
30 Ops.MUL dtypes.weakint [2, 23]
31 Ops.ADD dtypes.i32 [29, 30]
32 Ops.CMPLT dtypes.bool [31, 20]
33 Ops.WHERE dtypes.i32 [32, 20, 31]
34 Ops.CMPLT dtypes.bool [8, 33]
35 Ops.WHERE dtypes.i32 [34, 8, 33]
36 Ops.STAGE dtypes.i32 [35, 10] StageOpts(device="CPU", removable=True)
37 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 14)
38 Ops.INDEX dtypes.i32 [36, 37]
39 Ops.CONST dtypes.weakint [] 16
40 Ops.DIV dtypes.i32 [38, 39]
41 Ops.STAGE dtypes.i32 [40, 37] StageOpts(device="CPU", removable=True, broadcast=True)
42 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 13)
43 Ops.INDEX dtypes.i32 [41, 42]
44 Ops.STAGE dtypes.i32 [43, 20, 20, 42] StageOpts(device="CPU", removable=True)
45 Ops.INDEX dtypes.i32 [44, 20, 20, 3]
46 Ops.RANGE dtypes.weakint [28] (AxisType.WEAK, 11)
47 Ops.RANGE dtypes.weakint [28] (AxisType.WEAK, 12)
48 Ops.ADD dtypes.weakint [46, 47]
49 Ops.CONST dtypes.weakint [] 3
50 Ops.CMPLT dtypes.bool [48, 49]
51 Ops.CMPEQ dtypes.bool [50, 15]
52 Ops.AND dtypes.bool [9, 51]
53 Ops.WHERE dtypes.i32 [52, 19, 20]
54 Ops.REDUCE dtypes.i32 [53, 47] (Ops.ADD, 0)
55 Ops.STAGE dtypes.i32 [54, 46] StageOpts(device="CPU", removable=True, broadcast=True)
56 Ops.RANGE dtypes.weakint [28] (AxisType.WEAK, 10)
57 Ops.INDEX dtypes.i32 [55, 56]
58 Ops.ADD dtypes.i32 [57, 23]
59 Ops.STAGE dtypes.i32 [58, 56] StageOpts(device="CPU", removable=True, broadcast=True)
60 Ops.RANGE dtypes.weakint [28] (AxisType.WEAK, 2)
61 Ops.INDEX dtypes.i32 [59, 60]
62 Ops.CMPEQ dtypes.bool [45, 61]
63 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 4)
64 Ops.INDEX dtypes.i32 [44, 20, 20, 63]
65 Ops.RANGE dtypes.weakint [28] (AxisType.WEAK, 7)
66 Ops.INDEX dtypes.i32 [59, 65]
67 Ops.CMPEQ dtypes.bool [64, 66]
68 Ops.PARAM dtypes.f32 [39] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
69 Ops.RANGE dtypes.weakint [28] (AxisType.WEAK, 3)
70 Ops.MUL dtypes.weakint [69, 28]
71 Ops.ADD dtypes.weakint [70, 65]
72 Ops.INDEX dtypes.f32 [68, 71]
73 Ops.CONST dtypes.weakfloat [] 0.0
74 Ops.WHERE dtypes.f32 [67, 72, 73]
75 Ops.REDUCE dtypes.f32 [74, 65] (Ops.ADD, 0)
76 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 9)
77 Ops.INDEX dtypes.i32 [36, 76]
78 Ops.ADD dtypes.i32 [77, 39]
79 Ops.MUL dtypes.weakint [18, 23]
80 Ops.ADD dtypes.i32 [78, 79]
81 Ops.DIV dtypes.i32 [80, 39]
82 Ops.STAGE dtypes.i32 [81, 76] StageOpts(device="CPU", removable=True, broadcast=True)
83 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 8)
84 Ops.INDEX dtypes.i32 [82, 83]
85 Ops.STAGE dtypes.i32 [84, 20, 20, 83] StageOpts(device="CPU", removable=True)
86 Ops.INDEX dtypes.i32 [85, 20, 20, 63]
87 Ops.CMPEQ dtypes.bool [86, 66]
88 Ops.WHERE dtypes.f32 [87, 72, 73]
89 Ops.REDUCE dtypes.f32 [88, 65] (Ops.ADD, 0)
90 Ops.CONST dtypes.weakfloat [] -1.0
91 Ops.MUL dtypes.f32 [75, 90]
92 Ops.ADD dtypes.f32 [89, 91]
93 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 6)
94 Ops.INDEX dtypes.i32 [36, 93]
95 Ops.MOD dtypes.i32 [94, 39]
96 Ops.CAST dtypes.f32 [95] dtypes.f32
97 Ops.CONST dtypes.weakfloat [] 16.0
98 Ops.RECIP dtypes.weakfloat [97]
99 Ops.MUL dtypes.f32 [96, 98]
100 Ops.STAGE dtypes.f32 [99, 93] StageOpts(device="CPU", removable=True, broadcast=True)
101 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 5)
102 Ops.INDEX dtypes.f32 [100, 101]
103 Ops.STAGE dtypes.f32 [102, 20, 20, 101] StageOpts(device="CPU", removable=True)
104 Ops.INDEX dtypes.f32 [103, 20, 20, 63]
105 Ops.MUL dtypes.f32 [92, 104]
106 Ops.ADD dtypes.f32 [75, 105]
107 Ops.STAGE dtypes.f32 [106, 20, 20, 69, 63] StageOpts(device="CPU", removable=True, broadcast=True)
108 Ops.INDEX dtypes.f32 [107, 20, 20, 60, 5]
109 Ops.WHERE dtypes.f32 [62, 108, 73]
110 Ops.REDUCE dtypes.f32 [109, 60] (Ops.ADD, 0)
111 Ops.INDEX dtypes.i32 [85, 20, 20, 3]
112 Ops.CMPEQ dtypes.bool [111, 61]
113 Ops.WHERE dtypes.f32 [112, 108, 73]
114 Ops.REDUCE dtypes.f32 [113, 60] (Ops.ADD, 0)
115 Ops.MUL dtypes.f32 [110, 90]
116 Ops.ADD dtypes.f32 [114, 115]
117 Ops.INDEX dtypes.f32 [103, 20, 20, 3]
118 Ops.MUL dtypes.f32 [116, 117]
119 Ops.ADD dtypes.f32 [110, 118]
120 Ops.STORE dtypes.void [7, 119]
121 Ops.END dtypes.void [120, 3, 5]
122 Ops.AFTER dtypes.f32 [1, 121]
123 Ops.SINK dtypes.void [122]

