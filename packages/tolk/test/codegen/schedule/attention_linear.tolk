# tolk D163 D183 golden=f49669318144168f70dd99381efdc747
0 Ops.CONST dtypes.weakint [] 256
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 8
3 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 3)
4 Ops.MUL dtypes.weakint [3, 2]
5 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 4)
6 Ops.ADD dtypes.weakint [4, 5]
7 Ops.CONST dtypes.weakint [] 2
8 Ops.RANGE dtypes.weakint [7] (AxisType.WEAK, 2)
9 Ops.CONST dtypes.weakint [] 64
10 Ops.MUL dtypes.weakint [8, 9]
11 Ops.ADD dtypes.weakint [6, 10]
12 Ops.RANGE dtypes.weakint [7] (AxisType.WEAK, 1)
13 Ops.CONST dtypes.weakint [] 128
14 Ops.MUL dtypes.weakint [12, 13]
15 Ops.ADD dtypes.weakint [11, 14]
16 Ops.INDEX dtypes.f32 [1, 15]
17 Ops.PARAM dtypes.f32 [13] ParamArg(slot=1, dtype=dtypes.f32)
18 Ops.CONST dtypes.weakint [] 4
19 Ops.MUL dtypes.weakint [3, 18]
20 Ops.RANGE dtypes.weakint [18] (AxisType.WEAK, 0)
21 Ops.ADD dtypes.weakint [19, 20]
22 Ops.CONST dtypes.weakint [] 32
23 Ops.MUL dtypes.weakint [8, 22]
24 Ops.ADD dtypes.weakint [21, 23]
25 Ops.MUL dtypes.weakint [12, 9]
26 Ops.ADD dtypes.weakint [24, 25]
27 Ops.INDEX dtypes.f32 [17, 26]
28 Ops.PARAM dtypes.f32 [13] ParamArg(slot=2, dtype=dtypes.f32)
29 Ops.MUL dtypes.weakint [5, 18]
30 Ops.ADD dtypes.weakint [29, 20]
31 Ops.ADD dtypes.weakint [30, 23]
32 Ops.ADD dtypes.weakint [31, 25]
33 Ops.INDEX dtypes.f32 [28, 32]
34 Ops.MUL dtypes.f32 [27, 33]
35 Ops.REDUCE dtypes.f32 [34, 20] (Ops.ADD, 0)
36 Ops.CONST dtypes.weakfloat [] 0.5
37 Ops.MUL dtypes.f32 [35, 36]
38 Ops.STORE dtypes.void [16, 37]
39 Ops.END dtypes.void [38, 12, 8, 3, 5]
40 Ops.SINK dtypes.void [39] KernelInfo()
41 Ops.CONST dtypes.weakint [] 2560
42 Ops.ALLOC dtypes.i8 [41] ParamArg(slot=18, dtype=dtypes.i8, device="CPU")
43 Ops.CONST dtypes.weakint [] 0
44 Ops.CONST dtypes.weakint [] 1024
45 Ops.SHRINK dtypes.i8 [42, 43, 44]
46 Ops.BITCAST dtypes.f32 [45] dtypes.f32
47 Ops.EXTERN dtypes.f32 [13] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
48 Ops.EXTERN dtypes.f32 [13] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
49 Ops.CALL dtypes.void [40, 46, 47, 48] CallInfo()
50 Ops.PARAM dtypes.f32 [22] ParamArg(slot=0, dtype=dtypes.f32)
51 Ops.MUL dtypes.weakint [8, 2]
52 Ops.ADD dtypes.weakint [51, 3]
53 Ops.CONST dtypes.weakint [] 16
54 Ops.MUL dtypes.weakint [12, 53]
55 Ops.ADD dtypes.weakint [52, 54]
56 Ops.INDEX dtypes.f32 [50, 55]
57 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
58 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 0)
59 Ops.ADD dtypes.weakint [4, 58]
60 Ops.ADD dtypes.weakint [59, 10]
61 Ops.ADD dtypes.weakint [60, 14]
62 Ops.INDEX dtypes.f32 [57, 61]
63 Ops.REDUCE dtypes.f32 [62, 58] (Ops.MAX, 0)
64 Ops.CONST dtypes.weakfloat [] -1.0
65 Ops.MUL dtypes.f32 [63, 64]
66 Ops.STORE dtypes.void [56, 65]
67 Ops.END dtypes.void [66, 12, 8, 3]
68 Ops.SINK dtypes.void [67] KernelInfo()
69 Ops.CONST dtypes.weakint [] 2048
70 Ops.SHRINK dtypes.i8 [42, 69, 13]
71 Ops.BITCAST dtypes.f32 [70] dtypes.f32
72 Ops.CALL dtypes.void [68, 71, 46] CallInfo()
73 Ops.PARAM dtypes.f32 [22] ParamArg(slot=2, dtype=dtypes.f32)
74 Ops.INDEX dtypes.f32 [73, 55]
75 Ops.ADD dtypes.f32 [62, 74]
76 Ops.CONST dtypes.weakfloat [] 1.4426950408889634
77 Ops.MUL dtypes.f32 [75, 76]
78 Ops.EXP2 dtypes.f32 [77]
79 Ops.REDUCE dtypes.f32 [78, 58] (Ops.ADD, 0)
80 Ops.RECIP dtypes.f32 [79]
81 Ops.STORE dtypes.void [56, 80]
82 Ops.END dtypes.void [81, 12, 8, 3]
83 Ops.SINK dtypes.void [82] KernelInfo()
84 Ops.CONST dtypes.weakint [] 2304
85 Ops.SHRINK dtypes.i8 [42, 84, 13]
86 Ops.BITCAST dtypes.f32 [85] dtypes.f32
87 Ops.CALL dtypes.void [83, 86, 46, 71] CallInfo()
88 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 2)
89 Ops.MUL dtypes.weakint [88, 2]
90 Ops.ADD dtypes.weakint [89, 3]
91 Ops.ADD dtypes.weakint [90, 25]
92 Ops.RANGE dtypes.weakint [7] (AxisType.WEAK, 0)
93 Ops.MUL dtypes.weakint [92, 13]
94 Ops.ADD dtypes.weakint [91, 93]
95 Ops.INDEX dtypes.f32 [1, 94]
96 Ops.INDEX dtypes.f32 [57, 94]
97 Ops.MUL dtypes.weakint [12, 2]
98 Ops.ADD dtypes.weakint [97, 88]
99 Ops.MUL dtypes.weakint [92, 53]
100 Ops.ADD dtypes.weakint [98, 99]
101 Ops.INDEX dtypes.f32 [73, 100]
102 Ops.ADD dtypes.f32 [96, 101]
103 Ops.MUL dtypes.f32 [102, 76]
104 Ops.EXP2 dtypes.f32 [103]
105 Ops.PARAM dtypes.f32 [22] ParamArg(slot=3, dtype=dtypes.f32)
106 Ops.INDEX dtypes.f32 [105, 100]
107 Ops.MUL dtypes.f32 [104, 106]
108 Ops.STORE dtypes.void [95, 107]
109 Ops.END dtypes.void [108, 92, 12, 88, 3]
110 Ops.SINK dtypes.void [109] KernelInfo()
111 Ops.SHRINK dtypes.i8 [42, 44, 44]
112 Ops.BITCAST dtypes.f32 [111] dtypes.f32
113 Ops.CALL dtypes.void [110, 112, 46, 71, 86] CallInfo()
114 Ops.PARAM dtypes.f32 [13] ParamArg(slot=0, dtype=dtypes.f32)
115 Ops.RANGE dtypes.weakint [18] (AxisType.WEAK, 4)
116 Ops.ADD dtypes.weakint [19, 115]
117 Ops.ADD dtypes.weakint [116, 23]
118 Ops.ADD dtypes.weakint [117, 25]
119 Ops.INDEX dtypes.f32 [114, 118]
120 Ops.MUL dtypes.weakint [58, 18]
121 Ops.ADD dtypes.weakint [120, 115]
122 Ops.ADD dtypes.weakint [121, 23]
123 Ops.ADD dtypes.weakint [122, 25]
124 Ops.INDEX dtypes.f32 [28, 123]
125 Ops.MUL dtypes.f32 [62, 124]
126 Ops.REDUCE dtypes.f32 [125, 58] (Ops.ADD, 0)
127 Ops.STORE dtypes.void [119, 126]
128 Ops.END dtypes.void [127, 12, 8, 3, 115]
129 Ops.SINK dtypes.void [128] KernelInfo()
130 Ops.EXTERN dtypes.f32 [13] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
131 Ops.EXTERN dtypes.f32 [13] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
132 Ops.CALL dtypes.void [129, 130, 112, 131] CallInfo()
133 Ops.LINEAR dtypes.void [49, 72, 87, 113, 132]

