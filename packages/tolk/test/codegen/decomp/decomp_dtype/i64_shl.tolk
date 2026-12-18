# tolk D342 golden=779714a6b73ef2405eefc045b0b3794a
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 8
2 Ops.PARAM dtypes.i64 [1] ParamArg(slot=0, dtype=dtypes.i64)
3 Ops.CONST dtypes.weakint [] 2
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.RANGE dtypes.i32 [4] (AxisType.WEAK, 0)
6 Ops.SHL dtypes.i32 [5, 3]
7 Ops.INDEX dtypes.i64 [2, 6]
8 Ops.PARAM dtypes.i64 [1] ParamArg(slot=1, dtype=dtypes.i64)
9 Ops.INDEX dtypes.i64 [8, 6]
10 Ops.LOAD dtypes.i64 [9]
11 Ops.CONST dtypes.weakint [] 3
12 Ops.SHL dtypes.i64 [10, 11]
13 Ops.STORE dtypes.void [7, 12]
14 Ops.CONST dtypes.weakint [] 1
15 Ops.ADD dtypes.i32 [6, 14]
16 Ops.INDEX dtypes.i64 [2, 15]
17 Ops.INDEX dtypes.i64 [8, 15]
18 Ops.LOAD dtypes.i64 [17]
19 Ops.SHL dtypes.i64 [18, 11]
20 Ops.STORE dtypes.void [16, 19]
21 Ops.ADD dtypes.i32 [6, 3]
22 Ops.INDEX dtypes.i64 [2, 21]
23 Ops.INDEX dtypes.i64 [8, 21]
24 Ops.LOAD dtypes.i64 [23]
25 Ops.SHL dtypes.i64 [24, 11]
26 Ops.STORE dtypes.void [22, 25]
27 Ops.ADD dtypes.i32 [6, 11]
28 Ops.INDEX dtypes.i64 [2, 27]
29 Ops.INDEX dtypes.i64 [8, 27]
30 Ops.LOAD dtypes.i64 [29]
31 Ops.SHL dtypes.i64 [30, 11]
32 Ops.STORE dtypes.void [28, 31]
33 Ops.AFTER dtypes.void [0, 13, 20, 26, 32]
34 Ops.END dtypes.void [33, 5]
35 Ops.SINK dtypes.void [34] KernelInfo(name="E_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)),), optimized=True)
36 Ops.CONST dtypes.weakint [] 16
37 Ops.PARAM dtypes.i32 [36] ParamArg(slot=0, dtype=dtypes.i32)
38 Ops.MUL dtypes.i32 [6, 3]
39 Ops.CONST dtypes.weakint [] 0
40 Ops.ADD dtypes.i32 [38, 39]
41 Ops.INDEX dtypes.i32 [37, 40]
42 Ops.CAST dtypes.i32 [11] dtypes.i32
43 Ops.CAST dtypes.i32 [39] dtypes.i32
44 Ops.STACK dtypes.i32 [42, 43]
45 Ops.INDEX dtypes.i32 [44, 14]
46 Ops.CMPLT dtypes.bool [45, 43]
47 Ops.CMPEQ dtypes.bool [45, 43]
48 Ops.INDEX dtypes.i32 [44, 39]
49 Ops.BITCAST dtypes.u32 [48] dtypes.u32
50 Ops.CONST dtypes.weakint [] 64
51 Ops.CAST dtypes.i32 [50] dtypes.i32
52 Ops.BITCAST dtypes.u32 [51] dtypes.u32
53 Ops.CMPLT dtypes.bool [49, 52]
54 Ops.AND dtypes.bool [47, 53]
55 Ops.OR dtypes.bool [46, 54]
56 Ops.CONST dtypes.weakint [] 32
57 Ops.CMPLT dtypes.bool [48, 56]
58 Ops.CONST dtypes.bool [] False
59 Ops.CMPEQ dtypes.bool [57, 58]
60 Ops.PARAM dtypes.i32 [36] ParamArg(slot=1, dtype=dtypes.i32)
61 Ops.INDEX dtypes.i32 [60, 40]
62 Ops.LOAD dtypes.i32 [61]
63 Ops.ADD dtypes.i32 [38, 14]
64 Ops.INDEX dtypes.i32 [60, 63]
65 Ops.LOAD dtypes.i32 [64]
66 Ops.STACK dtypes.i32 [62, 65]
67 Ops.INDEX dtypes.i32 [66, 39]
68 Ops.BITCAST dtypes.u32 [67] dtypes.u32
69 Ops.CONST dtypes.weakint [] 31
70 Ops.AND dtypes.i32 [48, 69]
71 Ops.CAST dtypes.u32 [70] dtypes.u32
72 Ops.SHL dtypes.u32 [68, 71]
73 Ops.BITCAST dtypes.i32 [72] dtypes.i32
74 Ops.WHERE dtypes.i32 [59, 43, 73]
75 Ops.WHERE dtypes.i32 [55, 74, 43]
76 Ops.INDEX dtypes.i32 [66, 14]
77 Ops.BITCAST dtypes.u32 [76] dtypes.u32
78 Ops.SHL dtypes.u32 [77, 71]
79 Ops.SHR dtypes.u32 [68, 14]
80 Ops.CONST dtypes.weakint [] 4294967295
81 Ops.MUL dtypes.u32 [71, 80]
82 Ops.ADD dtypes.u32 [69, 81]
83 Ops.SHR dtypes.u32 [79, 82]
84 Ops.OR dtypes.u32 [78, 83]
85 Ops.BITCAST dtypes.i32 [84] dtypes.i32
86 Ops.WHERE dtypes.i32 [59, 73, 85]
87 Ops.WHERE dtypes.i32 [55, 86, 43]
88 Ops.STACK dtypes.i32 [75, 87]
89 Ops.INDEX dtypes.i32 [88, 39]
90 Ops.STORE dtypes.void [41, 89]
91 Ops.INDEX dtypes.i32 [37, 63]
92 Ops.INDEX dtypes.i32 [88, 14]
93 Ops.STORE dtypes.void [91, 92]
94 Ops.AFTER dtypes.void [0, 90, 93]
95 Ops.MUL dtypes.i32 [15, 3]
96 Ops.ADD dtypes.i32 [95, 39]
97 Ops.INDEX dtypes.i32 [37, 96]
98 Ops.INDEX dtypes.i32 [60, 96]
99 Ops.LOAD dtypes.i32 [98]
100 Ops.ADD dtypes.i32 [95, 14]
101 Ops.INDEX dtypes.i32 [60, 100]
102 Ops.LOAD dtypes.i32 [101]
103 Ops.STACK dtypes.i32 [99, 102]
104 Ops.INDEX dtypes.i32 [103, 39]
105 Ops.BITCAST dtypes.u32 [104] dtypes.u32
106 Ops.SHL dtypes.u32 [105, 71]
107 Ops.BITCAST dtypes.i32 [106] dtypes.i32
108 Ops.WHERE dtypes.i32 [59, 43, 107]
109 Ops.WHERE dtypes.i32 [55, 108, 43]
110 Ops.INDEX dtypes.i32 [103, 14]
111 Ops.BITCAST dtypes.u32 [110] dtypes.u32
112 Ops.SHL dtypes.u32 [111, 71]
113 Ops.SHR dtypes.u32 [105, 14]
114 Ops.SHR dtypes.u32 [113, 82]
115 Ops.OR dtypes.u32 [112, 114]
116 Ops.BITCAST dtypes.i32 [115] dtypes.i32
117 Ops.WHERE dtypes.i32 [59, 107, 116]
118 Ops.WHERE dtypes.i32 [55, 117, 43]
119 Ops.STACK dtypes.i32 [109, 118]
120 Ops.INDEX dtypes.i32 [119, 39]
121 Ops.STORE dtypes.void [97, 120]
122 Ops.INDEX dtypes.i32 [37, 100]
123 Ops.INDEX dtypes.i32 [119, 14]
124 Ops.STORE dtypes.void [122, 123]
125 Ops.AFTER dtypes.void [0, 121, 124]
126 Ops.MUL dtypes.i32 [21, 3]
127 Ops.ADD dtypes.i32 [126, 39]
128 Ops.INDEX dtypes.i32 [37, 127]
129 Ops.INDEX dtypes.i32 [60, 127]
130 Ops.LOAD dtypes.i32 [129]
131 Ops.ADD dtypes.i32 [126, 14]
132 Ops.INDEX dtypes.i32 [60, 131]
133 Ops.LOAD dtypes.i32 [132]
134 Ops.STACK dtypes.i32 [130, 133]
135 Ops.INDEX dtypes.i32 [134, 39]
136 Ops.BITCAST dtypes.u32 [135] dtypes.u32
137 Ops.SHL dtypes.u32 [136, 71]
138 Ops.BITCAST dtypes.i32 [137] dtypes.i32
139 Ops.WHERE dtypes.i32 [59, 43, 138]
140 Ops.WHERE dtypes.i32 [55, 139, 43]
141 Ops.INDEX dtypes.i32 [134, 14]
142 Ops.BITCAST dtypes.u32 [141] dtypes.u32
143 Ops.SHL dtypes.u32 [142, 71]
144 Ops.SHR dtypes.u32 [136, 14]
145 Ops.SHR dtypes.u32 [144, 82]
146 Ops.OR dtypes.u32 [143, 145]
147 Ops.BITCAST dtypes.i32 [146] dtypes.i32
148 Ops.WHERE dtypes.i32 [59, 138, 147]
149 Ops.WHERE dtypes.i32 [55, 148, 43]
150 Ops.STACK dtypes.i32 [140, 149]
151 Ops.INDEX dtypes.i32 [150, 39]
152 Ops.STORE dtypes.void [128, 151]
153 Ops.INDEX dtypes.i32 [37, 131]
154 Ops.INDEX dtypes.i32 [150, 14]
155 Ops.STORE dtypes.void [153, 154]
156 Ops.AFTER dtypes.void [0, 152, 155]
157 Ops.MUL dtypes.i32 [27, 3]
158 Ops.ADD dtypes.i32 [157, 39]
159 Ops.INDEX dtypes.i32 [37, 158]
160 Ops.INDEX dtypes.i32 [60, 158]
161 Ops.LOAD dtypes.i32 [160]
162 Ops.ADD dtypes.i32 [157, 14]
163 Ops.INDEX dtypes.i32 [60, 162]
164 Ops.LOAD dtypes.i32 [163]
165 Ops.STACK dtypes.i32 [161, 164]
166 Ops.INDEX dtypes.i32 [165, 39]
167 Ops.BITCAST dtypes.u32 [166] dtypes.u32
168 Ops.SHL dtypes.u32 [167, 71]
169 Ops.BITCAST dtypes.i32 [168] dtypes.i32
170 Ops.WHERE dtypes.i32 [59, 43, 169]
171 Ops.WHERE dtypes.i32 [55, 170, 43]
172 Ops.INDEX dtypes.i32 [165, 14]
173 Ops.BITCAST dtypes.u32 [172] dtypes.u32
174 Ops.SHL dtypes.u32 [173, 71]
175 Ops.SHR dtypes.u32 [167, 14]
176 Ops.SHR dtypes.u32 [175, 82]
177 Ops.OR dtypes.u32 [174, 176]
178 Ops.BITCAST dtypes.i32 [177] dtypes.i32
179 Ops.WHERE dtypes.i32 [59, 169, 178]
180 Ops.WHERE dtypes.i32 [55, 179, 43]
181 Ops.STACK dtypes.i32 [171, 180]
182 Ops.INDEX dtypes.i32 [181, 39]
183 Ops.STORE dtypes.void [159, 182]
184 Ops.INDEX dtypes.i32 [37, 162]
185 Ops.INDEX dtypes.i32 [181, 14]
186 Ops.STORE dtypes.void [184, 185]
187 Ops.AFTER dtypes.void [0, 183, 186]
188 Ops.AFTER dtypes.void [0, 94, 125, 156, 187]
189 Ops.END dtypes.void [188, 5]
190 Ops.SINK dtypes.void [189] KernelInfo(name="E_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)),), optimized=True)
191 Ops.SINK dtypes.void [35, 190]

