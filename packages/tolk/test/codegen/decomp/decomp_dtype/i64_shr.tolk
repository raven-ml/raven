# tolk D342 golden=d288467ba39880b3b10b18038d92aad9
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
11 Ops.CONST dtypes.weakint [] 5
12 Ops.SHR dtypes.i64 [10, 11]
13 Ops.STORE dtypes.void [7, 12]
14 Ops.CONST dtypes.weakint [] 1
15 Ops.ADD dtypes.i32 [6, 14]
16 Ops.INDEX dtypes.i64 [2, 15]
17 Ops.INDEX dtypes.i64 [8, 15]
18 Ops.LOAD dtypes.i64 [17]
19 Ops.SHR dtypes.i64 [18, 11]
20 Ops.STORE dtypes.void [16, 19]
21 Ops.ADD dtypes.i32 [6, 3]
22 Ops.INDEX dtypes.i64 [2, 21]
23 Ops.INDEX dtypes.i64 [8, 21]
24 Ops.LOAD dtypes.i64 [23]
25 Ops.SHR dtypes.i64 [24, 11]
26 Ops.STORE dtypes.void [22, 25]
27 Ops.CONST dtypes.weakint [] 3
28 Ops.ADD dtypes.i32 [6, 27]
29 Ops.INDEX dtypes.i64 [2, 28]
30 Ops.INDEX dtypes.i64 [8, 28]
31 Ops.LOAD dtypes.i64 [30]
32 Ops.SHR dtypes.i64 [31, 11]
33 Ops.STORE dtypes.void [29, 32]
34 Ops.AFTER dtypes.void [0, 13, 20, 26, 33]
35 Ops.END dtypes.void [34, 5]
36 Ops.SINK dtypes.void [35] KernelInfo(name="E_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)),), optimized=True)
37 Ops.CONST dtypes.weakint [] 16
38 Ops.PARAM dtypes.i32 [37] ParamArg(slot=0, dtype=dtypes.i32)
39 Ops.MUL dtypes.i32 [6, 3]
40 Ops.CONST dtypes.weakint [] 0
41 Ops.ADD dtypes.i32 [39, 40]
42 Ops.INDEX dtypes.i32 [38, 41]
43 Ops.CAST dtypes.i32 [11] dtypes.i32
44 Ops.CAST dtypes.i32 [40] dtypes.i32
45 Ops.STACK dtypes.i32 [43, 44]
46 Ops.INDEX dtypes.i32 [45, 14]
47 Ops.CMPLT dtypes.bool [46, 44]
48 Ops.CMPEQ dtypes.bool [46, 44]
49 Ops.INDEX dtypes.i32 [45, 40]
50 Ops.BITCAST dtypes.u32 [49] dtypes.u32
51 Ops.CONST dtypes.weakint [] 64
52 Ops.CAST dtypes.i32 [51] dtypes.i32
53 Ops.BITCAST dtypes.u32 [52] dtypes.u32
54 Ops.CMPLT dtypes.bool [50, 53]
55 Ops.AND dtypes.bool [48, 54]
56 Ops.OR dtypes.bool [47, 55]
57 Ops.CONST dtypes.weakint [] 32
58 Ops.CMPLT dtypes.bool [49, 57]
59 Ops.CONST dtypes.bool [] False
60 Ops.CMPEQ dtypes.bool [58, 59]
61 Ops.PARAM dtypes.i32 [37] ParamArg(slot=1, dtype=dtypes.i32)
62 Ops.INDEX dtypes.i32 [61, 41]
63 Ops.LOAD dtypes.i32 [62]
64 Ops.ADD dtypes.i32 [39, 14]
65 Ops.INDEX dtypes.i32 [61, 64]
66 Ops.LOAD dtypes.i32 [65]
67 Ops.STACK dtypes.i32 [63, 66]
68 Ops.INDEX dtypes.i32 [67, 14]
69 Ops.CONST dtypes.weakint [] 31
70 Ops.AND dtypes.i32 [49, 69]
71 Ops.SHR dtypes.i32 [68, 70]
72 Ops.INDEX dtypes.i32 [67, 40]
73 Ops.BITCAST dtypes.u32 [72] dtypes.u32
74 Ops.CAST dtypes.u32 [70] dtypes.u32
75 Ops.SHR dtypes.u32 [73, 74]
76 Ops.BITCAST dtypes.u32 [68] dtypes.u32
77 Ops.SHL dtypes.u32 [76, 14]
78 Ops.CONST dtypes.weakint [] 4294967295
79 Ops.MUL dtypes.u32 [74, 78]
80 Ops.ADD dtypes.u32 [69, 79]
81 Ops.SHL dtypes.u32 [77, 80]
82 Ops.OR dtypes.u32 [75, 81]
83 Ops.BITCAST dtypes.i32 [82] dtypes.i32
84 Ops.WHERE dtypes.i32 [60, 71, 83]
85 Ops.SHR dtypes.i32 [68, 69]
86 Ops.WHERE dtypes.i32 [56, 84, 85]
87 Ops.WHERE dtypes.i32 [60, 85, 71]
88 Ops.WHERE dtypes.i32 [56, 87, 85]
89 Ops.STACK dtypes.i32 [86, 88]
90 Ops.INDEX dtypes.i32 [89, 40]
91 Ops.STORE dtypes.void [42, 90]
92 Ops.INDEX dtypes.i32 [38, 64]
93 Ops.INDEX dtypes.i32 [89, 14]
94 Ops.STORE dtypes.void [92, 93]
95 Ops.AFTER dtypes.void [0, 91, 94]
96 Ops.MUL dtypes.i32 [15, 3]
97 Ops.ADD dtypes.i32 [96, 40]
98 Ops.INDEX dtypes.i32 [38, 97]
99 Ops.INDEX dtypes.i32 [61, 97]
100 Ops.LOAD dtypes.i32 [99]
101 Ops.ADD dtypes.i32 [96, 14]
102 Ops.INDEX dtypes.i32 [61, 101]
103 Ops.LOAD dtypes.i32 [102]
104 Ops.STACK dtypes.i32 [100, 103]
105 Ops.INDEX dtypes.i32 [104, 14]
106 Ops.SHR dtypes.i32 [105, 70]
107 Ops.INDEX dtypes.i32 [104, 40]
108 Ops.BITCAST dtypes.u32 [107] dtypes.u32
109 Ops.SHR dtypes.u32 [108, 74]
110 Ops.BITCAST dtypes.u32 [105] dtypes.u32
111 Ops.SHL dtypes.u32 [110, 14]
112 Ops.SHL dtypes.u32 [111, 80]
113 Ops.OR dtypes.u32 [109, 112]
114 Ops.BITCAST dtypes.i32 [113] dtypes.i32
115 Ops.WHERE dtypes.i32 [60, 106, 114]
116 Ops.SHR dtypes.i32 [105, 69]
117 Ops.WHERE dtypes.i32 [56, 115, 116]
118 Ops.WHERE dtypes.i32 [60, 116, 106]
119 Ops.WHERE dtypes.i32 [56, 118, 116]
120 Ops.STACK dtypes.i32 [117, 119]
121 Ops.INDEX dtypes.i32 [120, 40]
122 Ops.STORE dtypes.void [98, 121]
123 Ops.INDEX dtypes.i32 [38, 101]
124 Ops.INDEX dtypes.i32 [120, 14]
125 Ops.STORE dtypes.void [123, 124]
126 Ops.AFTER dtypes.void [0, 122, 125]
127 Ops.MUL dtypes.i32 [21, 3]
128 Ops.ADD dtypes.i32 [127, 40]
129 Ops.INDEX dtypes.i32 [38, 128]
130 Ops.INDEX dtypes.i32 [61, 128]
131 Ops.LOAD dtypes.i32 [130]
132 Ops.ADD dtypes.i32 [127, 14]
133 Ops.INDEX dtypes.i32 [61, 132]
134 Ops.LOAD dtypes.i32 [133]
135 Ops.STACK dtypes.i32 [131, 134]
136 Ops.INDEX dtypes.i32 [135, 14]
137 Ops.SHR dtypes.i32 [136, 70]
138 Ops.INDEX dtypes.i32 [135, 40]
139 Ops.BITCAST dtypes.u32 [138] dtypes.u32
140 Ops.SHR dtypes.u32 [139, 74]
141 Ops.BITCAST dtypes.u32 [136] dtypes.u32
142 Ops.SHL dtypes.u32 [141, 14]
143 Ops.SHL dtypes.u32 [142, 80]
144 Ops.OR dtypes.u32 [140, 143]
145 Ops.BITCAST dtypes.i32 [144] dtypes.i32
146 Ops.WHERE dtypes.i32 [60, 137, 145]
147 Ops.SHR dtypes.i32 [136, 69]
148 Ops.WHERE dtypes.i32 [56, 146, 147]
149 Ops.WHERE dtypes.i32 [60, 147, 137]
150 Ops.WHERE dtypes.i32 [56, 149, 147]
151 Ops.STACK dtypes.i32 [148, 150]
152 Ops.INDEX dtypes.i32 [151, 40]
153 Ops.STORE dtypes.void [129, 152]
154 Ops.INDEX dtypes.i32 [38, 132]
155 Ops.INDEX dtypes.i32 [151, 14]
156 Ops.STORE dtypes.void [154, 155]
157 Ops.AFTER dtypes.void [0, 153, 156]
158 Ops.MUL dtypes.i32 [28, 3]
159 Ops.ADD dtypes.i32 [158, 40]
160 Ops.INDEX dtypes.i32 [38, 159]
161 Ops.INDEX dtypes.i32 [61, 159]
162 Ops.LOAD dtypes.i32 [161]
163 Ops.ADD dtypes.i32 [158, 14]
164 Ops.INDEX dtypes.i32 [61, 163]
165 Ops.LOAD dtypes.i32 [164]
166 Ops.STACK dtypes.i32 [162, 165]
167 Ops.INDEX dtypes.i32 [166, 14]
168 Ops.SHR dtypes.i32 [167, 70]
169 Ops.INDEX dtypes.i32 [166, 40]
170 Ops.BITCAST dtypes.u32 [169] dtypes.u32
171 Ops.SHR dtypes.u32 [170, 74]
172 Ops.BITCAST dtypes.u32 [167] dtypes.u32
173 Ops.SHL dtypes.u32 [172, 14]
174 Ops.SHL dtypes.u32 [173, 80]
175 Ops.OR dtypes.u32 [171, 174]
176 Ops.BITCAST dtypes.i32 [175] dtypes.i32
177 Ops.WHERE dtypes.i32 [60, 168, 176]
178 Ops.SHR dtypes.i32 [167, 69]
179 Ops.WHERE dtypes.i32 [56, 177, 178]
180 Ops.WHERE dtypes.i32 [60, 178, 168]
181 Ops.WHERE dtypes.i32 [56, 180, 178]
182 Ops.STACK dtypes.i32 [179, 181]
183 Ops.INDEX dtypes.i32 [182, 40]
184 Ops.STORE dtypes.void [160, 183]
185 Ops.INDEX dtypes.i32 [38, 163]
186 Ops.INDEX dtypes.i32 [182, 14]
187 Ops.STORE dtypes.void [185, 186]
188 Ops.AFTER dtypes.void [0, 184, 187]
189 Ops.AFTER dtypes.void [0, 95, 126, 157, 188]
190 Ops.END dtypes.void [189, 5]
191 Ops.SINK dtypes.void [190] KernelInfo(name="E_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)),), optimized=True)
192 Ops.SINK dtypes.void [36, 191]

