# tolk D80 D151 golden=af1c39404817d8d6121d1fcd5c1b97a2
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 32
2 Ops.PARAM dtypes.i32 [1] ParamArg(slot=0, dtype=dtypes.i32)
3 Ops.PARAM dtypes.i32 [0] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(0, 16), name="block_lo", addrspace=AddrSpace.ALU)
4 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 16), name="block_hi", addrspace=AddrSpace.ALU)
5 Ops.SUB dtypes.i32 [4, 3]
6 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 0)
7 Ops.ADD dtypes.i32 [3, 6]
8 Ops.CONST dtypes.weakint [] 1
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SHL dtypes.i32 [7, 9]
11 Ops.INDEX dtypes.i32 [2, 10]
12 Ops.PARAM dtypes.i32 [1] ParamArg(slot=1, dtype=dtypes.i32)
13 Ops.INDEX dtypes.i32 [12, 10]
14 Ops.LOAD dtypes.i32 [13]
15 Ops.BITCAST dtypes.u32 [14] dtypes.u32
16 Ops.CONST dtypes.weakint [] 65535
17 Ops.CAST dtypes.u32 [16] dtypes.u32
18 Ops.AND dtypes.u32 [15, 17]
19 Ops.CONST dtypes.weakint [] 0
20 Ops.CAST dtypes.u32 [19] dtypes.u32
21 Ops.MUL dtypes.u32 [18, 20]
22 Ops.CONST dtypes.weakint [] 16
23 Ops.CAST dtypes.u32 [22] dtypes.u32
24 Ops.SHL dtypes.u32 [21, 23]
25 Ops.BITCAST dtypes.i32 [24] dtypes.i32
26 Ops.CAST dtypes.u32 [25] dtypes.u32
27 Ops.SHR dtypes.u32 [15, 23]
28 Ops.CONST dtypes.weakint [] 3
29 Ops.CAST dtypes.u32 [28] dtypes.u32
30 Ops.MUL dtypes.u32 [27, 29]
31 Ops.SHL dtypes.u32 [30, 23]
32 Ops.BITCAST dtypes.i32 [31] dtypes.i32
33 Ops.CAST dtypes.u32 [32] dtypes.u32
34 Ops.ADD dtypes.u32 [26, 33]
35 Ops.CAST dtypes.i32 [34] dtypes.i32
36 Ops.CAST dtypes.u32 [35] dtypes.u32
37 Ops.MUL dtypes.u32 [18, 29]
38 Ops.BITCAST dtypes.i32 [37] dtypes.i32
39 Ops.CAST dtypes.u32 [38] dtypes.u32
40 Ops.ADD dtypes.u32 [36, 39]
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.CAST dtypes.u32 [41] dtypes.u32
43 Ops.CAST dtypes.u32 [8] dtypes.u32
44 Ops.ADD dtypes.u32 [42, 43]
45 Ops.CAST dtypes.i32 [44] dtypes.i32
46 Ops.STORE dtypes.void [11, 45]
47 Ops.ADD dtypes.i32 [10, 9]
48 Ops.INDEX dtypes.i32 [2, 47]
49 Ops.CAST dtypes.i32 [19] dtypes.i32
50 Ops.SHR dtypes.u32 [30, 23]
51 Ops.BITCAST dtypes.i32 [50] dtypes.i32
52 Ops.ADD dtypes.i32 [49, 51]
53 Ops.ADD dtypes.i32 [52, 49]
54 Ops.CAST dtypes.u32 [53] dtypes.u32
55 Ops.MUL dtypes.u32 [27, 20]
56 Ops.BITCAST dtypes.i32 [55] dtypes.i32
57 Ops.MUL dtypes.i32 [14, 49]
58 Ops.ADD dtypes.i32 [56, 57]
59 Ops.CAST dtypes.u32 [58] dtypes.u32
60 Ops.INDEX dtypes.i32 [12, 47]
61 Ops.LOAD dtypes.i32 [60]
62 Ops.CAST dtypes.u32 [61] dtypes.u32
63 Ops.MUL dtypes.u32 [62, 29]
64 Ops.CAST dtypes.i32 [63] dtypes.i32
65 Ops.CAST dtypes.u32 [64] dtypes.u32
66 Ops.ADD dtypes.u32 [59, 65]
67 Ops.CAST dtypes.i32 [66] dtypes.i32
68 Ops.CAST dtypes.u32 [67] dtypes.u32
69 Ops.ADD dtypes.u32 [54, 68]
70 Ops.CAST dtypes.i32 [69] dtypes.i32
71 Ops.CAST dtypes.u32 [70] dtypes.u32
72 Ops.BITCAST dtypes.u32 [41] dtypes.u32
73 Ops.BITCAST dtypes.u32 [35] dtypes.u32
74 Ops.CMPLT dtypes.bool [72, 73]
75 Ops.CAST dtypes.i32 [74] dtypes.i32
76 Ops.CAST dtypes.u32 [75] dtypes.u32
77 Ops.ADD dtypes.u32 [71, 76]
78 Ops.CAST dtypes.i32 [77] dtypes.i32
79 Ops.ADD dtypes.i32 [78, 49]
80 Ops.CAST dtypes.u32 [79] dtypes.u32
81 Ops.BITCAST dtypes.u32 [45] dtypes.u32
82 Ops.CMPLT dtypes.bool [81, 72]
83 Ops.CAST dtypes.i32 [82] dtypes.i32
84 Ops.CAST dtypes.u32 [83] dtypes.u32
85 Ops.ADD dtypes.u32 [80, 84]
86 Ops.CAST dtypes.i32 [85] dtypes.i32
87 Ops.STORE dtypes.void [48, 86]
88 Ops.AFTER dtypes.void [0, 46, 87]
89 Ops.END dtypes.void [88, 6]
90 Ops.SINK dtypes.void [89] KernelInfo(name="E_16", optimized=True, split=(16, 2, 3))
91 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8, name="args")
92 Ops.BITCAST dtypes.u64 [91] dtypes.u64
93 Ops.INDEX dtypes.u64 [92, 49]
94 Ops.LOAD dtypes.u64 [93]
95 Ops.REFPARAM dtypes.i32 [1, 94] ParamArg(slot=0, dtype=dtypes.i32)
96 Ops.BITCAST dtypes.i32 [91] dtypes.i32
97 Ops.CONST dtypes.weakint [] 4
98 Ops.CAST dtypes.i32 [97] dtypes.i32
99 Ops.INDEX dtypes.i32 [96, 98]
100 Ops.LOAD dtypes.i32 [99]
101 Ops.CONST dtypes.weakint [] 5
102 Ops.CAST dtypes.i32 [101] dtypes.i32
103 Ops.INDEX dtypes.i32 [96, 102]
104 Ops.LOAD dtypes.i32 [103]
105 Ops.SUB dtypes.i32 [104, 100]
106 Ops.RANGE dtypes.i32 [105] (AxisType.WEAK, 0)
107 Ops.ADD dtypes.i32 [100, 106]
108 Ops.SHL dtypes.i32 [107, 9]
109 Ops.INDEX dtypes.i32 [95, 108]
110 Ops.INDEX dtypes.u64 [92, 9]
111 Ops.LOAD dtypes.u64 [110]
112 Ops.REFPARAM dtypes.i32 [1, 111] ParamArg(slot=1, dtype=dtypes.i32)
113 Ops.INDEX dtypes.i32 [112, 108]
114 Ops.LOAD dtypes.i32 [113]
115 Ops.BITCAST dtypes.u32 [114] dtypes.u32
116 Ops.AND dtypes.u32 [115, 17]
117 Ops.MUL dtypes.u32 [116, 20]
118 Ops.SHL dtypes.u32 [117, 23]
119 Ops.BITCAST dtypes.i32 [118] dtypes.i32
120 Ops.CAST dtypes.u32 [119] dtypes.u32
121 Ops.SHR dtypes.u32 [115, 23]
122 Ops.MUL dtypes.u32 [121, 29]
123 Ops.SHL dtypes.u32 [122, 23]
124 Ops.BITCAST dtypes.i32 [123] dtypes.i32
125 Ops.CAST dtypes.u32 [124] dtypes.u32
126 Ops.ADD dtypes.u32 [120, 125]
127 Ops.CAST dtypes.i32 [126] dtypes.i32
128 Ops.CAST dtypes.u32 [127] dtypes.u32
129 Ops.MUL dtypes.u32 [116, 29]
130 Ops.BITCAST dtypes.i32 [129] dtypes.i32
131 Ops.CAST dtypes.u32 [130] dtypes.u32
132 Ops.ADD dtypes.u32 [128, 131]
133 Ops.CAST dtypes.i32 [132] dtypes.i32
134 Ops.CAST dtypes.u32 [133] dtypes.u32
135 Ops.ADD dtypes.u32 [134, 43]
136 Ops.CAST dtypes.i32 [135] dtypes.i32
137 Ops.STORE dtypes.void [109, 136]
138 Ops.ADD dtypes.i32 [108, 9]
139 Ops.INDEX dtypes.i32 [95, 138]
140 Ops.SHR dtypes.u32 [122, 23]
141 Ops.BITCAST dtypes.i32 [140] dtypes.i32
142 Ops.ADD dtypes.i32 [49, 141]
143 Ops.ADD dtypes.i32 [142, 49]
144 Ops.CAST dtypes.u32 [143] dtypes.u32
145 Ops.MUL dtypes.u32 [121, 20]
146 Ops.BITCAST dtypes.i32 [145] dtypes.i32
147 Ops.MUL dtypes.i32 [114, 49]
148 Ops.ADD dtypes.i32 [146, 147]
149 Ops.CAST dtypes.u32 [148] dtypes.u32
150 Ops.INDEX dtypes.i32 [112, 138]
151 Ops.LOAD dtypes.i32 [150]
152 Ops.CAST dtypes.u32 [151] dtypes.u32
153 Ops.MUL dtypes.u32 [152, 29]
154 Ops.CAST dtypes.i32 [153] dtypes.i32
155 Ops.CAST dtypes.u32 [154] dtypes.u32
156 Ops.ADD dtypes.u32 [149, 155]
157 Ops.CAST dtypes.i32 [156] dtypes.i32
158 Ops.CAST dtypes.u32 [157] dtypes.u32
159 Ops.ADD dtypes.u32 [144, 158]
160 Ops.CAST dtypes.i32 [159] dtypes.i32
161 Ops.CAST dtypes.u32 [160] dtypes.u32
162 Ops.BITCAST dtypes.u32 [133] dtypes.u32
163 Ops.BITCAST dtypes.u32 [127] dtypes.u32
164 Ops.CMPLT dtypes.bool [162, 163]
165 Ops.CAST dtypes.i32 [164] dtypes.i32
166 Ops.CAST dtypes.u32 [165] dtypes.u32
167 Ops.ADD dtypes.u32 [161, 166]
168 Ops.CAST dtypes.i32 [167] dtypes.i32
169 Ops.ADD dtypes.i32 [168, 49]
170 Ops.CAST dtypes.u32 [169] dtypes.u32
171 Ops.BITCAST dtypes.u32 [136] dtypes.u32
172 Ops.CMPLT dtypes.bool [171, 162]
173 Ops.CAST dtypes.i32 [172] dtypes.i32
174 Ops.CAST dtypes.u32 [173] dtypes.u32
175 Ops.ADD dtypes.u32 [170, 174]
176 Ops.CAST dtypes.i32 [175] dtypes.i32
177 Ops.STORE dtypes.void [139, 176]
178 Ops.AFTER dtypes.void [0, 137, 177]
179 Ops.END dtypes.void [178, 106]
180 Ops.SINK dtypes.void [179] KernelInfo(name="E_16", estimates=Estimates(ops=384, lds=256, mem=256), optimized=True, split=(16, 2, 3))
181 Ops.LINEAR dtypes.void [1, 91, 92, 19, 49, 93, 94, 96, 97, 98, 99, 100, 101, 102, 103, 104, 8, 9, 110, 111, 0, 95, 105, 112, 16, 17, 20, 22, 23, 28, 29, 43, 106, 107, 108, 113, 114, 138, 150, 151, 109, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 137, 177, 178, 179, 180]
182 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = ((val1+Lidx0)<<1);\n    int val4 = (*(((int*)(val3))+alu0));\n    int alu1 = (alu0+1);\n    int val5 = (*(((int*)(val3))+alu1));\n    unsigned int cast0 = __builtin_bit_cast(unsigned int, (int)(val4));\n    unsigned int alu2 = (cast0&65535u);\n    unsigned int alu3 = (cast0>>16u);\n    unsigned int alu4 = (alu3*3u);\n    int cast1 = ((int)((((unsigned int)(__builtin_bit_cast(int, (unsigned int)(((alu2*0u)<<16u)))))+((unsigned int)(__builtin_bit_cast(int, (unsigned int)((alu4<<16u))))))));\n    int cast2 = ((int)((((unsigned int)(cast1))+((unsigned int)(__builtin_bit_cast(int, (unsigned int)((alu2*3u))))))));\n    int cast3 = ((int)((((unsigned int)(cast2))+1u)));\n    unsigned int cast4 = __builtin_bit_cast(unsigned int, (int)(cast2));\n    *(((int*)(val0))+alu0) = cast3;\n    *(((int*)(val0))+alu1) = ((int)((((unsigned int)((((int)((((unsigned int)(((int)((((unsigned int)((0+__builtin_bit_cast(int, (unsigned int)((alu4>>16u)))+0)))+((unsigned int)(((int)((((unsigned int)((__builtin_bit_cast(int, (unsigned int)((alu3*0u)))+(val4*0))))+((unsigned int)(((int)((((unsigned int)(val5))*3u)))))))))))))))+((unsigned int)(((int)((cast4<__builtin_bit_cast(unsigned int, (int)(cast1))))))))))+0)))+((unsigned int)(((int)((__builtin_bit_cast(unsigned int, (int)(cast3))<cast4))))))));\n  }\n}\n"
183 Ops.PROGRAM dtypes.void [180, 181, 182] ProgramInfo(global_size=(16, 1, 1), params=(%2, %12, %3, %4), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
184 Ops.SINK dtypes.void [90, 183]

