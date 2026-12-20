# tolk D80 D151 D574 golden=af1c39404817d8d6121d1fcd5c1b97a2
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
26 Ops.SHR dtypes.u32 [15, 23]
27 Ops.CONST dtypes.weakint [] 3
28 Ops.CAST dtypes.u32 [27] dtypes.u32
29 Ops.MUL dtypes.u32 [26, 28]
30 Ops.SHL dtypes.u32 [29, 23]
31 Ops.BITCAST dtypes.i32 [30] dtypes.i32
32 Ops.ADD dtypes.i32 [25, 31]
33 Ops.CAST dtypes.u32 [32] dtypes.u32
34 Ops.MUL dtypes.u32 [18, 28]
35 Ops.BITCAST dtypes.i32 [34] dtypes.i32
36 Ops.CAST dtypes.u32 [35] dtypes.u32
37 Ops.ADD dtypes.u32 [33, 36]
38 Ops.CAST dtypes.i32 [37] dtypes.i32
39 Ops.CAST dtypes.u32 [38] dtypes.u32
40 Ops.CAST dtypes.u32 [8] dtypes.u32
41 Ops.ADD dtypes.u32 [39, 40]
42 Ops.CAST dtypes.i32 [41] dtypes.i32
43 Ops.STORE dtypes.void [11, 42]
44 Ops.ADD dtypes.i32 [10, 9]
45 Ops.INDEX dtypes.i32 [2, 44]
46 Ops.CAST dtypes.i32 [19] dtypes.i32
47 Ops.SHR dtypes.u32 [29, 23]
48 Ops.BITCAST dtypes.i32 [47] dtypes.i32
49 Ops.ADD dtypes.i32 [46, 48]
50 Ops.ADD dtypes.i32 [49, 46]
51 Ops.CAST dtypes.u32 [50] dtypes.u32
52 Ops.MUL dtypes.u32 [26, 20]
53 Ops.BITCAST dtypes.i32 [52] dtypes.i32
54 Ops.MUL dtypes.i32 [14, 46]
55 Ops.ADD dtypes.i32 [53, 54]
56 Ops.INDEX dtypes.i32 [12, 44]
57 Ops.LOAD dtypes.i32 [56]
58 Ops.CAST dtypes.u32 [57] dtypes.u32
59 Ops.MUL dtypes.u32 [58, 28]
60 Ops.CAST dtypes.i32 [59] dtypes.i32
61 Ops.ADD dtypes.i32 [55, 60]
62 Ops.CAST dtypes.u32 [61] dtypes.u32
63 Ops.ADD dtypes.u32 [51, 62]
64 Ops.CAST dtypes.i32 [63] dtypes.i32
65 Ops.CAST dtypes.u32 [64] dtypes.u32
66 Ops.BITCAST dtypes.u32 [38] dtypes.u32
67 Ops.BITCAST dtypes.u32 [32] dtypes.u32
68 Ops.CMPLT dtypes.bool [66, 67]
69 Ops.CAST dtypes.i32 [68] dtypes.i32
70 Ops.CAST dtypes.u32 [69] dtypes.u32
71 Ops.ADD dtypes.u32 [65, 70]
72 Ops.CAST dtypes.i32 [71] dtypes.i32
73 Ops.ADD dtypes.i32 [72, 46]
74 Ops.CAST dtypes.u32 [73] dtypes.u32
75 Ops.BITCAST dtypes.u32 [42] dtypes.u32
76 Ops.CMPLT dtypes.bool [75, 66]
77 Ops.CAST dtypes.i32 [76] dtypes.i32
78 Ops.CAST dtypes.u32 [77] dtypes.u32
79 Ops.ADD dtypes.u32 [74, 78]
80 Ops.CAST dtypes.i32 [79] dtypes.i32
81 Ops.STORE dtypes.void [45, 80]
82 Ops.AFTER dtypes.void [0, 43, 81]
83 Ops.END dtypes.void [82, 6]
84 Ops.SINK dtypes.void [83] KernelInfo(name="E_16", optimized=True, split=(16, 2, 3))
85 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8, name="args")
86 Ops.BITCAST dtypes.u64 [85] dtypes.u64
87 Ops.INDEX dtypes.u64 [86, 46]
88 Ops.LOAD dtypes.u64 [87]
89 Ops.REFPARAM dtypes.i32 [1, 88] ParamArg(slot=0, dtype=dtypes.i32)
90 Ops.BITCAST dtypes.i32 [85] dtypes.i32
91 Ops.CONST dtypes.weakint [] 4
92 Ops.CAST dtypes.i32 [91] dtypes.i32
93 Ops.INDEX dtypes.i32 [90, 92]
94 Ops.LOAD dtypes.i32 [93]
95 Ops.CONST dtypes.weakint [] 5
96 Ops.CAST dtypes.i32 [95] dtypes.i32
97 Ops.INDEX dtypes.i32 [90, 96]
98 Ops.LOAD dtypes.i32 [97]
99 Ops.SUB dtypes.i32 [98, 94]
100 Ops.RANGE dtypes.i32 [99] (AxisType.WEAK, 0)
101 Ops.ADD dtypes.i32 [94, 100]
102 Ops.SHL dtypes.i32 [101, 9]
103 Ops.INDEX dtypes.i32 [89, 102]
104 Ops.INDEX dtypes.u64 [86, 9]
105 Ops.LOAD dtypes.u64 [104]
106 Ops.REFPARAM dtypes.i32 [1, 105] ParamArg(slot=1, dtype=dtypes.i32)
107 Ops.INDEX dtypes.i32 [106, 102]
108 Ops.LOAD dtypes.i32 [107]
109 Ops.BITCAST dtypes.u32 [108] dtypes.u32
110 Ops.AND dtypes.u32 [109, 17]
111 Ops.MUL dtypes.u32 [110, 20]
112 Ops.SHL dtypes.u32 [111, 23]
113 Ops.BITCAST dtypes.i32 [112] dtypes.i32
114 Ops.SHR dtypes.u32 [109, 23]
115 Ops.MUL dtypes.u32 [114, 28]
116 Ops.SHL dtypes.u32 [115, 23]
117 Ops.BITCAST dtypes.i32 [116] dtypes.i32
118 Ops.ADD dtypes.i32 [113, 117]
119 Ops.CAST dtypes.u32 [118] dtypes.u32
120 Ops.MUL dtypes.u32 [110, 28]
121 Ops.BITCAST dtypes.i32 [120] dtypes.i32
122 Ops.CAST dtypes.u32 [121] dtypes.u32
123 Ops.ADD dtypes.u32 [119, 122]
124 Ops.CAST dtypes.i32 [123] dtypes.i32
125 Ops.CAST dtypes.u32 [124] dtypes.u32
126 Ops.ADD dtypes.u32 [125, 40]
127 Ops.CAST dtypes.i32 [126] dtypes.i32
128 Ops.STORE dtypes.void [103, 127]
129 Ops.ADD dtypes.i32 [102, 9]
130 Ops.INDEX dtypes.i32 [89, 129]
131 Ops.SHR dtypes.u32 [115, 23]
132 Ops.BITCAST dtypes.i32 [131] dtypes.i32
133 Ops.ADD dtypes.i32 [46, 132]
134 Ops.ADD dtypes.i32 [133, 46]
135 Ops.CAST dtypes.u32 [134] dtypes.u32
136 Ops.MUL dtypes.u32 [114, 20]
137 Ops.BITCAST dtypes.i32 [136] dtypes.i32
138 Ops.MUL dtypes.i32 [108, 46]
139 Ops.ADD dtypes.i32 [137, 138]
140 Ops.INDEX dtypes.i32 [106, 129]
141 Ops.LOAD dtypes.i32 [140]
142 Ops.CAST dtypes.u32 [141] dtypes.u32
143 Ops.MUL dtypes.u32 [142, 28]
144 Ops.CAST dtypes.i32 [143] dtypes.i32
145 Ops.ADD dtypes.i32 [139, 144]
146 Ops.CAST dtypes.u32 [145] dtypes.u32
147 Ops.ADD dtypes.u32 [135, 146]
148 Ops.CAST dtypes.i32 [147] dtypes.i32
149 Ops.CAST dtypes.u32 [148] dtypes.u32
150 Ops.BITCAST dtypes.u32 [124] dtypes.u32
151 Ops.BITCAST dtypes.u32 [118] dtypes.u32
152 Ops.CMPLT dtypes.bool [150, 151]
153 Ops.CAST dtypes.i32 [152] dtypes.i32
154 Ops.CAST dtypes.u32 [153] dtypes.u32
155 Ops.ADD dtypes.u32 [149, 154]
156 Ops.CAST dtypes.i32 [155] dtypes.i32
157 Ops.ADD dtypes.i32 [156, 46]
158 Ops.CAST dtypes.u32 [157] dtypes.u32
159 Ops.BITCAST dtypes.u32 [127] dtypes.u32
160 Ops.CMPLT dtypes.bool [159, 150]
161 Ops.CAST dtypes.i32 [160] dtypes.i32
162 Ops.CAST dtypes.u32 [161] dtypes.u32
163 Ops.ADD dtypes.u32 [158, 162]
164 Ops.CAST dtypes.i32 [163] dtypes.i32
165 Ops.STORE dtypes.void [130, 164]
166 Ops.AFTER dtypes.void [0, 128, 165]
167 Ops.END dtypes.void [166, 100]
168 Ops.SINK dtypes.void [167] KernelInfo(name="E_16", estimates=Estimates(ops=384, lds=256, mem=256), optimized=True, split=(16, 2, 3))
169 Ops.LINEAR dtypes.void [1, 85, 86, 19, 46, 87, 88, 90, 91, 92, 93, 94, 95, 96, 97, 98, 8, 9, 104, 105, 0, 89, 99, 106, 16, 17, 20, 22, 23, 27, 28, 40, 100, 101, 102, 107, 108, 129, 140, 141, 103, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 128, 165, 166, 167, 168]
170 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = ((val1+Lidx0)<<1);\n    int val4 = (*(((int*)(val3))+alu0));\n    int alu1 = (alu0+1);\n    int val5 = (*(((int*)(val3))+alu1));\n    unsigned int cast0 = __builtin_bit_cast(unsigned int, (int)(val4));\n    unsigned int alu2 = (cast0&65535u);\n    unsigned int alu3 = (cast0>>16u);\n    unsigned int alu4 = (alu3*3u);\n    int alu5 = (__builtin_bit_cast(int, (unsigned int)(((alu2*0u)<<16u)))+__builtin_bit_cast(int, (unsigned int)((alu4<<16u))));\n    int cast1 = ((int)((((unsigned int)(alu5))+((unsigned int)(__builtin_bit_cast(int, (unsigned int)((alu2*3u))))))));\n    int cast2 = ((int)((((unsigned int)(cast1))+1u)));\n    unsigned int cast3 = __builtin_bit_cast(unsigned int, (int)(cast1));\n    *(((int*)(val0))+alu0) = cast2;\n    *(((int*)(val0))+alu1) = ((int)((((unsigned int)((((int)((((unsigned int)(((int)((((unsigned int)((0+__builtin_bit_cast(int, (unsigned int)((alu4>>16u)))+0)))+((unsigned int)((__builtin_bit_cast(int, (unsigned int)((alu3*0u)))+(val4*0)+((int)((((unsigned int)(val5))*3u)))))))))))+((unsigned int)(((int)((cast3<__builtin_bit_cast(unsigned int, (int)(alu5))))))))))+0)))+((unsigned int)(((int)((__builtin_bit_cast(unsigned int, (int)(cast2))<cast3))))))));\n  }\n}\n"
171 Ops.PROGRAM dtypes.void [168, 169, 170] ProgramInfo(global_size=(16, 1, 1), params=(%2, %12, %3, %4), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
172 Ops.SINK dtypes.void [84, 171]

