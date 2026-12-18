# tolk D89 golden=3ddf9fb94aed0634fc11c5e335eda6ae
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 4096
2 Ops.PARAM dtypes.f16 [1] ParamArg(slot=0, dtype=dtypes.f16)
3 Ops.CONST dtypes.weakint [] 32
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.CONST dtypes.weakint [] 4
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHR dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 8
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SHL dtypes.i32 [8, 10]
12 Ops.CONST dtypes.weakint [] 1
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.SHR dtypes.i32 [5, 13]
15 Ops.CONST dtypes.weakint [] 3
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.AND dtypes.i32 [14, 16]
18 Ops.CONST dtypes.weakint [] 6
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.SHL dtypes.i32 [17, 19]
21 Ops.ADD dtypes.i32 [11, 20]
22 Ops.SPECIAL dtypes.i32 [10] "gidx1"
23 Ops.CONST dtypes.weakint [] 9
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.SHL dtypes.i32 [22, 24]
26 Ops.ADD dtypes.i32 [21, 25]
27 Ops.SHR dtypes.i32 [5, 16]
28 Ops.AND dtypes.i32 [27, 13]
29 Ops.CONST dtypes.weakint [] 2
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.SHL dtypes.i32 [28, 30]
32 Ops.SPECIAL dtypes.i32 [10] "gidx0"
33 Ops.SHL dtypes.i32 [32, 16]
34 Ops.ADD dtypes.i32 [31, 33]
35 Ops.AND dtypes.i32 [5, 13]
36 Ops.SHL dtypes.i32 [35, 13]
37 Ops.ADD dtypes.i32 [34, 36]
38 Ops.ADD dtypes.i32 [26, 37]
39 Ops.SHRINK dtypes.f16 [2, 38, 30]
40 Ops.BUFFER dtypes.f32 [29] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
41 Ops.AFTER dtypes.f32 [40, 5, 22, 32]
42 Ops.CONST dtypes.weakint [] 0
43 Ops.CAST dtypes.i32 [42] dtypes.i32
44 Ops.INDEX dtypes.f32 [41, 43]
45 Ops.CONST dtypes.weakfloat [] 0.0
46 Ops.CAST dtypes.f32 [45] dtypes.f32
47 Ops.STORE dtypes.void [44, 46]
48 Ops.INDEX dtypes.f32 [41, 13]
49 Ops.STORE dtypes.void [48, 46]
50 Ops.RANGE dtypes.i32 [7] (AxisType.WEAK, 0)
51 Ops.AFTER dtypes.f32 [40, 47, 49, 50]
52 Ops.INDEX dtypes.f32 [51, 43]
53 Ops.PARAM dtypes.f16 [1] ParamArg(slot=1, dtype=dtypes.f16)
54 Ops.SHL dtypes.i32 [50, 7]
55 Ops.ADD dtypes.i32 [31, 54]
56 Ops.ADD dtypes.i32 [55, 36]
57 Ops.ADD dtypes.i32 [26, 56]
58 Ops.ADD dtypes.i32 [57, 10]
59 Ops.SHRINK dtypes.f16 [53, 58, 30]
60 Ops.LOAD dtypes.f16 [59]
61 Ops.PARAM dtypes.f16 [1] ParamArg(slot=2, dtype=dtypes.f16)
62 Ops.CONST dtypes.weakint [] 10
63 Ops.CAST dtypes.i32 [62] dtypes.i32
64 Ops.SHL dtypes.i32 [50, 63]
65 Ops.ADD dtypes.i32 [20, 64]
66 Ops.ADD dtypes.i32 [65, 11]
67 Ops.ADD dtypes.i32 [66, 37]
68 Ops.CONST dtypes.weakint [] 512
69 Ops.CAST dtypes.i32 [68] dtypes.i32
70 Ops.ADD dtypes.i32 [67, 69]
71 Ops.SHRINK dtypes.f16 [61, 70, 30]
72 Ops.LOAD dtypes.f16 [71]
73 Ops.SHRINK dtypes.f16 [53, 57, 30]
74 Ops.LOAD dtypes.f16 [73]
75 Ops.SHRINK dtypes.f16 [61, 67, 30]
76 Ops.LOAD dtypes.f16 [75]
77 Ops.LOAD dtypes.f32 [52]
78 Ops.INDEX dtypes.f32 [51, 13]
79 Ops.LOAD dtypes.f32 [78]
80 Ops.STACK dtypes.f32 [77, 79]
81 Ops.WMMA dtypes.f32 [74, 76, 80] ((8, 8, 8), dtypes.f16, 32, None)
82 Ops.WMMA dtypes.f32 [60, 72, 81] ((8, 8, 8), dtypes.f16, 32, None)
83 Ops.INDEX dtypes.f32 [82, 43]
84 Ops.STORE dtypes.void [52, 83]
85 Ops.INDEX dtypes.f32 [82, 13]
86 Ops.STORE dtypes.void [78, 85]
87 Ops.AFTER dtypes.void [0, 84, 86]
88 Ops.END dtypes.void [87, 50]
89 Ops.AFTER dtypes.f32 [40, 88]
90 Ops.INDEX dtypes.f32 [89, 43]
91 Ops.LOAD dtypes.f32 [90]
92 Ops.CAST dtypes.f16 [91] dtypes.f16
93 Ops.INDEX dtypes.f32 [89, 13]
94 Ops.LOAD dtypes.f32 [93]
95 Ops.CAST dtypes.f16 [94] dtypes.f16
96 Ops.STACK dtypes.f16 [92, 95]
97 Ops.STORE dtypes.void [39, 96]
98 Ops.AFTER dtypes.void [0, 97]
99 Ops.SINK dtypes.void [98] KernelInfo(name="r_8_8_32_2_4_2", applied_opts=(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=4, arg=(2, AxisType.UPCAST))), optimized=True)
100 Ops.CONST dtypes.weakint [] 24
101 Ops.PARAM dtypes.u8 [100] ParamArg(slot=0, dtype=dtypes.u8, name="args")
102 Ops.BITCAST dtypes.u64 [101] dtypes.u64
103 Ops.INDEX dtypes.u64 [102, 43]
104 Ops.LOAD dtypes.u64 [103]
105 Ops.REFPARAM dtypes.f16 [1, 104] ParamArg(slot=0, dtype=dtypes.f16)
106 Ops.SHRINK dtypes.f16 [105, 38, 30]
107 Ops.INDEX dtypes.u64 [102, 13]
108 Ops.LOAD dtypes.u64 [107]
109 Ops.REFPARAM dtypes.f16 [1, 108] ParamArg(slot=1, dtype=dtypes.f16)
110 Ops.SHRINK dtypes.f16 [109, 58, 30]
111 Ops.LOAD dtypes.f16 [110]
112 Ops.INDEX dtypes.u64 [102, 30]
113 Ops.LOAD dtypes.u64 [112]
114 Ops.REFPARAM dtypes.f16 [1, 113] ParamArg(slot=2, dtype=dtypes.f16)
115 Ops.SHRINK dtypes.f16 [114, 70, 30]
116 Ops.LOAD dtypes.f16 [115]
117 Ops.SHRINK dtypes.f16 [109, 57, 30]
118 Ops.LOAD dtypes.f16 [117]
119 Ops.SHRINK dtypes.f16 [114, 67, 30]
120 Ops.LOAD dtypes.f16 [119]
121 Ops.WMMA dtypes.f32 [118, 120, 80] ((8, 8, 8), dtypes.f16, 32, None)
122 Ops.WMMA dtypes.f32 [111, 116, 121] ((8, 8, 8), dtypes.f16, 32, None)
123 Ops.INDEX dtypes.f32 [122, 43]
124 Ops.STORE dtypes.void [52, 123]
125 Ops.INDEX dtypes.f32 [122, 13]
126 Ops.STORE dtypes.void [78, 125]
127 Ops.AFTER dtypes.void [0, 124, 126]
128 Ops.END dtypes.void [127, 50]
129 Ops.AFTER dtypes.f32 [40, 128]
130 Ops.INDEX dtypes.f32 [129, 43]
131 Ops.LOAD dtypes.f32 [130]
132 Ops.CAST dtypes.f16 [131] dtypes.f16
133 Ops.INDEX dtypes.f32 [129, 13]
134 Ops.LOAD dtypes.f32 [133]
135 Ops.CAST dtypes.f16 [134] dtypes.f16
136 Ops.STACK dtypes.f16 [132, 135]
137 Ops.STORE dtypes.void [106, 136]
138 Ops.AFTER dtypes.void [0, 137]
139 Ops.SINK dtypes.void [138] KernelInfo(name="r_8_8_32_2_4_2", applied_opts=(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=4, arg=(2, AxisType.UPCAST))), estimates=Estimates(ops=524288, lds=139264, mem=24576), optimized=True)
140 Ops.LINEAR dtypes.void [100, 101, 29, 40, 102, 12, 13, 107, 108, 30, 112, 113, 0, 1, 42, 43, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33, 34, 35, 36, 37, 41, 44, 45, 46, 48, 109, 114, 62, 63, 68, 69, 47, 49, 50, 54, 55, 56, 57, 58, 110, 111, 64, 65, 66, 67, 70, 115, 116, 117, 118, 119, 120, 51, 52, 77, 78, 79, 80, 121, 122, 123, 125, 124, 126, 127, 128, 103, 104, 129, 130, 131, 133, 134, 105, 38, 106, 132, 135, 136, 137, 138, 139]
141 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nfloat2 __WMMA_8_8_8_f16_f32(half2 a, half2 b, float2 c){\n  simdgroup_half8x8 mat_a, mat_b; simdgroup_float8x8 mat_c;\n  mat_a.thread_elements()[0] = a[0]; mat_b.thread_elements()[0] = b[0]; mat_c.thread_elements()[0] = c[0];\n  mat_a.thread_elements()[1] = a[1]; mat_b.thread_elements()[1] = b[1]; mat_c.thread_elements()[1] = c[1];\n  simdgroup_multiply_accumulate(mat_c, mat_a, mat_b, mat_c);\n  return float2(mat_c.thread_elements()[0], mat_c.thread_elements()[1]);\n}\nkernel void r_8_8_32_2_4_2(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[2];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  int lidx0 = lid.x; /* 32 */\n  int alu0 = ((lidx0>>4)<<8);\n  int alu1 = (((lidx0>>1)&3)<<6);\n  int gidx1 = gid.y; /* 8 */\n  int alu2 = (alu0+alu1+(gidx1<<9));\n  int alu3 = (((lidx0>>3)&1)<<2);\n  int gidx0 = gid.x; /* 8 */\n  int alu4 = ((lidx0&1)<<1);\n  int alu5 = (alu3+(gidx0<<3)+alu4);\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    int alu8 = (alu2+(alu3+(Lidx0<<4)+alu4));\n    half2 val2 = (*((device half2*)((((device half*)(val0))+(alu8+8)))));\n    int alu9 = (alu1+(Lidx0<<10)+alu0+alu5);\n    half2 val3 = (*((device half2*)((((device half*)(val1))+(alu9+512)))));\n    half2 val4 = (*((device half2*)((((device half*)(val0))+alu8))));\n    half2 val5 = (*((device half2*)((((device half*)(val1))+alu9))));\n    float2 wmma0 = __WMMA_8_8_8_f16_f32(val4, val5, float2((*(buf0+0)),(*(buf0+1))));\n    float2 wmma1 = __WMMA_8_8_8_f16_f32(val2, val3, wmma0);\n    *(buf0+0) = wmma1.x;\n    *(buf0+1) = wmma1.y;\n  }\n  unsigned long val6 = (*(((device unsigned long*)(args_24))+0));\n  *((device half2*)((((device half*)(val6))+(alu2+alu5)))) = half2(((half)((*(buf0+0)))),((half)((*(buf0+1)))));\n}"
142 Ops.PROGRAM dtypes.void [139, 140, 141] ProgramInfo(global_size=(8, 8, 1), local_size=(32, 1, 1), params=(%2, %53, %61), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
143 Ops.SINK dtypes.void [99, 142]

