# tolk D89 golden=abbe88f779af0211c256bfd225268fe3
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
50 Ops.RANGE dtypes.i32 [10] (AxisType.WEAK, 0)
51 Ops.AFTER dtypes.f32 [40, 47, 49, 50]
52 Ops.INDEX dtypes.f32 [51, 43]
53 Ops.PARAM dtypes.f16 [1] ParamArg(slot=1, dtype=dtypes.f16)
54 Ops.SHL dtypes.i32 [50, 16]
55 Ops.ADD dtypes.i32 [31, 54]
56 Ops.ADD dtypes.i32 [55, 36]
57 Ops.ADD dtypes.i32 [26, 56]
58 Ops.SHRINK dtypes.f16 [53, 57, 30]
59 Ops.LOAD dtypes.f16 [58]
60 Ops.PARAM dtypes.f16 [1] ParamArg(slot=2, dtype=dtypes.f16)
61 Ops.SHL dtypes.i32 [50, 24]
62 Ops.ADD dtypes.i32 [21, 61]
63 Ops.ADD dtypes.i32 [62, 37]
64 Ops.SHRINK dtypes.f16 [60, 63, 30]
65 Ops.LOAD dtypes.f16 [64]
66 Ops.LOAD dtypes.f32 [52]
67 Ops.INDEX dtypes.f32 [51, 13]
68 Ops.LOAD dtypes.f32 [67]
69 Ops.STACK dtypes.f32 [66, 68]
70 Ops.WMMA dtypes.f32 [59, 65, 69] ((8, 8, 8), dtypes.f16, 32, None)
71 Ops.INDEX dtypes.f32 [70, 43]
72 Ops.STORE dtypes.void [52, 71]
73 Ops.INDEX dtypes.f32 [70, 13]
74 Ops.STORE dtypes.void [67, 73]
75 Ops.AFTER dtypes.void [0, 72, 74]
76 Ops.END dtypes.void [75, 50]
77 Ops.AFTER dtypes.f32 [40, 76]
78 Ops.INDEX dtypes.f32 [77, 43]
79 Ops.LOAD dtypes.f32 [78]
80 Ops.CAST dtypes.f16 [79] dtypes.f16
81 Ops.INDEX dtypes.f32 [77, 13]
82 Ops.LOAD dtypes.f32 [81]
83 Ops.CAST dtypes.f16 [82] dtypes.f16
84 Ops.STACK dtypes.f16 [80, 83]
85 Ops.STORE dtypes.void [39, 84]
86 Ops.AFTER dtypes.void [0, 85]
87 Ops.SINK dtypes.void [86] KernelInfo(name="r_8_8_32_2_8", applied_opts=(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),), optimized=True)
88 Ops.CONST dtypes.weakint [] 24
89 Ops.PARAM dtypes.u8 [88] ParamArg(slot=0, dtype=dtypes.u8, name="args")
90 Ops.BITCAST dtypes.u64 [89] dtypes.u64
91 Ops.INDEX dtypes.u64 [90, 43]
92 Ops.LOAD dtypes.u64 [91]
93 Ops.REFPARAM dtypes.f16 [1, 92] ParamArg(slot=0, dtype=dtypes.f16)
94 Ops.SHRINK dtypes.f16 [93, 38, 30]
95 Ops.INDEX dtypes.u64 [90, 13]
96 Ops.LOAD dtypes.u64 [95]
97 Ops.REFPARAM dtypes.f16 [1, 96] ParamArg(slot=1, dtype=dtypes.f16)
98 Ops.SHRINK dtypes.f16 [97, 57, 30]
99 Ops.LOAD dtypes.f16 [98]
100 Ops.INDEX dtypes.u64 [90, 30]
101 Ops.LOAD dtypes.u64 [100]
102 Ops.REFPARAM dtypes.f16 [1, 101] ParamArg(slot=2, dtype=dtypes.f16)
103 Ops.SHRINK dtypes.f16 [102, 63, 30]
104 Ops.LOAD dtypes.f16 [103]
105 Ops.WMMA dtypes.f32 [99, 104, 69] ((8, 8, 8), dtypes.f16, 32, None)
106 Ops.INDEX dtypes.f32 [105, 43]
107 Ops.STORE dtypes.void [52, 106]
108 Ops.INDEX dtypes.f32 [105, 13]
109 Ops.STORE dtypes.void [67, 108]
110 Ops.AFTER dtypes.void [0, 107, 109]
111 Ops.END dtypes.void [110, 50]
112 Ops.AFTER dtypes.f32 [40, 111]
113 Ops.INDEX dtypes.f32 [112, 43]
114 Ops.LOAD dtypes.f32 [113]
115 Ops.CAST dtypes.f16 [114] dtypes.f16
116 Ops.INDEX dtypes.f32 [112, 13]
117 Ops.LOAD dtypes.f32 [116]
118 Ops.CAST dtypes.f16 [117] dtypes.f16
119 Ops.STACK dtypes.f16 [115, 118]
120 Ops.STORE dtypes.void [94, 119]
121 Ops.AFTER dtypes.void [0, 120]
122 Ops.SINK dtypes.void [121] KernelInfo(name="r_8_8_32_2_8", applied_opts=(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),), estimates=Estimates(ops=524288, lds=139264, mem=24576), optimized=True)
123 Ops.LINEAR dtypes.void [88, 89, 29, 40, 90, 12, 13, 95, 96, 30, 100, 101, 0, 1, 42, 43, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33, 34, 35, 36, 37, 41, 44, 45, 46, 48, 97, 102, 47, 49, 50, 54, 55, 56, 57, 98, 99, 61, 62, 63, 103, 104, 51, 52, 66, 67, 68, 69, 105, 106, 108, 107, 109, 110, 111, 91, 92, 112, 113, 114, 116, 117, 93, 38, 94, 115, 118, 119, 120, 121, 122]
124 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nfloat2 __WMMA_8_8_8_f16_f32(half2 a, half2 b, float2 c){\n  simdgroup_half8x8 mat_a, mat_b; simdgroup_float8x8 mat_c;\n  mat_a.thread_elements()[0] = a[0]; mat_b.thread_elements()[0] = b[0]; mat_c.thread_elements()[0] = c[0];\n  mat_a.thread_elements()[1] = a[1]; mat_b.thread_elements()[1] = b[1]; mat_c.thread_elements()[1] = c[1];\n  simdgroup_multiply_accumulate(mat_c, mat_a, mat_b, mat_c);\n  return float2(mat_c.thread_elements()[0], mat_c.thread_elements()[1]);\n}\nkernel void r_8_8_32_2_8(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[2];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  int lidx0 = lid.x; /* 32 */\n  int alu0 = (((lidx0>>4)<<8)+(((lidx0>>1)&3)<<6));\n  int gidx1 = gid.y; /* 8 */\n  int alu1 = (alu0+(gidx1<<9));\n  int alu2 = (((lidx0>>3)&1)<<2);\n  int gidx0 = gid.x; /* 8 */\n  int alu3 = ((lidx0&1)<<1);\n  int alu4 = (alu2+(gidx0<<3)+alu3);\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 8; Lidx0++) {\n    half2 val2 = (*((device half2*)((((device half*)(val0))+(alu1+(alu2+(Lidx0<<3)+alu3))))));\n    half2 val3 = (*((device half2*)((((device half*)(val1))+(alu0+(Lidx0<<9)+alu4)))));\n    float2 wmma0 = __WMMA_8_8_8_f16_f32(val2, val3, float2((*(buf0+0)),(*(buf0+1))));\n    *(buf0+0) = wmma0.x;\n    *(buf0+1) = wmma0.y;\n  }\n  unsigned long val4 = (*(((device unsigned long*)(args_24))+0));\n  *((device half2*)((((device half*)(val4))+(alu1+alu4)))) = half2(((half)((*(buf0+0)))),((half)((*(buf0+1)))));\n}"
125 Ops.PROGRAM dtypes.void [122, 123, 124] ProgramInfo(global_size=(8, 8, 1), local_size=(32, 1, 1), params=(%2, %53, %60), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
126 Ops.SINK dtypes.void [87, 125]

