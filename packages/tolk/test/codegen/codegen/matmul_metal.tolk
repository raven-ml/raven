# tolk D89 golden=28b236736c479bf2d8f094de604395ee
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 256
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 32
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.CONST dtypes.weakint [] 4
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHR dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 6
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SHL dtypes.i32 [8, 10]
12 Ops.CONST dtypes.weakint [] 1
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.SHR dtypes.i32 [5, 13]
15 Ops.CONST dtypes.weakint [] 3
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.AND dtypes.i32 [14, 16]
18 Ops.SHL dtypes.i32 [17, 7]
19 Ops.ADD dtypes.i32 [11, 18]
20 Ops.CONST dtypes.weakint [] 2
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.SPECIAL dtypes.i32 [21] "gidx1"
23 Ops.CONST dtypes.weakint [] 7
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.SHL dtypes.i32 [22, 24]
26 Ops.ADD dtypes.i32 [19, 25]
27 Ops.SHR dtypes.i32 [5, 16]
28 Ops.AND dtypes.i32 [27, 13]
29 Ops.SHL dtypes.i32 [28, 21]
30 Ops.SPECIAL dtypes.i32 [21] "gidx0"
31 Ops.SHL dtypes.i32 [30, 16]
32 Ops.ADD dtypes.i32 [29, 31]
33 Ops.AND dtypes.i32 [5, 13]
34 Ops.SHL dtypes.i32 [33, 13]
35 Ops.ADD dtypes.i32 [32, 34]
36 Ops.ADD dtypes.i32 [26, 35]
37 Ops.SHRINK dtypes.f32 [2, 36, 21]
38 Ops.BUFFER dtypes.f32 [20] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
39 Ops.AFTER dtypes.f32 [38, 5, 22, 30]
40 Ops.CONST dtypes.weakint [] 0
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.INDEX dtypes.f32 [39, 41]
43 Ops.CONST dtypes.weakfloat [] 0.0
44 Ops.CAST dtypes.f32 [43] dtypes.f32
45 Ops.STORE dtypes.void [42, 44]
46 Ops.INDEX dtypes.f32 [39, 13]
47 Ops.STORE dtypes.void [46, 44]
48 Ops.RANGE dtypes.i32 [21] (AxisType.WEAK, 0)
49 Ops.AFTER dtypes.f32 [38, 45, 47, 48]
50 Ops.INDEX dtypes.f32 [49, 41]
51 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
52 Ops.SHL dtypes.i32 [48, 16]
53 Ops.ADD dtypes.i32 [29, 52]
54 Ops.ADD dtypes.i32 [53, 34]
55 Ops.ADD dtypes.i32 [26, 54]
56 Ops.SHRINK dtypes.f32 [51, 55, 21]
57 Ops.LOAD dtypes.f32 [56]
58 Ops.PARAM dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32)
59 Ops.SHL dtypes.i32 [48, 24]
60 Ops.ADD dtypes.i32 [19, 59]
61 Ops.ADD dtypes.i32 [60, 35]
62 Ops.SHRINK dtypes.f32 [58, 61, 21]
63 Ops.LOAD dtypes.f32 [62]
64 Ops.LOAD dtypes.f32 [50]
65 Ops.INDEX dtypes.f32 [49, 13]
66 Ops.LOAD dtypes.f32 [65]
67 Ops.STACK dtypes.f32 [64, 66]
68 Ops.WMMA dtypes.f32 [57, 63, 67] ((8, 8, 8), dtypes.f32, 32, None)
69 Ops.INDEX dtypes.f32 [68, 41]
70 Ops.STORE dtypes.void [50, 69]
71 Ops.INDEX dtypes.f32 [68, 13]
72 Ops.STORE dtypes.void [65, 71]
73 Ops.AFTER dtypes.void [0, 70, 72]
74 Ops.END dtypes.void [73, 48]
75 Ops.AFTER dtypes.f32 [38, 74]
76 Ops.INDEX dtypes.f32 [75, 41]
77 Ops.LOAD dtypes.f32 [76]
78 Ops.INDEX dtypes.f32 [75, 13]
79 Ops.LOAD dtypes.f32 [78]
80 Ops.STACK dtypes.f32 [77, 79]
81 Ops.STORE dtypes.void [37, 80]
82 Ops.AFTER dtypes.void [0, 81]
83 Ops.SINK dtypes.void [82] KernelInfo(name="r_2_2_32_2_2", applied_opts=(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),), optimized=True)
84 Ops.CONST dtypes.weakint [] 24
85 Ops.PARAM dtypes.u8 [84] ParamArg(slot=0, dtype=dtypes.u8, name="args")
86 Ops.BITCAST dtypes.u64 [85] dtypes.u64
87 Ops.INDEX dtypes.u64 [86, 41]
88 Ops.LOAD dtypes.u64 [87]
89 Ops.REFPARAM dtypes.f32 [1, 88] ParamArg(slot=0, dtype=dtypes.f32)
90 Ops.SHRINK dtypes.f32 [89, 36, 21]
91 Ops.INDEX dtypes.u64 [86, 13]
92 Ops.LOAD dtypes.u64 [91]
93 Ops.REFPARAM dtypes.f32 [1, 92] ParamArg(slot=1, dtype=dtypes.f32)
94 Ops.SHRINK dtypes.f32 [93, 55, 21]
95 Ops.LOAD dtypes.f32 [94]
96 Ops.INDEX dtypes.u64 [86, 21]
97 Ops.LOAD dtypes.u64 [96]
98 Ops.REFPARAM dtypes.f32 [1, 97] ParamArg(slot=2, dtype=dtypes.f32)
99 Ops.SHRINK dtypes.f32 [98, 61, 21]
100 Ops.LOAD dtypes.f32 [99]
101 Ops.WMMA dtypes.f32 [95, 100, 67] ((8, 8, 8), dtypes.f32, 32, None)
102 Ops.INDEX dtypes.f32 [101, 41]
103 Ops.STORE dtypes.void [50, 102]
104 Ops.INDEX dtypes.f32 [101, 13]
105 Ops.STORE dtypes.void [65, 104]
106 Ops.AFTER dtypes.void [0, 103, 105]
107 Ops.END dtypes.void [106, 48]
108 Ops.AFTER dtypes.f32 [38, 107]
109 Ops.INDEX dtypes.f32 [108, 41]
110 Ops.LOAD dtypes.f32 [109]
111 Ops.INDEX dtypes.f32 [108, 13]
112 Ops.LOAD dtypes.f32 [111]
113 Ops.STACK dtypes.f32 [110, 112]
114 Ops.STORE dtypes.void [90, 113]
115 Ops.AFTER dtypes.void [0, 114]
116 Ops.SINK dtypes.void [115] KernelInfo(name="r_2_2_32_2_2", applied_opts=(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),), estimates=Estimates(ops=8192, lds=5120, mem=3072), optimized=True)
117 Ops.LINEAR dtypes.void [84, 85, 20, 38, 86, 12, 13, 91, 92, 21, 96, 97, 0, 1, 40, 41, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17, 18, 19, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 39, 42, 43, 44, 46, 93, 98, 45, 47, 48, 52, 53, 54, 55, 94, 95, 59, 60, 61, 99, 100, 49, 50, 64, 65, 66, 67, 101, 102, 104, 103, 105, 106, 107, 87, 88, 108, 109, 110, 111, 112, 89, 36, 90, 113, 114, 115, 116]
118 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nfloat2 __WMMA_8_8_8_f32_f32(float2 a, float2 b, float2 c){\n  simdgroup_float8x8 mat_a, mat_b; simdgroup_float8x8 mat_c;\n  mat_a.thread_elements()[0] = a[0]; mat_b.thread_elements()[0] = b[0]; mat_c.thread_elements()[0] = c[0];\n  mat_a.thread_elements()[1] = a[1]; mat_b.thread_elements()[1] = b[1]; mat_c.thread_elements()[1] = c[1];\n  simdgroup_multiply_accumulate(mat_c, mat_a, mat_b, mat_c);\n  return float2(mat_c.thread_elements()[0], mat_c.thread_elements()[1]);\n}\nkernel void r_2_2_32_2_2(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[2];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  int lidx0 = lid.x; /* 32 */\n  int alu0 = (((lidx0>>4)<<6)+(((lidx0>>1)&3)<<4));\n  int gidx1 = gid.y; /* 2 */\n  int alu1 = (alu0+(gidx1<<7));\n  int alu2 = (((lidx0>>3)&1)<<2);\n  int gidx0 = gid.x; /* 2 */\n  int alu3 = ((lidx0&1)<<1);\n  int alu4 = (alu2+(gidx0<<3)+alu3);\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 2; Lidx0++) {\n    float2 val2 = (*((device float2*)((((device float*)(val0))+(alu1+(alu2+(Lidx0<<3)+alu3))))));\n    float2 val3 = (*((device float2*)((((device float*)(val1))+(alu0+(Lidx0<<7)+alu4)))));\n    float2 wmma0 = __WMMA_8_8_8_f32_f32(val2, val3, float2((*(buf0+0)),(*(buf0+1))));\n    *(buf0+0) = wmma0.x;\n    *(buf0+1) = wmma0.y;\n  }\n  unsigned long val4 = (*(((device unsigned long*)(args_24))+0));\n  *((device float2*)((((device float*)(val4))+(alu1+alu4)))) = float2((*(buf0+0)),(*(buf0+1)));\n}"
119 Ops.PROGRAM dtypes.void [116, 117, 118] ProgramInfo(global_size=(2, 2, 1), local_size=(32, 1, 1), params=(%2, %51, %58), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
120 Ops.SINK dtypes.void [83, 119]

