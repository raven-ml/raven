# tolk D25 D151 golden=5171bb187cf5e2f63285f72f9a5dba0d
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
6 Ops.STACK dtypes.void []
7 Ops.INDEX dtypes.f32 [5, 3]
8 Ops.CONST dtypes.weakfloat [] 0.0
9 Ops.CAST dtypes.f32 [8] dtypes.f32
10 Ops.STORE dtypes.void [7, 9]
11 Ops.CONST dtypes.weakint [] 32
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.RANGE dtypes.i32 [12] (AxisType.WEAK, 0)
14 Ops.AFTER dtypes.f32 [5, 10, 13]
15 Ops.INDEX dtypes.f32 [14, 3]
16 Ops.LOAD dtypes.f32 [15]
17 Ops.CONST dtypes.weakint [] 128
18 Ops.PARAM dtypes.f32 [17] ParamArg(slot=0, dtype=dtypes.f32)
19 Ops.CONST dtypes.weakint [] 2
20 Ops.CAST dtypes.i32 [19] dtypes.i32
21 Ops.SHL dtypes.i32 [13, 20]
22 Ops.CONST dtypes.weakint [] 4
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.SHRINK dtypes.f32 [18, 21, 23]
25 Ops.LOAD dtypes.f32 [24]
26 Ops.INDEX dtypes.f32 [25, 3]
27 Ops.CAST dtypes.i32 [0] dtypes.i32
28 Ops.INDEX dtypes.f32 [25, 27]
29 Ops.ADD dtypes.f32 [26, 28]
30 Ops.INDEX dtypes.f32 [25, 20]
31 Ops.ADD dtypes.f32 [29, 30]
32 Ops.CONST dtypes.weakint [] 3
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.INDEX dtypes.f32 [25, 33]
35 Ops.ADD dtypes.f32 [31, 34]
36 Ops.ADD dtypes.f32 [16, 35]
37 Ops.STORE dtypes.void [15, 36]
38 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
39 Ops.INDEX dtypes.f32 [38, 3]
40 Ops.STORE dtypes.void [39, 9]
41 Ops.AFTER dtypes.f32 [38, 40, 13]
42 Ops.INDEX dtypes.f32 [41, 3]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.MUL dtypes.f32 [26, 26]
45 Ops.MULACC dtypes.f32 [28, 28, 44]
46 Ops.MULACC dtypes.f32 [30, 30, 45]
47 Ops.MULACC dtypes.f32 [34, 34, 46]
48 Ops.ADD dtypes.f32 [43, 47]
49 Ops.STORE dtypes.void [42, 48]
50 Ops.AFTER dtypes.void [6, 37, 49]
51 Ops.END dtypes.void [50, 13]
52 Ops.AFTER dtypes.f32 [5, 51]
53 Ops.INDEX dtypes.f32 [52, 3]
54 Ops.LOAD dtypes.f32 [53]
55 Ops.STORE dtypes.void [4, 54]
56 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
57 Ops.INDEX dtypes.f32 [56, 3]
58 Ops.AFTER dtypes.f32 [38, 51]
59 Ops.INDEX dtypes.f32 [58, 3]
60 Ops.LOAD dtypes.f32 [59]
61 Ops.STORE dtypes.void [57, 60]
62 Ops.SINK dtypes.void [55, 61] KernelInfo(name="parallel_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)),), optimized=True)
63 Ops.CONST dtypes.weakint [] 24
64 Ops.PARAM dtypes.u8 [63] ParamArg(slot=0, dtype=dtypes.u8, name="args")
65 Ops.BITCAST dtypes.u64 [64] dtypes.u64
66 Ops.INDEX dtypes.u64 [65, 27]
67 Ops.LOAD dtypes.u64 [66]
68 Ops.REFPARAM dtypes.f32 [0, 67] ParamArg(slot=1, dtype=dtypes.f32)
69 Ops.INDEX dtypes.f32 [68, 3]
70 Ops.INDEX dtypes.u64 [65, 3]
71 Ops.LOAD dtypes.u64 [70]
72 Ops.REFPARAM dtypes.f32 [17, 71] ParamArg(slot=0, dtype=dtypes.f32)
73 Ops.SHRINK dtypes.f32 [72, 21, 23]
74 Ops.LOAD dtypes.f32 [73]
75 Ops.INDEX dtypes.f32 [74, 3]
76 Ops.INDEX dtypes.f32 [74, 27]
77 Ops.ADD dtypes.f32 [75, 76]
78 Ops.INDEX dtypes.f32 [74, 20]
79 Ops.ADD dtypes.f32 [77, 78]
80 Ops.INDEX dtypes.f32 [74, 33]
81 Ops.ADD dtypes.f32 [79, 80]
82 Ops.ADD dtypes.f32 [16, 81]
83 Ops.STORE dtypes.void [15, 82]
84 Ops.MUL dtypes.f32 [75, 75]
85 Ops.MULACC dtypes.f32 [76, 76, 84]
86 Ops.MULACC dtypes.f32 [78, 78, 85]
87 Ops.MULACC dtypes.f32 [80, 80, 86]
88 Ops.ADD dtypes.f32 [43, 87]
89 Ops.STORE dtypes.void [42, 88]
90 Ops.AFTER dtypes.void [6, 83, 89]
91 Ops.END dtypes.void [90, 13]
92 Ops.AFTER dtypes.f32 [5, 91]
93 Ops.INDEX dtypes.f32 [92, 3]
94 Ops.LOAD dtypes.f32 [93]
95 Ops.STORE dtypes.void [69, 94]
96 Ops.INDEX dtypes.u64 [65, 20]
97 Ops.LOAD dtypes.u64 [96]
98 Ops.REFPARAM dtypes.f32 [0, 97] ParamArg(slot=2, dtype=dtypes.f32)
99 Ops.INDEX dtypes.f32 [98, 3]
100 Ops.AFTER dtypes.f32 [38, 91]
101 Ops.INDEX dtypes.f32 [100, 3]
102 Ops.LOAD dtypes.f32 [101]
103 Ops.STORE dtypes.void [99, 102]
104 Ops.SINK dtypes.void [95, 103] KernelInfo(name="parallel_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)),), estimates=Estimates(ops=384, lds=520, mem=520), optimized=True)
105 Ops.LINEAR dtypes.void [63, 64, 0, 5, 38, 65, 2, 3, 70, 71, 27, 6, 7, 8, 9, 11, 12, 17, 72, 19, 20, 22, 23, 32, 33, 39, 10, 40, 13, 14, 15, 16, 21, 73, 74, 41, 42, 43, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 83, 89, 90, 91, 66, 67, 92, 93, 94, 96, 97, 100, 101, 102, 68, 69, 98, 99, 95, 103, 104]
106 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void parallel_reduce(unsigned char* restrict args_24) {\n  float buf0[1];\n  float buf1[1];\n  unsigned long val0 = (*(((unsigned long*)(args_24))+0));\n  *(buf0+0) = 0.0f;\n  *(buf1+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 32; Lidx0++) {\n    float4 val1 = (*((float4*)((((float*)(val0))+(Lidx0<<2)))));\n    *(buf0+0) = ((*(buf0+0))+(val1[0]+val1[1]+val1[2]+val1[3]));\n    *(buf1+0) = ((*(buf1+0))+__builtin_fmaf(val1[3],val1[3],__builtin_fmaf(val1[2],val1[2],__builtin_fmaf(val1[1],val1[1],(val1[0]*val1[0])))));\n  }\n  unsigned long val2 = (*(((unsigned long*)(args_24))+1));\n  unsigned long val3 = (*(((unsigned long*)(args_24))+2));\n  *(((float*)(val2))+0) = (*(buf0+0));\n  *(((float*)(val3))+0) = (*(buf1+0));\n}\n"
107 Ops.PROGRAM dtypes.void [104, 105, 106] ProgramInfo(params=(%18, %1, %56), globals=(0, 1, 2), outs=(1, 2), ins=(0,), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
108 Ops.SINK dtypes.void [62, 107]

