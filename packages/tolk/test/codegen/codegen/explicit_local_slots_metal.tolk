# tolk D89 D342 golden=21e61d6fe96dc1039f16f2e4ea639fe7
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=1, dtype=dtypes.i32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.i32 [1, 3]
5 Ops.BUFFER dtypes.i32 [0] ParamArg(slot=21, dtype=dtypes.i32, addrspace=AddrSpace.LOCAL)
6 Ops.INDEX dtypes.i32 [5, 3]
7 Ops.BUFFER dtypes.i32 [0] ParamArg(slot=19, dtype=dtypes.i32, addrspace=AddrSpace.REG)
8 Ops.INDEX dtypes.i32 [7, 3]
9 Ops.STORE dtypes.void [8, 3]
10 Ops.CONST dtypes.weakint [] 4
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.RANGE dtypes.i32 [11] (AxisType.WEAK, 0)
13 Ops.AFTER dtypes.i32 [7, 9, 12]
14 Ops.INDEX dtypes.i32 [13, 3]
15 Ops.LOAD dtypes.i32 [14]
16 Ops.CAST dtypes.u32 [15] dtypes.u32
17 Ops.PARAM dtypes.i32 [10] ParamArg(slot=0, dtype=dtypes.i32)
18 Ops.INDEX dtypes.i32 [17, 12]
19 Ops.LOAD dtypes.i32 [18]
20 Ops.CAST dtypes.u32 [19] dtypes.u32
21 Ops.ADD dtypes.u32 [16, 20]
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.STORE dtypes.void [14, 22]
24 Ops.END dtypes.void [23, 12]
25 Ops.AFTER dtypes.i32 [7, 24]
26 Ops.INDEX dtypes.i32 [25, 3]
27 Ops.LOAD dtypes.i32 [26]
28 Ops.STORE dtypes.void [6, 27]
29 Ops.BARRIER dtypes.void [28]
30 Ops.AFTER dtypes.i32 [5, 29]
31 Ops.INDEX dtypes.i32 [30, 3]
32 Ops.LOAD dtypes.i32 [31]
33 Ops.CAST dtypes.u32 [32] dtypes.u32
34 Ops.BUFFER dtypes.i32 [0] ParamArg(slot=22, dtype=dtypes.i32, addrspace=AddrSpace.LOCAL)
35 Ops.INDEX dtypes.i32 [34, 3]
36 Ops.CONST dtypes.weakint [] 3
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.STORE dtypes.void [35, 37]
39 Ops.BARRIER dtypes.void [38]
40 Ops.AFTER dtypes.i32 [34, 39]
41 Ops.INDEX dtypes.i32 [40, 3]
42 Ops.LOAD dtypes.i32 [41]
43 Ops.CAST dtypes.u32 [42] dtypes.u32
44 Ops.ADD dtypes.u32 [33, 43]
45 Ops.CAST dtypes.i32 [44] dtypes.i32
46 Ops.STORE dtypes.void [4, 45]
47 Ops.SINK dtypes.void [46] KernelInfo(optimized=True)
48 Ops.CONST dtypes.weakint [] 16
49 Ops.PARAM dtypes.u8 [48] ParamArg(slot=0, dtype=dtypes.u8, name="args")
50 Ops.BITCAST dtypes.u64 [49] dtypes.u64
51 Ops.CAST dtypes.i32 [0] dtypes.i32
52 Ops.INDEX dtypes.u64 [50, 51]
53 Ops.LOAD dtypes.u64 [52]
54 Ops.REFPARAM dtypes.i32 [0, 53] ParamArg(slot=1, dtype=dtypes.i32)
55 Ops.INDEX dtypes.i32 [54, 3]
56 Ops.INDEX dtypes.u64 [50, 3]
57 Ops.LOAD dtypes.u64 [56]
58 Ops.REFPARAM dtypes.i32 [10, 57] ParamArg(slot=0, dtype=dtypes.i32)
59 Ops.INDEX dtypes.i32 [58, 12]
60 Ops.LOAD dtypes.i32 [59]
61 Ops.CAST dtypes.u32 [60] dtypes.u32
62 Ops.ADD dtypes.u32 [16, 61]
63 Ops.CAST dtypes.i32 [62] dtypes.i32
64 Ops.STORE dtypes.void [14, 63]
65 Ops.END dtypes.void [64, 12]
66 Ops.AFTER dtypes.i32 [7, 65]
67 Ops.INDEX dtypes.i32 [66, 3]
68 Ops.LOAD dtypes.i32 [67]
69 Ops.STORE dtypes.void [6, 68]
70 Ops.BARRIER dtypes.void [69]
71 Ops.AFTER dtypes.i32 [5, 70]
72 Ops.INDEX dtypes.i32 [71, 3]
73 Ops.LOAD dtypes.i32 [72]
74 Ops.CAST dtypes.u32 [73] dtypes.u32
75 Ops.ADD dtypes.u32 [74, 43]
76 Ops.CAST dtypes.i32 [75] dtypes.i32
77 Ops.STORE dtypes.void [55, 76]
78 Ops.SINK dtypes.void [77] KernelInfo(estimates=Estimates(ops=5, lds=36, mem=20), optimized=True)
79 Ops.LINEAR dtypes.void [48, 49, 0, 7, 5, 34, 50, 2, 3, 56, 57, 8, 10, 11, 58, 9, 12, 13, 14, 15, 59, 60, 16, 61, 62, 63, 64, 65, 51, 52, 53, 66, 67, 68, 6, 69, 70, 71, 72, 73, 35, 36, 37, 38, 39, 40, 41, 42, 54, 55, 74, 43, 75, 76, 77, 78]
80 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void test(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  int buf0[1];\n  threadgroup __attribute__((aligned(16))) int buf1[1];\n  threadgroup __attribute__((aligned(16))) int buf2[1];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+0));\n  *(buf0+0) = 0;\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    int val1 = (*(((device int*)(val0))+Lidx0));\n    *(buf0+0) = ((int)((((uint)((*(buf0+0))))+((uint)(val1)))));\n  }\n  unsigned long val2 = (*(((device unsigned long*)(args_16))+1));\n  *(buf1+0) = (*(buf0+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  int val3 = (*(buf1+0));\n  *(buf2+0) = 3;\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  int val4 = (*(buf2+0));\n  *(((device int*)(val2))+0) = ((int)((((uint)(val3))+((uint)(val4)))));\n}"
81 Ops.PROGRAM dtypes.void [78, 79, 80] ProgramInfo(params=(%17, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
82 Ops.SINK dtypes.void [47, 81]

