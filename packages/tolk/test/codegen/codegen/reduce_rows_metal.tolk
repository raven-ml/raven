# tolk D89 D735 golden=9db0b2960ab2399ffdfad4c99145efb0
0 Ops.CONST dtypes.weakint [] 8
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.RANGE dtypes.i32 [2] (AxisType.LOOP, 0)
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 1
6 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
7 Ops.AFTER dtypes.f32 [6, 3]
8 Ops.CONST dtypes.weakint [] 0
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.INDEX dtypes.f32 [7, 9]
11 Ops.CONST dtypes.weakfloat [] 0.0
12 Ops.CAST dtypes.f32 [11] dtypes.f32
13 Ops.STORE dtypes.void [10, 12]
14 Ops.CONST dtypes.weakint [] 16
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.AFTER dtypes.i32 [15, 3]
17 Ops.RANGE dtypes.i32 [16] (AxisType.WEAK, 102)
18 Ops.AFTER dtypes.f32 [6, 13, 17]
19 Ops.INDEX dtypes.f32 [18, 9]
20 Ops.LOAD dtypes.f32 [19]
21 Ops.BUFFER dtypes.f32 [14] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
22 Ops.SPECIAL dtypes.i32 [15] "lidx0"
23 Ops.INDEX dtypes.f32 [21, 22]
24 Ops.CONST dtypes.weakint [] 256
25 Ops.PARAM dtypes.f32 [24] ParamArg(slot=0, dtype=dtypes.f32)
26 Ops.CONST dtypes.weakint [] 5
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.SHL dtypes.i32 [3, 27]
29 Ops.ADD dtypes.i32 [28, 22]
30 Ops.INDEX dtypes.f32 [25, 29]
31 Ops.LOAD dtypes.f32 [30]
32 Ops.ADD dtypes.i32 [29, 15]
33 Ops.INDEX dtypes.f32 [25, 32]
34 Ops.LOAD dtypes.f32 [33]
35 Ops.ADD dtypes.f32 [31, 34]
36 Ops.STORE dtypes.void [23, 35]
37 Ops.BARRIER dtypes.void [36]
38 Ops.AFTER dtypes.f32 [21, 37]
39 Ops.INDEX dtypes.f32 [38, 17]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.ADD dtypes.f32 [20, 40]
42 Ops.STORE dtypes.void [19, 41]
43 Ops.END dtypes.void [42, 17]
44 Ops.AFTER dtypes.f32 [6, 43]
45 Ops.INDEX dtypes.f32 [44, 9]
46 Ops.LOAD dtypes.f32 [45]
47 Ops.CMPEQ dtypes.bool [22, 9]
48 Ops.STORE dtypes.void [4, 46, 47]
49 Ops.BARRIER dtypes.void [48]
50 Ops.END dtypes.void [49, 3]
51 Ops.SINK dtypes.void [50] KernelInfo(name="reduce_rows", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), optimized=True)
52 Ops.PARAM dtypes.u8 [14] ParamArg(slot=0, dtype=dtypes.u8, name="args")
53 Ops.BITCAST dtypes.u64 [52] dtypes.u64
54 Ops.CAST dtypes.i32 [5] dtypes.i32
55 Ops.INDEX dtypes.u64 [53, 54]
56 Ops.LOAD dtypes.u64 [55]
57 Ops.REFPARAM dtypes.f32 [0, 56] ParamArg(slot=1, dtype=dtypes.f32)
58 Ops.INDEX dtypes.f32 [57, 3]
59 Ops.INDEX dtypes.u64 [53, 9]
60 Ops.LOAD dtypes.u64 [59]
61 Ops.REFPARAM dtypes.f32 [24, 60] ParamArg(slot=0, dtype=dtypes.f32)
62 Ops.INDEX dtypes.f32 [61, 29]
63 Ops.LOAD dtypes.f32 [62]
64 Ops.INDEX dtypes.f32 [61, 32]
65 Ops.LOAD dtypes.f32 [64]
66 Ops.ADD dtypes.f32 [63, 65]
67 Ops.STORE dtypes.void [23, 66]
68 Ops.BARRIER dtypes.void [67]
69 Ops.AFTER dtypes.f32 [21, 68]
70 Ops.INDEX dtypes.f32 [69, 17]
71 Ops.LOAD dtypes.f32 [70]
72 Ops.ADD dtypes.f32 [20, 71]
73 Ops.STORE dtypes.void [19, 72]
74 Ops.END dtypes.void [73, 17]
75 Ops.AFTER dtypes.f32 [6, 74]
76 Ops.INDEX dtypes.f32 [75, 9]
77 Ops.LOAD dtypes.f32 [76]
78 Ops.STORE dtypes.void [58, 77]
79 Ops.BARRIER dtypes.void [78]
80 Ops.END dtypes.void [79, 3]
81 Ops.SINK dtypes.void [80] KernelInfo(name="reduce_rows", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=2192, lds=10240, mem=1056), optimized=True)
82 Ops.IF dtypes.void [47, 58]
83 Ops.ENDIF dtypes.void [82]
84 Ops.LINEAR dtypes.void [14, 52, 5, 6, 21, 53, 54, 55, 56, 8, 9, 59, 60, 0, 57, 2, 11, 12, 15, 22, 23, 24, 61, 26, 27, 47, 3, 28, 29, 62, 63, 32, 64, 65, 7, 10, 16, 66, 67, 68, 69, 13, 17, 18, 19, 20, 70, 71, 72, 73, 74, 75, 76, 77, 58, 82, 78, 83, 79, 80, 81]
85 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void reduce_rows(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_16))+0));\n  int lidx0 = lid.x; /* 16 */\n  for (int Lidx0 = 0; Lidx0 < 8; Lidx0++) {\n    int alu0 = ((Lidx0<<5)+lidx0);\n    float val2 = (*(((device float*)(val1))+alu0));\n    float val3 = (*(((device float*)(val1))+(alu0+16)));\n    *(buf1+lidx0) = (val2+val3);\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n    *(buf0+0) = 0.0f;\n    for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n      float val4 = (*(buf1+Lidx102));\n      *(buf0+0) = ((*(buf0+0))+val4);\n    }\n    if ((lidx0==0)) {\n      *(((device float*)(val0))+Lidx0) = (*(buf0+0));\n    }\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n  }\n}"
86 Ops.PROGRAM dtypes.void [81, 84, 85] ProgramInfo(local_size=(16, 1, 1), params=(%25, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
87 Ops.SINK dtypes.void [51, 86]

