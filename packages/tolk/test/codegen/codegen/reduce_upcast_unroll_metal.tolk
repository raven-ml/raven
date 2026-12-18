# tolk D25 D88 D89 golden=747fd14e1cd4ba83962f120f58ea6717
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.CAST dtypes.i32 [0] dtypes.i32
5 Ops.SHRINK dtypes.f32 [1, 3, 4]
6 Ops.CONST dtypes.weakfloat [] 0.0
7 Ops.CAST dtypes.f32 [6] dtypes.f32
8 Ops.CONST dtypes.weakint [] 3
9 Ops.PARAM dtypes.f32 [8] ParamArg(slot=1, dtype=dtypes.f32)
10 Ops.CONST dtypes.weakint [] 2
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.SHRINK dtypes.f32 [9, 3, 11]
13 Ops.LOAD dtypes.f32 [12]
14 Ops.INDEX dtypes.f32 [13, 3]
15 Ops.PARAM dtypes.f32 [10] ParamArg(slot=2, dtype=dtypes.f32)
16 Ops.SHRINK dtypes.f32 [15, 3, 11]
17 Ops.LOAD dtypes.f32 [16]
18 Ops.CONST dtypes.weakint [] 1
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.INDEX dtypes.f32 [17, 19]
21 Ops.INDEX dtypes.f32 [17, 3]
22 Ops.MUL dtypes.f32 [7, 21]
23 Ops.MULACC dtypes.f32 [14, 20, 22]
24 Ops.CMPLT dtypes.bool [7, 23]
25 Ops.WHERE dtypes.f32 [24, 23, 7]
26 Ops.INDEX dtypes.f32 [13, 19]
27 Ops.MUL dtypes.f32 [14, 21]
28 Ops.MULACC dtypes.f32 [26, 20, 27]
29 Ops.CMPLT dtypes.bool [7, 28]
30 Ops.WHERE dtypes.f32 [29, 28, 7]
31 Ops.INDEX dtypes.f32 [9, 11]
32 Ops.LOAD dtypes.f32 [31]
33 Ops.MUL dtypes.f32 [26, 21]
34 Ops.MULACC dtypes.f32 [32, 20, 33]
35 Ops.CMPLT dtypes.bool [7, 34]
36 Ops.WHERE dtypes.f32 [35, 34, 7]
37 Ops.MUL dtypes.f32 [32, 21]
38 Ops.MULACC dtypes.f32 [7, 20, 37]
39 Ops.CMPLT dtypes.bool [7, 38]
40 Ops.WHERE dtypes.f32 [39, 38, 7]
41 Ops.STACK dtypes.f32 [25, 30, 36, 40]
42 Ops.STORE dtypes.void [5, 41]
43 Ops.SINK dtypes.void [42, 42, 42, 42] KernelInfo(name="r_4_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), optimized=True)
44 Ops.CONST dtypes.weakint [] 24
45 Ops.PARAM dtypes.u8 [44] ParamArg(slot=0, dtype=dtypes.u8, name="args")
46 Ops.BITCAST dtypes.u64 [45] dtypes.u64
47 Ops.INDEX dtypes.u64 [46, 3]
48 Ops.LOAD dtypes.u64 [47]
49 Ops.REFPARAM dtypes.f32 [0, 48] ParamArg(slot=0, dtype=dtypes.f32)
50 Ops.SHRINK dtypes.f32 [49, 3, 4]
51 Ops.INDEX dtypes.u64 [46, 19]
52 Ops.LOAD dtypes.u64 [51]
53 Ops.REFPARAM dtypes.f32 [8, 52] ParamArg(slot=1, dtype=dtypes.f32)
54 Ops.SHRINK dtypes.f32 [53, 3, 11]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.INDEX dtypes.f32 [55, 3]
57 Ops.INDEX dtypes.u64 [46, 11]
58 Ops.LOAD dtypes.u64 [57]
59 Ops.REFPARAM dtypes.f32 [10, 58] ParamArg(slot=2, dtype=dtypes.f32)
60 Ops.SHRINK dtypes.f32 [59, 3, 11]
61 Ops.LOAD dtypes.f32 [60]
62 Ops.INDEX dtypes.f32 [61, 19]
63 Ops.INDEX dtypes.f32 [61, 3]
64 Ops.MUL dtypes.f32 [7, 63]
65 Ops.MULACC dtypes.f32 [56, 62, 64]
66 Ops.CMPLT dtypes.bool [7, 65]
67 Ops.WHERE dtypes.f32 [66, 65, 7]
68 Ops.INDEX dtypes.f32 [55, 19]
69 Ops.MUL dtypes.f32 [56, 63]
70 Ops.MULACC dtypes.f32 [68, 62, 69]
71 Ops.CMPLT dtypes.bool [7, 70]
72 Ops.WHERE dtypes.f32 [71, 70, 7]
73 Ops.INDEX dtypes.f32 [53, 11]
74 Ops.LOAD dtypes.f32 [73]
75 Ops.MUL dtypes.f32 [68, 63]
76 Ops.MULACC dtypes.f32 [74, 62, 75]
77 Ops.CMPLT dtypes.bool [7, 76]
78 Ops.WHERE dtypes.f32 [77, 76, 7]
79 Ops.MUL dtypes.f32 [74, 63]
80 Ops.MULACC dtypes.f32 [7, 62, 79]
81 Ops.CMPLT dtypes.bool [7, 80]
82 Ops.WHERE dtypes.f32 [81, 80, 7]
83 Ops.STACK dtypes.f32 [67, 72, 78, 82]
84 Ops.STORE dtypes.void [50, 83]
85 Ops.SINK dtypes.void [84, 84, 84, 84] KernelInfo(name="r_4_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=20, lds=36, mem=36), optimized=True)
86 Ops.LINEAR dtypes.void [44, 45, 46, 2, 3, 47, 48, 18, 19, 51, 52, 8, 53, 10, 11, 54, 55, 57, 58, 59, 60, 61, 73, 74, 0, 49, 4, 50, 6, 7, 56, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85]
87 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_4_2(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+1));\n  float2 val2 = (*((device float2*)((((device float*)(val1))+0))));\n  unsigned long val3 = (*(((device unsigned long*)(args_24))+2));\n  float2 val4 = (*((device float2*)((((device float*)(val3))+0))));\n  float val5 = (*(((device float*)(val1))+2));\n  float alu0 = fma(val2.x,val4.y,(0.0f*val4.x));\n  float alu1 = ((({volatile float z = 0.0f; z;})<alu0)?alu0:0.0f);\n  float alu2 = fma(val2.y,val4.y,(val2.x*val4.x));\n  float alu3 = ((({volatile float z = 0.0f; z;})<alu2)?alu2:0.0f);\n  float alu4 = fma(val5,val4.y,(val2.y*val4.x));\n  float alu5 = ((({volatile float z = 0.0f; z;})<alu4)?alu4:0.0f);\n  float alu6 = fma(0.0f,val4.y,(val5*val4.x));\n  float alu7 = ((({volatile float z = 0.0f; z;})<alu6)?alu6:0.0f);\n  *((device float4*)((((device float*)(val0))+0))) = float4(alu1,alu3,alu5,alu7);\n}"
88 Ops.PROGRAM dtypes.void [85, 86, 87] ProgramInfo(params=(%1, %9, %15), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
89 Ops.SINK dtypes.void [43, 88]

