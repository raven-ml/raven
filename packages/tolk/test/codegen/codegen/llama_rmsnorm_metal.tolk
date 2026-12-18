# tolk D25 D89 golden=96e16b1e5eacf07b81c64bf588892a74
0 Ops.CONST dtypes.weakint [] 2
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "lidx0"
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 16
6 Ops.PARAM dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32)
7 Ops.CONST dtypes.weakint [] 3
8 Ops.CAST dtypes.i32 [7] dtypes.i32
9 Ops.SHL dtypes.i32 [3, 8]
10 Ops.CONST dtypes.weakint [] 4
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.ADD dtypes.i32 [9, 11]
13 Ops.SHRINK dtypes.f32 [6, 12, 11]
14 Ops.LOAD dtypes.f32 [13]
15 Ops.INDEX dtypes.f32 [14, 8]
16 Ops.INDEX dtypes.f32 [14, 2]
17 Ops.CONST dtypes.weakint [] 1
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.INDEX dtypes.f32 [14, 18]
20 Ops.CONST dtypes.weakint [] 0
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.INDEX dtypes.f32 [14, 21]
23 Ops.SHRINK dtypes.f32 [6, 9, 11]
24 Ops.LOAD dtypes.f32 [23]
25 Ops.INDEX dtypes.f32 [24, 8]
26 Ops.INDEX dtypes.f32 [24, 2]
27 Ops.INDEX dtypes.f32 [24, 18]
28 Ops.INDEX dtypes.f32 [24, 21]
29 Ops.MUL dtypes.f32 [28, 28]
30 Ops.MULACC dtypes.f32 [27, 27, 29]
31 Ops.MULACC dtypes.f32 [26, 26, 30]
32 Ops.MULACC dtypes.f32 [25, 25, 31]
33 Ops.MULACC dtypes.f32 [22, 22, 32]
34 Ops.MULACC dtypes.f32 [19, 19, 33]
35 Ops.MULACC dtypes.f32 [16, 16, 34]
36 Ops.MULACC dtypes.f32 [15, 15, 35]
37 Ops.CONST dtypes.weakfloat [] 0.125
38 Ops.CAST dtypes.f32 [37] dtypes.f32
39 Ops.MUL dtypes.f32 [36, 38]
40 Ops.CONST dtypes.weakfloat [] 9.999999747378752e-06
41 Ops.CAST dtypes.f32 [40] dtypes.f32
42 Ops.ADD dtypes.f32 [39, 41]
43 Ops.SQRT dtypes.f32 [42]
44 Ops.RECIP dtypes.f32 [43]
45 Ops.STORE dtypes.void [4, 44]
46 Ops.SINK dtypes.void [45] KernelInfo(name="r_2_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL))), optimized=True)
47 Ops.PARAM dtypes.u8 [5] ParamArg(slot=0, dtype=dtypes.u8, name="args")
48 Ops.BITCAST dtypes.u64 [47] dtypes.u64
49 Ops.INDEX dtypes.u64 [48, 21]
50 Ops.LOAD dtypes.u64 [49]
51 Ops.REFPARAM dtypes.f32 [0, 50] ParamArg(slot=0, dtype=dtypes.f32)
52 Ops.INDEX dtypes.f32 [51, 3]
53 Ops.INDEX dtypes.u64 [48, 18]
54 Ops.LOAD dtypes.u64 [53]
55 Ops.REFPARAM dtypes.f32 [5, 54] ParamArg(slot=1, dtype=dtypes.f32)
56 Ops.SHRINK dtypes.f32 [55, 12, 11]
57 Ops.LOAD dtypes.f32 [56]
58 Ops.INDEX dtypes.f32 [57, 8]
59 Ops.INDEX dtypes.f32 [57, 2]
60 Ops.INDEX dtypes.f32 [57, 18]
61 Ops.INDEX dtypes.f32 [57, 21]
62 Ops.SHRINK dtypes.f32 [55, 9, 11]
63 Ops.LOAD dtypes.f32 [62]
64 Ops.INDEX dtypes.f32 [63, 8]
65 Ops.INDEX dtypes.f32 [63, 2]
66 Ops.INDEX dtypes.f32 [63, 18]
67 Ops.INDEX dtypes.f32 [63, 21]
68 Ops.MUL dtypes.f32 [67, 67]
69 Ops.MULACC dtypes.f32 [66, 66, 68]
70 Ops.MULACC dtypes.f32 [65, 65, 69]
71 Ops.MULACC dtypes.f32 [64, 64, 70]
72 Ops.MULACC dtypes.f32 [61, 61, 71]
73 Ops.MULACC dtypes.f32 [60, 60, 72]
74 Ops.MULACC dtypes.f32 [59, 59, 73]
75 Ops.MULACC dtypes.f32 [58, 58, 74]
76 Ops.MUL dtypes.f32 [75, 38]
77 Ops.ADD dtypes.f32 [76, 41]
78 Ops.SQRT dtypes.f32 [77]
79 Ops.RECIP dtypes.f32 [78]
80 Ops.STORE dtypes.void [52, 79]
81 Ops.SINK dtypes.void [80] KernelInfo(name="r_2_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL))), estimates=Estimates(ops=38, lds=72, mem=72), optimized=True)
82 Ops.LINEAR dtypes.void [5, 47, 48, 20, 21, 49, 50, 17, 18, 53, 54, 0, 2, 3, 55, 7, 8, 9, 10, 11, 12, 56, 57, 62, 63, 51, 52, 58, 59, 60, 61, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 37, 38, 76, 40, 41, 77, 78, 79, 80, 81]
83 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_2_8(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_16))+1));\n  int lidx0 = lid.x; /* 2 */\n  int alu0 = (lidx0<<3);\n  float4 val2 = (*((device float4*)((((device float*)(val1))+(alu0+4)))));\n  float4 val3 = (*((device float4*)((((device float*)(val1))+alu0))));\n  *(((device float*)(val0))+lidx0) = (1/sqrt(((fma(val2.w,val2.w,fma(val2.z,val2.z,fma(val2.y,val2.y,fma(val2.x,val2.x,fma(val3.w,val3.w,fma(val3.z,val3.z,fma(val3.y,val3.y,(val3.x*val3.x))))))))*0.125f)+9.999999747378752e-06f)));\n}"
84 Ops.PROGRAM dtypes.void [81, 82, 83] ProgramInfo(local_size=(2, 1, 1), params=(%1, %6), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
85 Ops.SINK dtypes.void [46, 84]

