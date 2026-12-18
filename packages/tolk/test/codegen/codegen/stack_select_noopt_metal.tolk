# tolk D527 golden=d37d4f4efa4c7f0bed7c4fd19f906dc3
0 Ops.CONST dtypes.weakint [] 60
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "gidx0"
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 28
6 Ops.PARAM dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32)
7 Ops.CONST dtypes.weakint [] -12
8 Ops.CAST dtypes.i32 [7] dtypes.i32
9 Ops.ADD dtypes.i32 [3, 8]
10 Ops.INDEX dtypes.f32 [6, 9]
11 Ops.CONST dtypes.weakfloat [] 0.0
12 Ops.CAST dtypes.f32 [11] dtypes.f32
13 Ops.CONST dtypes.weakint [] 11
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.CMPLT dtypes.bool [14, 3]
16 Ops.CONST dtypes.weakint [] 40
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.CMPLT dtypes.bool [3, 17]
19 Ops.AND dtypes.bool [15, 18]
20 Ops.LOAD dtypes.f32 [10, 12, 19]
21 Ops.STORE dtypes.void [4, 20]
22 Ops.SINK dtypes.void [21] KernelInfo(name="E_60", optimized=True)
23 Ops.CONST dtypes.weakint [] 16
24 Ops.PARAM dtypes.u8 [23] ParamArg(slot=0, dtype=dtypes.u8, name="args")
25 Ops.BITCAST dtypes.u64 [24] dtypes.u64
26 Ops.CONST dtypes.weakint [] 0
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.INDEX dtypes.u64 [25, 27]
29 Ops.LOAD dtypes.u64 [28]
30 Ops.REFPARAM dtypes.f32 [0, 29] ParamArg(slot=0, dtype=dtypes.f32)
31 Ops.INDEX dtypes.f32 [30, 3]
32 Ops.CONST dtypes.weakint [] 1
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.INDEX dtypes.u64 [25, 33]
35 Ops.LOAD dtypes.u64 [34]
36 Ops.REFPARAM dtypes.f32 [5, 35] ParamArg(slot=1, dtype=dtypes.f32)
37 Ops.INDEX dtypes.f32 [36, 9]
38 Ops.LOAD dtypes.f32 [37, 12, 19]
39 Ops.STORE dtypes.void [31, 38]
40 Ops.SINK dtypes.void [39] KernelInfo(name="E_60", estimates=Estimates(ops=180, lds=480, mem=352), optimized=True)
41 Ops.LINEAR dtypes.void [23, 24, 25, 26, 27, 28, 29, 32, 33, 34, 35, 0, 2, 3, 5, 36, 7, 8, 9, 37, 11, 12, 13, 14, 15, 16, 17, 18, 19, 38, 30, 31, 39, 40]
42 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_60(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_16))+1));\n  int gidx0 = gid.x; /* 60 */\n  float val2 = (((11<gidx0)&(gidx0<40))?*(((device float*)(val1))+(gidx0+-12)):0.0f);\n  *(((device float*)(val0))+gidx0) = val2;\n}"
43 Ops.PROGRAM dtypes.void [40, 41, 42] ProgramInfo(global_size=(60, 1, 1), params=(%1, %6), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
44 Ops.SINK dtypes.void [22, 43]

