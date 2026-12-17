# tolk D88 golden=afb02ec037069def170043ed6327fb55
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 4
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "gidx0"
5 Ops.ADD dtypes.i32 [4, 3]
6 Ops.INDEX dtypes.f32 [1, 5]
7 Ops.CONST dtypes.weakfloat [] 2.0
8 Ops.CAST dtypes.f32 [7] dtypes.f32
9 Ops.CONST dtypes.weakint [] 0
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SPECIAL dtypes.i32 [3] "gidx1"
12 Ops.CMPLT dtypes.bool [10, 11]
13 Ops.CONST dtypes.weakint [] 2
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.CMPLT dtypes.bool [11, 14]
16 Ops.AND dtypes.bool [12, 15]
17 Ops.CONST dtypes.weakfloat [] 0.0
18 Ops.CAST dtypes.f32 [17] dtypes.f32
19 Ops.LOAD dtypes.f32 [6, 18, 16]
20 Ops.CMPNE dtypes.bool [19, 18]
21 Ops.AND dtypes.bool [16, 20]
22 Ops.STORE dtypes.void [6, 8, 21]
23 Ops.SINK dtypes.void [22] KernelInfo(name="E_4_4", optimized=True)
24 Ops.CONST dtypes.weakint [] 8
25 Ops.PARAM dtypes.u8 [24] ParamArg(slot=0, dtype=dtypes.u8, name="args")
26 Ops.BITCAST dtypes.u64 [25] dtypes.u64
27 Ops.INDEX dtypes.u64 [26, 10]
28 Ops.LOAD dtypes.u64 [27]
29 Ops.REFPARAM dtypes.f32 [0, 28] ParamArg(slot=0, dtype=dtypes.f32)
30 Ops.INDEX dtypes.f32 [29, 5]
31 Ops.STORE dtypes.void [30, 8]
32 Ops.SINK dtypes.void [31] KernelInfo(name="E_4_4", estimates=Estimates(ops=80, lds=128, mem=128), optimized=True)
33 Ops.LOAD dtypes.f32 [30, 18, 16]
34 Ops.CMPNE dtypes.bool [33, 18]
35 Ops.AND dtypes.bool [16, 34]
36 Ops.IF dtypes.void [35, 30]
37 Ops.ENDIF dtypes.void [36]
38 Ops.LINEAR dtypes.void [24, 25, 9, 10, 26, 27, 28, 2, 3, 4, 11, 0, 29, 5, 30, 17, 18, 13, 14, 15, 12, 16, 33, 7, 8, 34, 35, 36, 31, 37, 32]
39 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_4_4(device unsigned char* args_8, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_8))+0));\n  int gidx0 = gid.x; /* 4 */\n  int gidx1 = gid.y; /* 4 */\n  bool alu0 = ((0<gidx1)&(gidx1<2));\n  float val1 = (alu0?*(((device float*)(val0))+(gidx0+4)):0.0f);\n  if ((alu0&(val1!=({volatile float z = 0.0f; z;})))) {\n    *(((device float*)(val0))+(gidx0+4)) = 2.0f;\n  }\n}"
40 Ops.PROGRAM dtypes.void [32, 38, 39] ProgramInfo(global_size=(4, 4, 1), params=(%1,), globals=(0,), outs=(0,), ins=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
41 Ops.SINK dtypes.void [23, 40]

