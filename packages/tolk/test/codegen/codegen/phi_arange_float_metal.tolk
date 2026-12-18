# tolk D501 golden=bb60ce105e980e125dc7e24ba26d4844
0 Ops.CONST dtypes.weakint [] 299
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 10
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "gidx0"
5 Ops.CONST dtypes.weakint [] 5
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.SHL dtypes.i32 [4, 6]
8 Ops.CONST dtypes.weakint [] 32
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SPECIAL dtypes.i32 [9] "lidx0"
11 Ops.ADD dtypes.i32 [7, 10]
12 Ops.INDEX dtypes.f32 [1, 11]
13 Ops.CONST dtypes.weakint [] 1
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.ADD dtypes.i32 [11, 14]
16 Ops.CAST dtypes.f32 [15] dtypes.f32
17 Ops.CONST dtypes.weakfloat [] 3.5
18 Ops.CAST dtypes.f32 [17] dtypes.f32
19 Ops.MUL dtypes.f32 [16, 18]
20 Ops.CONST dtypes.weakfloat [] 2.0
21 Ops.CAST dtypes.f32 [20] dtypes.f32
22 Ops.ADD dtypes.f32 [19, 21]
23 Ops.CAST dtypes.i32 [0] dtypes.i32
24 Ops.CMPLT dtypes.bool [11, 23]
25 Ops.STORE dtypes.void [12, 22, 24]
26 Ops.SINK dtypes.void [25] KernelInfo(name="E_10_32", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), optimized=True)
27 Ops.CONST dtypes.weakint [] 8
28 Ops.PARAM dtypes.u8 [27] ParamArg(slot=0, dtype=dtypes.u8, name="args")
29 Ops.BITCAST dtypes.u64 [28] dtypes.u64
30 Ops.CONST dtypes.weakint [] 0
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.INDEX dtypes.u64 [29, 31]
33 Ops.LOAD dtypes.u64 [32]
34 Ops.REFPARAM dtypes.f32 [0, 33] ParamArg(slot=0, dtype=dtypes.f32)
35 Ops.INDEX dtypes.f32 [34, 11]
36 Ops.STORE dtypes.void [35, 22]
37 Ops.SINK dtypes.void [36] KernelInfo(name="E_10_32", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), estimates=Estimates(ops=1280, lds=1280, mem=1196), optimized=True)
38 Ops.IF dtypes.void [24, 35]
39 Ops.ENDIF dtypes.void [38]
40 Ops.LINEAR dtypes.void [27, 28, 29, 30, 31, 32, 33, 0, 34, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 35, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 38, 36, 39, 37]
41 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_10_32(device unsigned char* args_8, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_8))+0));\n  int gidx0 = gid.x; /* 10 */\n  int lidx0 = lid.x; /* 32 */\n  int alu0 = ((gidx0<<5)+lidx0);\n  if ((alu0<299)) {\n    *(((device float*)(val0))+alu0) = ((((float)((alu0+1)))*3.5f)+2.0f);\n  }\n}"
42 Ops.PROGRAM dtypes.void [37, 40, 41] ProgramInfo(global_size=(10, 1, 1), local_size=(32, 1, 1), params=(%1,), globals=(0,), outs=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
43 Ops.SINK dtypes.void [26, 42]

