# tolk D501 D563 golden=3a3ac2e74e5162eaa4bd224427cd4864
0 Ops.CONST dtypes.weakint [] 255
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
2 Ops.CONST dtypes.weakint [] 8
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "gidx0"
5 Ops.CONST dtypes.weakint [] 5
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.SHL dtypes.i32 [4, 6]
8 Ops.CONST dtypes.weakint [] 32
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SPECIAL dtypes.i32 [9] "lidx0"
11 Ops.ADD dtypes.i32 [7, 10]
12 Ops.CAST dtypes.i32 [0] dtypes.i32
13 Ops.CMPLT dtypes.bool [11, 12]
14 Ops.CONST dtypes.weakint [] 1
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.CONST dtypes.weakint [] 0
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.WHERE dtypes.i32 [13, 15, 17]
19 Ops.AFTER dtypes.i32 [18, 4, 10]
20 Ops.RANGE dtypes.i32 [19] (AxisType.LOOP, 1)
21 Ops.AFTER dtypes.i32 [1, 20]
22 Ops.INDEX dtypes.i32 [21, 11]
23 Ops.STORE dtypes.void [22, 11]
24 Ops.END dtypes.void [23, 20]
25 Ops.SINK dtypes.void [24] KernelInfo(name="E_8_32", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), optimized=True)
26 Ops.PARAM dtypes.u8 [2] ParamArg(slot=0, dtype=dtypes.u8, name="args")
27 Ops.BITCAST dtypes.u64 [26] dtypes.u64
28 Ops.INDEX dtypes.u64 [27, 17]
29 Ops.LOAD dtypes.u64 [28]
30 Ops.REFPARAM dtypes.i32 [0, 29] ParamArg(slot=0, dtype=dtypes.i32)
31 Ops.AFTER dtypes.i32 [30, 20]
32 Ops.INDEX dtypes.i32 [31, 11]
33 Ops.STORE dtypes.void [32, 11]
34 Ops.END dtypes.void [33, 20]
35 Ops.SINK dtypes.void [34] KernelInfo(name="E_8_32", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), estimates=Estimates(ops=512, lds=1024, mem=1020), optimized=True)
36 Ops.LINEAR dtypes.void [2, 26, 27, 16, 17, 28, 29, 0, 30, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18, 19, 20, 31, 32, 33, 34, 35]
37 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_8_32(device unsigned char* args_8, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_8))+0));\n  int gidx0 = gid.x; /* 8 */\n  int lidx0 = lid.x; /* 32 */\n  int alu0 = ((gidx0<<5)+lidx0);\n  int alu1 = ((alu0<255)?1:0);\n  for (int Lidx1 = 0; Lidx1 < alu1; Lidx1++) {\n    *(((device int*)(val0))+alu0) = alu0;\n  }\n}"
38 Ops.PROGRAM dtypes.void [35, 36, 37] ProgramInfo(global_size=(8, 1, 1), local_size=(32, 1, 1), params=(%1,), globals=(0,), outs=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
39 Ops.SINK dtypes.void [25, 38]

