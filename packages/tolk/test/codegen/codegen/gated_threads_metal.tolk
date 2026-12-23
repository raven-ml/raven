# tolk D563 golden=d413e4012650b9f670d2358951d92c63
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "lidx0"
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.CMPNE dtypes.bool [3, 5]
7 Ops.CONST dtypes.weakint [] 1
8 Ops.CAST dtypes.i32 [7] dtypes.i32
9 Ops.WHERE dtypes.i32 [6, 8, 5]
10 Ops.RANGE dtypes.i32 [9] (AxisType.LOOP, 0)
11 Ops.AFTER dtypes.i32 [1, 10]
12 Ops.INDEX dtypes.i32 [11, 3]
13 Ops.STORE dtypes.void [12, 8]
14 Ops.END dtypes.void [13, 10]
15 Ops.SINK dtypes.void [14] KernelInfo(optimized=True)
16 Ops.CONST dtypes.weakint [] 8
17 Ops.PARAM dtypes.u8 [16] ParamArg(slot=0, dtype=dtypes.u8, name="args")
18 Ops.BITCAST dtypes.u64 [17] dtypes.u64
19 Ops.INDEX dtypes.u64 [18, 5]
20 Ops.LOAD dtypes.u64 [19]
21 Ops.REFPARAM dtypes.i32 [0, 20] ParamArg(slot=0, dtype=dtypes.i32)
22 Ops.AFTER dtypes.i32 [21, 10]
23 Ops.INDEX dtypes.i32 [22, 3]
24 Ops.STORE dtypes.void [23, 8]
25 Ops.END dtypes.void [24, 10]
26 Ops.SINK dtypes.void [25] KernelInfo(estimates=Estimates(ops=8, lds=16, mem=16), optimized=True)
27 Ops.LINEAR dtypes.void [16, 17, 18, 4, 5, 19, 20, 0, 21, 2, 3, 6, 7, 8, 9, 10, 22, 23, 24, 25, 26]
28 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void test(device unsigned char* args_8, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_8))+0));\n  int lidx0 = lid.x; /* 4 */\n  int alu0 = ((lidx0!=0)?1:0);\n  for (int Lidx0 = 0; Lidx0 < alu0; Lidx0++) {\n    *(((device int*)(val0))+lidx0) = 1;\n  }\n}"
29 Ops.PROGRAM dtypes.void [26, 27, 28] ProgramInfo(local_size=(4, 1, 1), params=(%1,), globals=(0,), outs=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
30 Ops.SINK dtypes.void [15, 29]

