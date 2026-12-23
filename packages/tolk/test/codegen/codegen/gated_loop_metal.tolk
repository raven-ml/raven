# tolk D563 golden=c0df46d3e230b751c4ef7f04c88395f2
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.RANGE dtypes.i32 [2] (AxisType.LOOP, 0)
4 Ops.CONST dtypes.weakint [] 8
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.CMPLT dtypes.bool [3, 5]
7 Ops.CONST dtypes.weakint [] 1
8 Ops.CAST dtypes.i32 [7] dtypes.i32
9 Ops.CONST dtypes.weakint [] 0
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.WHERE dtypes.i32 [6, 8, 10]
12 Ops.AFTER dtypes.i32 [11, 3]
13 Ops.AFTER dtypes.i32 [12, 3]
14 Ops.RANGE dtypes.i32 [13] (AxisType.LOOP, 1)
15 Ops.AFTER dtypes.i32 [1, 14]
16 Ops.INDEX dtypes.i32 [15, 3]
17 Ops.STORE dtypes.void [16, 3]
18 Ops.END dtypes.void [17, 14]
19 Ops.END dtypes.void [18, 3]
20 Ops.SINK dtypes.void [19] KernelInfo(optimized=True)
21 Ops.PARAM dtypes.u8 [4] ParamArg(slot=0, dtype=dtypes.u8, name="args")
22 Ops.BITCAST dtypes.u64 [21] dtypes.u64
23 Ops.INDEX dtypes.u64 [22, 10]
24 Ops.LOAD dtypes.u64 [23]
25 Ops.REFPARAM dtypes.i32 [0, 24] ParamArg(slot=0, dtype=dtypes.i32)
26 Ops.AFTER dtypes.i32 [25, 14]
27 Ops.INDEX dtypes.i32 [26, 3]
28 Ops.STORE dtypes.void [27, 3]
29 Ops.END dtypes.void [28, 14]
30 Ops.END dtypes.void [29, 3]
31 Ops.SINK dtypes.void [30] KernelInfo(estimates=Estimates(ops=32, lds=64, mem=64), optimized=True)
32 Ops.LINEAR dtypes.void [4, 21, 22, 9, 10, 23, 24, 0, 25, 2, 5, 7, 8, 3, 6, 11, 12, 13, 14, 26, 27, 28, 29, 30, 31]
33 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void test(device unsigned char* args_8, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_8))+0));\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    int alu0 = ((Lidx0<8)?1:0);\n    for (int Lidx1 = 0; Lidx1 < alu0; Lidx1++) {\n      *(((device int*)(val0))+Lidx0) = Lidx0;\n    }\n  }\n}"
34 Ops.PROGRAM dtypes.void [31, 32, 33] ProgramInfo(params=(%1,), globals=(0,), outs=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
35 Ops.SINK dtypes.void [20, 34]

