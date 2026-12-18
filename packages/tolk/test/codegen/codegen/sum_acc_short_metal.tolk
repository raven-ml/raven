# tolk D89 D342 golden=e8030d2c76a7a40adcd26fead884cc56
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.i32 [1, 3]
5 Ops.BUFFER dtypes.i32 [0] ParamArg(slot=1, dtype=dtypes.i32, addrspace=AddrSpace.REG)
6 Ops.INDEX dtypes.i32 [5, 3]
7 Ops.STORE dtypes.void [6, 3]
8 Ops.CONST dtypes.weakint [] 3
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.RANGE dtypes.i32 [9] (AxisType.WEAK, 0)
11 Ops.AFTER dtypes.i32 [5, 7, 10]
12 Ops.INDEX dtypes.i32 [11, 3]
13 Ops.LOAD dtypes.i32 [12]
14 Ops.CAST dtypes.u32 [13] dtypes.u32
15 Ops.PARAM dtypes.i16 [8] ParamArg(slot=1, dtype=dtypes.i16)
16 Ops.INDEX dtypes.i16 [15, 10]
17 Ops.LOAD dtypes.i16 [16]
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.CAST dtypes.u32 [18] dtypes.u32
20 Ops.ADD dtypes.u32 [14, 19]
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.STORE dtypes.void [12, 21]
23 Ops.END dtypes.void [22, 10]
24 Ops.AFTER dtypes.i32 [5, 23]
25 Ops.INDEX dtypes.i32 [24, 3]
26 Ops.LOAD dtypes.i32 [25]
27 Ops.STORE dtypes.void [4, 26]
28 Ops.SINK dtypes.void [27] KernelInfo(name="r_3", optimized=True)
29 Ops.CONST dtypes.weakint [] 16
30 Ops.PARAM dtypes.u8 [29] ParamArg(slot=0, dtype=dtypes.u8, name="args")
31 Ops.BITCAST dtypes.u64 [30] dtypes.u64
32 Ops.INDEX dtypes.u64 [31, 3]
33 Ops.LOAD dtypes.u64 [32]
34 Ops.REFPARAM dtypes.i32 [0, 33] ParamArg(slot=0, dtype=dtypes.i32)
35 Ops.INDEX dtypes.i32 [34, 3]
36 Ops.CAST dtypes.i32 [0] dtypes.i32
37 Ops.INDEX dtypes.u64 [31, 36]
38 Ops.LOAD dtypes.u64 [37]
39 Ops.REFPARAM dtypes.i16 [8, 38] ParamArg(slot=1, dtype=dtypes.i16)
40 Ops.INDEX dtypes.i16 [39, 10]
41 Ops.LOAD dtypes.i16 [40]
42 Ops.CAST dtypes.i32 [41] dtypes.i32
43 Ops.CAST dtypes.u32 [42] dtypes.u32
44 Ops.ADD dtypes.u32 [14, 43]
45 Ops.CAST dtypes.i32 [44] dtypes.i32
46 Ops.STORE dtypes.void [12, 45]
47 Ops.END dtypes.void [46, 10]
48 Ops.AFTER dtypes.i32 [5, 47]
49 Ops.INDEX dtypes.i32 [48, 3]
50 Ops.LOAD dtypes.i32 [49]
51 Ops.STORE dtypes.void [35, 50]
52 Ops.SINK dtypes.void [51] KernelInfo(name="r_3", estimates=Estimates(ops=3, lds=10, mem=10), optimized=True)
53 Ops.LINEAR dtypes.void [29, 30, 0, 5, 31, 36, 37, 38, 2, 3, 6, 8, 9, 39, 7, 10, 11, 12, 13, 40, 41, 14, 42, 43, 44, 45, 46, 47, 32, 33, 48, 49, 50, 34, 35, 51, 52]
54 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_3(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  int buf0[1];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  *(buf0+0) = 0;\n  for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {\n    short val1 = (*(((device short*)(val0))+Lidx0));\n    *(buf0+0) = ((int)((((uint)((*(buf0+0))))+((uint)(((int)(val1)))))));\n  }\n  unsigned long val2 = (*(((device unsigned long*)(args_16))+0));\n  *(((device int*)(val2))+0) = (*(buf0+0));\n}"
55 Ops.PROGRAM dtypes.void [52, 53, 54] ProgramInfo(params=(%1, %15), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
56 Ops.SINK dtypes.void [28, 55]

