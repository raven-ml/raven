# tolk D89 D342 golden=c3ae3b4617a79b50e41f0d93251fde93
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
15 Ops.PARAM dtypes.u8 [8] ParamArg(slot=1, dtype=dtypes.u8)
16 Ops.INDEX dtypes.u8 [15, 10]
17 Ops.LOAD dtypes.u8 [16]
18 Ops.CAST dtypes.u8 [2] dtypes.u8
19 Ops.CMPNE dtypes.bool [17, 18]
20 Ops.CAST dtypes.i32 [19] dtypes.i32
21 Ops.CAST dtypes.u32 [20] dtypes.u32
22 Ops.ADD dtypes.u32 [14, 21]
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.STORE dtypes.void [12, 23]
25 Ops.END dtypes.void [24, 10]
26 Ops.AFTER dtypes.i32 [5, 25]
27 Ops.INDEX dtypes.i32 [26, 3]
28 Ops.LOAD dtypes.i32 [27]
29 Ops.STORE dtypes.void [4, 28]
30 Ops.SINK dtypes.void [29] KernelInfo(name="r_3", optimized=True)
31 Ops.CONST dtypes.weakint [] 16
32 Ops.PARAM dtypes.u8 [31] ParamArg(slot=0, dtype=dtypes.u8, name="args")
33 Ops.BITCAST dtypes.u64 [32] dtypes.u64
34 Ops.INDEX dtypes.u64 [33, 3]
35 Ops.LOAD dtypes.u64 [34]
36 Ops.REFPARAM dtypes.i32 [0, 35] ParamArg(slot=0, dtype=dtypes.i32)
37 Ops.INDEX dtypes.i32 [36, 3]
38 Ops.CAST dtypes.i32 [0] dtypes.i32
39 Ops.INDEX dtypes.u64 [33, 38]
40 Ops.LOAD dtypes.u64 [39]
41 Ops.REFPARAM dtypes.u8 [8, 40] ParamArg(slot=1, dtype=dtypes.u8)
42 Ops.INDEX dtypes.u8 [41, 10]
43 Ops.LOAD dtypes.u8 [42]
44 Ops.CMPNE dtypes.bool [43, 18]
45 Ops.CAST dtypes.i32 [44] dtypes.i32
46 Ops.CAST dtypes.u32 [45] dtypes.u32
47 Ops.ADD dtypes.u32 [14, 46]
48 Ops.CAST dtypes.i32 [47] dtypes.i32
49 Ops.STORE dtypes.void [12, 48]
50 Ops.END dtypes.void [49, 10]
51 Ops.AFTER dtypes.i32 [5, 50]
52 Ops.INDEX dtypes.i32 [51, 3]
53 Ops.LOAD dtypes.i32 [52]
54 Ops.STORE dtypes.void [37, 53]
55 Ops.SINK dtypes.void [54] KernelInfo(name="r_3", estimates=Estimates(ops=6, lds=7, mem=7), optimized=True)
56 Ops.LINEAR dtypes.void [31, 32, 0, 5, 33, 38, 39, 40, 2, 3, 6, 8, 9, 41, 18, 7, 10, 11, 12, 13, 42, 43, 14, 44, 45, 46, 47, 48, 49, 50, 34, 35, 51, 52, 53, 36, 37, 54, 55]
57 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_3(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  int buf0[1];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  *(buf0+0) = 0;\n  for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {\n    unsigned char val1 = (*(((device unsigned char*)(val0))+Lidx0));\n    *(buf0+0) = ((int)((((uint)((*(buf0+0))))+((uint)(((int)((val1!=((unsigned char)(0u))))))))));\n  }\n  unsigned long val2 = (*(((device unsigned long*)(args_16))+0));\n  *(((device int*)(val2))+0) = (*(buf0+0));\n}"
58 Ops.PROGRAM dtypes.void [55, 56, 57] ProgramInfo(params=(%1, %15), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
59 Ops.SINK dtypes.void [30, 58]

