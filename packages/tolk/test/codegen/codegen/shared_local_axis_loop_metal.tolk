# tolk D563 golden=e58f18df26c989d3b0e4c99dbf30c483
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=1, dtype=dtypes.i32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.i32 [1, 3]
5 Ops.BUFFER dtypes.i32 [0] ParamArg(slot=11, dtype=dtypes.i32, addrspace=AddrSpace.LOCAL)
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SPECIAL dtypes.i32 [7] "lidx0"
9 Ops.AFTER dtypes.i32 [5, 8]
10 Ops.INDEX dtypes.i32 [9, 3]
11 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
12 Ops.INDEX dtypes.i32 [11, 3]
13 Ops.LOAD dtypes.i32 [12]
14 Ops.STORE dtypes.void [10, 13]
15 Ops.BARRIER dtypes.void [14]
16 Ops.AFTER dtypes.i32 [5, 15]
17 Ops.CMPEQ dtypes.bool [8, 3]
18 Ops.CAST dtypes.i32 [0] dtypes.i32
19 Ops.WHERE dtypes.i32 [17, 18, 3]
20 Ops.AFTER dtypes.i32 [19, 8, 15]
21 Ops.RANGE dtypes.i32 [20] (AxisType.LOOP, 1)
22 Ops.AFTER dtypes.i32 [16, 21]
23 Ops.INDEX dtypes.i32 [22, 3]
24 Ops.LOAD dtypes.i32 [23]
25 Ops.STORE dtypes.void [4, 24]
26 Ops.END dtypes.void [25, 21]
27 Ops.SINK dtypes.void [26] KernelInfo(optimized=True)
28 Ops.IF dtypes.void [17]
29 Ops.ENDIF dtypes.void [28]
30 Ops.SINK dtypes.void [29] KernelInfo(estimates=Estimates(ops=2, lds=28, mem=8), optimized=True)
31 Ops.CONST dtypes.weakint [] 16
32 Ops.PARAM dtypes.u8 [31] ParamArg(slot=0, dtype=dtypes.u8, name="args")
33 Ops.BITCAST dtypes.u64 [32] dtypes.u64
34 Ops.INDEX dtypes.u64 [33, 18]
35 Ops.LOAD dtypes.u64 [34]
36 Ops.INDEX dtypes.u64 [33, 3]
37 Ops.LOAD dtypes.u64 [36]
38 Ops.REFPARAM dtypes.i32 [0, 37] ParamArg(slot=0, dtype=dtypes.i32)
39 Ops.INDEX dtypes.i32 [38, 3]
40 Ops.LOAD dtypes.i32 [39]
41 Ops.REFPARAM dtypes.i32 [0, 35] ParamArg(slot=1, dtype=dtypes.i32)
42 Ops.INDEX dtypes.i32 [41, 3]
43 Ops.STORE dtypes.void [10, 40]
44 Ops.BARRIER dtypes.void [43]
45 Ops.AFTER dtypes.i32 [5, 44]
46 Ops.AFTER dtypes.i32 [3, 28]
47 Ops.AFTER dtypes.i32 [45, 46]
48 Ops.INDEX dtypes.i32 [47, 3]
49 Ops.LOAD dtypes.i32 [48]
50 Ops.STORE dtypes.void [42, 49]
51 Ops.LINEAR dtypes.void [31, 32, 0, 5, 33, 18, 34, 35, 2, 3, 36, 37, 38, 39, 40, 41, 42, 6, 7, 8, 9, 10, 43, 44, 45, 17, 2, 3, 28, 46, 47, 48, 49, 50, 29, 30]
52 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void test(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  threadgroup __attribute__((aligned(16))) int buf0[1];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_16))+0));\n  int val2 = (*(((device int*)(val1))+0));\n  int lidx0 = lid.x; /* 2 */\n  *(buf0+0) = val2;\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  if ((lidx0==0)) {\n    int val3 = (*(buf0+0));\n    *(((device int*)(val0))+0) = val3;\n  }\n}"
53 Ops.PROGRAM dtypes.void [30, 51, 52] ProgramInfo(local_size=(2, 1, 1), params=(%11, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
54 Ops.SINK dtypes.void [27, 53]

