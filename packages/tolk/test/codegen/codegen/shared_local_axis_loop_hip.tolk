# tolk D563 golden=851bc8cd2efaaa4388b4ffffadf82673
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
31 Ops.AFTER dtypes.i32 [3, 28]
32 Ops.AFTER dtypes.i32 [16, 31]
33 Ops.INDEX dtypes.i32 [32, 3]
34 Ops.LOAD dtypes.i32 [33]
35 Ops.STORE dtypes.void [4, 34]
36 Ops.LINEAR dtypes.void [0, 11, 1, 5, 2, 3, 12, 13, 4, 6, 7, 8, 9, 10, 14, 15, 16, 17, 2, 3, 28, 31, 32, 33, 34, 35, 29, 30]
37 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 2))) test(int* data0_1, int* data1_1) {\n  __attribute__((shared, aligned(16)))int buf0[1];\n  int val0 = (*(data0_1+0));\n  int lidx0 = __ockl_get_local_id(0); /* 2 */\n  *(buf0+0) = val0;\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  if ((lidx0==0)) {\n    int val1 = (*(buf0+0));\n    *(data1_1+0) = val1;\n  }\n}"
38 Ops.PROGRAM dtypes.void [30, 36, 37] ProgramInfo(local_size=(2, 1, 1), params=(%11, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
39 Ops.SINK dtypes.void [27, 38]

