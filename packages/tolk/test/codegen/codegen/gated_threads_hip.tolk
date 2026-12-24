# tolk D563 golden=3e54e4b71ea5e0bac751cd871fc19ffd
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
16 Ops.IF dtypes.void [6]
17 Ops.ENDIF dtypes.void [16]
18 Ops.SINK dtypes.void [17] KernelInfo(estimates=Estimates(ops=4, lds=16, mem=16), optimized=True)
19 Ops.AFTER dtypes.i32 [5, 16]
20 Ops.AFTER dtypes.i32 [1, 19]
21 Ops.INDEX dtypes.i32 [20, 3]
22 Ops.STORE dtypes.void [21, 8]
23 Ops.LINEAR dtypes.void [0, 1, 2, 3, 4, 5, 6, 7, 8, 4, 5, 16, 19, 20, 21, 22, 17, 18]
24 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 4))) test(int* data0_4) {\n  int lidx0 = __ockl_get_local_id(0); /* 4 */\n  if ((lidx0!=0)) {\n    *(data0_4+lidx0) = 1;\n  }\n}"
25 Ops.PROGRAM dtypes.void [18, 23, 24] ProgramInfo(local_size=(4, 1, 1), params=(%1,), globals=(0,), outs=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
26 Ops.SINK dtypes.void [15, 25]

