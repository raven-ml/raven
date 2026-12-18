# tolk D89 D342 golden=86bba074f4b173afaf60d0b410ad7e77
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=1, dtype=dtypes.i32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.i32 [1, 3]
5 Ops.BUFFER dtypes.i32 [0] ParamArg(slot=21, dtype=dtypes.i32, addrspace=AddrSpace.LOCAL)
6 Ops.INDEX dtypes.i32 [5, 3]
7 Ops.BUFFER dtypes.i32 [0] ParamArg(slot=19, dtype=dtypes.i32, addrspace=AddrSpace.REG)
8 Ops.INDEX dtypes.i32 [7, 3]
9 Ops.STORE dtypes.void [8, 3]
10 Ops.CONST dtypes.weakint [] 4
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.RANGE dtypes.i32 [11] (AxisType.WEAK, 0)
13 Ops.AFTER dtypes.i32 [7, 9, 12]
14 Ops.INDEX dtypes.i32 [13, 3]
15 Ops.LOAD dtypes.i32 [14]
16 Ops.CAST dtypes.u32 [15] dtypes.u32
17 Ops.PARAM dtypes.i32 [10] ParamArg(slot=0, dtype=dtypes.i32)
18 Ops.INDEX dtypes.i32 [17, 12]
19 Ops.LOAD dtypes.i32 [18]
20 Ops.CAST dtypes.u32 [19] dtypes.u32
21 Ops.ADD dtypes.u32 [16, 20]
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.STORE dtypes.void [14, 22]
24 Ops.END dtypes.void [23, 12]
25 Ops.AFTER dtypes.i32 [7, 24]
26 Ops.INDEX dtypes.i32 [25, 3]
27 Ops.LOAD dtypes.i32 [26]
28 Ops.STORE dtypes.void [6, 27]
29 Ops.BARRIER dtypes.void [28]
30 Ops.AFTER dtypes.i32 [5, 29]
31 Ops.INDEX dtypes.i32 [30, 3]
32 Ops.LOAD dtypes.i32 [31]
33 Ops.CAST dtypes.u32 [32] dtypes.u32
34 Ops.BUFFER dtypes.i32 [0] ParamArg(slot=22, dtype=dtypes.i32, addrspace=AddrSpace.LOCAL)
35 Ops.INDEX dtypes.i32 [34, 3]
36 Ops.CONST dtypes.weakint [] 3
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.STORE dtypes.void [35, 37]
39 Ops.BARRIER dtypes.void [38]
40 Ops.AFTER dtypes.i32 [34, 39]
41 Ops.INDEX dtypes.i32 [40, 3]
42 Ops.LOAD dtypes.i32 [41]
43 Ops.CAST dtypes.u32 [42] dtypes.u32
44 Ops.ADD dtypes.u32 [33, 43]
45 Ops.CAST dtypes.i32 [44] dtypes.i32
46 Ops.STORE dtypes.void [4, 45]
47 Ops.SINK dtypes.void [46] KernelInfo(optimized=True)
48 Ops.SINK dtypes.void [46] KernelInfo(estimates=Estimates(ops=5, lds=36, mem=20), optimized=True)
49 Ops.LINEAR dtypes.void [10, 17, 0, 1, 7, 5, 34, 2, 3, 8, 11, 9, 12, 13, 14, 15, 18, 19, 16, 20, 21, 22, 23, 24, 25, 26, 27, 6, 28, 29, 30, 31, 32, 35, 36, 37, 38, 39, 40, 41, 42, 4, 33, 43, 44, 45, 46, 48]
50 Ops.SOURCE dtypes.void [] "\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 1))) test(int* data0_4, int* data1_1) {\n  int buf0[1];\n  __attribute__((shared, aligned(16)))int buf1[1];\n  __attribute__((shared, aligned(16)))int buf2[1];\n  *(buf0+0) = 0;\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    int val0 = (*(data0_4+Lidx0));\n    *(buf0+0) = ((int)((((unsigned int)((*(buf0+0))))+((unsigned int)(val0)))));\n  }\n  *(buf1+0) = (*(buf0+0));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  int val1 = (*(buf1+0));\n  *(buf2+0) = 3;\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  int val2 = (*(buf2+0));\n  *(data1_1+0) = ((int)((((unsigned int)(val1))+((unsigned int)(val2)))));\n}"
51 Ops.PROGRAM dtypes.void [48, 49, 50] ProgramInfo(params=(%17, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
52 Ops.SINK dtypes.void [47, 51]

