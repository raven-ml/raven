# tolk D80 D151 golden=99e9e6f87b48f7c2d16ae5f5cae473bb
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.STACK dtypes.void []
3 Ops.PARAM dtypes.i32 [2] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(0, 16), name="block_lo", addrspace=AddrSpace.ALU)
4 Ops.PARAM dtypes.i32 [2] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 16), name="block_hi", addrspace=AddrSpace.ALU)
5 Ops.SUB dtypes.i32 [4, 3]
6 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 0)
7 Ops.ADD dtypes.i32 [3, 6]
8 Ops.INDEX dtypes.f32 [1, 7]
9 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
10 Ops.INDEX dtypes.f32 [9, 7]
11 Ops.LOAD dtypes.f32 [10]
12 Ops.STORE dtypes.void [8, 11]
13 Ops.END dtypes.void [12, 6]
14 Ops.SINK dtypes.void [13] KernelInfo(name="E_16", optimized=True, split=(16, 2, 3))
15 Ops.CONST dtypes.weakint [] 32
16 Ops.PARAM dtypes.u8 [15] ParamArg(slot=0, dtype=dtypes.u8, name="args")
17 Ops.BITCAST dtypes.u64 [16] dtypes.u64
18 Ops.CONST dtypes.weakint [] 0
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.INDEX dtypes.u64 [17, 19]
21 Ops.LOAD dtypes.u64 [20]
22 Ops.REFPARAM dtypes.f32 [0, 21] ParamArg(slot=0, dtype=dtypes.f32)
23 Ops.BITCAST dtypes.i32 [16] dtypes.i32
24 Ops.CONST dtypes.weakint [] 4
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.INDEX dtypes.i32 [23, 25]
27 Ops.LOAD dtypes.i32 [26]
28 Ops.CONST dtypes.weakint [] 5
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.INDEX dtypes.i32 [23, 29]
31 Ops.LOAD dtypes.i32 [30]
32 Ops.SUB dtypes.i32 [31, 27]
33 Ops.RANGE dtypes.i32 [32] (AxisType.WEAK, 0)
34 Ops.ADD dtypes.i32 [27, 33]
35 Ops.INDEX dtypes.f32 [22, 34]
36 Ops.CONST dtypes.weakint [] 1
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.INDEX dtypes.u64 [17, 37]
39 Ops.LOAD dtypes.u64 [38]
40 Ops.REFPARAM dtypes.f32 [0, 39] ParamArg(slot=1, dtype=dtypes.f32)
41 Ops.INDEX dtypes.f32 [40, 34]
42 Ops.LOAD dtypes.f32 [41]
43 Ops.STORE dtypes.void [35, 42]
44 Ops.END dtypes.void [43, 33]
45 Ops.SINK dtypes.void [44] KernelInfo(name="E_16", estimates=Estimates(lds=128, mem=128), optimized=True, split=(16, 2, 3))
46 Ops.LINEAR dtypes.void [15, 16, 17, 18, 19, 20, 21, 23, 24, 25, 26, 27, 28, 29, 30, 31, 36, 37, 38, 39, 0, 22, 32, 40, 33, 34, 41, 42, 35, 43, 44, 45]
47 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    float val4 = (*(((float*)(val3))+alu0));\n    *(((float*)(val0))+alu0) = val4;\n  }\n}\n"
48 Ops.PROGRAM dtypes.void [45, 46, 47] ProgramInfo(global_size=(16, 1, 1), params=(%1, %9, %3, %4), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
49 Ops.SINK dtypes.void [14, 48]

