# tolk D80 D141 D151 golden=495dad19d9611fc3a60f23ff7282235f
0 Ops.CONST dtypes.weakint [] 10
1 Ops.CONST dtypes.weakint [] 32
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8, name="args")
3 Ops.BITCAST dtypes.u64 [2] dtypes.u64
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.INDEX dtypes.u64 [3, 5]
7 Ops.LOAD dtypes.u64 [6]
8 Ops.REFPARAM dtypes.f32 [0, 7] ParamArg(slot=0, dtype=dtypes.f32)
9 Ops.BITCAST dtypes.i32 [2] dtypes.i32
10 Ops.CONST dtypes.weakint [] 4
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.INDEX dtypes.i32 [9, 11]
13 Ops.LOAD dtypes.i32 [12]
14 Ops.CONST dtypes.weakint [] 5
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.INDEX dtypes.i32 [9, 15]
17 Ops.LOAD dtypes.i32 [16]
18 Ops.SUB dtypes.i32 [17, 13]
19 Ops.RANGE dtypes.i32 [18] (AxisType.WEAK, 1)
20 Ops.ADD dtypes.i32 [13, 19]
21 Ops.INDEX dtypes.f32 [8, 20]
22 Ops.CONST dtypes.weakint [] 30
23 Ops.CONST dtypes.weakint [] 1
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.INDEX dtypes.u64 [3, 24]
26 Ops.LOAD dtypes.u64 [25]
27 Ops.REFPARAM dtypes.f32 [22, 26] ParamArg(slot=2, dtype=dtypes.f32)
28 Ops.CONST dtypes.weakint [] 3
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.MUL dtypes.i32 [20, 29]
31 Ops.INDEX dtypes.f32 [27, 30]
32 Ops.LOAD dtypes.f32 [31]
33 Ops.ADD dtypes.i32 [30, 24]
34 Ops.INDEX dtypes.f32 [27, 33]
35 Ops.LOAD dtypes.f32 [34]
36 Ops.ADD dtypes.f32 [32, 35]
37 Ops.CONST dtypes.weakint [] 2
38 Ops.CAST dtypes.i32 [37] dtypes.i32
39 Ops.ADD dtypes.i32 [30, 38]
40 Ops.INDEX dtypes.f32 [27, 39]
41 Ops.LOAD dtypes.f32 [40]
42 Ops.ADD dtypes.f32 [36, 41]
43 Ops.CONST dtypes.weakfloat [] 0.3333333432674408
44 Ops.CAST dtypes.f32 [43] dtypes.f32
45 Ops.MUL dtypes.f32 [42, 44]
46 Ops.STORE dtypes.void [21, 45]
47 Ops.END dtypes.void [46, 19]
48 Ops.STACK dtypes.void []
49 Ops.PARAM dtypes.i32 [48] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
50 Ops.SUB dtypes.i32 [49, 4]
51 Ops.MUL dtypes.i32 [50, 28]
52 Ops.CONST dtypes.weakint [] 16
53 Ops.MUL dtypes.i32 [50, 52]
54 Ops.SINK dtypes.void [47] KernelInfo(name="r_p1_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST)),), estimates=Estimates(ops=%51, lds=%53, mem=%53), optimized=True, split=(%49, 3, 4))
55 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 23, 24, 25, 26, 0, 8, 18, 22, 27, 28, 29, 37, 38, 43, 44, 19, 20, 30, 31, 32, 33, 34, 35, 39, 40, 41, 21, 36, 42, 45, 46, 47, 54]
56 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void r_p1_3(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    int alu1 = (alu0*3);\n    float val4 = (*(((float*)(val3))+alu1));\n    float val5 = (*(((float*)(val3))+(alu1+1)));\n    float val6 = (*(((float*)(val3))+(alu1+2)));\n    *(((float*)(val0))+alu0) = ((val4+val5+val6)*0.3333333432674408f);\n  }\n}\n"
57 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void r_p1_3(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    int alu1 = (alu0*3);\n    float val4 = (*(((float*)(val3))+alu1));\n    float val5 = (*(((float*)(val3))+(alu1+1)));\n    float val6 = (*(((float*)(val3))+(alu1+2)));\n    *(((float*)(val0))+alu0) = ((val4+val5+val6)*0.3333333432674408f);\n  }\n}\n"
58 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
59 Ops.PARAM dtypes.f32 [22] ParamArg(slot=2, dtype=dtypes.f32)
60 Ops.PARAM dtypes.i32 [48] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_lo", addrspace=AddrSpace.ALU)
61 Ops.PARAM dtypes.i32 [48] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_hi", addrspace=AddrSpace.ALU)
62 Ops.PROGRAM dtypes.void [54, 55, 56, 57] ProgramInfo(global_size=(%49, 1, 1), params=(%58, %59, %60, %61), globals=(0, 2), outs=(0,), ins=(2,), target=Target(device="CPU", arch="x86_64,x86-64"))
63 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
64 Ops.PARAM dtypes.weakint [48] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
65 Ops.PARAM dtypes.f32 [22] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
66 Ops.CALL dtypes.void [62, 63, 64, 65] CallInfo()
67 Ops.LINEAR dtypes.void [66]

