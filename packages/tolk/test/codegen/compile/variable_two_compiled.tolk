# tolk D80 D141 D151 golden=7b5b6ce669abc7fdc3722edbd40aa161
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
19 Ops.RANGE dtypes.i32 [18] (AxisType.WEAK, 0)
20 Ops.ADD dtypes.i32 [13, 19]
21 Ops.INDEX dtypes.f32 [8, 20]
22 Ops.CONST dtypes.weakint [] 1
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.INDEX dtypes.u64 [3, 23]
25 Ops.LOAD dtypes.u64 [24]
26 Ops.REFPARAM dtypes.f32 [0, 25] ParamArg(slot=2, dtype=dtypes.f32)
27 Ops.INDEX dtypes.f32 [26, 20]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.CONST dtypes.weakfloat [] 2.0
30 Ops.CAST dtypes.f32 [29] dtypes.f32
31 Ops.MUL dtypes.f32 [28, 30]
32 Ops.STORE dtypes.void [21, 31]
33 Ops.END dtypes.void [32, 19]
34 Ops.STACK dtypes.void []
35 Ops.PARAM dtypes.i32 [34] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
36 Ops.SUB dtypes.i32 [35, 4]
37 Ops.CONST dtypes.weakint [] 8
38 Ops.MUL dtypes.i32 [36, 37]
39 Ops.SINK dtypes.void [33] KernelInfo(name="E_p1", estimates=Estimates(ops=%36, lds=%38, mem=%38), optimized=True, split=(%35, 3, 4))
40 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 22, 23, 24, 25, 0, 8, 18, 26, 29, 30, 19, 20, 27, 28, 21, 31, 32, 33, 39]
41 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_p1(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    float val4 = (*(((float*)(val3))+alu0));\n    *(((float*)(val0))+alu0) = (val4*2.0f);\n  }\n}\n"
42 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E_p1(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    float val4 = (*(((float*)(val3))+alu0));\n    *(((float*)(val0))+alu0) = (val4*2.0f);\n  }\n}\n"
43 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
44 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
45 Ops.PARAM dtypes.i32 [34] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_lo", addrspace=AddrSpace.ALU)
46 Ops.PARAM dtypes.i32 [34] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_hi", addrspace=AddrSpace.ALU)
47 Ops.PROGRAM dtypes.void [39, 40, 41, 42] ProgramInfo(global_size=(%35, 1, 1), params=(%43, %44, %45, %46), globals=(0, 2), outs=(0,), ins=(2,), target=Target(device="CPU", arch="x86_64,x86-64"))
48 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
49 Ops.PARAM dtypes.weakint [34] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="v", addrspace=AddrSpace.ALU, val=4)
50 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
51 Ops.CALL dtypes.void [47, 48, 49, 50] CallInfo()
52 Ops.CONST dtypes.weakfloat [] 1.0
53 Ops.CAST dtypes.f32 [52] dtypes.f32
54 Ops.ADD dtypes.f32 [28, 53]
55 Ops.STORE dtypes.void [21, 54]
56 Ops.END dtypes.void [55, 19]
57 Ops.SINK dtypes.void [56] KernelInfo(name="E_p1", estimates=Estimates(ops=%36, lds=%38, mem=%38), optimized=True, split=(%35, 3, 4))
58 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 22, 23, 24, 25, 0, 8, 18, 26, 52, 53, 19, 20, 27, 28, 21, 54, 55, 56, 57]
59 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_p1(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    float val4 = (*(((float*)(val3))+alu0));\n    *(((float*)(val0))+alu0) = (val4+1.0f);\n  }\n}\n"
60 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E_p1(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    float val4 = (*(((float*)(val3))+alu0));\n    *(((float*)(val0))+alu0) = (val4+1.0f);\n  }\n}\n"
61 Ops.PROGRAM dtypes.void [57, 58, 59, 60] ProgramInfo(global_size=(%35, 1, 1), params=(%43, %44, %45, %46), globals=(0, 2), outs=(0,), ins=(2,), target=Target(device="CPU", arch="x86_64,x86-64"))
62 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=5, dtype=dtypes.f32, device="CPU")
63 Ops.PARAM dtypes.weakint [34] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="w", addrspace=AddrSpace.ALU, val=7)
64 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
65 Ops.CALL dtypes.void [61, 62, 63, 64] CallInfo()
66 Ops.LINEAR dtypes.void [51, 65]

