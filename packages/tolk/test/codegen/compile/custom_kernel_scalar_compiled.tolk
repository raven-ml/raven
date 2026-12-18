# tolk D141 D151 golden=ed1d9e1acd7ba3ec40987efb35c83320
0 Ops.CONST dtypes.weakint [] 4
1 Ops.CONST dtypes.weakint [] 24
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8, name="args")
3 Ops.BITCAST dtypes.u64 [2] dtypes.u64
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.INDEX dtypes.u64 [3, 5]
7 Ops.LOAD dtypes.u64 [6]
8 Ops.REFPARAM dtypes.i32 [0, 7] ParamArg(slot=0, dtype=dtypes.i32)
9 Ops.CAST dtypes.i32 [0] dtypes.i32
10 Ops.RANGE dtypes.i32 [9] (AxisType.LOOP, 0)
11 Ops.INDEX dtypes.i32 [8, 10]
12 Ops.CONST dtypes.weakint [] 2
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.INDEX dtypes.u64 [3, 13]
15 Ops.LOAD dtypes.u64 [14]
16 Ops.REFPARAM dtypes.i32 [0, 15] ParamArg(slot=2, dtype=dtypes.i32)
17 Ops.INDEX dtypes.i32 [16, 10]
18 Ops.LOAD dtypes.i32 [17]
19 Ops.CAST dtypes.u32 [18] dtypes.u32
20 Ops.BITCAST dtypes.i32 [2] dtypes.i32
21 Ops.INDEX dtypes.i32 [20, 13]
22 Ops.LOAD dtypes.i32 [21]
23 Ops.CAST dtypes.u32 [22] dtypes.u32
24 Ops.ADD dtypes.u32 [19, 23]
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.STORE dtypes.void [11, 25]
27 Ops.END dtypes.void [26, 10]
28 Ops.SINK dtypes.void [27] KernelInfo(name="add_n", estimates=Estimates(ops=4, lds=32, mem=32), optimized=True)
29 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 0, 8, 9, 16, 23, 10, 17, 18, 11, 19, 24, 25, 26, 27, 28]
30 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void add_n(unsigned char* restrict args_24) {\n  unsigned long val0 = (*(((unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_24))+2));\n  int val2 = (*(((int*)(args_24))+2));\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    int val3 = (*(((int*)(val1))+Lidx0));\n    *(((int*)(val0))+Lidx0) = ((int)((((unsigned int)(val3))+((unsigned int)(val2)))));\n  }\n}\n"
31 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void add_n(unsigned char* restrict args_24) {\n  unsigned long val0 = (*(((unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_24))+2));\n  int val2 = (*(((int*)(args_24))+2));\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    int val3 = (*(((int*)(val1))+Lidx0));\n    *(((int*)(val0))+Lidx0) = ((int)((((unsigned int)(val3))+((unsigned int)(val2)))));\n  }\n}\n"
32 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
33 Ops.STACK dtypes.void []
34 Ops.PARAM dtypes.i32 [33] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(0, 100), name="n", addrspace=AddrSpace.ALU)
35 Ops.PARAM dtypes.i32 [0] ParamArg(slot=2, dtype=dtypes.i32)
36 Ops.PROGRAM dtypes.void [28, 29, 30, 31] ProgramInfo(params=(%32, %34, %35), globals=(0, 2), outs=(0,), ins=(2,), target=Target(device="CPU", arch="x86_64,x86-64"))
37 Ops.BUFFER dtypes.i32 [0] ParamArg(slot=2, dtype=dtypes.i32, device="CPU")
38 Ops.PARAM dtypes.i32 [33] ParamArg(slot=-1, dtype=dtypes.i32, vmin_vmax=(0, 100), name="n", addrspace=AddrSpace.ALU, val=5)
39 Ops.BUFFER dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, device="CPU")
40 Ops.CALL dtypes.void [36, 37, 38, 39] CallInfo()
41 Ops.CONST dtypes.weakint [] 16
42 Ops.PARAM dtypes.u8 [41] ParamArg(slot=0, dtype=dtypes.u8, name="args")
43 Ops.BITCAST dtypes.u64 [42] dtypes.u64
44 Ops.INDEX dtypes.u64 [43, 5]
45 Ops.LOAD dtypes.u64 [44]
46 Ops.REFPARAM dtypes.i32 [0, 45] ParamArg(slot=0, dtype=dtypes.i32)
47 Ops.SHRINK dtypes.i32 [46, 5, 9]
48 Ops.CONST dtypes.weakint [] 1
49 Ops.CAST dtypes.i32 [48] dtypes.i32
50 Ops.INDEX dtypes.u64 [43, 49]
51 Ops.LOAD dtypes.u64 [50]
52 Ops.REFPARAM dtypes.i32 [0, 51] ParamArg(slot=1, dtype=dtypes.i32)
53 Ops.SHRINK dtypes.i32 [52, 5, 9]
54 Ops.LOAD dtypes.i32 [53]
55 Ops.CAST dtypes.u32 [54] dtypes.u32
56 Ops.CAST dtypes.u32 [48] dtypes.u32
57 Ops.ADD dtypes.u32 [55, 56]
58 Ops.CAST dtypes.i32 [57] dtypes.i32
59 Ops.STORE dtypes.void [47, 58]
60 Ops.SINK dtypes.void [59, 59, 59, 59] KernelInfo(name="E_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)),), estimates=Estimates(ops=4, lds=32, mem=32), optimized=True)
61 Ops.LINEAR dtypes.void [41, 42, 43, 4, 5, 44, 45, 48, 49, 50, 51, 0, 9, 52, 53, 54, 46, 47, 55, 56, 57, 58, 59, 60]
62 Ops.SOURCE dtypes.void [] "typedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef unsigned int unsigned_int4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void E_4(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  int4 val2 = (*((int4*)((((int*)(val1))+0))));\n  unsigned_int4 cast0 = __builtin_convertvector(val2, unsigned_int4);\n  int4 cast1 = __builtin_convertvector((cast0+1u), int4);\n  *((int4*)((((int*)(val0))+0))) = cast1;\n}\n"
63 Ops.BINARY dtypes.u8 [] b"typedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef unsigned int unsigned_int4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void E_4(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  int4 val2 = (*((int4*)((((int*)(val1))+0))));\n  unsigned_int4 cast0 = __builtin_convertvector(val2, unsigned_int4);\n  int4 cast1 = __builtin_convertvector((cast0+1u), int4);\n  *((int4*)((((int*)(val0))+0))) = cast1;\n}\n"
64 Ops.PARAM dtypes.i32 [0] ParamArg(slot=1, dtype=dtypes.i32)
65 Ops.PROGRAM dtypes.void [60, 61, 62, 63] ProgramInfo(params=(%32, %64), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
66 Ops.BUFFER dtypes.i32 [0] ParamArg(slot=4, dtype=dtypes.i32, device="CPU")
67 Ops.CALL dtypes.void [65, 66, 37] CallInfo()
68 Ops.LINEAR dtypes.void [40, 67]

