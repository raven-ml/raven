# tolk D141 D151 golden=57c42202e0ffc24107adb328bdd52ed2
0 Ops.CONST dtypes.weakint [] 8
1 Ops.PARAM dtypes.u16 [0] ParamArg(slot=0, dtype=dtypes.u16)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.CAST dtypes.i32 [0] dtypes.i32
5 Ops.SHRINK dtypes.u16 [1, 3, 4]
6 Ops.CONST dtypes.weakint [] 4
7 Ops.PARAM dtypes.f32 [6] ParamArg(slot=1, dtype=dtypes.f32)
8 Ops.CAST dtypes.i32 [6] dtypes.i32
9 Ops.SHRINK dtypes.f32 [7, 3, 8]
10 Ops.LOAD dtypes.f32 [9]
11 Ops.BITCAST dtypes.u32 [10] dtypes.u32
12 Ops.INDEX dtypes.u32 [11, 3]
13 Ops.CONST dtypes.weakint [] 16
14 Ops.CAST dtypes.u32 [13] dtypes.u32
15 Ops.SHR dtypes.u32 [11, 14]
16 Ops.INDEX dtypes.u32 [15, 3]
17 Ops.CONST dtypes.weakint [] 1
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.INDEX dtypes.u32 [11, 18]
20 Ops.INDEX dtypes.u32 [15, 18]
21 Ops.CONST dtypes.weakint [] 2
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.INDEX dtypes.u32 [11, 22]
24 Ops.INDEX dtypes.u32 [15, 22]
25 Ops.CONST dtypes.weakint [] 3
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.INDEX dtypes.u32 [11, 26]
28 Ops.INDEX dtypes.u32 [15, 26]
29 Ops.STACK dtypes.u32 [12, 16, 19, 20, 23, 24, 27, 28]
30 Ops.CAST dtypes.u16 [29] dtypes.u16
31 Ops.STORE dtypes.void [5, 30]
32 Ops.SINK dtypes.void [31, 31, 31, 31, 31, 31, 31, 31] KernelInfo(name="E_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), optimized=True)
33 Ops.PARAM dtypes.u8 [13] ParamArg(slot=0, dtype=dtypes.u8, name="args")
34 Ops.BITCAST dtypes.u64 [33] dtypes.u64
35 Ops.INDEX dtypes.u64 [34, 3]
36 Ops.LOAD dtypes.u64 [35]
37 Ops.REFPARAM dtypes.u16 [0, 36] ParamArg(slot=0, dtype=dtypes.u16)
38 Ops.SHRINK dtypes.u16 [37, 3, 4]
39 Ops.INDEX dtypes.u64 [34, 18]
40 Ops.LOAD dtypes.u64 [39]
41 Ops.REFPARAM dtypes.f32 [6, 40] ParamArg(slot=1, dtype=dtypes.f32)
42 Ops.SHRINK dtypes.f32 [41, 3, 8]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.BITCAST dtypes.u32 [43] dtypes.u32
45 Ops.INDEX dtypes.u32 [44, 3]
46 Ops.SHR dtypes.u32 [44, 14]
47 Ops.INDEX dtypes.u32 [46, 3]
48 Ops.INDEX dtypes.u32 [44, 18]
49 Ops.INDEX dtypes.u32 [46, 18]
50 Ops.INDEX dtypes.u32 [44, 22]
51 Ops.INDEX dtypes.u32 [46, 22]
52 Ops.INDEX dtypes.u32 [44, 26]
53 Ops.INDEX dtypes.u32 [46, 26]
54 Ops.STACK dtypes.u32 [45, 47, 48, 49, 50, 51, 52, 53]
55 Ops.CAST dtypes.u16 [54] dtypes.u16
56 Ops.STORE dtypes.void [38, 55]
57 Ops.SINK dtypes.void [56, 56, 56, 56, 56, 56, 56, 56] KernelInfo(name="E_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=4, lds=32, mem=32), optimized=True)
58 Ops.LINEAR dtypes.void [13, 33, 34, 2, 3, 35, 36, 17, 18, 39, 40, 6, 41, 8, 42, 43, 0, 37, 4, 38, 44, 45, 14, 46, 47, 48, 49, 21, 22, 50, 51, 25, 26, 52, 53, 54, 55, 56, 57]
59 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef unsigned int unsigned_int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef unsigned int unsigned_int8 __attribute__((aligned(4),ext_vector_type(8)));\ntypedef unsigned short unsigned_short8 __attribute__((aligned(2),ext_vector_type(8)));\n__attribute__((min_vector_width(512))) void E_2_4(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  float4 val2 = (*((float4*)((((float*)(val1))+0))));\n  unsigned_int4 cast0 = ((unsigned_int4)((float4)(val2)));\n  unsigned_int4 alu0 = (cast0>>16u);\n  unsigned_short8 cast1 = __builtin_convertvector(((unsigned_int8)__builtin_shufflevector(cast0, alu0, 0, 4, 1, 5, 2, 6, 3, 7)), unsigned_short8);\n  *((unsigned_short8*)((((unsigned short*)(val0))+0))) = cast1;\n}\n"
60 Ops.PROGRAM dtypes.void [57, 58, 59] ProgramInfo(params=(%1, %7), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
61 Ops.SINK dtypes.void [32, 60]

