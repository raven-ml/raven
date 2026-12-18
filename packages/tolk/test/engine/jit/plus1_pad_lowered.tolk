# tolk D80 D141 D151 golden=fcf27fb92156833c3eb8ff1cb8236ed8
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 30
2 Ops.CONST dtypes.weakint [] 40
3 Ops.PARAM dtypes.u8 [2] ParamArg(slot=0, dtype=dtypes.u8, name="args")
4 Ops.BITCAST dtypes.u64 [3] dtypes.u64
5 Ops.CONST dtypes.weakint [] 0
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.INDEX dtypes.u64 [4, 6]
8 Ops.LOAD dtypes.u64 [7]
9 Ops.REFPARAM dtypes.f32 [1, 8] ParamArg(slot=0, dtype=dtypes.f32)
10 Ops.CONST dtypes.weakint [] 3
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.RANGE dtypes.i32 [11] (AxisType.WEAK, 0)
13 Ops.CONST dtypes.weakint [] 10
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.MUL dtypes.i32 [12, 14]
16 Ops.BITCAST dtypes.i32 [3] dtypes.i32
17 Ops.CONST dtypes.weakint [] 6
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.INDEX dtypes.i32 [16, 18]
20 Ops.LOAD dtypes.i32 [19]
21 Ops.CONST dtypes.weakint [] 7
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.INDEX dtypes.i32 [16, 22]
24 Ops.LOAD dtypes.i32 [23]
25 Ops.SUB dtypes.i32 [24, 20]
26 Ops.AFTER dtypes.i32 [25, 12]
27 Ops.RANGE dtypes.i32 [26] (AxisType.WEAK, 1)
28 Ops.ADD dtypes.i32 [20, 27]
29 Ops.CONST dtypes.weakint [] 1
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.SHL dtypes.i32 [28, 30]
32 Ops.ADD dtypes.i32 [15, 31]
33 Ops.CONST dtypes.weakint [] 2
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.SHRINK dtypes.f32 [9, 32, 34]
36 Ops.INDEX dtypes.i32 [16, 34]
37 Ops.LOAD dtypes.i32 [36]
38 Ops.CMPLT dtypes.bool [31, 37]
39 Ops.INDEX dtypes.u64 [4, 34]
40 Ops.LOAD dtypes.u64 [39]
41 Ops.REFPARAM dtypes.f32 [1, 40] ParamArg(slot=2, dtype=dtypes.f32)
42 Ops.INDEX dtypes.f32 [41, 32]
43 Ops.CONST dtypes.weakfloat [] 0.0
44 Ops.CAST dtypes.f32 [43] dtypes.f32
45 Ops.LOAD dtypes.f32 [42, 44, 38]
46 Ops.ADD dtypes.i32 [32, 30]
47 Ops.INDEX dtypes.f32 [41, 46]
48 Ops.ADD dtypes.i32 [31, 30]
49 Ops.CMPLT dtypes.bool [48, 37]
50 Ops.LOAD dtypes.f32 [47, 44, 49]
51 Ops.STACK dtypes.f32 [45, 50]
52 Ops.CONST dtypes.weakfloat [] 1.0
53 Ops.CAST dtypes.f32 [52] dtypes.f32
54 Ops.ADD dtypes.f32 [51, 53]
55 Ops.INDEX dtypes.f32 [54, 6]
56 Ops.WHERE dtypes.f32 [38, 55, 44]
57 Ops.INDEX dtypes.f32 [54, 30]
58 Ops.WHERE dtypes.f32 [49, 57, 44]
59 Ops.STACK dtypes.f32 [56, 58]
60 Ops.STORE dtypes.void [35, 59]
61 Ops.AFTER dtypes.void [0, 60]
62 Ops.END dtypes.void [61, 27]
63 Ops.END dtypes.void [62, 12]
64 Ops.SINK dtypes.void [63] KernelInfo(name="E_3_5_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.UPCAST)),), estimates=Estimates(ops=105, lds=240, mem=240), optimized=True, split=(5, 3, 4))
65 Ops.LINEAR dtypes.void [2, 3, 4, 5, 6, 7, 8, 16, 17, 18, 19, 20, 21, 22, 23, 24, 33, 34, 36, 37, 39, 40, 0, 1, 9, 10, 11, 13, 14, 25, 29, 30, 41, 43, 44, 52, 53, 12, 15, 26, 27, 28, 31, 32, 38, 42, 45, 46, 47, 48, 49, 50, 35, 51, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64]
66 Ops.SOURCE dtypes.void [] "typedef float float2 __attribute__((aligned(4),ext_vector_type(2)));\n__attribute__((min_vector_width(512))) void E_3_5_2(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  int val3 = (*(((int*)(args_40))+2));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {\n    for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n      int alu0 = ((val1+Lidx1)<<1);\n      int alu1 = ((Lidx0*10)+alu0);\n      _Bool alu2 = (alu0<val3);\n      float val5 = (alu2?*(((float*)(val4))+alu1):0.0f);\n      _Bool alu3 = ((alu0+1)<val3);\n      float val6 = (alu3?*(((float*)(val4))+(alu1+1)):0.0f);\n      float2 alu4 = ((float2){val5,val6}+1.0f);\n      float alu5 = (alu2?alu4[0]:0.0f);\n      float alu6 = (alu3?alu4[1]:0.0f);\n      *((float2*)((((float*)(val0))+alu1))) = (float2){alu5,alu6};\n    }\n  }\n}\n"
67 Ops.BINARY dtypes.u8 [] b"typedef float float2 __attribute__((aligned(4),ext_vector_type(2)));\n__attribute__((min_vector_width(512))) void E_3_5_2(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  int val3 = (*(((int*)(args_40))+2));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {\n    for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n      int alu0 = ((val1+Lidx1)<<1);\n      int alu1 = ((Lidx0*10)+alu0);\n      _Bool alu2 = (alu0<val3);\n      float val5 = (alu2?*(((float*)(val4))+alu1):0.0f);\n      _Bool alu3 = ((alu0+1)<val3);\n      float val6 = (alu3?*(((float*)(val4))+(alu1+1)):0.0f);\n      float2 alu4 = ((float2){val5,val6}+1.0f);\n      float alu5 = (alu2?alu4[0]:0.0f);\n      float alu6 = (alu3?alu4[1]:0.0f);\n      *((float2*)((((float*)(val0))+alu1))) = (float2){alu5,alu6};\n    }\n  }\n}\n"
68 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
69 Ops.PARAM dtypes.i32 [0] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
70 Ops.PARAM dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32)
71 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 5), name="block_lo", addrspace=AddrSpace.ALU)
72 Ops.PARAM dtypes.i32 [0] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 5), name="block_hi", addrspace=AddrSpace.ALU)
73 Ops.PROGRAM dtypes.void [64, 65, 66, 67] ProgramInfo(global_size=(5, 1, 1), params=(%68, %69, %70, %71, %72), globals=(0, 2), outs=(0,), ins=(2,), target=Target(device="CPU", arch="x86_64,x86-64"))
74 Ops.EXTERN dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
75 Ops.PARAM dtypes.weakint [0] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
76 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
77 Ops.CALL dtypes.void [73, 74, 75, 76] CallInfo()
78 Ops.LINEAR dtypes.void [77]

