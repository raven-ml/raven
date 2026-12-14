# tolk D501 golden=bae52cd02d30ae421ab4dfe7811da916
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 20
2 Ops.PARAM dtypes.i32 [1] ParamArg(slot=0, dtype=dtypes.i32)
3 Ops.CONST dtypes.weakint [] 2
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 12
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.MUL dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 3
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SPECIAL dtypes.i32 [10] "lidx0"
12 Ops.SHL dtypes.i32 [11, 4]
13 Ops.ADD dtypes.i32 [8, 12]
14 Ops.CONST dtypes.weakint [] 4
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.SHRINK dtypes.i32 [2, 13, 15]
17 Ops.CONST dtypes.weakint [] -5
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.MUL dtypes.i32 [13, 18]
20 Ops.CONST dtypes.weakint [] -1
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.ADD dtypes.i32 [19, 21]
23 Ops.CONST dtypes.weakint [] -6
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.ADD dtypes.i32 [19, 24]
26 Ops.CONST dtypes.weakint [] -11
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.ADD dtypes.i32 [19, 27]
29 Ops.CONST dtypes.weakint [] -16
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.ADD dtypes.i32 [19, 30]
32 Ops.STACK dtypes.i32 [22, 25, 28, 31]
33 Ops.MUL dtypes.i32 [5, 10]
34 Ops.ADD dtypes.i32 [33, 11]
35 Ops.CONST dtypes.weakint [] 5
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.CMPLT dtypes.bool [34, 36]
38 Ops.STORE dtypes.void [16, 32, 37]
39 Ops.AFTER dtypes.void [0, 38]
40 Ops.SINK dtypes.void [39] KernelInfo(name="E_2_3_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=0, arg=3), Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.LOCAL))), optimized=True)
41 Ops.CONST dtypes.weakint [] 8
42 Ops.PARAM dtypes.u8 [41] ParamArg(slot=0, dtype=dtypes.u8, name="args")
43 Ops.BITCAST dtypes.u64 [42] dtypes.u64
44 Ops.CONST dtypes.weakint [] 0
45 Ops.CAST dtypes.i32 [44] dtypes.i32
46 Ops.INDEX dtypes.u64 [43, 45]
47 Ops.LOAD dtypes.u64 [46]
48 Ops.REFPARAM dtypes.i32 [1, 47] ParamArg(slot=0, dtype=dtypes.i32)
49 Ops.SHRINK dtypes.i32 [48, 13, 15]
50 Ops.STORE dtypes.void [49, 32]
51 Ops.AFTER dtypes.void [0, 50]
52 Ops.SINK dtypes.void [51] KernelInfo(name="E_2_3_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=0, arg=3), Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.LOCAL))), estimates=Estimates(ops=48, lds=96, mem=80), optimized=True)
53 Ops.IF dtypes.void [37, 49]
54 Ops.ENDIF dtypes.void [53]
55 Ops.LINEAR dtypes.void [41, 42, 44, 45, 43, 46, 47, 3, 4, 5, 9, 10, 11, 1, 48, 0, 20, 21, 26, 27, 29, 30, 17, 18, 23, 24, 6, 7, 8, 12, 13, 19, 22, 28, 31, 25, 32, 14, 15, 49, 35, 36, 33, 34, 37, 53, 50, 54, 51, 52]
56 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_2_3_4(device unsigned char* args_8, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_8))+0));\n  int gidx0 = gid.x; /* 2 */\n  int lidx0 = lid.x; /* 3 */\n  int alu0 = ((gidx0*12)+(lidx0<<2));\n  int alu1 = (alu0*-5);\n  if ((((gidx0*3)+lidx0)<5)) {\n    *((device int4*)((((device int*)(val0))+alu0))) = int4((alu1+-1),(alu1+-6),(alu1+-11),(alu1+-16));\n  }\n}"
57 Ops.PROGRAM dtypes.void [52, 55, 56] ProgramInfo(global_size=(2, 1, 1), local_size=(3, 1, 1), params=(%2,), globals=(0,), outs=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
58 Ops.SINK dtypes.void [40, 57]

