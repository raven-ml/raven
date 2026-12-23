# tolk D501 D563 golden=d925400492b3dfb206c052e7b43fc9ec
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 20
2 Ops.PARAM dtypes.i32 [1] ParamArg(slot=0, dtype=dtypes.i32)
3 Ops.CONST dtypes.weakint [] 2
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 3
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.MUL dtypes.i32 [5, 7]
9 Ops.SPECIAL dtypes.i32 [7] "lidx0"
10 Ops.ADD dtypes.i32 [8, 9]
11 Ops.CONST dtypes.weakint [] 5
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.CMPLT dtypes.bool [10, 12]
14 Ops.CONST dtypes.weakint [] 1
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.CONST dtypes.weakint [] 0
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.WHERE dtypes.i32 [13, 15, 17]
19 Ops.AFTER dtypes.i32 [18, 5, 9]
20 Ops.RANGE dtypes.i32 [19] (AxisType.LOOP, 1)
21 Ops.AFTER dtypes.i32 [2, 20]
22 Ops.CONST dtypes.weakint [] 12
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.MUL dtypes.i32 [5, 23]
25 Ops.SHL dtypes.i32 [9, 4]
26 Ops.ADD dtypes.i32 [24, 25]
27 Ops.CONST dtypes.weakint [] 4
28 Ops.CAST dtypes.i32 [27] dtypes.i32
29 Ops.SHRINK dtypes.i32 [21, 26, 28]
30 Ops.CONST dtypes.weakint [] -5
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.MUL dtypes.i32 [26, 31]
33 Ops.CONST dtypes.weakint [] -1
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.ADD dtypes.i32 [32, 34]
36 Ops.CONST dtypes.weakint [] -6
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.ADD dtypes.i32 [32, 37]
39 Ops.CONST dtypes.weakint [] -11
40 Ops.CAST dtypes.i32 [39] dtypes.i32
41 Ops.ADD dtypes.i32 [32, 40]
42 Ops.CONST dtypes.weakint [] -16
43 Ops.CAST dtypes.i32 [42] dtypes.i32
44 Ops.ADD dtypes.i32 [32, 43]
45 Ops.STACK dtypes.i32 [35, 38, 41, 44]
46 Ops.STORE dtypes.void [29, 45]
47 Ops.END dtypes.void [46, 20]
48 Ops.AFTER dtypes.void [0, 47]
49 Ops.SINK dtypes.void [48] KernelInfo(name="E_2_3_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=0, arg=3), Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.LOCAL))), optimized=True)
50 Ops.IF dtypes.void [13]
51 Ops.ENDIF dtypes.void [50]
52 Ops.AFTER dtypes.void [0, 51]
53 Ops.SINK dtypes.void [52] KernelInfo(name="E_2_3_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=0, arg=3), Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.LOCAL))), estimates=Estimates(ops=44, lds=96, mem=80), optimized=True)
54 Ops.AFTER dtypes.i32 [17, 50]
55 Ops.AFTER dtypes.i32 [2, 54]
56 Ops.SHRINK dtypes.i32 [55, 26, 28]
57 Ops.STORE dtypes.void [56, 45]
58 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 22, 23, 24, 25, 26, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 16, 17, 50, 54, 55, 56, 57, 51, 0, 52, 53]
59 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef int int4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) int4 make_int4(int x, int y, int z, int w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 3))) E_2_3_4(int* data0_20) {\n  int gidx0 = __ockl_get_group_id(0); /* 2 */\n  int lidx0 = __ockl_get_local_id(0); /* 3 */\n  int alu0 = ((gidx0*12)+(lidx0<<2));\n  int alu1 = (alu0*-5);\n  if ((((gidx0*3)+lidx0)<5)) {\n    *((int4*)((data0_20+alu0))) = make_int4((alu1+-1),(alu1+-6),(alu1+-11),(alu1+-16));\n  }\n}"
60 Ops.PROGRAM dtypes.void [53, 58, 59] ProgramInfo(global_size=(2, 1, 1), local_size=(3, 1, 1), params=(%2,), globals=(0,), outs=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
61 Ops.SINK dtypes.void [49, 60]

