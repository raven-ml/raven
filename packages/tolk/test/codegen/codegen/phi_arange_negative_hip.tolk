# tolk D501 golden=d925400492b3dfb206c052e7b43fc9ec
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
41 Ops.STORE dtypes.void [16, 32]
42 Ops.AFTER dtypes.void [0, 41]
43 Ops.SINK dtypes.void [42] KernelInfo(name="E_2_3_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=0, arg=3), Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.LOCAL))), estimates=Estimates(ops=48, lds=96, mem=80), optimized=True)
44 Ops.IF dtypes.void [37, 16]
45 Ops.ENDIF dtypes.void [44]
46 Ops.LINEAR dtypes.void [1, 2, 0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 44, 41, 45, 42, 43]
47 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef int int4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) int4 make_int4(int x, int y, int z, int w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 3))) E_2_3_4(int* data0_20) {\n  int gidx0 = __ockl_get_group_id(0); /* 2 */\n  int lidx0 = __ockl_get_local_id(0); /* 3 */\n  int alu0 = ((gidx0*12)+(lidx0<<2));\n  int alu1 = (alu0*-5);\n  if ((((gidx0*3)+lidx0)<5)) {\n    *((int4*)((data0_20+alu0))) = make_int4((alu1+-1),(alu1+-6),(alu1+-11),(alu1+-16));\n  }\n}"
48 Ops.PROGRAM dtypes.void [43, 46, 47] ProgramInfo(global_size=(2, 1, 1), local_size=(3, 1, 1), params=(%2,), globals=(0,), outs=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
49 Ops.SINK dtypes.void [40, 48]

