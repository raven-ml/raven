# tolk D89 D342 golden=287889a440ec8d71a3142a1ac27e7ba6
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 16
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 8
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.INDEX dtypes.f32 [2, 5]
7 Ops.CONST dtypes.weakint [] 256
8 Ops.PARAM dtypes.f32 [7] ParamArg(slot=2, dtype=dtypes.f32)
9 Ops.CONST dtypes.weakint [] 2
10 Ops.PARAM dtypes.i32 [9] ParamArg(slot=1, dtype=dtypes.i32)
11 Ops.CONST dtypes.weakint [] 0
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.CAST dtypes.i32 [9] dtypes.i32
14 Ops.SHRINK dtypes.i32 [10, 12, 13]
15 Ops.LOAD dtypes.i32 [14]
16 Ops.INDEX dtypes.i32 [15, 12]
17 Ops.CAST dtypes.u32 [16] dtypes.u32
18 Ops.CONST dtypes.weakint [] 3
19 Ops.CAST dtypes.u32 [18] dtypes.u32
20 Ops.SHL dtypes.u32 [17, 19]
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.CAST dtypes.u32 [21] dtypes.u32
23 Ops.CAST dtypes.u32 [5] dtypes.u32
24 Ops.ADD dtypes.u32 [22, 23]
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.INDEX dtypes.f32 [8, 25]
27 Ops.CONST dtypes.weakfloat [] 0.0
28 Ops.CAST dtypes.f32 [27] dtypes.f32
29 Ops.CONST dtypes.weakint [] -1
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.CMPLT dtypes.bool [30, 16]
32 Ops.CONST dtypes.weakint [] 32
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.CMPLT dtypes.bool [16, 33]
35 Ops.AND dtypes.bool [31, 34]
36 Ops.LOAD dtypes.f32 [26, 28, 35]
37 Ops.STORE dtypes.void [6, 36]
38 Ops.ADD dtypes.i32 [5, 4]
39 Ops.INDEX dtypes.f32 [2, 38]
40 Ops.CONST dtypes.weakint [] 1
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.INDEX dtypes.i32 [15, 41]
43 Ops.CAST dtypes.u32 [42] dtypes.u32
44 Ops.SHL dtypes.u32 [43, 19]
45 Ops.CAST dtypes.i32 [44] dtypes.i32
46 Ops.CAST dtypes.u32 [45] dtypes.u32
47 Ops.ADD dtypes.u32 [46, 23]
48 Ops.CAST dtypes.i32 [47] dtypes.i32
49 Ops.INDEX dtypes.f32 [8, 48]
50 Ops.CMPLT dtypes.bool [30, 42]
51 Ops.CMPLT dtypes.bool [42, 33]
52 Ops.AND dtypes.bool [50, 51]
53 Ops.LOAD dtypes.f32 [49, 28, 52]
54 Ops.STORE dtypes.void [39, 53]
55 Ops.AFTER dtypes.void [0, 37, 54]
56 Ops.SINK dtypes.void [55] KernelInfo(name="E_8_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL))), optimized=True)
57 Ops.SINK dtypes.void [55] KernelInfo(name="E_8_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL))), estimates=Estimates(ops=48, lds=136, mem=136), optimized=True)
58 Ops.LINEAR dtypes.void [1, 2, 9, 10, 7, 8, 11, 12, 13, 14, 15, 3, 4, 5, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 0, 6, 38, 39, 37, 54, 55, 57]
59 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef int int2 __attribute__((ext_vector_type(2)));\nstatic inline __attribute__((device)) int2 make_int2(int x, int y) { return { x, y }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 8))) E_8_2(float* data0_16, int* data1_2, float* data2_256) {\n  int2 val0 = (*((int2*)((data1_2+0))));\n  int lidx0 = __ockl_get_local_id(0); /* 8 */\n  unsigned int cast0 = ((unsigned int)(lidx0));\n  float val1 = (((-1<val0.x)&(val0.x<32))?*(data2_256+((int)((((unsigned int)(((int)((((unsigned int)(val0.x))<<3u)))))+cast0)))):0.0f);\n  float val2 = (((-1<val0.y)&(val0.y<32))?*(data2_256+((int)((((unsigned int)(((int)((((unsigned int)(val0.y))<<3u)))))+cast0)))):0.0f);\n  *(data0_16+lidx0) = val1;\n  *(data0_16+(lidx0+8)) = val2;\n}"
60 Ops.PROGRAM dtypes.void [57, 58, 59] ProgramInfo(local_size=(8, 1, 1), params=(%2, %10, %8), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
61 Ops.SINK dtypes.void [56, 60]

