# tolk D743 golden=1ec6007c4764d7a57dfa45968ddc2ae7
0 Ops.CONST dtypes.weakint [] 8
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "gidx0"
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 1
6 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
7 Ops.AFTER dtypes.f32 [6, 3]
8 Ops.CONST dtypes.weakint [] 0
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.INDEX dtypes.f32 [7, 9]
11 Ops.CONST dtypes.weakfloat [] 0.0
12 Ops.CAST dtypes.f32 [11] dtypes.f32
13 Ops.STORE dtypes.void [10, 12]
14 Ops.AFTER dtypes.f32 [7, 13]
15 Ops.INDEX dtypes.f32 [14, 9]
16 Ops.CONST dtypes.weakint [] 16
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.RANGE dtypes.i32 [17] (AxisType.LOOP, 1)
19 Ops.AFTER dtypes.f32 [14, 18]
20 Ops.INDEX dtypes.f32 [19, 9]
21 Ops.LOAD dtypes.f32 [20]
22 Ops.CONST dtypes.weakint [] 128
23 Ops.PARAM dtypes.f32 [22] ParamArg(slot=1, dtype=dtypes.f32)
24 Ops.CONST dtypes.weakint [] 4
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.SHL dtypes.i32 [3, 25]
27 Ops.ADD dtypes.i32 [18, 26]
28 Ops.INDEX dtypes.f32 [23, 27]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.ADD dtypes.f32 [21, 29]
31 Ops.STORE dtypes.void [15, 30]
32 Ops.END dtypes.void [31, 18]
33 Ops.AFTER dtypes.f32 [14, 32]
34 Ops.INDEX dtypes.f32 [33, 9]
35 Ops.LOAD dtypes.f32 [34]
36 Ops.STORE dtypes.void [4, 35]
37 Ops.SINK dtypes.void [1, 36] KernelInfo(name="slice_sum_8_16", optimized=True)
38 Ops.SINK dtypes.void [1, 36] KernelInfo(name="slice_sum_8_16", estimates=Estimates(ops=128, lds=544, mem=544), optimized=True)
39 Ops.LINEAR dtypes.void [0, 1, 22, 23, 5, 6, 2, 3, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 24, 25, 26, 18, 19, 20, 21, 27, 28, 29, 30, 31, 32, 33, 34, 35, 4, 36, 38]
40 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 1))) slice_sum_8_16(float* data0_8, float* data1_128) {\n  float buf0[1];\n  int gidx0 = __ockl_get_group_id(0); /* 8 */\n  *(buf0+0) = 0.0f;\n  for (int Lidx1 = 0; Lidx1 < 16; Lidx1++) {\n    float val0 = (*(data1_128+(Lidx1+(gidx0<<4))));\n    *(buf0+0) = ((*(buf0+0))+val0);\n  }\n  *(data0_8+gidx0) = (*(buf0+0));\n}"
41 Ops.PROGRAM dtypes.void [38, 39, 40] ProgramInfo(global_size=(8, 1, 1), params=(%1, %23), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
42 Ops.SINK dtypes.void [37, 41]

