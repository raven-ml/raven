# tolk D501 D563 golden=b1c3b5533d8429b22ad938914d24512b
0 Ops.CONST dtypes.weakint [] 255
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
2 Ops.CONST dtypes.weakint [] 8
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "gidx0"
5 Ops.CONST dtypes.weakint [] 5
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.SHL dtypes.i32 [4, 6]
8 Ops.CONST dtypes.weakint [] 32
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SPECIAL dtypes.i32 [9] "lidx0"
11 Ops.ADD dtypes.i32 [7, 10]
12 Ops.CAST dtypes.i32 [0] dtypes.i32
13 Ops.CMPLT dtypes.bool [11, 12]
14 Ops.CONST dtypes.weakint [] 1
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.CONST dtypes.weakint [] 0
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.WHERE dtypes.i32 [13, 15, 17]
19 Ops.AFTER dtypes.i32 [18, 4, 10]
20 Ops.RANGE dtypes.i32 [19] (AxisType.LOOP, 1)
21 Ops.AFTER dtypes.i32 [1, 20]
22 Ops.INDEX dtypes.i32 [21, 11]
23 Ops.STORE dtypes.void [22, 11]
24 Ops.END dtypes.void [23, 20]
25 Ops.SINK dtypes.void [24] KernelInfo(name="E_8_32", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), optimized=True)
26 Ops.SINK dtypes.void [24] KernelInfo(name="E_8_32", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), estimates=Estimates(ops=512, lds=1024, mem=1020), optimized=True)
27 Ops.LINEAR dtypes.void [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26]
28 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 32))) E_8_32(int* data0_255) {\n  int gidx0 = __ockl_get_group_id(0); /* 8 */\n  int lidx0 = __ockl_get_local_id(0); /* 32 */\n  int alu0 = ((gidx0<<5)+lidx0);\n  int alu1 = ((alu0<255)?1:0);\n  for (int Lidx1 = 0; Lidx1 < alu1; Lidx1++) {\n    *(data0_255+alu0) = alu0;\n  }\n}"
29 Ops.PROGRAM dtypes.void [26, 27, 28] ProgramInfo(global_size=(8, 1, 1), local_size=(32, 1, 1), params=(%1,), globals=(0,), outs=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
30 Ops.SINK dtypes.void [25, 29]

