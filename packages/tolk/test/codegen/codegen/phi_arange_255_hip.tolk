# tolk D501 golden=b1c3b5533d8429b22ad938914d24512b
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
12 Ops.INDEX dtypes.i32 [1, 11]
13 Ops.CAST dtypes.i32 [0] dtypes.i32
14 Ops.CMPLT dtypes.bool [11, 13]
15 Ops.STORE dtypes.void [12, 11, 14]
16 Ops.SINK dtypes.void [15] KernelInfo(name="E_8_32", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), optimized=True)
17 Ops.STORE dtypes.void [12, 11]
18 Ops.SINK dtypes.void [17] KernelInfo(name="E_8_32", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), estimates=Estimates(ops=256, lds=1024, mem=1020), optimized=True)
19 Ops.IF dtypes.void [14, 12]
20 Ops.ENDIF dtypes.void [19]
21 Ops.LINEAR dtypes.void [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 19, 17, 20, 18]
22 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 32))) E_8_32(int* data0_255) {\n  int gidx0 = __ockl_get_group_id(0); /* 8 */\n  int lidx0 = __ockl_get_local_id(0); /* 32 */\n  int alu0 = ((gidx0<<5)+lidx0);\n  if ((alu0<255)) {\n    *(data0_255+alu0) = alu0;\n  }\n}"
23 Ops.PROGRAM dtypes.void [18, 21, 22] ProgramInfo(global_size=(8, 1, 1), local_size=(32, 1, 1), params=(%1,), globals=(0,), outs=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
24 Ops.SINK dtypes.void [16, 23]

