# tolk D137 golden=04106f35d2562a30ee63d6c5b8d82a92
0 Ops.CONST dtypes.weakint [] 1
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 0
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.CONST dtypes.weakint [] 40
6 Ops.PARAM dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32)
7 Ops.CONST dtypes.weakint [] 4
8 Ops.RANGE dtypes.weakint [7] (AxisType.WEAK, 0)
9 Ops.CONST dtypes.weakint [] 10
10 Ops.MUL dtypes.weakint [8, 9]
11 Ops.STACK dtypes.void []
12 Ops.PARAM dtypes.weakint [11] ParamArg(slot=2, dtype=dtypes.weakint, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
13 Ops.RANGE dtypes.weakint [12] (AxisType.WEAK, 1)
14 Ops.ADD dtypes.weakint [10, 13]
15 Ops.INDEX dtypes.f32 [6, 14]
16 Ops.EXP2 dtypes.f32 [15]
17 Ops.REDUCE dtypes.f32 [16, 8, 13] (Ops.ADD, 0)
18 Ops.REDUCE dtypes.f32 [16, 8, 13] (Ops.MAX, 0)
19 Ops.ADD dtypes.f32 [17, 18]
20 Ops.STORE dtypes.void [4, 19]
21 Ops.SINK dtypes.void [20] KernelInfo()
22 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
23 Ops.EXTERN dtypes.weakint [11] ParamArg(slot=2, dtype=dtypes.weakint, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
24 Ops.CALL dtypes.void [21, 1, 22, 23] CallInfo()
25 Ops.AFTER dtypes.f32 [1, 24]
26 Ops.SINK dtypes.void [25]

