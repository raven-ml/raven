# tolk D54 D350 golden=8f8d3b5df3762489d36fac43c1465a41
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.STACK dtypes.void []
3 Ops.PARAM dtypes.weakint [2] ParamArg(slot=1, dtype=dtypes.weakint, vmin_vmax=(1, 4), addrspace=AddrSpace.ALU)
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 0)
5 Ops.INDEX dtypes.f32 [1, 4]
6 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
7 Ops.INDEX dtypes.f32 [6, 4]
8 Ops.STORE dtypes.void [5, 7]
9 Ops.END dtypes.void [8, 4]
10 Ops.SINK dtypes.void [9] KernelInfo()
11 Ops.CONST dtypes.weakint [] 768
12 Ops.ALLOC dtypes.i8 [11] ParamArg(slot=16, dtype=dtypes.i8, device="CPU")
13 Ops.CONST dtypes.weakint [] 0
14 Ops.CONST dtypes.weakint [] 16
15 Ops.SHRINK dtypes.i8 [12, 13, 14]
16 Ops.BITCAST dtypes.f32 [15] dtypes.f32
17 Ops.EXTERN dtypes.weakint [2] ParamArg(slot=1, dtype=dtypes.weakint, vmin_vmax=(1, 4), addrspace=AddrSpace.ALU)
18 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
19 Ops.CALL dtypes.void [10, 16, 17, 18] CallInfo()
20 Ops.CONST dtypes.weakint [] 256
21 Ops.SHRINK dtypes.i8 [12, 20, 14]
22 Ops.BITCAST dtypes.f32 [21] dtypes.f32
23 Ops.CALL dtypes.void [10, 22, 17, 16] CallInfo()
24 Ops.CALL dtypes.void [10, 16, 17, 22] CallInfo()
25 Ops.CONST dtypes.weakint [] 512
26 Ops.SHRINK dtypes.i8 [12, 25, 14]
27 Ops.BITCAST dtypes.f32 [26] dtypes.f32
28 Ops.CALL dtypes.void [10, 27, 17, 22] CallInfo()
29 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
30 Ops.INDEX dtypes.f32 [29, 4]
31 Ops.ADD dtypes.f32 [7, 30]
32 Ops.STORE dtypes.void [5, 31]
33 Ops.END dtypes.void [32, 4]
34 Ops.SINK dtypes.void [33] KernelInfo()
35 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
36 Ops.CALL dtypes.void [34, 35, 17, 16, 27] CallInfo()
37 Ops.LINEAR dtypes.void [19, 23, 24, 28, 36]

