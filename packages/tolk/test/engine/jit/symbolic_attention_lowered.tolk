# tolk D183 golden=545be9f7c6845380ee2da90b8720025d
0 Ops.PROGRAM dtypes.void [] ProgramInfo(globals=(0, 2, 3), outs=(0,), ins=(2, 3), target=Target(device="CPU", arch="x86_64,x86-64-v3"))
1 Ops.CONST dtypes.weakint [] 1536
2 Ops.ALLOC dtypes.i8 [1] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU")
3 Ops.CONST dtypes.weakint [] 0
4 Ops.CONST dtypes.weakint [] 320
5 Ops.SHRINK dtypes.i8 [2, 3, 4]
6 Ops.BITCAST dtypes.f32 [5] dtypes.f32
7 Ops.STACK dtypes.void []
8 Ops.PARAM dtypes.weakint [7] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
9 Ops.CONST dtypes.weakint [] 64
10 Ops.PARAM dtypes.f32 [9] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
11 Ops.CONST dtypes.weakint [] 640
12 Ops.PARAM dtypes.f32 [11] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
13 Ops.CALL dtypes.void [0, 6, 8, 10, 12] CallInfo()
14 Ops.PROGRAM dtypes.void [] ProgramInfo(globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64-v3"))
15 Ops.CONST dtypes.weakint [] 1024
16 Ops.CONST dtypes.weakint [] 32
17 Ops.SHRINK dtypes.i8 [2, 15, 16]
18 Ops.BITCAST dtypes.f32 [17] dtypes.f32
19 Ops.CALL dtypes.void [14, 18, 6, 8] CallInfo()
20 Ops.PROGRAM dtypes.void [] ProgramInfo(globals=(0, 1, 3), outs=(0,), ins=(1, 3), target=Target(device="CPU", arch="x86_64,x86-64-v3"))
21 Ops.CONST dtypes.weakint [] 1280
22 Ops.SHRINK dtypes.i8 [2, 21, 16]
23 Ops.BITCAST dtypes.f32 [22] dtypes.f32
24 Ops.CALL dtypes.void [20, 23, 6, 8, 18] CallInfo()
25 Ops.PROGRAM dtypes.void [] ProgramInfo(globals=(0, 2, 3, 4), outs=(0,), ins=(2, 3, 4), target=Target(device="CPU", arch="x86_64,x86-64-v3"))
26 Ops.CONST dtypes.weakint [] 512
27 Ops.SHRINK dtypes.i8 [2, 26, 4]
28 Ops.BITCAST dtypes.f32 [27] dtypes.f32
29 Ops.CALL dtypes.void [25, 28, 8, 6, 18, 23] CallInfo()
30 Ops.EXTERN dtypes.f32 [9] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
31 Ops.PARAM dtypes.f32 [11] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
32 Ops.CALL dtypes.void [20, 30, 28, 8, 31] CallInfo()
33 Ops.LINEAR dtypes.void [13, 19, 24, 29, 32]

