# tolk D41 golden=452420ca9d6aa76ae59af2f4b02947aa
0 Ops.PROGRAM dtypes.void [] ProgramInfo(globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64-v3"))
1 Ops.CONST dtypes.weakint [] 768
2 Ops.ALLOC dtypes.i8 [1] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU")
3 Ops.CONST dtypes.weakint [] 0
4 Ops.CONST dtypes.weakint [] 20
5 Ops.SHRINK dtypes.i8 [2, 3, 4]
6 Ops.BITCAST dtypes.i32 [5] dtypes.i32
7 Ops.CONST dtypes.weakint [] 5
8 Ops.PARAM dtypes.i32 [7] ParamArg(slot=0, dtype=dtypes.i32, device="CPU")
9 Ops.CALL dtypes.void [0, 6, 8] CallInfo()
10 Ops.PARAM dtypes.i32 [7] ParamArg(slot=0, dtype=dtypes.i32)
11 Ops.PARAM dtypes.i32 [7] ParamArg(slot=1, dtype=dtypes.i32)
12 Ops.STORE dtypes.void [10, 11]
13 Ops.CONST dtypes.weakint [] 256
14 Ops.SHRINK dtypes.i8 [2, 13, 4]
15 Ops.BITCAST dtypes.i32 [14] dtypes.i32
16 Ops.EXTERN dtypes.i32 [7] ParamArg(slot=1, dtype=dtypes.i32, device="PYTHON")
17 Ops.CALL dtypes.void [12, 15, 16] CallInfo()
18 Ops.PROGRAM dtypes.void [] ProgramInfo(globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", arch="x86_64,x86-64-v3"))
19 Ops.CONST dtypes.weakint [] 512
20 Ops.SHRINK dtypes.i8 [2, 19, 4]
21 Ops.BITCAST dtypes.i32 [20] dtypes.i32
22 Ops.CALL dtypes.void [18, 21, 6, 15] CallInfo()
23 Ops.CONST dtypes.weakint [] 1
24 Ops.EXTERN dtypes.i32 [23] ParamArg(slot=2, dtype=dtypes.i32, device="CPU")
25 Ops.CALL dtypes.void [0, 24, 21] CallInfo()
26 Ops.LINEAR dtypes.void [9, 17, 22, 25]

