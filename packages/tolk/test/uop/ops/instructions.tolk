# tolk D748 golden=ae28ac80d7e23d80a1b767c7c5a291db
0 Ops.STACK dtypes.void []
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=-1, dtype=dtypes.f32)
2 Ops.NATIVE dtypes.f32 [1] NativeInfo(code="v_mov", ins=True)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.PARAM dtypes.f32 [3] ParamArg(slot=0, dtype=dtypes.f32)
5 Ops.CONST dtypes.weakint [] 0
6 Ops.INDEX dtypes.f32 [4, 5]
7 Ops.CALL dtypes.f32 [2, 6] CallInfo()
8 Ops.PARAM dtypes.f16 [0] ParamArg(slot=-1, dtype=dtypes.f16)
9 Ops.NATIVE dtypes.f16 [8] NativeInfo(code="v_add", ins=True)
10 Ops.CALL dtypes.f16 [9, 6, 6] CallInfo()
11 Ops.PARAM dtypes.void [0] ParamArg(slot=-1, dtype=dtypes.void)
12 Ops.NATIVE dtypes.void [11] NativeInfo(code="nop", ins=True)
13 Ops.CALL dtypes.void [12, 6] CallInfo()
14 Ops.PARAM dtypes.i32 [0] ParamArg(slot=1, dtype=dtypes.i32)
15 Ops.CAST dtypes.f32 [14] dtypes.f32
16 Ops.PARAM dtypes.i32 [0] ParamArg(slot=2, dtype=dtypes.i32)
17 Ops.AFTER dtypes.f32 [15, 16]
18 Ops.NATIVE dtypes.f32 [17] NativeInfo(code="div", ins=True)
19 Ops.CALL dtypes.f32 [18, 6, 6] CallInfo()
20 Ops.SINK dtypes.void [7, 10, 13, 19]

