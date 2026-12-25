# tolk D749 golden=1b6e23fa59205c8882c2492820ea6ed0
0 Ops.STACK dtypes.void []
1 Ops.PARAM dtypes.weakint [0] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 8), name="n", addrspace=AddrSpace.ALU)
2 Ops.CONST dtypes.weakint [] 4
3 Ops.MUL dtypes.weakint [1, 2]
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 0)
5 Ops.DIV dtypes.weakint [4, 2]
6 Ops.MOD dtypes.weakint [4, 2]
7 Ops.SINK dtypes.void [5, 6]

