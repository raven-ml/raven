# tolk D571 D656 golden=2b92e9af1de598bed7e8ad068e363352
0 Ops.STACK dtypes.void []
1 Ops.PARAM dtypes.u32 [0] ParamArg(slot=-1, dtype=dtypes.u32, vmin_vmax=(0, 1000), name="u", addrspace=AddrSpace.ALU)
2 Ops.CONST dtypes.weakint [] 8
3 Ops.TRUNCDIV dtypes.u32 [1, 2]
4 Ops.CONST dtypes.weakint [] 1
5 Ops.TRUNCDIV dtypes.u32 [1, 4]
6 Ops.PARAM dtypes.i32 [0] ParamArg(slot=-1, dtype=dtypes.i32, vmin_vmax=(0, 1000), name="p", addrspace=AddrSpace.ALU)
7 Ops.TRUNCDIV dtypes.i32 [6, 2]
8 Ops.PARAM dtypes.i32 [0] ParamArg(slot=-1, dtype=dtypes.i32, vmin_vmax=(-1000, 1000), name="m", addrspace=AddrSpace.ALU)
9 Ops.TRUNCDIV dtypes.i32 [8, 2]
10 Ops.TRUNCDIV dtypes.i32 [8, 4]
11 Ops.CONST dtypes.weakint [] 7
12 Ops.TRUNCDIV dtypes.i32 [6, 11]
13 Ops.TRUNCMOD dtypes.i32 [6, 11]
14 Ops.TRUNCDIV dtypes.i32 [8, 11]
15 Ops.TRUNCMOD dtypes.i32 [8, 11]
16 Ops.PARAM dtypes.i32 [0] ParamArg(slot=-1, dtype=dtypes.i32, vmin_vmax=(1, 9), name="d", addrspace=AddrSpace.ALU)
17 Ops.TRUNCMOD dtypes.i32 [6, 16]
18 Ops.CONST dtypes.weakint [] -3
19 Ops.TRUNCDIV dtypes.i32 [6, 18]
20 Ops.CONST dtypes.weakint [] 0
21 Ops.TRUNCMOD dtypes.i32 [6, 20]
22 Ops.PARAM dtypes.u64 [0] ParamArg(slot=-1, dtype=dtypes.u64, vmin_vmax=(0, 18446744073709551615), name="w", addrspace=AddrSpace.ALU)
23 Ops.CONST dtypes.weakint [] 3
24 Ops.TRUNCMOD dtypes.u64 [22, 23]
25 Ops.PARAM dtypes.u32 [0] ParamArg(slot=-1, dtype=dtypes.u32, vmin_vmax=(0, 4294967295), name="x", addrspace=AddrSpace.ALU)
26 Ops.TRUNCDIV dtypes.u32 [25, 11]
27 Ops.TRUNCMOD dtypes.u32 [25, 11]
28 Ops.PARAM dtypes.weakint [0] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(0, 100), name="k", addrspace=AddrSpace.ALU)
29 Ops.TRUNCDIV dtypes.weakint [28, 2]
30 Ops.CONST dtypes.weakint [] 4
31 Ops.TRUNCMOD dtypes.i32 [8, 30]
32 Ops.PARAM dtypes.i64 [0] ParamArg(slot=-1, dtype=dtypes.i64, vmin_vmax=(0, 100), name="l", addrspace=AddrSpace.ALU)
33 Ops.CONST dtypes.weakint [] 9223372036854775807
34 Ops.TRUNCDIV dtypes.i64 [32, 33]
35 Ops.SINK dtypes.void [3, 5, 7, 9, 10, 12, 13, 14, 15, 17, 19, 21, 24, 26, 27, 29, 31, 34]
36 Ops.SHR dtypes.u32 [1, 23]
37 Ops.MUL dtypes.u32 [1, 4]
38 Ops.SHR dtypes.u32 [37, 20]
39 Ops.SHR dtypes.i32 [6, 23]
40 Ops.CMPLT dtypes.bool [8, 20]
41 Ops.CONST dtypes.weakint [] -1
42 Ops.MUL dtypes.weakint [4, 41]
43 Ops.ADD dtypes.weakint [2, 42]
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.CAST dtypes.i32 [20] dtypes.i32
46 Ops.WHERE dtypes.i32 [40, 44, 45]
47 Ops.ADD dtypes.i32 [8, 46]
48 Ops.SHR dtypes.i32 [47, 23]
49 Ops.CONST dtypes.weakint [] 1171
50 Ops.MUL dtypes.i32 [6, 49]
51 Ops.CONST dtypes.weakint [] 13
52 Ops.SHR dtypes.i32 [50, 51]
53 Ops.MUL dtypes.i32 [11, 52]
54 Ops.MUL dtypes.i32 [53, 41]
55 Ops.ADD dtypes.i32 [6, 54]
56 Ops.MUL dtypes.i32 [8, 49]
57 Ops.SHR dtypes.i32 [56, 51]
58 Ops.SHR dtypes.i32 [57, 20]
59 Ops.CONST dtypes.weakint [] 31
60 Ops.SHR dtypes.i32 [8, 59]
61 Ops.MUL dtypes.i32 [60, 41]
62 Ops.ADD dtypes.i32 [58, 61]
63 Ops.MUL dtypes.i32 [11, 62]
64 Ops.MUL dtypes.i32 [63, 41]
65 Ops.ADD dtypes.i32 [8, 64]
66 Ops.CONST dtypes.weakint [] 683
67 Ops.MUL dtypes.i32 [6, 66]
68 Ops.CONST dtypes.weakint [] 11
69 Ops.SHR dtypes.i32 [67, 68]
70 Ops.MUL dtypes.i32 [69, 41]
71 Ops.CAST dtypes.i64 [20] dtypes.i64
72 Ops.SINK dtypes.void [36, 38, 39, 48, 10, 52, 55, 62, 65, 17, 70, 21, 24, 26, 27, 29, 31, 71]
73 Ops.SINK dtypes.void [35, 72]

