# tolk D88 golden=a5f0970556caa4b861d73db88519c8fd
0 Ops.CONST dtypes.weakint [] 256
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.RANGE dtypes.i32 [2] (AxisType.LOOP, 0)
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakfloat [] 0.0
6 Ops.CAST dtypes.f32 [5] dtypes.f32
7 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
8 Ops.INDEX dtypes.f32 [7, 3]
9 Ops.LOAD dtypes.f32 [8]
10 Ops.CMPLT dtypes.bool [6, 9]
11 Ops.WHERE dtypes.f32 [10, 9, 6]
12 Ops.STORE dtypes.void [4, 11]
13 Ops.END dtypes.void [12, 3]
14 Ops.SINK dtypes.void [13] KernelInfo(name="relu", optimized=True)
15 Ops.SINK dtypes.void [13] KernelInfo(name="relu", estimates=Estimates(ops=512, lds=2048, mem=2048), optimized=True)
16 Ops.LINEAR dtypes.void [0, 7, 1, 5, 6, 2, 3, 8, 9, 4, 10, 11, 12, 13, 15]
17 Ops.SOURCE dtypes.void [] "typedef unsigned int uint;\n#define INFINITY (__int_as_float(0x7f800000))\n#define NAN (__int_as_float(0x7fffffff))\ntemplate <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }\n__device__ __forceinline__ float tg_opaque(float z) { asm(\"\" : \"+f\"(z)); return z; }\n__device__ __forceinline__ double tg_opaque(double z) { asm(\"\" : \"+d\"(z)); return z; }\nextern \"C\" __global__ void __launch_bounds__(1) relu(float* data0_256, float* data1_256) {\n  for (int Lidx0 = 0; Lidx0 < 256; Lidx0++) {\n    float val0 = (*(data0_256+Lidx0));\n    float alu0 = ((tg_opaque(0.0f)<val0)?val0:0.0f);\n    *(data1_256+Lidx0) = alu0;\n  }\n}"
18 Ops.PROGRAM dtypes.void [15, 16, 17] ProgramInfo(params=(%7, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="CUDA", renderer="CUDA", arch="sm_89"))
19 Ops.SINK dtypes.void [14, 18]

