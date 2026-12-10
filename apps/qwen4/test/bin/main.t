The command line prints the tokens greedy decoding chooses after a prompt, one
a line: those transformers chooses after the prompt "medium" on the small dense
checkpoint (test/gen/reference.py, prompts.medium.generate.ids).

  $ M="--model ../checkpoints/qwen4-dense"
  $ IDS=124,5,50,90,122,30,66,7,3,80,119,93,58,112,40,44,84,79,116,17,111
  $ ../../bin/main.exe $M --ids $IDS --count 8 2> /dev/null
  8
  65
  48
  92
  56
  45
  55
  127

In pieces of at most 8 tokens, 8, 8 and 5 padded to 8, the prompt gives the
same tokens:

  $ ../../bin/main.exe $M --ids $IDS --count 8 --piece 8 2> /dev/null
  8
  65
  48
  92
  56
  45
  55
  127

The GGUF file llama.cpp's converter wrote of the decay checkpoint, at
float32, gives the tokens transformers chooses after the prompt "long" on the
checkpoint (prompts.long.generate.ids):

  $ G=../checkpoints/qwen4-decay/model-f32.gguf
  $ LONG=105,3,58,39,11,55,43,61,2,91,96,71,81,5,86,77,39,73,8,38,76,95,0,102,85,47,34,55,43,97,124,124,42,113,62,72,92,97,11,48,96,71,81,5,86,18,110,103,93,101,17,100,124,71,78,42,60,47,30,2,13,20,61,114,4,22,16,117,71,37,32,106,124,116,126,86,34,83,118,111,34,127,36,3,111,18,33,68,84,27,116,89,117,77,114,92,98,21,18,51,52,77,126,107,68,85,99,78,100,73,31,1,112,125,65,71,92,4,66,7,123,113,77,125,119,55,24,124,22,114,102,102,32,51,92,126,10,31,87,44,115
  $ ../../bin/main.exe --gguf $G --ids $LONG --count 8 2> /dev/null
  38
  67
  113
  88
  50
  62
  113
  38

Without a prompt it stops:

  $ ../../bin/main.exe $M
  main.exe: --model or --gguf, and --ids, are required
  [2]
