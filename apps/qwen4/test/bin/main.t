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

Without a prompt it stops:

  $ ../../bin/main.exe $M
  main.exe: --model and --ids are required
  [2]
