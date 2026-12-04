Without a model, finetune trains a tiny random Llama, written first as a
checkpoint of two files and an index. Each run compiles its step.

The optimizer's counter picks the next batch, so three steps, a saved state
and two resumed steps print the losses of five steps in one run.

  $ finetune --steps 5 > whole
  $ finetune --steps 3 --save state.safetensors > first
  $ finetune --resume state.safetensors --steps 2 > rest
  $ cat first rest | diff whole -
  $ cut -d: -f1 rest
  step 4
  step 5

A PEFT directory may carry a token table of its own. The program trains the
model that reads it, writes it with the trained adapters, keeping the
directory's revision and dropout, and merges into it. It names the merged
directory once the merged model's logits are the adapted model's, within a
bound for the dtype.

  $ finetune --steps 1 --peft-out fresh > /dev/null
  $ ./peft_base.exe fresh based
  $ ./peft_base.exe show based
  revision r1, dropout 0.1, base model.embed_tokens.weight
  $ finetune --peft-in based --steps 1 --peft-out out --merged merged | cut -d: -f1
  step 1
  merged into merged
  $ ./peft_base.exe show out
  revision r1, dropout 0.1, base model.embed_tokens.weight

The merged checkpoint is the checkpoint's two files and its index.

  $ ls merged
  model-00001-of-00002.safetensors
  model-00002-of-00002.safetensors
  model.safetensors.index.json
