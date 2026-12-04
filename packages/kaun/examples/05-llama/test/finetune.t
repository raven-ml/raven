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

A directory of a checkpoint, its config.json and its tokenizer.json: the
merged checkpoint above with the tiny model's configuration and a tokenizer of
four words, every other word unknown. Its merged checkpoint keeps the
configuration, the index and the tokenizer, so that the program reads it as it
read the directory.

  $ cat > merged/config.json <<'EOF'
  > {"vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2,
  >  "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
  >  "intermediate_size": 128, "rms_norm_eps": 1e-05,
  >  "max_position_embeddings": 128, "tie_word_embeddings": true,
  >  "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}}
  > EOF
  $ cat > merged/tokenizer.json <<'EOF'
  > {"version": "1.0", "truncation": null, "padding": null,
  >  "added_tokens": [], "normalizer": null,
  >  "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
  >  "decoder": null,
  >  "model": {"type": "WordLevel", "unk_token": "[UNK]",
  >            "vocab": {"[UNK]": 0, "the": 1, "adapters": 2, "matrix": 3}}}
  > EOF
  $ finetune --dir merged --steps 1 --seq 8 --merged again | cut -d: -f1
  step 1
  merged into again
  $ ls again
  config.json
  model-00001-of-00002.safetensors
  model-00002-of-00002.safetensors
  model.safetensors.index.json
  tokenizer.json
  $ finetune --dir again --steps 1 --seq 8 | cut -d: -f1
  step 1
