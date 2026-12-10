# /// script
# requires-python = "==3.13.*"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.27.0",
#   "safetensors==0.8.0",
#   "llama-cpp-scripts @ git+https://github.com/ggml-org/llama.cpp@7b9a6d7ec0d29416186e768d3e8c3800f7f06821",
# ]
#
# [tool.uv]
# # llama.cpp pins transformers 4.57.6, which has no Qwen4.
# override-dependencies = ["transformers==5.27.0"]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Write qwen4's small checkpoints and record transformers on them, on CPU.

    CUDA_VISIBLE_DEVICES= uv run apps/qwen4/test/gen/reference.py [--check]

Writes test/checkpoints/<name>/ (config.json, model.safetensors, and
model-<type>.gguf where listed below) and
test/fixtures/<name>.safetensors, lists each file it changed, removes the
files under those two directories that it no longer makes, and prints the
sha256 and size of every file. With --check nothing is written: each file
that would change is listed, a fixture with the first entries that moved,
and the run fails if any would.

Pins: transformers 5.27.0, torch 2.15.0 (the CPU wheel), safetensors 0.8.0,
llama.cpp b13098 (commit 7b9a6d7ec0d2) for its converter and gguf-py,
Python 3.13. The fixtures were recorded with Python 3.13.16 on x86-64. A
checkpoint's bytes depend on its seeds alone: its weights are sums of
integers drawn from torch's generator. A fixture's floats also depend on the
machine's kernels, so on another processor --check can report a fixture
whose last digits moved.

The model is Qwen4-35B-A3B's language model, transformers'
Qwen4MoeForCausalLM: the vision tower and the MTP head are left out, and
transformers 5.27.0 has no code for MTP. A checkpoint holds random weights
named, shaped and stored as the published file stores them: under
model.language_model., every expert's gate and up projection as one tensor
with the gate first, the n-gram table in split_ngram_parts shards, and the
n-gram multipliers, head sizes and head offsets as integer tensors.
config.json nests the fields under text_config and spells the attention
layers full_attention, as the published one does.

    qwen4-dense       4 layers (3 Gated DeltaNet, 1 attention), float32.
                      indexer_budget 2048, as published: on these prompts
                      attention reads every earlier token.
    qwen4-dense-bf16  the same weights rounded to bfloat16, stored so.
    qwen4-sparse      8 layers (the pattern twice), float32. indexer_budget
                      8, two groups of 4: from the twelfth token on the
                      indexer selects.
    qwen4-sparse-bf16 qwen4-sparse's sizes, at bfloat16, stored so, from a
                      seed of its own.
    qwen4-decay       qwen4-dense's sizes with 4 key heads and 8 value heads
                      in Gated DeltaNet, so that a key head serves another
                      number of value heads than there are key heads, as in
                      the published file (16 and 32), and with the published
                      file's decays: the 24 heads' A_log spread evenly over
                      its range (exp(A_log) from 4.778e-3 to 237.2), their
                      dt_bias over its range (-10.5 to 5.781), each dealt to
                      the heads in an order of its own, and in_proj_a three
                      times as large, so that within a chunk a token's decay
                      runs from nearly none to all of the state. The other
                      checkpoints keep exp(A_log) under 3.1, near its initial
                      value.

All have 4 streams, the n-gram layer at layer 1, twice as many value heads
as key heads in Gated DeltaNet (2 and 4 but in qwen4-decay), 4 query heads over 2 key-value heads in
attention, rotary on a quarter of a head, a shared expert and more experts
than a token routes to.

Prompts are token ids: no tokenizer is involved. "long" has 141 tokens: two
chunks of the chunked delta rule (64) and 13 tokens of a third, a multiple
neither of the chunk nor of the group size (4), with eos at 30, 31, 52, 72
and 127 and a repeated phrase. "medium" has 21 tokens and starts with eos.
"short" has 3, fewer than a group or either convolution reads.

A fixture records transformers at float32, eager attention and eager
experts, one prompt in one call with a cache. The script checks that the
call without a cache, and the same call again, return the same bits.

GGUF files. llama.cpp's converter, convert_hf_to_gguf.py of b13098, which
wrote the published GGUF files, writes model-<type>.gguf from a checkpoint,
as --no-mtp --outtype <type> does. It is the converter's own code, imported
from its commit: the small checkpoints have no tokenizer, so the file
states none (tokenizer.ggml.model "none") and the vocabulary's size
(qwen4exp.vocab_size), as llama.cpp reads a file without a tokenizer, and
the converter's tokenizer is not run. transformers 5.27.0 replaces the
4.57.6 llama.cpp pins, which has no Qwen4; the converter reads config.json
through it.

    qwen4-decay       model-f32.gguf, every array at float32.
    qwen4-sparse      model-q8_0.gguf: Q8_0 where a row is a whole number
                      of blocks of 32, float16 elsewhere, float32 where the
                      converter keeps it.

A quantized file's fixture records transformers on the values the file
holds: the checkpoint with each weight rounded as the converter stores it,
which the script checks by converting that checkpoint to float32 and
comparing every array with the quantized file's, decoded by gguf-py, bit for
bit.

    <type>.prompts.<prompt>   at float32, one call
      logits [P; vocab], logits_argmax [T]
      max_abs_diff         its logits against the float checkpoint's, over
                           the T
      exact                the same call with the exact recurrence (below),
                           which makes the same choices
        logits [P; vocab], logits_argmax [T]
        max_abs_diff       the logits above against these

A fixture is a SafeTensors file. An entry's name is its path below, the
members joined by ".", the elements of a list by their index from 0
(prompts.long.layers.0.stream, which layers[i] below writes). A recorded tensor keeps its shape, at
float32 or int64; a number is a tensor of no axes, at float64 or int64; a
list of numbers a tensor of one axis, int64 when the numbers are integers or
the list empty; a list of lists one entry by element. Strings are the
file's metadata, a list of them joined by ",". An absent value (null) has
no entry.

    prompts.<prompt>
      ids                  the prompt
      eos                  where it holds eos
      positions            the tokens whose float tensors are recorded: P
                           of the T
      logits [P; vocab], logits_argmax [T]
      hidden [P; dim]      the head's input, after the last gated residual
      stream_rms [layers; T]   the root mean square of the residual stream
                           after each layer, at every token
      layers[i]
        kind
        stream [P; streams * dim]   the residual stream after the layer
        mixer_input, mixer_output [P; dim]   what enters and leaves Gated
                           DeltaNet or attention
        mixer_inject [P; streams]   the weights its output is added with
        experts_input, experts_output [P; dim], experts_inject [P; streams]
        experts [T; k]     the experts the router selects, by decreasing
                           weight, and expert_weights [P; k]
        router_margins [T]   at each token, the gap between the last
                           selected probability and the next, after the
                           softmax the reference ranks by
        router_logit_margins [T]   the same gap between the two logits
        router_margin      the least of router_margins
       Gated DeltaNet:
        state [value heads; key dim; value dim]   after the prompt
        conv_state [channels; 4]   the last 4 inputs of the convolution, as
                           transformers keeps them: a step reads the last 3
        rule_gap, rule_state_gap [value heads]   see "The exact recurrence"
       n-gram layer:
        ngram_ids [T; 16]  the rows of the table each token reads
        ple_output [P; streams * dim]   what the layer adds to the stream
        ple_conv_state [streams * dim; 9], ple_ids [2]
       attention:
        selected           for each of the T queries, the tokens it reads,
                           ascending: its selected groups and its unfinished
                           group. transformers' -1 fillers are dropped.
        scores             for each of the P queries, the score of every
                           complete group before it
        selection_margin   the least gap between the last selected score and
                           the next, over the queries that leave a group
                           out; null when none does
        keys, values [P; key-value heads; head dim]
        group_keys [T / 4; indexer dim]   the complete groups' keys
        tail_keys [T mod 4; indexer dim]  the unfinished group's raw keys
      decode.<split>       the same prompt in several calls through one
                           cache: a prefix then one token a call (steps), a
                           prefix then the rest (two_calls), one token a
                           call (all_steps), and for "long" calls of 63, 64
                           and 65 tokens (by_63, by_64, by_65), which end
                           before, at and after the chunk's end
        calls              the length of each call
        max_abs_diff       its logits against the one call's, over the T
        exact_max_abs_diff   its logits against exact's
        state_max_abs_diff the same as max_abs_diff for every state above,
                           by kind
        from, logits       the logits from token [from] on, when recorded
      default_max_abs_diff   the logits of transformers' default
                           implementations (sdpa, and its own choice of
                           experts kernel) against the eager ones
      exact                see "The exact recurrence"
      generate             where the checkpoint lists the prompt: the
                           GENERATED tokens greedy decoding chooses after it,
                           as generate does, the prompt in one call and then
                           each chosen token in a call of its own
        ids [G]            the tokens, each the first largest of its logits
        logits [G; vocab]  the logits each token is chosen from
        margins [G]        the gap between their two largest values
        exact_max_abs_diff   its logits against exact's on the same tokens

The exact recurrence. For a prompt transformers computes the delta rule by
chunks of 64, with the decay between two tokens of a chunk as the exponential
of a difference of running sums. Where a chunk's sum is large and one of its
tokens decays little, that difference has lost the digits the token's decay
needs: at qwen4-decay's scales a head's outputs are off by more than 1e-3 of
their root mean square. One token a call, transformers runs the recurrence
itself and has no such loss. So this script also computes the recurrence, in
float64, one token at a time, from the float32 queries, keys, values, decays
and betas that transformers gives its own rule. These values are the
script's, not transformers':

    layers[i].rule_gap [value heads]   for each head, the greatest
                           difference between transformers' outputs of the
                           rule and the recurrence's on the same inputs,
                           over the root mean square of the recurrence's
    layers[i].rule_state_gap   the same for the state after the prompt
    exact                  transformers with its chunked rule replaced by
                           the recurrence, whose outputs and state it gets
                           rounded to float32
      max_abs_diff, hidden_max_abs_diff   transformers' logits and head
                           input against exact's, over the T
      layers[i].stream_max_abs_diff, mixer_output_max_abs_diff, and for
      Gated DeltaNet state_max_abs_diff   likewise
      logits [P; vocab], logits_argmax [T], hidden [P; dim],
      layers[i].stream, mixer_output, state   exact's own values, kept
                           where the checkpoint has the published decays

The script checks that exact routes every token to the same experts and
selects the same groups as transformers, so these differences are rounding's
and the rule's. A port that follows the recurrence is compared with exact
where the fixture has its values, within a tolerance no less than all_steps'
exact_max_abs_diff; against the transformers values it can differ by
exact.max_abs_diff more. The fixture's "against" lists which recorded
differences are distances to transformers and which to exact, and
"rule_gap" is the greatest rule_gap of its prompts.

    batch                  prompts as the lanes of one call, the shorter
                           ones padded on the left with eos, with the
                           attention mask and the position ids generate
                           gives: each lane's own, 0 under padding
      prompts, pad         the lanes, and the padding before each
      ids, attention_mask, position_ids [lanes; width]
      lanes[b].logits [P; vocab]   at the prompt's positions
      lanes[b].max_abs_diff, state_max_abs_diff   the lane's logits over
                           its T tokens, and its states, against the same
                           prompt alone
      step                 then one more token a lane through the cache:
                           ids (each prompt's own greedy token), logits
                           [lanes; vocab], and max_abs_diff [lanes] against
                           the lane alone
    restart                two prompts through one cache, with the cache's
                           reset between them: first, second, and the
                           second's logits against its own record, in one
                           call (max_abs_diff) and one token a call
                           (all_steps_max_abs_diff)

In a batch the script checks that each lane routes, hashes and selects as it
does alone. After a reset it checks that the second prompt's logits are,
bit for bit, those of a new cache.

What restarts a sequence. An eos restarts the n-gram ids and nothing else:
the rows from the token after an eos on are those of that suffix fed alone,
which the script checks on every eos, while the recurrent state, the
convolutions and attention read across it. transformers also takes several
sequences packed in one row (cu_seq_lens_q, seq_idx). They are not recorded:
its own delta rule and convolutions ignore them, so that without the fla and
causal_conv1d kernels a packed row restarts the n-gram ids and the indexer's
groups and keeps the state.

qwen4-dense-bf16 and qwen4-sparse-bf16 also have "bfloat16": transformers
run at bfloat16 on the same file, with logits, hidden, each layer's stream,
experts and router_margins, and how far each lies from the float32 run over
the same weights; an attention layer adds selected, scores,
selection_margin, group_keys and tail_keys, as a prompt's layers record
them, mixer_output [P; dim], and mixer_input [T; dim] at every token, from
which a port can compute the layer alone. Its attention computes the products, scores and softmax in float32
and rounds the output once (float32_attention): the eager function rounds
the scores and the probabilities to bfloat16, which a port that keeps them
in float32 cannot follow. Its selections are not held to MARGIN. At
bfloat16 the router picks other experts for some tokens, which moves
those tokens' streams by whole units: experts_differ_at lists them, layer by
layer, and experts_differ counts them. A port's experts at bfloat16 can be
compared at the other tokens.

Each layer's all_steps_max_abs_diff is transformers' own one token a call
against its one call at bfloat16: the greatest difference, over the tokens,
of what enters and leaves the layer's mixer and experts and of its stream.
The two paths make the same choices and round at the same points; they
differ where the rule's float32 sums, chunked or token by token, round to
another bfloat16. That is the tolerance for a port at bfloat16 that rounds
where transformers rounds. bfloat16's distance from float32 is no tolerance
for it: computing a decay, a beta or the router's weights at another
precision moves the stream by less.

The script fails when a regeneration stops reaching a case:

- a selection, of experts or of groups, with a gap under MARGIN at float32.
  torch.topk leaves the order of equal scores open, and group scores are
  sums of relu, so several groups can score exactly 0;
- a checkpoint with the published decays whose greatest rule_gap is under
  RULE_GAP, or another whose greatest is over a tenth of it;
- a "long" prompt under two chunks and two tokens, or a multiple of the
  chunk or of the group;
- a bfloat16 run that picks the float32 run's experts everywhere;
- a quantized file's values whose selections have a gap under MARGIN, or
  that the script's rounding does not reproduce bit for bit;
- a batch without a padded lane, a padded lane more than LANE from the lane
  alone or, where the budget is under the batch's width, one in which no
  padded lane leaves a group out.
"""
import argparse, collections, filecmp, hashlib, json, math, os, shutil, sys, tempfile, types
from pathlib import Path
import numpy, torch, transformers, safetensors, safetensors.torch
import gguf
from convert_hf_to_gguf import ModelBase, ModelType, get_model_architecture, get_model_class
from safetensors.torch import save_file
from transformers import DynamicCache, Qwen4MoeForCausalLM
from transformers.models.qwen4_moe import modeling_qwen4_moe as reference

PROMPT_SEED = 20261209
MARGIN = 1e-4
VOCAB, EOS = 128, 124
# transformers' default for the n-gram multipliers; the published config
# leaves it out.
NGRAM_SEED = 1234
# The chunk of transformers' chunked delta rule.
CHUNK = 64
LONG = 141
# The published file's Gated DeltaNet, over its 960 heads: the least and
# greatest exp(A_log) and dt_bias.
PUBLISHED_A = (4.778e-3, 237.2)
PUBLISHED_DT = (-10.5, 5.781)
# The least rule_gap a checkpoint with those decays must show.
RULE_GAP = 1e-3
# The most a padded lane's logits may differ from the lane alone.
LANE = 1e-4
# The tokens greedy decoding records after a prompt.
GENERATED = 8
# The converter's output types the GGUF files are written at.
GGUF_TYPES = {"f32": gguf.LlamaFileType.ALL_F32, "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0}
LLAMA_CPP = "b13098 7b9a6d7ec0d29416186e768d3e8c3800f7f06821"

# Each checkpoint's seed is the first, counting up from the prompts', at
# which every selection clears MARGIN and exact selects as transformers does.
# The seed of qwen4-decay's decays is the first, counting likewise, at which
# its rule_gap also reaches RULE_GAP.
MODELS = {
    "qwen4-dense": {
        "seed": 20261210,
        "dtype": "float32",
        "layers": 4,
        "config": {"indexer_budget": 2048},
        "prompts": ["long", "medium", "short"],
        "batch": ["long", "medium", "short"],
        "restart": ("long", "medium"),
        "generate": ["medium"],
    },
    "qwen4-dense-bf16": {
        "seed": 20261210,
        "dtype": "bfloat16",
        "layers": 4,
        "config": {"indexer_budget": 2048},
        "prompts": ["long"],
        "bfloat16": ["long"],
    },
    "qwen4-sparse": {
        "seed": 20261802,
        "dtype": "float32",
        "layers": 8,
        # Another n-gram table, experts as wide as the shared one, and three
        # experts a token.
        "config": {
            "indexer_budget": 8,
            "ngram_vocab_size_base": 24,
            "ple_embed_dim": 16,
            "moe_intermediate_size": 8,
            "num_experts_per_tok": 3,
        },
        "prompts": ["long", "medium"],
        "batch": ["long", "medium"],
        "restart": ("long", "medium"),
        "generate": ["medium"],
        # The prompts a quantized file's values are recorded on.
        "gguf": {"q8_0": ["medium"]},
    },
    "qwen4-sparse-bf16": {
        # The first seed from qwen4-sparse's at which its rounded weights clear
        # MARGIN too, and transformers at bfloat16 makes the same choices one
        # token a call as in one call.
        "seed": 20261859,
        "dtype": "bfloat16",
        "layers": 8,
        "config": {
            "indexer_budget": 8,
            "ngram_vocab_size_base": 24,
            "ple_embed_dim": 16,
            "moe_intermediate_size": 8,
            "num_experts_per_tok": 3,
        },
        "prompts": ["long"],
        "bfloat16": ["long"],
    },
    "qwen4-decay": {
        "seed": 20261210,
        "decays": 20261225,
        "dtype": "float32",
        "layers": 4,
        # Key heads other than the value heads a key head serves, so that the
        # order of value heads is not its own transpose.
        "config": {"indexer_budget": 2048, "linear_num_key_heads": 4, "linear_num_value_heads": 8},
        "prompts": ["long"],
        "generate": ["long"],
        "gguf": {"f32": []},
    },
}


def text_config(layers, dtype, changes):
    """The published text_config's fields at small sizes, without MTP."""
    config = {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": EOS,
        "dtype": dtype,
        "eos_token_id": EOS,
        "full_attention_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 4,
        "head_dim": 16,
        "heads_per_ngram": 8,
        "hidden_act": "silu",
        "hidden_size": 16,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 8,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
        "initializer_range": 0.02,
        "layer_types": [
            "full_attention" if i % 4 == 3 else "linear_attention" for i in range(layers)
        ],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 8,
        "make_ngram_vocab_size_divisible_by": 16,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 1024,
        "model_type": "qwen4_moe_text",
        # A multiple of 4: torch's grouped_mm, transformers' default experts
        # kernel, refuses other widths at float32 on CPU.
        "moe_intermediate_size": 12,
        "ngram_size": 3,
        "ngram_vocab_size_base": 16,
        "num_attention_heads": 4,
        "num_experts": 6,
        "num_experts_per_tok": 2,
        "num_hidden_layers": layers,
        "num_key_value_heads": 2,
        "output_gate_type": "sigmoid",
        "output_router_logits": False,
        "pad_token_id": None,
        "partial_rotary_factor": 0.25,
        "ple_conv_kernel_size": 4,
        "ple_embed_dim": 32,
        "ple_layer_ids": [2],
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [1, 1, 0],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000,
            "rope_type": "default",
        },
        "router_aux_loss_coef": 0.001,
        "shared_expert_intermediate_size": 8,
        "split_ngram_parts": 4,
        "tie_word_embeddings": False,
        "use_cache": True,
        "vocab_size": VOCAB,
    }
    config.update(changes)
    return config


def normal(g, *shape, scale=1.0, mean=0.0):
    """Near-normal float32 values that are the same on every machine: the sum
    of four 16-bit integers from torch's generator, centred and scaled in
    float64. 37837 is that sum's standard deviation."""
    total = torch.randint(0, 65536, (4, *shape), generator=g, dtype=torch.int64).sum(0)
    return ((total.to(torch.float64) - 131070.0) / 37837.0 * scale + mean).to(torch.float32)


def uniform(g, *shape, low, high):
    u = torch.randint(0, 65536, shape, generator=g, dtype=torch.int64).to(torch.float64)
    return (low + (high - low) * u / 65536.0).to(torch.float32)


def cover(g, n, low, high):
    """[n] values evenly spaced from [low] to [high], both included, in an
    order drawn from [g]."""
    return torch.linspace(low, high, n, dtype=torch.float64)[torch.randperm(n, generator=g)].to(torch.float32)


def ngram_heads(c):
    """The size and first row of each head of the n-gram table, and the rows
    of the table, by transformers' own functions."""
    sizes = [
        reference._find_nth_prime_after(c["ngram_vocab_size_base"] - 1, h + 1)
        for h in range((c["ngram_size"] - 1) * c["heads_per_ngram"])
    ]
    offsets = [sum(sizes[:h]) for h in range(len(sizes))]
    by = c["make_ngram_vocab_size_divisible_by"]
    return sizes, offsets, -(-sum(sizes) // by) * by


def weights(c, g, decays=None):
    """The checkpoint's tensors at float32, named and shaped as the published
    file's. Scales keep the gates off their ends and the recurrent state's
    decay, averaged by head, between 0.5 and 0.96 a token, so that the state
    of one chunk reaches the next. With [decays], a seed, the Gated DeltaNet
    heads take the published file's decays instead, and the other tensors
    stay those of the same checkpoint without it."""
    dim, streams = c["hidden_size"], c["hc_count"]
    wide = dim * streams
    t = {"lm_head.weight": normal(g, VOCAB, dim)}
    root = "model.language_model."
    t[root + "embed_tokens.weight"] = normal(g, VOCAB, dim)

    def gated_residual(p, inject=True):
        t[p + "hc_norm.weight"] = normal(g, wide, scale=0.1)
        t[p + "input_mix_weight_down.weight"] = normal(g, c["hc_lowrank"], wide, scale=0.5)
        t[p + "input_mix_weight_up.weight"] = normal(g, wide, c["hc_lowrank"])
        if inject:
            t[p + "block_inject_weight.weight"] = normal(g, streams, wide, scale=0.5)

    def gated_deltanet(p):
        keys = c["linear_num_key_heads"] * c["linear_key_head_dim"]
        values = c["linear_num_value_heads"] * c["linear_value_head_dim"]
        heads = c["linear_num_value_heads"]
        t[p + "in_proj_qkv.weight"] = normal(g, 2 * keys + values, dim, scale=0.5)
        t[p + "in_proj_z.weight"] = normal(g, values, dim, scale=0.5)
        t[p + "in_proj_b.weight"] = normal(g, heads, dim)
        t[p + "in_proj_a.weight"] = normal(g, heads, dim, scale=0.5 if decays is None else 1.5)
        t[p + "conv1d.weight"] = normal(g, 2 * keys + values, 1, c["linear_conv_kernel_dim"], scale=0.5)
        t[p + "A_log"] = uniform(g, heads, low=-1.2, high=1.1)
        t[p + "dt_bias"] = normal(g, heads, scale=0.5, mean=-1.5)
        t[p + "norm.weight"] = normal(g, c["linear_value_head_dim"], scale=0.1, mean=1.0)
        t[p + "out_proj.weight"] = normal(g, dim, values, scale=0.2)

    def attention(p):
        head, heads, kv = c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"]
        t[p + "q_proj.weight"] = normal(g, 2 * heads * head, dim, scale=0.5)
        t[p + "k_proj.weight"] = normal(g, kv * head, dim, scale=0.5)
        t[p + "v_proj.weight"] = normal(g, kv * head, dim, scale=0.5)
        t[p + "o_proj.weight"] = normal(g, dim, heads * head, scale=0.2)
        t[p + "q_norm.weight"] = normal(g, head, scale=0.1)
        t[p + "k_norm.weight"] = normal(g, head, scale=0.1)
        index = c["indexer_head_dim"]
        t[p + "indexer.index_qk_proj.weight"] = normal(
            g, (c["indexer_n_heads"] + c["indexer_kv_heads"]) * index, dim, scale=0.5
        )
        t[p + "indexer.q_layernorm.weight"] = normal(g, index, scale=0.1)
        t[p + "indexer.k_layernorm.weight"] = normal(g, index, scale=0.1)

    def experts(p):
        n, hidden, shared = c["num_experts"], c["moe_intermediate_size"], c["shared_expert_intermediate_size"]
        t[p + "gate.weight"] = normal(g, n, dim)
        t[p + "experts.gate_up_proj"] = normal(g, n, 2 * hidden, dim, scale=0.5)
        t[p + "experts.down_proj"] = normal(g, n, dim, hidden, scale=0.5)
        t[p + "shared_expert.gate_proj.weight"] = normal(g, shared, dim, scale=0.5)
        t[p + "shared_expert.up_proj.weight"] = normal(g, shared, dim, scale=0.5)
        t[p + "shared_expert.down_proj.weight"] = normal(g, dim, shared, scale=0.5)
        t[p + "shared_expert_gate.weight"] = normal(g, 1, dim)

    def ngram(p):
        sizes, offsets, rows = ngram_heads(c)
        embed, parts = c["ple_embed_dim"], c["split_ngram_parts"]
        table = normal(g, rows, embed // len(sizes))
        for part, shard in enumerate(table.chunk(parts)):
            t[p + f"ple_embedding.ngram_embedding.shard_{part}.weight"] = shard.clone()
        t[p + "ple_embedding.layer_multipliers"] = reference._build_layer_multipliers(
            VOCAB, c["ngram_size"], 0, NGRAM_SEED
        )
        t[p + "ple_embedding.ngram_heads_vocab_sizes"] = torch.tensor(sizes, dtype=torch.int64)
        t[p + "ple_embedding.ngram_heads_offsets"] = torch.tensor(offsets, dtype=torch.int64)
        t[p + "key_proj.weight"] = normal(g, wide, embed, scale=0.5)
        t[p + "value_proj.weight"] = normal(g, dim, embed, scale=0.2)
        for norm in ("norm_key", "norm_query", "norm_conv"):
            t[p + norm + ".weight"] = normal(g, wide, scale=0.1)
        t[p + "conv1d.weight"] = normal(g, wide, 1, c["ple_conv_kernel_size"], scale=0.2)

    for i, kind in enumerate(c["layer_types"]):
        p = root + f"layers.{i}."
        gated_residual(p + "attn_hyper_connection.")
        if kind == "linear_attention":
            gated_deltanet(p + "linear_attn.")
        else:
            attention(p + "self_attn.")
        gated_residual(p + "mlp_hyper_connection.")
        experts(p + "mlp.")
        if i + 1 in c["ple_layer_ids"]:
            ngram(p + "ple.")
    gated_residual(root + "hyper_connection_mixer.", inject=False)
    if decays is None:
        return t

    # The published ranges, their ends included, over all the heads of the
    # checkpoint.
    g = torch.Generator().manual_seed(decays)
    a_log = [k for k in t if k.endswith(".A_log")]
    heads = c["linear_num_value_heads"]
    low, high = (math.log(a) for a in PUBLISHED_A)
    for name, values in (("A_log", cover(g, len(a_log) * heads, low, high)),
                         ("dt_bias", cover(g, len(a_log) * heads, *PUBLISHED_DT))):
        for k, part in zip(a_log, values.split(heads)):
            t[k.replace("A_log", name)] = part.clone()
    return t


def checkpoint(out, name, spec):
    """<out>/checkpoints/<name>/: config.json and model.safetensors."""
    directory = os.path.join(out, "checkpoints", name)
    os.makedirs(directory, exist_ok=True)
    c = text_config(spec["layers"], spec["dtype"], spec["config"])
    config = {
        "architectures": ["Qwen4MoeForCausalLM"],
        "dtype": spec["dtype"],
        "model_type": "qwen4_moe",
        "text_config": c,
        "tie_word_embeddings": False,
    }
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
        f.write("\n")
    stored = getattr(torch, spec["dtype"])
    made = weights(c, torch.Generator().manual_seed(spec["seed"]), spec.get("decays"))
    tensors = {k: v.to(stored) if v.is_floating_point() else v for k, v in made.items()}
    save_file(tensors, os.path.join(directory, "model.safetensors"), metadata={"format": "pt"})
    return directory, tensors


def float32_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """eager_attention_forward with its products, scores and softmax in
    float32 and its output rounded once to the query's dtype. At bfloat16
    the eager function rounds the scores and the probabilities to bfloat16."""
    groups = module.num_key_value_groups
    key, value = (reference.repeat_kv(t, groups).float() for t in (key, value))
    weights = torch.matmul(query.float(), key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        weights = weights + attention_mask.float()
    weights = torch.nn.functional.softmax(weights, dim=-1)
    output = torch.matmul(weights, value).to(query.dtype)
    return output.transpose(1, 2).contiguous(), weights


transformers.AttentionInterface.register("float32", float32_attention)


def load(directory, dtype, tensors=None, **implementations):
    """transformers' model of [directory] at [dtype]. With [tensors], checks
    that it holds exactly the tensors the file was written from."""
    model, info = Qwen4MoeForCausalLM.from_pretrained(
        directory, dtype=dtype, output_loading_info=True, **implementations
    )
    assert not any(info.values()), info
    model = model.eval()
    if tensors is None:
        return model
    state = model.state_dict()
    held = {}
    for k, v in tensors.items():
        k = k.replace("model.language_model.", "model.")
        if ".shard_" in k:
            stem, part = k.split(".shard_")
            held.setdefault(stem + ".weight", []).append((int(part.split(".")[0]), v))
        else:
            held[k] = v
    assert held.keys() == state.keys(), held.keys() ^ state.keys()
    for k, v in held.items():
        if isinstance(v, list):
            v = torch.cat([shard for _, shard in sorted(v, key=lambda s: s[0])])
        assert torch.equal(v.to(state[k].dtype), state[k]), k
    return model


def prompts():
    """The prompts' ids, from a generator of their own, and the tokens whose
    float tensors are recorded."""
    g = torch.Generator().manual_seed(PROMPT_SEED)

    def draw(n):
        ids = torch.randint(0, VOCAB - 1, (n,), generator=g).tolist()
        return [i + (i >= EOS) for i in ids]

    # Two chunk ends inside the prompt and a last chunk that is not whole.
    assert LONG >= 2 * CHUNK + 2 and LONG % CHUNK and LONG % 4
    long = draw(LONG)
    long[40:45] = long[10:15]
    for at in (30, 31, 52, 72, 2 * CHUNK - 1):
        long[at] = EOS
    medium = [EOS] + draw(20)
    short = draw(3)
    return {
        "long": (long, [0, 3, 4, 30, 31, 32, 33, 53, 63, 64, 73, 76, 127, 128, 129, 140]),
        "medium": (medium, [0, 1, 2, 3, 4, 10, 11, 12, 20]),
        "short": (short, list(range(3))),
    }


def pieces(n, size):
    """[n] tokens in calls of [size], the last one shorter."""
    return [size] * (n // size) + [n % size] * (n % size > 0)


# The calls each prompt is also decoded in, and the token its recorded logits
# start at. "steps" is a prefix and then one token a call; "two_calls"
# continues a cached prefix with several tokens; "all_steps" is one token a
# call from the first; "by_<n>" is calls of n tokens.
SPLITS = {
    "long": {
        "steps": ([LONG - 7] + [1] * 7, LONG - 7),
        "two_calls": ([LONG - 7, 7], LONG - 7),
        "all_steps": ([1] * LONG, None),
        "by_63": (pieces(LONG, CHUNK - 1), None),
        "by_64": (pieces(LONG, CHUNK), None),
        "by_65": (pieces(LONG, CHUNK + 1), None),
    },
    "medium": {"steps": ([17] + [1] * 4, 17), "all_steps": ([1] * 21, None)},
    "short": {"all_steps": ([1] * 3, 0)},
}


def recurrence(query, key, value, g, beta, state):
    """The gated delta rule in float64, one token at a time, on the inputs
    transformers gives its own rule: [lanes; tokens; heads; dim], and [g] and
    [beta] [lanes; tokens; heads]. Written from the rule: unit keys, unit
    queries over the root of their dimension, each key head serving
    consecutive value heads, and for each token

        S <- S exp(g);  S <- S + k (x) ((v - S' k) beta);  o = S' q.

    Returns the outputs [lanes; tokens; heads; dim] and the last state
    [lanes; heads; key dim; value dim]."""
    query, key, value, g, beta = (t.to(torch.float64) for t in (query, key, value, g, beta))
    heads = value.shape[2]
    unit = lambda t: t * torch.rsqrt((t * t).sum(-1, keepdim=True) + 1e-6)
    query, key = (unit(t).repeat_interleave(heads // t.shape[2], dim=2) for t in (query, key))
    query = query * query.shape[-1] ** -0.5
    if state is None:
        state = torch.zeros(value.shape[0], heads, key.shape[-1], value.shape[-1], dtype=torch.float64)
    state, outputs = state.to(torch.float64), []
    for t in range(value.shape[1]):
        q, k, v = (x[:, t] for x in (query, key, value))
        state = state * g[:, t].exp()[..., None, None]
        delta = (v - (state * k[..., None]).sum(-2)) * beta[:, t][..., None]
        state = state + k[..., None] * delta[..., None, :]
        outputs.append((state * q[..., None]).sum(-2))
    return torch.stack(outputs, dim=1), state


class Watch:
    """What the model's modules return, call after call, through forward
    hooks. Group scores are not a module's output: they are read as the
    argument of the reference's select_topk_indices, which is called
    unchanged. The chunked delta rule is called unchanged too, and its
    outputs kept beside the recurrence's on the same inputs; in an exact run
    the model gets the recurrence's."""

    def __init__(self, model):
        self.seen = collections.defaultdict(list)
        self.scores, self.rules, self.exact = [], [], False
        keep = lambda name, pick: lambda m, args, out: self.seen[name].append(pick(args, out).detach().clone())
        for i, layer in enumerate(model.model.layers):
            mixer = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
            pairs = [
                (layer, "stream", lambda a, o: o),
                (layer.attn_hyper_connection, "mixer_input", lambda a, o: o[0]),
                (layer.attn_hyper_connection, "mixer_inject", lambda a, o: o[2]),
                (mixer, "mixer_output", lambda a, o: o if torch.is_tensor(o) else o[0]),
                (layer.mlp_hyper_connection, "experts_input", lambda a, o: o[0]),
                (layer.mlp_hyper_connection, "experts_inject", lambda a, o: o[2]),
                (layer.mlp, "experts_output", lambda a, o: o),
                (layer.mlp.gate, "router_logits", lambda a, o: o[0]),
                (layer.mlp.gate, "expert_weights", lambda a, o: o[1]),
                (layer.mlp.gate, "experts", lambda a, o: o[2]),
            ]
            if layer.ple is not None:
                pairs += [
                    (layer.ple, "ple_output", lambda a, o: o),
                    (layer.ple.ple_embedding.ngram_embedding, "ngram_ids", lambda a, o: a[0]),
                ]
            if layer.layer_type != "linear_attention":
                pairs.append((layer.self_attn.indexer, "selected", lambda a, o: o))
            for module, name, pick in pairs:
                module.register_forward_hook(keep((i, name), pick))
        model.model.hyper_connection_mixer.register_forward_hook(keep("hidden", lambda a, o: o))

        select, chunked = reference.select_topk_indices, reference.torch_chunk_gated_delta_rule

        def selecting(scores, *args, **kwargs):
            self.scores.append(scores.detach().clone())
            return select(scores, *args, **kwargs)

        def ruling(query, key, value, g, beta, initial_state=None, **kwargs):
            assert kwargs["use_qk_l2norm_in_kernel"]
            out, state = chunked(query, key, value, g=g, beta=beta, initial_state=initial_state, **kwargs)
            exact_out, exact_state = recurrence(query, key, value, g, beta, initial_state)
            self.rules.append((out.detach().clone(), None if state is None else state.detach().clone(),
                               exact_out, exact_state))
            if not self.exact:
                return out, state
            return exact_out.to(out.dtype), None if state is None else exact_state.to(state.dtype)

        self.original, self.watched = (select, chunked), (selecting, ruling)

    def run(self, model, ids, calls, cache=True, store=None, mask=None, positions=None, exact=False):
        """[ids], [lanes; tokens], fed in calls of the given lengths through
        one cache, [store] or a new one. Returns the logits, the cache, what
        every hook saw joined along the tokens, each call's group scores, and
        each chunked rule's outputs and state with the recurrence's."""
        self.seen.clear()
        self.scores, self.rules, self.exact = [], [], exact
        if cache and store is None:
            store = DynamicCache(config=model.config)
        logits, at, lanes = [], 0, ids.shape[0]
        reference.select_topk_indices, reference.torch_chunk_gated_delta_rule = self.watched
        try:
            with torch.no_grad():
                for n in calls:
                    out = model(
                        input_ids=ids[:, at : at + n],
                        attention_mask=None if mask is None else mask[:, : at + n],
                        position_ids=None if positions is None else positions[:, at : at + n],
                        cache=store,
                        use_cache=cache,
                    )
                    logits.append(out.logits)
                    at += n
                    # The router sees tokens as rows: restore the lanes.
                    for key, seen in self.seen.items():
                        if key != "hidden" and key[1] in ("router_logits", "expert_weights", "experts"):
                            seen[-1] = seen[-1].reshape(lanes, n, -1)
        finally:
            reference.select_topk_indices, reference.torch_chunk_gated_delta_rule = self.original
        assert at == ids.shape[1]
        return types.SimpleNamespace(
            logits=torch.cat(logits, dim=1),
            cache=store,
            seen={k: torch.cat(v, dim=1) for k, v in self.seen.items()},
            scores=list(self.scores),
            rules=list(self.rules),
        )


class Fixture:
    """Builds one fixture's tensors and keeps each one's dtype, shape and
    range of magnitudes for the summary printed at the end."""

    def __init__(self, name):
        self.name, self.ranges = name, collections.OrderedDict()

    def note(self, label, t):
        assert bool(torch.isfinite(t).all()), label
        a = t.detach().to(torch.float64).abs()
        low, high = (float(a.min()), float(a.max())) if a.numel() else (0.0, 0.0)
        dtype, shape, lo, hi = self.ranges.get(label, (str(t.dtype), list(t.shape), low, high))
        self.ranges[label] = (dtype, shape, min(lo, low), max(hi, high))

    def floats(self, label, t):
        self.note(label, t)
        return t.detach().to(torch.float32).clone()

    def ints(self, label, t):
        self.note(label, t)
        return t.detach().to(torch.int64).clone()

    def ragged(self, label, rows):
        """Rows of unequal lengths, as a list of rows."""
        for row in rows:
            self.note(label, row)
        dtype, _, low, high = self.ranges[label]
        self.ranges[label] = (dtype, [len(rows), "ragged"], low, high)
        return [row.detach().to(torch.float32).clone() for row in rows]


def state_of(model, cache, n, lane=0, pad=0):
    """The decode state of [lane] after its [n] tokens, which follow [pad]
    tokens of padding, by layer and kind."""
    c, s = model.config, {}
    for i, kind in enumerate(c.layer_types):
        layer = cache.layers[i]
        if kind == "linear_attention":
            s[i, "state"] = layer.recurrent_states[0][lane]
            s[i, "conv_state"] = layer.conv_states[0][lane]
            if i + 1 in c.ple_layer_ids:
                s[i, "ple_conv_state"] = layer.conv_states[1][lane]
                s[i, "ple_ids"] = layer.conv_states[2][lane]
        else:
            group = c.indexer_compress_ratio
            s[i, "keys"] = layer.keys[lane].transpose(0, 1)[pad:]
            s[i, "values"] = layer.values[lane].transpose(0, 1)[pad:]
            s[i, "group_keys"] = layer.compressed_states["indexer"][lane, : n // group]
            s[i, "tail_keys"] = layer.compression_tails["indexer"][lane, : n % group, : c.indexer_head_dim]
    return {k: v.detach().clone() for k, v in s.items()}


def router_margins(logits, k):
    """At each token, the gap between the k-th probability and the next, and
    between the k-th logit and the next."""
    logits = logits.to(torch.float32)
    gaps = lambda t: (lambda s: s[:, k - 1] - s[:, k])(t.sort(dim=-1, descending=True).values)
    return gaps(torch.softmax(logits, dim=-1)), gaps(logits)


def selection(c, scores, n):
    """For each query, the scores of the complete groups before it, and the
    least gap between the last group kept and the first left out."""
    group, keep = c.indexer_compress_ratio, c.indexer_budget // c.indexer_compress_ratio
    per_query, margin = [], None
    for q in range(n):
        s = scores[0, q, : (q + 1) // group]
        assert bool(torch.isfinite(s).all()) and bool(torch.isinf(scores[0, q, (q + 1) // group :]).all())
        per_query.append(s)
        if s.numel() > keep:
            ordered = s.sort(descending=True).values
            gap = float(ordered[keep - 1] - ordered[keep])
            margin = gap if margin is None else min(margin, gap)
    return per_query, margin


def selected_sets(selected, pad=0):
    """transformers' rows of token indices, -1 where a slot is unused, as
    ascending lists of the lane's own tokens: the lane follows [pad] tokens
    of padding."""
    return [sorted(int(v) - pad for v in row.tolist() if v >= 0) for row in selected]


def max_abs(a, b):
    return float((a.to(torch.float64) - b.to(torch.float64)).abs().max()) if a.numel() else 0.0


def head_gap(got, exact, over):
    """For each head, the greatest difference of [got] from [exact] over the
    root mean square of [exact], both taken over the dimensions [over]."""
    gap = (got.to(torch.float64) - exact).abs().amax(over) / exact.pow(2).mean(over).sqrt()
    assert bool(torch.isfinite(gap).all())
    return gap.tolist()


def same_choices(seen, other, at=slice(None), pad=0):
    """Whether the run [other] routes, hashes and selects as the lane [seen]
    does: [other]'s lane is [seen]'s tokens at [at], after [pad] tokens of
    padding."""
    for key, v in seen.items():
        if key != "hidden" and key[1] in ("experts", "ngram_ids"):
            if not torch.equal(v.sort(-1).values, other[key][at].sort(-1).values):
                return False
        if key != "hidden" and key[1] == "selected" and selected_sets(v) != selected_sets(other[key][at], pad):
            return False
    return True


def record_prompt(fx, model, watch, prompt, ids, positions, default, exact_values):
    c = model.config
    n, x, at = len(ids), torch.tensor([ids]), torch.tensor(positions)
    tag = lambda label: f"{prompt}/{label}"
    lane = lambda run: {k: v[0] for k, v in run.seen.items()}
    run = watch.run(model, x, [n])
    logits, seen = run.logits[0], lane(run)

    # Without a cache, and a second time: the same bits.
    for again in (watch.run(model, x, [n], cache=False), watch.run(model, x, [n])):
        assert torch.equal(again.logits[0], logits)
    state = state_of(model, run.cache, n)

    # The same call with the recurrence in place of the chunked rule. Its
    # selections are transformers', with margins of their own.
    exact_run = watch.run(model, x, [n], exact=True)
    exact_logits, exact_seen = exact_run.logits[0], lane(exact_run)
    exact_state = state_of(model, exact_run.cache, n)
    assert same_choices(seen, exact_seen), (prompt, "exact")

    # An eos restarts the n-gram ids: the rows after it are the suffix's.
    eos = [t for t, token in enumerate(ids) if token == EOS]
    for t in eos:
        if t + 1 < n:
            suffix = lane(watch.run(model, x[:, t + 1 :], [n - t - 1]))
            for key, rows in seen.items():
                if key != "hidden" and key[1] == "ngram_ids":
                    assert torch.equal(rows[t + 1 :], suffix[key]), (prompt, "eos", t)

    layers, exact_layers, attention, rule = [], [], 0, 0
    for i, kind in enumerate(c.layer_types):
        k = c.num_experts_per_tok
        margins, logit_margins = router_margins(seen[i, "router_logits"], k)
        margin = float(margins.min())
        assert margin >= MARGIN, (prompt, i, "router", margin)
        exact_margin = float(router_margins(exact_seen[i, "router_logits"], k)[0].min())
        assert exact_margin >= MARGIN, (prompt, i, "exact router", exact_margin)
        entry = {"kind": "linear_attention" if kind == "linear_attention" else "full_attention"}
        for label in ("stream", "mixer_input", "mixer_inject", "mixer_output",
                      "experts_input", "experts_inject", "experts_output"):
            entry[label] = fx.floats(tag(label), seen[i, label][at])
        entry["experts"] = fx.ints(tag("experts"), seen[i, "experts"])
        entry["expert_weights"] = fx.floats(tag("expert_weights"), seen[i, "expert_weights"][at])
        entry["router_margins"] = fx.floats(tag("router_margins"), margins)
        entry["router_logit_margins"] = fx.floats(tag("router_logit_margins"), logit_margins)
        entry["router_margin"] = margin
        exact_entry = {
            "stream_max_abs_diff": max_abs(seen[i, "stream"], exact_seen[i, "stream"]),
            "mixer_output_max_abs_diff": max_abs(seen[i, "mixer_output"], exact_seen[i, "mixer_output"]),
        }
        if exact_values:
            for label in ("stream", "mixer_output"):
                exact_entry[label] = fx.floats(tag("exact." + label), exact_seen[i, label][at])
        if kind == "linear_attention":
            entry["state"] = fx.floats(tag("state"), state[i, "state"])
            entry["conv_state"] = fx.floats(tag("conv_state"), state[i, "conv_state"])
            out, last, exact_out, exact_last = run.rules[rule]
            rule += 1
            assert torch.equal(last[0], state[i, "state"])
            entry["rule_gap"] = head_gap(out[0], exact_out[0], (0, 2))
            entry["rule_state_gap"] = head_gap(last[0], exact_last[0], (1, 2))
            exact_entry["state_max_abs_diff"] = max_abs(state[i, "state"], exact_state[i, "state"])
            if exact_values:
                exact_entry["state"] = fx.floats(tag("exact.state"), exact_state[i, "state"])
            if i + 1 in c.ple_layer_ids:
                entry["ngram_ids"] = fx.ints(tag("ngram_ids"), seen[i, "ngram_ids"])
                entry["ple_output"] = fx.floats(tag("ple_output"), seen[i, "ple_output"][at])
                entry["ple_conv_state"] = fx.floats(tag("ple_conv_state"), state[i, "ple_conv_state"])
                entry["ple_ids"] = fx.ints(tag("ple_ids"), state[i, "ple_ids"])
        else:
            per_query, margin = selection(c, run.scores[attention], n)
            _, exact_margin = selection(c, exact_run.scores[attention], n)
            attention += 1
            assert margin is None or min(margin, exact_margin) >= MARGIN, (prompt, i, "indexer", margin, exact_margin)
            fx.note(tag("selected"), seen[i, "selected"])
            entry["selected"] = selected_sets(seen[i, "selected"])
            entry["scores"] = fx.ragged(tag("scores"), [per_query[p] for p in positions])
            entry["selection_margin"] = margin
            for label in ("keys", "values"):
                entry[label] = fx.floats(tag(label), state[i, label][at])
            entry["group_keys"] = fx.floats(tag("group_keys"), state[i, "group_keys"])
            entry["tail_keys"] = fx.floats(tag("tail_keys"), state[i, "tail_keys"])
        layers.append(entry)
        exact_layers.append(exact_entry)
    assert rule == len(run.rules) == len(exact_run.rules)

    rms = torch.stack([seen[i, "stream"].pow(2).mean(-1).sqrt() for i in range(len(layers))])
    decode = {}
    for split, (calls, start) in SPLITS[prompt].items():
        assert sum(calls) == n
        step = watch.run(model, x, calls)
        step_state = state_of(model, step.cache, n)
        by_kind = {}
        for (i, kind), v in state.items():
            by_kind[kind] = max(by_kind.get(kind, 0.0), max_abs(v, step_state[i, kind]))
        # The paths make the same discrete choices.
        assert same_choices(seen, lane(step)), (prompt, split)
        decode[split] = {
            "calls": calls,
            "max_abs_diff": max_abs(step.logits[0], logits),
            "exact_max_abs_diff": max_abs(step.logits[0], exact_logits),
            "state_max_abs_diff": by_kind,
        }
        if start is not None:
            decode[split]["from"] = start
            decode[split]["logits"] = fx.floats(tag(f"decode.{split}.logits"), step.logits[0, start:])

    exact = {
        "max_abs_diff": max_abs(logits, exact_logits),
        "hidden_max_abs_diff": max_abs(seen["hidden"], exact_seen["hidden"]),
        "layers": exact_layers,
    }
    if exact_values:
        exact["logits"] = fx.floats(tag("exact.logits"), exact_logits[at])
        exact["logits_argmax"] = exact_logits.argmax(-1).tolist()
        exact["hidden"] = fx.floats(tag("exact.hidden"), exact_seen["hidden"][at])
    with torch.no_grad():
        default_logits = default(input_ids=x, use_cache=False).logits[0]
    entry = {
        "ids": ids,
        "eos": eos,
        "positions": positions,
        "logits": fx.floats(tag("logits"), logits[at]),
        "logits_argmax": logits.argmax(-1).tolist(),
        "hidden": fx.floats(tag("hidden"), seen["hidden"][at]),
        "stream_rms": fx.floats(tag("stream_rms"), rms),
        "layers": layers,
        "decode": decode,
        "default_max_abs_diff": max_abs(default_logits, logits),
        "exact": exact,
    }
    return entry, types.SimpleNamespace(logits=logits, seen=seen, state=state)


def record_generate(fx, model, watch, prompt, ids):
    """The GENERATED tokens greedy decoding chooses after [prompt]: the prompt
    in one call, then each token chosen in a call of its own through the
    cache, as generate feeds them."""
    n, tokens = len(ids), []
    calls = lambda: [n] + [1] * len(tokens)
    for _ in range(GENERATED):
        run = watch.run(model, torch.tensor([ids + tokens]), calls())
        tokens.append(int(run.logits[0, -1].argmax()))
    x = torch.tensor([ids + tokens[:-1]])
    run = watch.run(model, x, calls()[:-1])
    logits = run.logits[0, n - 1 :]
    assert logits.argmax(-1).tolist() == tokens, prompt
    seen = {k: v[0] for k, v in run.seen.items()}
    # The tokens chosen route and select as in one call and as exact does,
    # each router clearing the margin.
    assert same_choices(seen, {k: v[0] for k, v in watch.run(model, x, [x.shape[1]]).seen.items()}), prompt
    exact = watch.run(model, x, calls()[:-1], exact=True)
    assert same_choices(seen, {k: v[0] for k, v in exact.seen.items()}), (prompt, "exact")
    for i in range(model.config.num_hidden_layers):
        margins, _ = router_margins(seen[i, "router_logits"], model.config.num_experts_per_tok)
        assert float(margins.min()) >= MARGIN, (prompt, "generate", i, float(margins.min()))
    top = logits.topk(2, dim=-1).values
    tag = lambda label: f"{prompt}/generate.{label}"
    return {
        "ids": tokens,
        "logits": fx.floats(tag("logits"), logits),
        "margins": fx.floats(tag("margins"), top[:, 0] - top[:, 1]),
        "exact_max_abs_diff": max_abs(logits, exact.logits[0, n - 1 :]),
    }


def record_batch(fx, model, watch, names, alone):
    """The prompts [names] as the lanes of one call, padded on the left, then
    one more token a lane, against each prompt [alone]."""
    c = model.config
    given = [prompts()[name] for name in names]
    width = max(len(ids) for ids, _ in given)
    pad = [width - len(ids) for ids, _ in given]
    # Each lane's greedy token after its prompt.
    following = [int(alone[name].logits[-1].argmax()) for name in names]
    ids = torch.tensor([[EOS] * p + lane + [token] for p, (lane, _), token in zip(pad, given, following)])
    mask = torch.tensor([[0] * p + [1] * (width + 1 - p) for p in pad])
    # generate's position ids: each lane's own, 0 under padding.
    position = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
    run = watch.run(model, ids[:, :width], [width], mask=mask, positions=position)
    step = watch.run(model, ids, [width, 1], mask=mask, positions=position)

    group, keep = c.indexer_compress_ratio, c.indexer_budget // c.indexer_compress_ratio
    assert any(pad) and len(set(pad)) > 1, pad
    assert c.indexer_budget >= width or any(p and (width - p) // group > keep for p in pad), names
    lanes, step_diffs = [], []
    for b, (name, (lane, positions), p) in enumerate(zip(names, given, pad)):
        n, tag = len(lane), lambda label: f"batch/{name}/{label}"
        seen = {k: v[b, p:] for k, v in run.seen.items()}
        assert same_choices(alone[name].seen, seen, pad=p), (names, name)
        state = state_of(model, run.cache, n, lane=b, pad=p)
        by_kind = {}
        for (i, kind), v in alone[name].state.items():
            by_kind[kind] = max(by_kind.get(kind, 0.0), max_abs(v, state[i, kind]))
        diff = max_abs(run.logits[b, p:], alone[name].logits)
        assert diff <= LANE, (names, name, diff)
        lanes.append({
            "logits": fx.floats(tag("logits"), run.logits[b, p:][torch.tensor(positions)]),
            "max_abs_diff": diff,
            "state_max_abs_diff": by_kind,
        })
        after = watch.run(model, torch.tensor([lane + [following[b]]]), [n, 1])
        step_diffs.append(max_abs(step.logits[b, -1], after.logits[0, -1]))
        assert step_diffs[-1] <= LANE, (names, name, "step", step_diffs[-1])
    return {
        "prompts": names,
        "pad": pad,
        "ids": fx.ints("batch/ids", ids[:, :width]),
        "attention_mask": fx.ints("batch/attention_mask", mask[:, :width]),
        "position_ids": fx.ints("batch/position_ids", position[:, :width]),
        "lanes": lanes,
        "step": {
            "ids": following,
            "logits": fx.floats("batch/step.logits", step.logits[:, -1]),
            "max_abs_diff": step_diffs,
        },
    }


def record_restart(model, watch, first, second, alone):
    """[second] through the cache that held [first], after its reset."""
    (before, _), (ids, _) = prompts()[first], prompts()[second]
    x, diffs = torch.tensor([ids]), []
    for calls in ([len(ids)], [1] * len(ids)):
        store = watch.run(model, torch.tensor([before]), [len(before)]).cache
        store.reset()
        again = watch.run(model, x, calls, store=store).logits[0]
        assert torch.equal(again, watch.run(model, x, calls).logits[0]), (first, second, calls)
        diffs.append(max_abs(again, alone[second].logits))
    return {"first": first, "second": second, "max_abs_diff": diffs[0], "all_steps_max_abs_diff": diffs[1]}


# What a layer's bfloat16 all_steps_max_abs_diff is the greatest over.
BFLOAT16_STEPS = ("mixer_input", "mixer_output", "experts_input", "experts_output", "stream")


def record_bfloat16(fx, model, watch, prompt, ids, positions, float32):
    """transformers at bfloat16 on the same prompt, and its distance from the
    float32 run. Its selections can differ from float32's: they are recorded,
    with their margins, and the tokens where they differ listed."""
    c = model.config
    n, x, at = len(ids), torch.tensor([ids]), torch.tensor(positions)
    tag = lambda label: f"bfloat16/{prompt}/{label}"
    run = watch.run(model, x, [n])
    logits, seen = run.logits[0], {k: v[0] for k, v in run.seen.items()}
    assert torch.equal(watch.run(model, x, [n]).logits[0], logits)
    state = state_of(model, run.cache, n)
    steps = watch.run(model, x, [1] * n)
    steps_seen = {k: v[0] for k, v in steps.seen.items()}
    # The paths make the same discrete choices.
    assert same_choices(seen, steps_seen), (prompt, "bfloat16 all_steps")
    layers, attention = [], 0
    for i in range(c.num_hidden_layers):
        experts, experts32 = (s[i, "experts"].sort(-1).values for s in (seen, float32.seen))
        differ = (experts != experts32).any(-1).nonzero().flatten().tolist()
        margins, _ = router_margins(seen[i, "router_logits"], c.num_experts_per_tok)
        layers.append({
            "stream": fx.floats(tag("stream"), seen[i, "stream"][at]),
            "experts": fx.ints(tag("experts"), seen[i, "experts"]),
            "router_margins": fx.floats(tag("router_margins"), margins),
            "router_margin": float(margins.min()),
            "experts_differ": len(differ),
            "experts_differ_at": differ,
            "stream_max_abs_diff": max_abs(seen[i, "stream"], float32.seen[i, "stream"]),
            "all_steps_max_abs_diff": max(max_abs(seen[i, label], steps_seen[i, label]) for label in BFLOAT16_STEPS),
        })
        if c.layer_types[i] != "linear_attention":
            per_query, margin = selection(c, run.scores[attention], n)
            attention += 1
            layers[-1]["selected"] = selected_sets(seen[i, "selected"])
            layers[-1]["scores"] = fx.ragged(tag("scores"), [per_query[p] for p in positions])
            layers[-1]["selection_margin"] = margin
            layers[-1]["mixer_input"] = fx.floats(tag("mixer_input"), seen[i, "mixer_input"])
            layers[-1]["mixer_output"] = fx.floats(tag("mixer_output"), seen[i, "mixer_output"][at])
            for label in ("group_keys", "tail_keys"):
                layers[-1][label] = fx.floats(tag(label), state[i, label])
    assert any(layer["experts_differ"] for layer in layers), prompt
    by_token = (logits.to(torch.float64) - float32.logits.to(torch.float64)).abs().amax(-1)
    return {
        "positions": positions,
        "logits": fx.floats(tag("logits"), logits[at]),
        "logits_argmax": logits.argmax(-1).tolist(),
        "hidden": fx.floats(tag("hidden"), seen["hidden"][at]),
        "layers": layers,
        # Against float32: the greatest difference of a logit, the median
        # over the tokens of each token's greatest, and of the head's input.
        "max_abs_diff": float(by_token.max()),
        "median_abs_diff": float(by_token.median()),
        "hidden_max_abs_diff": max_abs(seen["hidden"], float32.seen["hidden"]),
        # Its own logits one token a call against one call.
        "all_steps_max_abs_diff": max_abs(steps.logits[0], logits),
    }


# Which recorded differences are distances to transformers' own values, and
# which to the values of this script's recurrence.
AGAINST = {
    "transformers": [
        "prompts.*.decode.*.max_abs_diff",
        "prompts.*.decode.*.state_max_abs_diff",
        "prompts.*.default_max_abs_diff",
        "batch.lanes.*.max_abs_diff",
        "batch.lanes.*.state_max_abs_diff",
        "batch.step.max_abs_diff",
        "restart.max_abs_diff",
        "restart.all_steps_max_abs_diff",
        "bfloat16.*",
        "q8_0.prompts.*.max_abs_diff",
    ],
    "exact": [
        "q8_0.prompts.*.exact.*",
        "prompts.*.layers.*.rule_gap",
        "prompts.*.layers.*.rule_state_gap",
        "prompts.*.exact.*",
        "prompts.*.decode.*.exact_max_abs_diff",
        "prompts.*.generate.exact_max_abs_diff",
        "rule_gap",
    ],
}


def convert(directory, outtype, path):
    """Writes the GGUF file [path] of the checkpoint in [directory], of
    [outtype], as llama.cpp's convert_hf_to_gguf.py --no-mtp --outtype
    [outtype] does. The small checkpoints have no tokenizer: the file states
    none, with its vocabulary's size, as llama.cpp reads a file without one."""
    hparams = ModelBase.load_hparams(Path(directory), False)
    converter = get_model_class(get_model_architecture(hparams, ModelType.TEXT))

    class Untokenized(converter):
        model_arch = converter.model_arch
        no_mtp = True

        def set_vocab(self):
            self.gguf_writer.add_tokenizer_model("none")
            self.gguf_writer.add_vocab_size(self.hparams["vocab_size"])

    with torch.inference_mode():
        Untokenized(Path(directory), GGUF_TYPES[outtype], Path(path), hparams=hparams).write()


def gguf_values(path):
    """The arrays of the GGUF file [path] by name, decoded to float32 as
    gguf-py decodes a block format."""
    reader = gguf.GGUFReader(path)
    return {t.name: gguf.quants.dequantize(t.data, t.tensor_type).astype(numpy.float32).reshape(-1)
            for t in reader.tensors}


def stored_as(tensors, outtype):
    """[tensors] as a GGUF file of [outtype] holds their values: the
    converter keeps at float32 a tensor of one axis, the router, the shared
    expert's gate and Gated DeltaNet's convolution, writes [outtype] where a
    row is a whole number of its blocks, and float16 elsewhere
    (prepare_tensors, _tensor_requires_f32). The converter moves values
    between rows and joins tensors by rows, which keeps a row's blocks; the
    caller checks the result against the file."""
    qtype = gguf.GGMLQuantizationType[outtype.upper()]
    block = gguf.GGML_QUANT_SIZES[qtype][0]
    kept = (".mlp.gate.weight", ".mlp.shared_expert_gate.weight", ".linear_attn.conv1d.weight")
    stored = {}
    for name, t in tensors.items():
        if not t.is_floating_point() or t.dim() <= 1 or name.endswith(kept):
            stored[name] = t
            continue
        q = qtype if t.shape[-1] % block == 0 else gguf.GGMLQuantizationType.F16
        values = gguf.quants.dequantize(gguf.quants.quantize(t.to(torch.float32).numpy(), q), q)
        stored[name] = torch.from_numpy(values.astype(numpy.float32)).reshape(t.shape).to(t.dtype)
    return stored


def record_stored(out, name, outtype, tensors):
    """The checkpoint [name] with its weights as its GGUF file of [outtype]
    holds them (stored_as), written under <out>/stored/, after checking
    that its float32 GGUF file holds every array of the [outtype] file,
    decoded, bit for bit."""
    directory = os.path.join(out, "stored", name)
    os.makedirs(directory)
    shutil.copyfile(os.path.join(out, "checkpoints", name, "config.json"), os.path.join(directory, "config.json"))
    stored = stored_as(tensors, outtype)
    save_file(stored, os.path.join(directory, "model.safetensors"), metadata={"format": "pt"})
    convert(directory, "f32", os.path.join(directory, "model-f32.gguf"))
    want = gguf_values(os.path.join(out, "checkpoints", name, f"model-{outtype}.gguf"))
    got = gguf_values(os.path.join(directory, "model-f32.gguf"))
    assert want.keys() == got.keys(), want.keys() ^ got.keys()
    for k, v in want.items():
        assert numpy.array_equal(v.view(numpy.uint32), got[k].view(numpy.uint32)), (name, outtype, k)
    return directory, stored


def record_quantized(fx, model, watch, prompt, ids, positions, float32):
    """transformers on the weights a quantized GGUF file holds, at float32:
    the prompt in one call, its logits against the float weights', and
    the same call with the exact recurrence, which makes its choices."""
    c = model.config
    n, x, at = len(ids), torch.tensor([ids]), torch.tensor(positions)
    tag = lambda label: f"{prompt}/quantized/{label}"
    lane = lambda run: {k: v[0] for k, v in run.seen.items()}
    run = watch.run(model, x, [n])
    exact_run = watch.run(model, x, [n], exact=True)
    seen, exact_seen = lane(run), lane(exact_run)
    assert same_choices(seen, exact_seen), (prompt, "quantized exact")
    attention = 0
    for i, kind in enumerate(c.layer_types):
        for s in (seen, exact_seen):
            margin = float(router_margins(s[i, "router_logits"], c.num_experts_per_tok)[0].min())
            assert margin >= MARGIN, (prompt, i, "quantized router", margin)
        if kind != "linear_attention":
            margins = [selection(c, r.scores[attention], n)[1] for r in (run, exact_run)]
            attention += 1
            assert all(m is None or m >= MARGIN for m in margins), (prompt, i, "quantized indexer", margins)
    logits, exact_logits = run.logits[0], exact_run.logits[0]
    return {
        "logits": fx.floats(tag("logits"), logits[at]),
        "logits_argmax": logits.argmax(-1).tolist(),
        "max_abs_diff": max_abs(logits, float32.logits),
        "exact": {
            "logits": fx.floats(tag("exact.logits"), exact_logits[at]),
            "logits_argmax": exact_logits.argmax(-1).tolist(),
            "max_abs_diff": max_abs(logits, exact_logits),
        },
    }


def record(out, name, spec):
    """Writes the checkpoint [name] and its fixture under [out]; returns their
    paths relative to it."""
    directory, tensors = checkpoint(out, name, spec)
    made = [f"checkpoints/{name}/config.json", f"checkpoints/{name}/model.safetensors"]
    for outtype in spec.get("gguf", []):
        convert(directory, outtype, os.path.join(directory, f"model-{outtype}.gguf"))
        made.append(f"checkpoints/{name}/model-{outtype}.gguf")
    model = load(directory, torch.float32, tensors, attn_implementation="eager", experts_implementation="eager")
    assert model.config._attn_implementation == "eager"
    assert model.config._experts_implementation == "eager"
    default = load(directory, torch.float32)
    watch, fx = Watch(model), Fixture(name)
    fixture = {
        "checkpoint": name,
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "safetensors": safetensors.__version__,
        },
        "dtype": "float32",
        "implementations": {
            "attention": model.config._attn_implementation,
            "experts": model.config._experts_implementation,
            "default_attention": default.config._attn_implementation,
            "default_experts": default.config._experts_implementation,
        },
        "margin": MARGIN,
        "against": AGAINST,
        "prompts": {},
    }
    if "gguf" in spec:
        fixture["versions"]["llama.cpp"] = LLAMA_CPP
    published, alone = spec.get("decays") is not None, {}
    for prompt in spec["prompts"]:
        ids, positions = prompts()[prompt]
        fixture["prompts"][prompt], alone[prompt] = record_prompt(
            fx, model, watch, prompt, ids, positions, default, exact_values=published
        )
        if prompt in spec.get("generate", []):
            fixture["prompts"][prompt]["generate"] = record_generate(fx, model, watch, prompt, ids)
    fixture["rule_gap"] = max(
        gap for p in fixture["prompts"].values() for layer in p["layers"] for gap in layer.get("rule_gap", [])
    )
    assert fixture["rule_gap"] >= RULE_GAP if published else fixture["rule_gap"] <= RULE_GAP / 10, fixture["rule_gap"]
    if "batch" in spec:
        fixture["batch"] = record_batch(fx, model, watch, spec["batch"], alone)
    if "restart" in spec:
        fixture["restart"] = record_restart(model, watch, *spec["restart"], alone)
    if "bfloat16" in spec:
        half = load(directory, torch.bfloat16, attn_implementation="float32", experts_implementation="eager")
        assert half.config._attn_implementation == "float32"
        half_watch = Watch(half)
        fixture["implementations"]["bfloat16_attention"] = half.config._attn_implementation
        fixture["bfloat16"] = {
            prompt: record_bfloat16(fx, half, half_watch, prompt, *prompts()[prompt], alone[prompt])
            for prompt in spec["bfloat16"]
        }
    for outtype, recorded in spec.get("gguf", {}).items():
        if not recorded:
            continue
        stored_directory, stored = record_stored(out, name, outtype, tensors)
        quantized = load(stored_directory, torch.float32, stored, attn_implementation="eager",
                         experts_implementation="eager")
        quantized_watch = Watch(quantized)
        fixture[outtype] = {"prompts": {
            prompt: record_quantized(fx, quantized, quantized_watch, prompt, *prompts()[prompt], alone[prompt])
            for prompt in recorded
        }}
    tensors, metadata = {}, {}
    entries(fixture, "", tensors, metadata)
    save_fixture(tensors, metadata, os.path.join(out, "fixtures", name + ".safetensors"))
    summary(fx, fixture)
    return made + [f"fixtures/{name}.safetensors"]


def save_fixture(tensors, metadata, path):
    """A SafeTensors file of [tensors] and [metadata] whose bytes depend on them
    alone: safetensors writes metadata in the order of a hash map, so the
    header is written again with the metadata sorted by key."""
    data = safetensors.torch.save(tensors, metadata=metadata)
    length = int.from_bytes(data[:8], "little")
    header = json.loads(data[8 : 8 + length])
    header["__metadata__"] = dict(sorted(header["__metadata__"].items()))
    text = json.dumps(header, separators=(",", ":")).encode()
    # The format pads the header with spaces to a multiple of 8 bytes.
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as f:
        f.write(len(text).to_bytes(8, "little") + text + data[8 + length :])


def entries(value, name, tensors, metadata):
    """The fixture's [value] at [name] as SafeTensors entries and metadata, as
    the module's documentation lays them out."""
    at = lambda key: f"{name}.{key}" if name else str(key)
    if value is None:
        return
    if isinstance(value, str):
        metadata[name] = value
    elif isinstance(value, bool):
        raise TypeError(name)
    elif isinstance(value, int):
        tensors[name] = torch.tensor(value, dtype=torch.int64)
    elif isinstance(value, float):
        tensors[name] = torch.tensor(value, dtype=torch.float64)
    elif torch.is_tensor(value):
        tensors[name] = value.contiguous()
    elif isinstance(value, dict):
        for key, v in value.items():
            entries(v, at(key), tensors, metadata)
    elif all(isinstance(v, str) for v in value) and value:
        metadata[name] = ",".join(value)
    elif all(isinstance(v, int) and not isinstance(v, bool) for v in value):
        tensors[name] = torch.tensor(value, dtype=torch.int64)
    elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        tensors[name] = torch.tensor(value, dtype=torch.float64)
    else:
        for i, v in enumerate(value):
            entries(torch.tensor(v, dtype=torch.int64) if isinstance(v, list) else v, at(i), tensors, metadata)


def summary(fx, fixture):
    print(f"\n{fx.name}: tensors recorded (dtype, shape in the first layer that has one, least and greatest magnitude)")
    for label, (dtype, shape, low, high) in fx.ranges.items():
        print(f"  {label:34} {dtype.replace('torch.', ''):9} {str(shape):14} {low:.3g} .. {high:.3g}")
    print(f"  transformers' rule against the recurrence, of a head's rms: {fixture['rule_gap']:.3g}")
    for prompt, p in fixture["prompts"].items():
        router = min(layer["router_margin"] for layer in p["layers"])
        chosen = [layer["selection_margin"] for layer in p["layers"] if layer.get("selection_margin") is not None]
        print(f"  {prompt}: least router margin {router:.3g}, least selection margin "
              f"{min(chosen) if chosen else None}, default implementations {p['default_max_abs_diff']:.3g}")
        gaps = [max(layer["rule_gap"]) for layer in p["layers"] if "rule_gap" in layer]
        states = [max(layer["rule_state_gap"]) for layer in p["layers"] if "rule_gap" in layer]
        print(f"    rule against the recurrence, by layer: outputs {[float(f'{g:.3g}') for g in gaps]}, "
              f"state {[float(f'{g:.3g}') for g in states]}")
        streams = [float(f"{layer['stream_max_abs_diff']:.3g}") for layer in p["exact"]["layers"]]
        print(f"    against exact: logits {p['exact']['max_abs_diff']:.3g}, hidden "
              f"{p['exact']['hidden_max_abs_diff']:.3g}, stream by layer {streams}")
        for split, d in p["decode"].items():
            states = ", ".join(f"{k} {v:.3g}" for k, v in d["state_max_abs_diff"].items())
            print(f"    {split}: logits {d['max_abs_diff']:.3g}, against exact {d['exact_max_abs_diff']:.3g}; {states}")
        if "generate" in p:
            g = p["generate"]
            print(f"    generate: {g['ids']}, least margin {float(g['margins'].min()):.3g}, against exact "
                  f"{g['exact_max_abs_diff']:.3g}")
    if "batch" in fixture:
        b = fixture["batch"]
        print(f"  batch {b['prompts']}, padding {b['pad']}: lanes against alone "
              f"{[float(f'{lane['max_abs_diff']:.3g}') for lane in b['lanes']]}, states "
              f"{[float(f'{max(lane['state_max_abs_diff'].values()):.3g}') for lane in b['lanes']]}, the step "
              f"{[float(f'{d:.3g}') for d in b['step']['max_abs_diff']]}")
    if "restart" in fixture:
        r = fixture["restart"]
        print(f"  restart {r['first']} then {r['second']}: one call {r['max_abs_diff']:.3g}, one token a call "
              f"{r['all_steps_max_abs_diff']:.3g}")
    for outtype in (t for t in GGUF_TYPES if t in fixture):
        for prompt, p in fixture[outtype]["prompts"].items():
            print(f"  {outtype} {prompt}: logits against float32 {p['max_abs_diff']:.3g}, against exact "
                  f"{p['exact']['max_abs_diff']:.3g}")
    for prompt, p in fixture.get("bfloat16", {}).items():
        print(f"  bfloat16 {prompt}: logits against float32 {p['max_abs_diff']:.3g} (median over tokens "
              f"{p['median_abs_diff']:.3g}), hidden {p['hidden_max_abs_diff']:.3g}, its own steps "
              f"{p['all_steps_max_abs_diff']:.3g}, least router margin "
              f"{min(layer['router_margin'] for layer in p['layers']):.3g}, tokens with other experts "
              f"{[layer['experts_differ_at'] for layer in p['layers']]}, stream "
              f"{[float(format(layer['stream_max_abs_diff'], '.3g')) for layer in p['layers']]}")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def moved(before, after):
    """The entries and metadata at which two fixtures differ, as (name, a, b),
    a tensor's values summarised by its shape and greatest difference."""
    def read(path):
        with safetensors.safe_open(path, "pt") as f:
            return {k: f.get_tensor(k) for k in f.keys()}, f.metadata() or {}
    (a, meta_a), (b, meta_b) = read(before), read(after)
    leaves = [(k, meta_a.get(k), meta_b.get(k)) for k in sorted(meta_a.keys() | meta_b.keys())
              if meta_a.get(k) != meta_b.get(k)]
    for k in sorted(a.keys() | b.keys()):
        x, y = a.get(k), b.get(k)
        if x is None or y is None or x.dtype != y.dtype or x.shape != y.shape:
            describe = lambda t: None if t is None else f"{str(t.dtype).replace('torch.', '')} {list(t.shape)}"
            leaves.append((k, describe(x), describe(y)))
        elif not torch.equal(x, y):
            leaves.append((k, "...", f"max abs diff {max_abs(x, y):.3g}"))
    return leaves


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="write nothing; fail if a file would change")
    args = parser.parse_args()
    # One thread and no GPU: the same sums in the same order on every run.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert not torch.cuda.is_available()
    test = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with tempfile.TemporaryDirectory() as out:
        os.makedirs(os.path.join(out, "fixtures"))
        made = [path for name, spec in MODELS.items() for path in record(out, name, spec)]
        held = [
            os.path.relpath(os.path.join(directory, file), test)
            for top in ("checkpoints", "fixtures")
            for directory, _, files in os.walk(os.path.join(test, top))
            for file in files
        ]
        removed = sorted(set(held) - set(made))
        changed = [
            path for path in made
            if path not in held or not filecmp.cmp(os.path.join(out, path), os.path.join(test, path), shallow=False)
        ]
        print()
        total = 0
        for path in made:
            total += os.path.getsize(os.path.join(out, path))
            print(sha256(os.path.join(out, path)), f"{os.path.getsize(os.path.join(out, path)):8}", path)
        print(f"{total} bytes in {len(made)} files")
        if args.check:
            for path in changed:
                print(f"would rewrite {path}")
                if path.startswith("fixtures/") and path in held:
                    leaves = moved(os.path.join(test, path), os.path.join(out, path))
                    for leaf, a, b in leaves[:8]:
                        print(f"  {leaf}: {a} -> {b}")
                    print(f"  {len(leaves)} values moved")
            for path in removed:
                print(f"would remove {path}")
            if changed or removed:
                sys.exit(1)
            print(f"{len(made)} files match transformers {transformers.__version__}")
            return
        for path in changed:
            os.makedirs(os.path.dirname(os.path.join(test, path)), exist_ok=True)
            shutil.copyfile(os.path.join(out, path), os.path.join(test, path))
            print(f"wrote {path}")
        for path in removed:
            os.remove(os.path.join(test, path))
            if not os.listdir(os.path.dirname(os.path.join(test, path))):
                os.rmdir(os.path.dirname(os.path.join(test, path)))
            print(f"removed {path}")
        if not changed and not removed:
            print(f"no file changed ({len(made)} generated)")


if __name__ == "__main__":
    main()
