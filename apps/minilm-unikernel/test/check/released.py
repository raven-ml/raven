# /// script
# requires-python = "==3.13.*"
# dependencies = [
#   "sentence-transformers==6.3.0",
#   "transformers==5.26.0",
#   "tokenizers==0.23.3",
#   "torch==2.15.0",
#   "numpy==2.5.5",
# ]
#
# [tool.uv]
# sources = { torch = { index = "pytorch-cpu" } }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""The command against sentence-transformers on the released weights of
all-MiniLM-L6-v2, at the commit the command fetches. It needs those weights,
90 MB from the Hugging Face Hub, which a test run does not hold, so it lives
outside runtest.

    dune build apps/minilm-unikernel/bin/main.exe
    uv run apps/minilm-unikernel/test/check/released.py \\
      _build/default/apps/minilm-unikernel/bin/main.exe

Embeds fixed texts, one of them past the token limit of 256, with the command
and with sentence-transformers at float32 and float64, and passes when the
command's largest distance to the float64 embeddings is at most 16 times
sentence-transformers' own float32 distance, as test_model's rule states.
Prints both distances.
"""
import subprocess, sys

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

REPO = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
C = 16

torch.set_num_threads(1)
command = sys.argv[1]
texts = [
    "A man is eating food.",
    "Someone is playing a guitar on stage, LOUDLY!",
    "",
    "Café au lait, s'il vous plaît.",
    "the [MASK] sat on the mat.",
    " ".join(["word"] * 400),
]

out = subprocess.run([command, "embed", *texts], check=True, capture_output=True, text=True)
ours = np.array([[float(x) for x in line.split()] for line in out.stdout.splitlines()])


def embeddings(dtype):
    st = SentenceTransformer(REPO, revision=REVISION, device="cpu")
    assert st.max_seq_length == 256, st.max_seq_length
    st.to(dtype)
    return st.encode(texts, batch_size=len(texts), convert_to_numpy=True).astype(np.float64)


e32 = embeddings(torch.float32)
e64 = embeddings(torch.float64)
ref = np.abs(e32 - e64).max()
got = np.abs(ours - e64).max()
print(f"sentence-transformers float32 to float64: {ref:.3e}")
print(f"minilm-unikernel to float64:              {got:.3e} (bound {C * ref:.3e})")
sys.exit(0 if got <= C * ref else 1)
