"""Goldens of tinygrad/runtime/autogen/amd/rdna4: what AMD's manual says of
RDNA4's instructions.
"""

import re

from golden import text
from tinygrad.runtime.autogen.amd.rdna4.str_pcode import PCODE


@text
def writes_scc():
    """The instructions whose pseudocode assigns SCC, a mnemonic a line."""
    return "\n".join(sorted(op.name.lower() for op, code in PCODE.items() if re.search(r"\bSCC\s*=(?!=)", code)))
