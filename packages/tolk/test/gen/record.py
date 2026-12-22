"""Check the record of tinygrad: `DIVERGENCES.md` and `test/REGRESSIONS.md`.

    uv run packages/tolk/test/gen/record.py entries [OLD]
    uv run packages/tolk/test/gen/record.py tests [OLD]

OLD is the commit that a pin moves from; the one it moves to is TINYGRAD, which
`generate.py` pins. Both are read from the tinygrad checkout, which stays as it
is.

`entries` reads the names that DIVERGENCES.md puts in backquotes, and fails if
one is wrong:
- in a `tinygrad:` field, a path `file.py` that tinygrad has not, or a name
  that is in none of the files its field cites;
- in a `tolk:` field, a `Module.value` that raven's libraries have not, or a
  `snake_case` name that no module its field cites defines;
- anywhere, in the first line of a `.tolk` and in REGRESSIONS.md, an entry that
  isn't there.
A name counts wherever a file's code holds it, so the check finds a name that
went, and not one that means something else now. A name in no backquotes is
prose. With OLD, it also lists the entries to read again after the pin moves
from OLD: those that cite a definition whose source changed, moved or went.

`tests` reads the tests that REGRESSIONS.md names, and fails if tinygrad has not
one of them. With OLD, it also lists the tests added, changed and removed since,
less those it says have no counterpart in tolk.
"""

import argparse
import ast
import functools
import io
from pathlib import Path
import re
import subprocess
import sys
import tarfile

from generate import TINYGRAD, default_tinygrad

TEST = Path(__file__).resolve().parent.parent
TOLK = TEST.parent
PACKAGES = TOLK.parent


# tinygrad

class Tree:
    """The Python files of tinygrad at a commit, by path from its root."""

    def __init__(self, checkout, commit):
        archive = subprocess.run(["git", "-C", str(checkout), "archive", commit, "tinygrad", "test", "extra"],
                                 check=True, capture_output=True).stdout
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            self.files = {member.name: tar.extractfile(member).read().decode()
                          for member in tar if member.isfile() and member.name.endswith(".py")}

    @functools.cache
    def words(self, path):
        return set(re.findall(r"\w+", self.files[path]))

    @functools.cache
    def definitions(self, path):
        """The source of each function, class, method and assigned name of a
        file, by its dotted name."""
        text, found = self.files[path], {}
        lines = text.splitlines()

        def visit(node, prefix):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.ClassDef)):
                    names = [child.name]
                elif isinstance(child, (ast.Assign, ast.AnnAssign)):
                    targets = child.targets if isinstance(child, ast.Assign) else [child.target]
                    names = [name.id for target in targets for name in ast.walk(target) if isinstance(name, ast.Name)]
                else:
                    visit(child, prefix)
                    continue
                for name in names:
                    found.setdefault(prefix + name, "\n".join(lines[child.lineno - 1:child.end_lineno]))
                if isinstance(child, (ast.FunctionDef, ast.ClassDef)):
                    visit(child, prefix + child.name + ".")

        visit(ast.parse(text), "")
        return found

    def resolve(self, cited):
        """The path of a file that an entry cites from tinygrad's package, root or tests."""
        return next((path for path in (f"tinygrad/{cited}", cited, f"test/{cited}") if path in self.files), None)

    def definition(self, path, name):
        found = self.definitions(path)
        if name in found:
            return found[name]
        inner = [source for dotted, source in found.items() if dotted.endswith("." + name)]
        return inner[0] if len(inner) == 1 else None


# DIVERGENCES.md

def entries():
    """Each entry's number and text."""
    text = (TOLK / "DIVERGENCES.md").read_text(encoding="utf-8")
    head, *found = re.split(r"(?m)^## (?=D\d+\. )", text)
    return head, {entry.split(".", 1)[0]: entry for entry in found}


def fields(entry, name):
    """The text of each `name:` field of an entry, one a part."""
    return re.findall(rf"(?ms)^- \*\*{name}:\*\*(.*?)(?=^- \*\*|^#|\Z)", entry)


def quoted(text):
    """What a text has between backquotes, one or two of them."""
    return [" ".join(code.split()) for _, code in re.findall(r"(?s)(?<!`)(``?)(?!`)(.+?)(?<!`)\1(?!`)", text)]


def cited(field):
    """The files that a `tinygrad:` field cites, and its names."""
    codes = quoted(field)
    paths = [code for code in codes if re.fullmatch(r"[\w/]+\.py", code)]
    names = [code for code in codes if re.fullmatch(r"[A-Za-z_]\w*(\.\w+)*", code) and code not in paths]
    return paths, names


# raven's libraries

# What defines a value, a type, a module, a constructor or a field.
DEFINED = re.compile(r"""
    \b(?:let|and|val|external|type|exception|module)\s+(?:rec\s+|type\s+)?
      (?:\([^()]*\)\s*|[+-]?'\w+\s+)*([\w']+)
    | [|=\[]\s*`?([A-Z]\w*)\b
    | [{;]\s*(?:mutable\s+)?([a-z_][\w']*)\s*:""", re.VERBOSE)


@functools.cache
def modules():
    """The names each module of raven's libraries defines, private ones and
    local ones included, by the module's name. Modules of one name, and a
    module inside a file, add up."""
    found = {}
    for path in sorted(path for root in ("*/lib", "tolk/engine") for path in PACKAGES.glob(f"{root}/**/*.ml*")):
        code = re.sub(r"(?s)\(\*.*?\*\)", " ", path.read_text(encoding="utf-8"))
        defined = {name for names in DEFINED.findall(code) for name in names if name}
        for name in {path.stem.capitalize(), *re.findall(r"\bmodule (?:rec |type )?([A-Z]\w*)", code)}:
            found.setdefault(name, set()).update(defined)
    return found


def absent_from_raven(name):
    *path, value = name.split(".")
    return not all(module in modules() for module in path) or value not in modules()[path[-1]]


# Commands

def wrong_names(tree, number, entry):
    everywhere = set().union(*(tree.words(path) for path in tree.files))
    for field in fields(entry, "tinygrad"):
        paths, names = cited(field)
        found = [tree.resolve(path) for path in paths]
        for path, there in zip(paths, found):
            if not there:
                yield f"{number}: tinygrad has no {path}"
        words = set().union(*(tree.words(path) for path in found if path))
        for name in names:
            # An operation is named by its type, wherever it is used.
            missing = [part for part in name.split(".") if part not in (everywhere if name.startswith("Ops.") else words)]
            if missing:
                where = [path for path in tree.files if path.startswith("tinygrad/") and missing[0] in tree.words(path)]
                yield f"{number}: {name} is not in {', '.join(paths) or 'any file cited'}" + (
                    f", but in {', '.join(where[:3])}" if where else "")
    for field in fields(entry, "tolk"):
        for name in quoted(field):
            if re.fullmatch(r"([A-Z]\w*\.)+[A-Za-z_][\w']*", name) and absent_from_raven(name):
                yield f"{number}: raven has no {name}"
        there = set().union(*(modules().get(name, ()) for name in re.findall(r"\b[A-Z]\w*", field)))
        for name in quoted(field):
            if re.fullmatch(r"[a-z]+(_\w+)+", name) and name not in there:
                yield f"{number}: no module cited defines {name}"


def wrong_numbers(head, found):
    for number, entry in found.items():
        for other in sorted(set(re.findall(r"\bD\d+\b", entry)) - found.keys()):
            yield f"{number}: {other} is no entry"
    listed = (TEST / "REGRESSIONS.md").read_text(encoding="utf-8")
    for number in sorted(set(re.findall(r"\bD\d+\b", listed)) - found.keys()):
        yield f"test/REGRESSIONS.md: {number} is no entry"
    for path in sorted(TEST.rglob("*.tolk")):
        if path.parent == TEST / "support":
            continue
        with path.open(encoding="utf-8") as lines:
            for number in sorted(set(re.findall(r"\bD\d+\b", next(lines, ""))) - found.keys()):
                yield f"{path.relative_to(TOLK)}: {number} is no entry"


def moves(old, new, entry):
    """What became of the definitions of `old` that an entry cites."""
    for field in fields(entry, "tinygrad"):
        paths, names = cited(field)
        for path in dict.fromkeys(paths):
            there = old.resolve(path)
            for name in dict.fromkeys(names) if there else ():
                before = old.definition(there, name)
                if before is None:
                    continue
                after = new.definition(there, name) if there in new.files else None
                if after == before:
                    continue
                if after is not None:
                    yield f"{path} {name} changed"
                    continue
                now = [other for other in new.files if name.split(".")[-1] in new.words(other)
                       and new.definition(other, name) == before]
                yield f"{path} {name} " + (f"moved to {now[0].removeprefix('tinygrad/')}" if now else "went")


def check_entries(checkout, old):
    tree = Tree(checkout, TINYGRAD)
    head, found = entries()
    wrong = [line for number, entry in found.items() for line in wrong_names(tree, number, entry)]
    wrong += wrong_numbers(head, found)
    if old:
        before = Tree(checkout, old)
        for number, entry in found.items():
            for line in dict.fromkeys(moves(before, tree, entry)):
                print(f"{number}: {line}")
    if wrong:
        sys.exit("\n".join(wrong))


# REGRESSIONS.md

def named_tests(text):
    """The files, classes and tests that a text names, each as (file, class or
    None, test or None)."""
    file = group = None
    for code in quoted(text):
        match = re.fullmatch(r"(?:([\w/]+\.py)(?:::|$))?(?:(\w+)(?:::|$))??(test_\w+)?", code)
        if not match or not (match[1] or match[3] or (match[2] or "").startswith("Test")):
            continue
        if match[1]:
            file, group = match[1], None
        group = match[2] or group
        yield file, group, match[3]


def tests(tree):
    """The source of each test of a tree, by (file, class or None, test)."""
    found = {}
    for path in tree.files:
        if path.startswith("test/") and Path(path).name.startswith(("test_", "external_")):
            for name, source in tree.definitions(path).items():
                group, _, test = name.rpartition(".")
                if test.startswith("test_") and "." not in group:
                    found[path.removeprefix("test/"), group or None, test] = source
    return found


def names(named, key):
    """Whether what a row names, a file, a class or a test, holds the test `key`."""
    return all(part is None or part == other for part, other in zip(named, key))


def check_tests(checkout, old):
    text = (TEST / "REGRESSIONS.md").read_text(encoding="utf-8")
    left_out, in_part = text.split("\n## In part\n")
    after = tests(tree := Tree(checkout, TINYGRAD))
    # A file may hold no `test_` function, as a fuzzer does.
    wrong = ["::".join(filter(None, named)) for named in [*named_tests(left_out), *named_tests(in_part)]
             if not (any(names(named, key) for key in after)
                     or named[1:] == (None, None) and f"test/{named[0]}" in tree.files)]
    if old:
        before = tests(Tree(checkout, old))
        rows = set(named_tests(left_out))
        for key in sorted(before.keys() | after.keys(), key=lambda key: [part or "" for part in key]):
            if before.get(key) == after.get(key) or any(names(named, key) for named in rows):
                continue
            change = "added" if key not in before else "removed" if key not in after else "changed"
            print(f"{change} {'::'.join(filter(None, key))}")
    if wrong:
        sys.exit("\n".join(f"tinygrad has no {name}" for name in wrong))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tinygrad", type=Path, default=None, help="the tinygrad checkout")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, check in ("entries", check_entries), ("tests", check_tests):
        command = commands.add_parser(name)
        command.add_argument("old", nargs="?", metavar="OLD")
        command.set_defaults(check=check)
    args = parser.parse_args()
    args.check(args.tinygrad or default_tinygrad(), args.old)


if __name__ == "__main__":
    main()
