"""Voice audit of the manuscript source: semicolons and dashes in prose, after stripping comments, math and commands.

    python paper/scripts/voice_audit.py        # prints each hit with file and line, exits 1 on any hit

The script tests itself first on lines known to violate each rule, so a pattern that silently matches nothing is
caught. Hyphenated compound modifiers are correct English and are not counted.
"""
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
FILES = [PAPER / "main.tex"] + sorted((PAPER / "sections").glob("*.tex"))


def strip(line):
    line = re.sub(r"(?<!\\)%.*", "", line)                     # comments
    line = re.sub(r"\$[^$]*\$", " ", line)                      # inline math
    line = re.sub(r"\\(?:ref|label|cite[pt]?|includegraphics|input|eqref|url|href)\{[^}]*\}", " ", line)
    line = re.sub(r"\\[A-Za-z]+\*?", " ", line)                 # control words
    return line


RULES = {
    "semicolon": re.compile(r";"),
    "double dash": re.compile(r"--"),
    "unicode dash": re.compile("[\u2013\u2014]"),
    "spaced hyphen": re.compile(r"\s-\s"),
}


def hits(text):
    return [name for name, pat in RULES.items() if pat.search(strip(text))]


def self_test():
    cases = {"semicolon": "A result; another result.", "double dash": "A result -- another.",
             "unicode dash": "A result \u2014 another.", "spaced hyphen": "A result - another."}
    for name, line in cases.items():
        assert name in hits(line), f"rule {name} matched nothing on its test line"
    assert not hits(r"A well-known result with $a; b$ and \cite{x--y} % c; d"), "false positive"


def main():
    self_test()
    total = 0
    math_block = False
    for f in FILES:
        text = re.sub(r"(?<!\\)%.*", "", f.read_text(encoding="utf-8"))
        # inline math may span lines: blank it out, keeping the line count
        text = re.sub(r"\$[^$]*\$", lambda m: "\n" * m.group(0).count("\n"), text)
        for i, line in enumerate(text.splitlines(), 1):
            if re.search(r"\\begin\{(equation|align|tikzpicture|tabular|verbatim)", line):
                math_block = True
            if not math_block:
                for name in hits(line):
                    total += 1
                    print(f"{f.relative_to(PAPER)}:{i}: {name}: {line.strip()[:90]}")
            if re.search(r"\\end\{(equation|align|tikzpicture|tabular|verbatim)", line):
                math_block = False
    print(f"voice audit: {total} hits")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
