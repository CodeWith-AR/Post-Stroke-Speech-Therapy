"""Static consistency checks for paper/main.tex (no TeX toolchain needed)."""
import re, os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
tex = open(os.path.join(ROOT, "paper", "main.tex"), encoding="utf-8").read()
bib = open(os.path.join(ROOT, "paper", "references.bib"), encoding="utf-8").read()
body = re.sub(r"(?<!\\)%.*", "", tex)  # strip comments
problems = []

# 1. citations
bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
cited = set()
for grp in re.findall(r"\\cite\{([^}]+)\}", body):
    cited.update(k.strip() for k in grp.split(","))
missing = cited - bib_keys
unused = bib_keys - cited
if missing: problems.append(f"Missing bib keys: {sorted(missing)}")
print(f"Citations: {len(cited)} cited / {len(bib_keys)} in bib; unused: {sorted(unused)}")

# 2. labels / refs
labels = re.findall(r"\\label\{([^}]+)\}", body)
dups = {l for l in labels if labels.count(l) > 1}
if dups: problems.append(f"Duplicate labels: {dups}")
refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", body))
if refs - set(labels): problems.append(f"Undefined refs: {sorted(refs - set(labels))}")
unref = [l for l in labels if l not in refs]
print(f"Labels: {len(labels)}; never referenced: {unref}")

# 3. graphics
for g in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body):
    if not os.path.exists(os.path.join(ROOT, "paper", "figures", g)):
        problems.append(f"Missing figure file: {g}")

# 4. environments & braces
for env in set(re.findall(r"\\begin\{([^}]+)\}", body)):
    b = len(re.findall(r"\\begin\{" + re.escape(env) + r"\}", body))
    e = len(re.findall(r"\\end\{" + re.escape(env) + r"\}", body))
    if b != e: problems.append(f"Unbalanced env {env}: {b} begin vs {e} end")
depth = 0
for ch_i, ch in enumerate(re.sub(r"\\[{}]", "", body)):
    depth += (ch == "{") - (ch == "}")
    if depth < 0:
        problems.append(f"Brace closes before open near char {ch_i}"); break
if depth != 0: problems.append(f"Unbalanced braces: depth {depth}")

# 5. placeholders / unescaped specials in text
if "%%__" in tex: problems.append("Unfilled %%__ placeholders remain")
text_only = re.sub(r"\$[^$]*\$", "", body)
text_only = re.sub(r"\\(includegraphics(\[[^\]]*\])?|label|ref|eqref|cite|url)\{[^}]*\}", "", text_only)
text_only = re.sub(r"\\begin\{(equation|align)\}.*?\\end\{\1\}", "", text_only, flags=re.S)
for m in re.finditer(r"(?<!\\)_", text_only):
    ctx = text_only[max(0, m.start()-30):m.end()+30].replace("\n", " ")
    if "\\label" in ctx or "\\ref" in ctx or "\\cite" in ctx or "includegraphics" in ctx or "\\url" in ctx:
        continue
    problems.append(f"Unescaped _ near: ...{ctx}...")
for m in re.finditer(r"(?<!\\)&", text_only):
    pass  # & is legitimate inside tabular; checked by eye

# 6. rough word count (excluding tables/figures/equations)
prose = re.sub(r"\\begin\{(table\*?|figure\*?|equation|align|tabular)\}.*?\\end\{\1\}", "", body, flags=re.S)
prose = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", prose)
words = len(re.findall(r"[A-Za-z]{2,}", prose))
print(f"Approx. prose words: {words}")

print("\nPROBLEMS:" if problems else "\nNo problems found.")
for p in problems: print(" -", p)
sys.exit(1 if problems else 0)
