import re, sys
BS = chr(92)
s = open(sys.argv[1], encoding="utf-8").read()
a = s.index(BS + "section{Introduction}")
b = s.index(BS + "section*{Declaration of competing interest}")
t = s[a:b]
lines = []
for ln in t.split("\n"):
    out, prev = [], ""
    for ch in ln:
        if ch == "%" and prev != BS:
            break
        out.append(ch); prev = ch
    lines.append("".join(out))
t = "\n".join(lines)
for env in ["figure*", "figure", "table*", "table", "equation", "gather", "align"]:
    beg, end = BS + "begin{" + env + "}", BS + "end{" + env + "}"
    while beg in t:
        i = t.index(beg); j = t.index(end, i) + len(end)
        t = t[:i] + t[j:]
for cmd in ["cite", "ref", "label"]:
    t = re.sub(re.escape(BS + cmd) + r"\{[^}]*\}", "", t)
t = re.sub(r"\$[^$]*\$", " X ", t)
t = re.sub(re.escape(BS) + r"[a-zA-Z]+\*?", " ", t)
t = re.sub(r"[{}~\[\]]", " ", t)
print(len(re.findall(r"[A-Za-z0-9][A-Za-z0-9.%-]*", t)))
