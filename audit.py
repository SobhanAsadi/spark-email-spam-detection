import csv, sys, hashlib, collections, json, re
csv.field_size_limit(2**30)
counts = collections.Counter()
groups = {}
with open(sys.argv[1], encoding="utf-8-sig", newline="") as f:
    rows = csv.reader(f, strict=True)
    assert next(rows) == ["label","text"]
    multiline = 0
    for label, body in rows:
        if label not in ("Ham", "Spam"):
            raise ValueError(f"Unknown label near line {rows.line_num}")
        multiline += int("\n" in body or "\r" in body)
        counts[label] += 1
        body = re.sub(r"\s+", " ", body.lower()).strip()
        if body:
            key = hashlib.sha256(body.encode()).digest()
            groups.setdefault(key,set()).add(label)
        else:
            counts["blank"] += 1
print(json.dumps(dict(raw=dict(counts), multiline=multiline, unique_nonempty=len(groups),
                      retained=dict(collections.Counter(next(iter(v)) if len(v)==1 else "conflict" for v in groups.values()))),indent=2))
