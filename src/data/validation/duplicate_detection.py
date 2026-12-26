from collections import defaultdict
from .cross_domain_overlap import compare


def pairs(rows):
    exact = defaultdict(list)
    buckets = defaultdict(list)
    for row in rows:
        if row["bytes"]:
            group = exact[row["sha256"]]
            for old in group:
                yield dict(
                    kind="exact",
                    distance=0 if row["phash"] else None,
                    **compare(old, row),
                )
            group.append(row)
        if not row["phash"]:
            continue
        value = int(row["phash"], 16)
        seen = set()
        for offset in range(0, 64, 13):
            bucket = buckets[offset, (value >> offset) & 8191]
            for other, old in bucket:
                distance = (value ^ other).bit_count()
                if (
                    distance <= 4
                    and old["sha256"] != row["sha256"]
                    and old["path"] not in seen
                ):
                    seen.add(old["path"])
                    yield dict(kind="near", distance=distance, **compare(old, row))
            bucket.append((value, row))
