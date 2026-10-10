"""User edits of a color analysis: renamed, merged and hidden clusters.

Merging adds up the full-resolution pixel counts, so the merged percentages are
exact (nothing is re-clustered). Hidden clusters still count; hiding only
affects the views. The original clusters stay available for the report.
"""
import numpy as np

from .color import rgb_hex


class EditError(ValueError):
    pass


def clean_edits(edits, k):
    """Validated {"names": {idx: str}, "merges": [[target, source], ...], "hidden": [idx, ...]}."""
    edits = edits or {}
    names = {}
    for key, v in (edits.get("names") or {}).items():
        i = int(key)
        if not 0 <= i < k:
            raise EditError("Unknown color group.")
        v = str(v).strip()[:60]
        if v:
            names[i] = v
    merges = []
    for pair in edits.get("merges") or []:
        t, s = int(pair[0]), int(pair[1])
        if not (0 <= t < k and 0 <= s < k) or t == s:
            raise EditError("These color groups cannot be merged.")
        merges.append([t, s])
    hidden = sorted({int(i) for i in edits.get("hidden") or [] if 0 <= int(i) < k})
    return {"names": names, "merges": merges, "hidden": hidden}


def remap_of(merges, k):
    """label -> representative label after the merges (applied in order)."""
    rep = list(range(k))

    def find(i):
        while rep[i] != i:
            rep[i] = rep[rep[i]]
            i = rep[i]
        return i
    for t, s in merges:
        rt, rs = find(t), find(s)
        if rt != rs:
            rep[rs] = rt
    return [find(i) for i in range(k)]


def apply_edits(result, edits):
    """Clusters after the edits, as JSON-friendly dicts (index = representative label)."""
    k = result.k
    edits = clean_edits(edits, k)
    remap = remap_of(edits["merges"], k)
    groups = {}
    for c in result.clusters:
        groups.setdefault(remap[c.index], []).append(c)
    total = sum(c.count for c in result.clusters)
    out = []
    for rep in sorted(groups):
        members = groups[rep]
        count = sum(c.count for c in members)
        if count:
            w = np.array([c.count for c in members], np.float64)
            lab = tuple(float(v) for v in (np.array([c.lab for c in members]) * w[:, None]).sum(0) / w.sum())
            rgb = tuple(int(v) for v in (np.array([c.rgb for c in members], np.float64) * w[:, None]).sum(0) / w.sum())
        else:
            lab, rgb = members[0].lab, members[0].rgb
        head = next(c for c in members if c.index == rep)
        out.append({
            "index": rep,
            "label": " + ".join(c.label for c in sorted(members, key=lambda c: c.index)),
            "members": [c.index for c in sorted(members, key=lambda c: c.index)],
            "name": edits["names"].get(rep) or head.name,
            "auto_name": head.name,
            "renamed": rep in edits["names"],
            "munsell": head.munsell if len(members) == 1 else _munsell(lab),
            "hex": rgb_hex(rgb), "rgb": list(rgb), "lab": [round(v, 3) for v in lab],
            "count": count, "percent": 100.0 * count / total if total else 0.0,
            "hidden": rep in edits["hidden"],
        })
    return out, remap, edits


def _munsell(lab):
    from .names import munsell
    return munsell(lab)[0]


def remap_labels(labels, remap):
    """Applies a cluster remap to a label map (codes >= 250 stay)."""
    lut = np.arange(256, dtype=np.uint8)
    lut[:len(remap)] = remap
    return lut[labels]
