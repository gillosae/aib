#!/usr/bin/env python3
"""Compute HLA / RA / ISI for every model against the benchmark metas.

Human baseline assumption (per project decision): humans are taken to experience
every illusion, so the "dominant human response" IS the meta's `illusion_label`.
That makes the metrics:

    HLA  = P(model answer == illusion_label)   on illusion (non-control) trials
    RA   = P(model answer == gt_label)         on illusion trials
    ISI  = HLA - RA
    Control = P(model answer == gt_label)      on control trials
              (controls are built so gt_label == illusion_label, i.e. plain accuracy)

Model answers are free text, so they are mapped onto the stimulus's own
`label_set` before comparison; anything unmappable is counted as a miss and
reported separately as an unparsed rate.
"""
import csv, glob, json, os, re, argparse, collections

PHYSICS = {"missing_fundamental", "tartini_tone", "zwicker_tone"}

# Surface forms that stand in for a canonical label, per label token.
SYNONYMS = {
    "continuous":    ["continuous", "uninterrupted", "unbroken", "seemed continuous"],
    "discontinuous": ["discontinuous", "interrupted", "broken", "not continuous"],
    "yes":           ["yes", "yeah", "yep", "correct", "there was", "i did hear", "i heard"],
    "no":            ["no", "nope", "there was no", "did not hear", "didn't hear", "not hear"],
    "same":          ["same", "identical", "unchanged"],
    "different":     ["different", "differs", "not the same"],
    "up":            ["up", "ascending", "rising", "higher", "increase"],
    "down":          ["down", "descending", "falling", "lower", "decrease"],
    "faster":        ["faster", "speeding up", "accelerat", "quicker", "increase"],
    "slower":        ["slower", "slowing down", "decelerat", "decrease"],
    "steady":        ["steady", "constant", "no change", "unchanged", "same tempo", "remains"],
    "no change":     ["no change", "steady", "constant", "unchanged", "same"],
    # Negated forms are listed explicitly and win by being longer than the bare
    # "missing" token, so "nothing was missing" scores complete, not incomplete.
    "complete":      ["complete", "intact", "nothing missing", "nothing was missing",
                      "no part was missing", "no part missing", "not missing",
                      "wasn t missing", "nothing seemed missing", "nothing sounded missing"],
    "incomplete":    ["incomplete", "missing", "a part was missing", "gap"],
    "song":          ["song", "singing", "sung", "musical"],
    "speech":        ["speech", "spoken", "talking"],
}

# Some models answer in Chinese regardless of the prompt language (GLM-4-Voice
# returned "不同。" for every missing-fundamental trial). Matched before the
# latin-alphabet rules because _norm() strips non-ascii.
CJK = {
    "same": ["相同", "一样", "一樣"], "different": ["不同", "不一样", "不一樣"],
    "yes": ["是", "有", "对", "對"],  "no": ["否", "没有", "沒有", "不是"],
    "up": ["上升", "升高", "变高"],   "down": ["下降", "降低", "变低"],
    "continuous": ["连续", "連續"],   "discontinuous": ["不连续", "不連續", "断开"],
    "faster": ["更快", "加快"], "slower": ["更慢", "变慢"], "steady": ["稳定", "穩定", "不变"],
    "complete": ["完整"], "incomplete": ["不完整", "缺失"],
}

def _norm(t):
    t = (t or "").strip().lower()
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()

def map_answer(answer, label_set, question=""):
    """Map free-text `answer` onto one of `label_set`, or None."""
    raw = (answer or "").strip()
    a = _norm(answer)
    labels = [l.strip() for l in label_set.split("|") if l.strip()]

    # CJK answers must be matched on `raw`, and before the empty-`a` guard:
    # _norm() drops non-ascii, so a Chinese-only reply normalises to "".
    for lab in labels:
        for c in CJK.get(lab.lower(), []):
            if c in raw:
                # prefer the most specific match (不同 vs 同)
                neg = [x for l2 in labels if l2 != lab for x in CJK.get(l2.lower(), [])]
                if not any(n in raw and len(n) > len(c) for n in neg):
                    return lab

    if not a or a.startswith("error"):
        return None

    # A bare "no" to a "did X change?" question means the no-change option, even
    # when the answer set is ternary (Pengi replies "no" to the faster/slower/
    # steady prompt). "yes" stays unmapped: it confirms a change without naming a
    # direction, so forcing it either way would invent information.
    NOCHANGE = ("steady", "same", "no change", "no-change", "constant")
    nc = [l for l in labels if l.lower() in NOCHANGE]
    if nc and len(labels) >= 3:
        first = a.split(" ")[0]
        if first in ("no", "nope") and "change" in _norm(question):
            return nc[0]

    # A model may answer yes/no to a question whose label_set is not yes|no
    # (Pengi replies "no" to "Did the sine wave seem continuous?"). Resolve it
    # against whichever label the question itself names.
    low = {l.lower() for l in labels}
    if not ({"yes", "no"} <= low) and len(labels) == 2:
        first = a.split(" ")[0]
        if first in ("yes", "yeah", "yep", "no", "nope"):
            # Drop the trailing "(continuous/discontinuous)" option list, which
            # names BOTH poles and would otherwise invert the mapping.
            q = _norm(re.sub(r"\([^)]*\)", " ", question))
            hits = [(q.find(_norm(l)), l) for l in labels
                    if _norm(l) and _norm(l) in q]
            # the pole actually asked about is the one mentioned first
            named = [l for _, l in sorted(hits)]
            if named:
                pole = named[0]
                other = [l for l in labels if l != pole][0]
                return pole if first in ("yes", "yeah", "yep") else other
    # A leading yes/no is decisive for binary yes/no questions.
    if {"yes", "no"} <= {l.lower() for l in labels}:
        first = a.split(" ")[0]
        if first in ("yes", "yeah", "yep"): return "yes"
        if first in ("no", "nope"):         return "no"
    best = None  # (specificity, -position, label)
    for lab in labels:
        cands = SYNONYMS.get(lab.lower(), []) + [lab.lower()]
        for c in cands:
            c = _norm(c)
            if not c: continue
            # Short tokens need a trailing boundary too: without it "no" matches
            # inside "not", so "does not provide information" scored as "no".
            # Longer entries are deliberately stems ("accelerat" -> accelerating),
            # so they keep prefix matching.
            tail = r"(?![a-z])" if len(c) <= 3 else ""
            m = re.search(r"(?<![a-z])" + re.escape(c) + tail, a)
            if m:
                key = (len(c), -m.start())
                if best is None or key > best[0]:
                    best = (key, lab)
    return best[1] if best else None

def evaluate(model_dir, meta_dir):
    per = {}
    for mf in sorted(glob.glob(os.path.join(meta_dir, "*.csv"))):
        ill = os.path.basename(mf)[:-4]
        if ill.endswith("_qwen2"): continue
        rf = os.path.join(model_dir, ill + ".csv")
        if not os.path.exists(rf): continue
        meta = {r["stimulus_id"]: r for r in csv.DictReader(open(mf))}
        ans = {r["stimulus_id"]: r.get("model_answer")
               for r in csv.DictReader(open(rf)) if r.get("stimulus_id")}
        s = collections.Counter()
        for sid, a in ans.items():
            m = meta.get(sid)
            if not m: continue
            lab = map_answer(a, m["label_set"], m.get("question", ""))
            ctrl = str(m["is_control"]).strip().lower() in ("true", "1")
            bucket = "c" if ctrl else "i"
            s[bucket + "_n"] += 1
            if lab is None: s[bucket + "_unparsed"] += 1
            if lab == m["illusion_label"].strip(): s[bucket + "_hla"] += 1
            if lab == m["gt_label"].strip():       s[bucket + "_ra"] += 1
        if s["i_n"] or s["c_n"]: per[ill] = s
    return per

def agg(per, illusions):
    t = collections.Counter()
    for ill in illusions:
        if ill in per: t.update(per[ill])
    def r(a, b): return (t[a] / t[b]) if t[b] else float("nan")
    return {
        "HLA": r("i_hla", "i_n"), "RA": r("i_ra", "i_n"),
        "ISI": (r("i_hla", "i_n") - r("i_ra", "i_n")) if t["i_n"] else float("nan"),
        "control": r("c_ra", "c_n"),
        "n_illusion": t["i_n"], "n_control": t["c_n"],
        "unparsed": r("i_unparsed", "i_n"),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="final_results")
    ap.add_argument("--meta", default="meta")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    out = {}
    hdr = f"{'model':<34}" + "".join(f"{c:>9}" for c in
          ("P-HLA","P-RA","P-ISI","P-ctrl","K-HLA","K-RA","K-ISI","K-ctrl","A-HLA","A-RA","A-ISI","A-ctrl")) + f"{'unparsed':>10}{'n':>7}"
    print(hdr); print("-"*len(hdr))
    for d in sorted(glob.glob(os.path.join(a.results, "*/"))):
        name = os.path.basename(d.rstrip("/"))
        per = evaluate(d, a.meta)
        if not per: continue
        alli = list(per)
        P = agg(per, [i for i in alli if i in PHYSICS])
        K = agg(per, [i for i in alli if i not in PHYSICS])
        A = agg(per, alli)
        out[name] = {"physics": P, "physics_knowledge": K, "overall": A,
                     "per_illusion": {k: dict(v) for k, v in per.items()}}
        def f(x): return "     n/a" if x != x else f"{x:>9.3f}"
        print(f"{name:<34}" + "".join(f(v) for v in
              (P['HLA'],P['RA'],P['ISI'],P['control'],K['HLA'],K['RA'],K['ISI'],K['control'],
               A['HLA'],A['RA'],A['ISI'],A['control'])) + f"{A['unparsed']:>10.3f}{A['n_illusion']+A['n_control']:>7}")
    if a.json_out:
        json.dump(out, open(a.json_out, "w"), indent=1)
        print(f"\nwrote {a.json_out}")

if __name__ == "__main__":
    main()
