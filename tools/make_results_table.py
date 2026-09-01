#!/usr/bin/env python3
"""Emit tables/benchmark_results.tex from the current final_results/.

Human baseline: humans are taken to experience every illusion, so the dominant
human response IS the meta's illusion_label. Humans therefore score HLA 1.000 /
RA 0.000 / ISI 1.000 on illusion trials, and 1.000 on controls (where
gt_label == illusion_label by construction).
"""
import csv, glob, os, sys, collections, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compute_metrics import evaluate, agg, PHYSICS

# The draft's original model pool, in its original order. `dirname=None` means
# the model could not be re-evaluated on the corrected stimuli, so its row is
# emitted with dashes rather than carrying numbers from the superseded audio.
DRAFT_POOL = [
    ("Pengi",                    "Pengi",                "323M", "deshmukh2023pengi"),
    ("audio-flamingo-3-hf",      "Audio Flamingo 3",     "8B",   "kong2024audio"),
    ("MU-LLaMA",                 "MuLLaMa",              "7B",   "liu2024music"),
    ("Qwen-Audio-Chat",          "Qwen-Audio-Chat",      "8.4B", "chu2023qwen"),
    (None,                       "Qwen2-Audio",          "8.4B", "chu2024qwen2"),
    ("Qwen2-Audio-7B-Instruct",  "Qwen2-Audio-Instruct", "8.4B", "chu2024qwen2"),
]
DRAFT_LLM = [
    ("Gemini-3.1-Pro",           "Gemini 3.1 Pro",       "-",    None),
]

# display name, parameter count, bibtex key
MODELS = [
    ("Pengi",                           "Pengi",                "323M", "deshmukh2023pengi"),
    ("MU-LLaMA",                        "MuLLaMa",              "7B",   "liu2024music"),
    ("Qwen-Audio-Chat",                 "Qwen-Audio-Chat",      "8.4B", "chu2023qwen"),
    ("Qwen2-Audio-7B-Instruct",         "Qwen2-Audio-Instruct", "8.4B", "chu2024qwen2"),
    ("audio-flamingo-3-hf",             "Audio Flamingo 3",     "8B",   "kong2024audio"),
    ("Voxtral-Mini-3B-2507-Transformers","Voxtral-Mini",        "3B",   None),
    ("Kimi-Audio-7B-Instruct",          "Kimi-Audio-Instruct",  "7B",   None),
    ("GLM-4-Voice",                     "GLM-4-Voice",          "9B",   None),
    ("Fun-Audio-Chat",                  "Fun-Audio-Chat",       "8B",   None),
]
LLMS = [
    ("Gemini-3.1-Pro",                  "Gemini 3.1 Pro",       "-"),
]
REFINED = [
    ("Pengi-refined",                   "Pengi",                "323M"),
    ("Qwen-Audio-refined",              "Qwen-Audio-Chat",      "8.4B"),
    ("Qwen2-Audio-7B-Instruct-refined", "Qwen2-Audio-Instruct", "8.4B"),
]
UNPARSED_FLAG = 0.20   # mark rows whose answers largely failed to map onto the label set

def baselines(meta_dir):
    ill_files = [f for f in glob.glob(os.path.join(meta_dir, "*.csv"))
                 if not f.endswith("_qwen2.csv")]
    groups = {"P": [], "K": [], "A": []}
    for f in ill_files:
        name = os.path.basename(f)[:-4]
        (groups["P"] if name in PHYSICS else groups["K"]).append((name, f))
        groups["A"].append((name, f))
    out = {}
    for g, items in groups.items():
        rg_i = rg_c = 0.0; ni = nc = 0; mf_h = mf_r = mf_c = 0
        for name, f in items:
            R = list(csv.DictReader(open(f)))
            top = collections.Counter(r["illusion_label"].strip() for r in R).most_common(1)[0][0]
            for r in R:
                k = len([x for x in r["label_set"].split("|") if x.strip()])
                ctrl = str(r["is_control"]).strip().lower() in ("true", "1")
                if ctrl:
                    nc += 1; rg_c += 1.0 / k; mf_c += (top == r["gt_label"].strip())
                else:
                    ni += 1; rg_i += 1.0 / k
                    mf_h += (top == r["illusion_label"].strip())
                    mf_r += (top == r["gt_label"].strip())
        out[g] = dict(rg_hla=rg_i/max(ni,1), rg_ctl=rg_c/max(nc,1),
                      mf_hla=mf_h/max(ni,1), mf_ra=mf_r/max(ni,1), mf_ctl=mf_c/max(nc,1))
    return out

def fnum(x):
    return "--" if x != x else f"{x:.3f}"

def row(label, size, P, K, A, flag=False):
    cells = []
    for g in (P, K, A):
        cells += [fnum(g["HLA"]), fnum(g["RA"]), fnum(g["ISI"]), fnum(g["control"])]
    mark = "$^{\\dagger}$" if flag else ""
    return f"    {label}{mark} & {size} & " + " & ".join(cells) + r" \\"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="final_results")
    ap.add_argument("--meta", default="meta")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pool", choices=["draft","full"], default="full")
    a = ap.parse_args()

    B = baselines(a.meta)
    L = []
    L.append(r"\begin{table*}[t]")
    L.append(r"  \centering")
    common = (r"Humans are modelled as experiencing every illusion, so the human response is the "
              r"illusion label by construction. $\dagger$ marks models whose free-text replies could "
              r"not be mapped onto the answer set for more than 20\% of trials; their scores "
              r"understate failure rather than measuring perception.")
    if a.pool == "draft":
        cap = (r"Performance on auditory illusions, categorized by Physics and Physics+Knowledge "
               r"domains. " + common + r" Rows marked -- could not be re-evaluated on the corrected "
               r"stimuli: Qwen2-Audio (base) is not instruction-tuned and returns empty or "
               r"off-task text under every decoding setting tried. Its earlier numbers are omitted "
               r"rather than carried over, because five of the ten illusion categories were "
               r"regenerated. The Gemini row reports Gemini 3.1 Pro: the draft's Gemini 1.5 Pro has "
               r"been retired and is no longer served by the API.")
    else:
        cap = (r"Performance of all evaluated LALMs on auditory illusions, categorized by Physics "
               r"and Physics+Knowledge domains. " + common)
    L.append(r"  \caption{" + cap + r"}")
    L.append(r"  \label{tab:benchmark_results}")
    L.append(r"  {")
    L.append(r"  \fontsize{9}{11}\selectfont")
    L.append(r"  \setlength{\tabcolsep}{4pt}")
    L.append(r"  \scalebox{0.93}{")
    L.append(r"  \begin{tabular}{lcccccccccccccc}")
    L.append(r"    \toprule")
    L.append(r"    \textbf{Models} & \textbf{Size}")
    L.append(r"    & \multicolumn{4}{c}{\textbf{Physics}}")
    L.append(r"    & \multicolumn{4}{c}{\textbf{Physics+Knowledge}}")
    L.append(r"    & \multicolumn{4}{c}{\textbf{Average}} \\")
    L.append(r"    \cmidrule(lr){3-6} \cmidrule(lr){7-10} \cmidrule(lr){11-14}")
    L.append(r"    & & \multicolumn{3}{c}{Illusion} & Control")
    L.append(r"    & \multicolumn{3}{c}{Illusion} & Control")
    L.append(r"    & \multicolumn{3}{c}{Illusion} & Control \\")
    L.append(r"    \cmidrule(lr){3-5} \cmidrule(lr){7-9} \cmidrule(lr){11-13}")
    L.append(r"    & & HLA & RA & ISI & & HLA & RA & ISI & & HLA & RA & ISI & \\")
    L.append(r"    \midrule")
    rg = lambda g: dict(HLA=B[g]["rg_hla"], RA=B[g]["rg_hla"], ISI=0.0, control=B[g]["rg_ctl"])
    mf = lambda g: dict(HLA=B[g]["mf_hla"], RA=B[g]["mf_ra"],
                        ISI=B[g]["mf_hla"]-B[g]["mf_ra"], control=B[g]["mf_ctl"])
    hu = dict(HLA=1.0, RA=0.0, ISI=1.0, control=1.0)
    L.append(row("Random Guess", "-", rg("P"), rg("K"), rg("A")))
    L.append(row("Most Frequent Choice", "-", mf("P"), mf("K"), mf("A")))
    L.append(row("Human", "-", hu, hu, hu))
    L.append(r"    \midrule")
    L.append(r"    \multicolumn{14}{l}{\textit{Large Audio Language Models (LALMs)}} \\")

    def emit(dirname, disp, size, cite, keep_empty=False):
        label = disp + (f" \\cite{{{cite}}}" if cite else "")
        blank = dict(HLA=float("nan"), RA=float("nan"), ISI=float("nan"),
                     control=float("nan"), unparsed=float("nan"))
        if dirname is None:
            return row(label, size, blank, blank, blank) if keep_empty else None
        d = os.path.join(a.results, dirname)
        if not os.path.isdir(d):
            return row(label, size, blank, blank, blank) if keep_empty else None
        per = evaluate(d, a.meta)
        if not per:
            return row(label, size, blank, blank, blank) if keep_empty else None
        ill = list(per)
        P = agg(per, [i for i in ill if i in PHYSICS])
        K = agg(per, [i for i in ill if i not in PHYSICS])
        A = agg(per, ill)
        return row(label, size, P, K, A, flag=(A["unparsed"] == A["unparsed"] and A["unparsed"] > UNPARSED_FLAG))

    n = 0
    if a.pool == "draft":
        for dirname, disp, size, cite in DRAFT_POOL:
            r = emit(dirname, disp, size, cite, keep_empty=True)
            if r: L.append(r); n += 1
        L.append(r"    \midrule")
        L.append(r"    \multicolumn{14}{l}{\textit{Large Language Models (LLMs)}} \\")
        for dirname, disp, size, cite in DRAFT_LLM:
            r = emit(dirname, disp, size, cite, keep_empty=True)
            if r: L.append(r)
        ref = []
    else:
        for dirname, disp, size, cite in MODELS:
            r = emit(dirname, disp, size, cite)
            if r: L.append(r); n += 1
        ref = [emit(d, disp, size, None) for d, disp, size in REFINED]
        ref = [r for r in ref if r]
        llm = [emit(d, disp, size, None) for d, disp, size in LLMS]
        llm = [r for r in llm if r]
        if llm:
            L.append(r"    \midrule")
            L.append(r"    \multicolumn{14}{l}{\textit{Large Language Models (LLMs)}} \\")
            L += llm
    if ref:
        L.append(r"    \midrule")
        L.append(r"    \multicolumn{14}{l}{\textit{Same checkpoints, refined prompt wording}} \\")
        L += ref
    L.append(r"    \bottomrule")
    L.append(r"  \end{tabular}")
    L.append(r"  }")
    L.append(r"  }")
    L.append(r"\end{table*}")
    txt = "\n".join(L) + "\n"
    if a.out:
        open(a.out, "w").write(txt)
        print(f"wrote {a.out}  ({n} LALM rows + {len(ref)} refined)", file=sys.stderr)
    else:
        print(txt)

if __name__ == "__main__":
    main()
