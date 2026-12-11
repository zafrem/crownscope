"""`crownscope label sample` and `crownscope label check`: the two ends of the labeling job (SRS 7.1, FR-8.6, FR-8.7).

`sample` draws a stratified sample of unlabeled documents into a CSV sheet with empty `label`, `cluster` and
`hard_negative` columns, for a person to fill in. `check` reads the filled sheet and says whether `evaluate` and `fit`
can use it, and what it is too small or too one-sided to show.

The sheet holds document text: it is the maintainer's labeled data and stays in the private workspace (SRS 7.1).
"""
from __future__ import annotations

import random
import sys
from collections import Counter, defaultdict

from . import analyze as A
from .evaluate import BANDS, LABELS, TRUE, FALSE, length_band

SHEET_COLUMNS = ["id", "text", "label", "cluster", "hard_negative", "notes", "band",
                 "author", "source", "product", "timestamp", "domain"]
MIN_BAND_CLASS = 10  # per class and length band: below this a band's AUC is not worth reading
GOOD_CLASS = 30  # per class overall: an AUC is then good to about +-0.07
IMBALANCE = 10  # larger class over smaller


def auc_error(n_pos: int, n_neg: int) -> float:
    """Standard error of a ROC-AUC near 0.5 for these class sizes (Hanley and McNeil): about +-this, one sigma."""
    return ((n_pos + n_neg + 1) / (12 * n_pos * n_neg)) ** 0.5


def stratified_sample(docs: list[dict], n: int, seed: int) -> list[dict]:
    """About `n` documents, the same number from each length band where the data allows; a short band's unused
    share goes to the others. Deterministic for a seed. Each document keeps its place in the input order."""
    rng = random.Random(seed)
    bands: dict[str, list[dict]] = defaultdict(list)
    for d in docs:
        bands[length_band(len(d["text"]))].append(d)
    for ds in bands.values():
        rng.shuffle(ds)
    take = dict.fromkeys(bands, 0)
    left = min(n, len(docs))
    while left:
        open_ = [b for b in bands if take[b] < len(bands[b])]
        if not open_:
            break
        share, extra = divmod(left, len(open_))
        for i, b in enumerate(sorted(open_)):
            grant = min(share + (i < extra), len(bands[b]) - take[b])
            take[b] += grant
            left -= grant
    chosen = {id(d) for b in bands for d in bands[b][:take[b]]}
    return [d for d in docs if id(d) in chosen]


def sample_rows(picked: list[dict]) -> list[dict]:
    return [{"id": d["id"], "text": d["text"], "label": "", "cluster": "", "hard_negative": "", "notes": "",
             "band": length_band(len(d["text"])), **{k: d["meta"].get(k, "") for k in
                                                     ("author", "source", "product", "timestamp", "domain")}}
            for d in picked]


def run_sample(args) -> int:
    try:
        docs = A.read_documents(args)
        picked = stratified_sample(docs, args.n, args.seed)
        A._write_csv(args.output, SHEET_COLUMNS, sample_rows(picked))
        counts = Counter(length_band(len(d["text"])) for d in picked)
        have = Counter(length_band(len(d["text"])) for d in docs)
        print(f"sampled {len(picked)} of {len(docs)} documents: "
              + ", ".join(f"{label} {counts[k]}/{have[k]}" for k, label in BANDS), file=sys.stderr)
        return 0
    except A.InputError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


# ---------------------------------------------------------------- check

def _confound_warnings(labeled: list[tuple[dict, str]], min_each: int = 3) -> list[str]:
    """Warn when the genre column cannot separate authorship from genre: if bulk and human documents come from
    different `domain` or `source` values, a high AUC may measure the genre, as it did on the Korean core set."""
    out, any_field = [], False
    for field in ("domain", "source"):
        groups: dict[str, Counter] = defaultdict(Counter)
        for d, label in labeled:
            value = str(d["meta"].get(field) or "").strip()
            if value:
                groups[value][label] += 1
        if not groups:
            continue
        any_field = True
        total = sum(sum(c.values()) for c in groups.values())
        shared = sum(sum(c.values()) for c in groups.values() if min(c["bulk"], c["human"]) >= min_each)
        if shared < total / 2:
            out.append(f"only {shared} of {total} documents sit in a {field} that holds both bulk and human "
                       f"({min_each}+ each): authorship may be confounded with {field}, so an AUC may measure the "
                       f"{field}")
    if not any_field:
        out.append("no domain or source recorded: cannot tell whether bulk and human documents come from the same "
                   "genre, which inflated the scores on the public Korean set")
    return out


def check_labels(docs: list[dict], label_col: str, cluster_col: str, hard_col: str) -> dict:
    """Problems (errors stop `evaluate`; warnings say what the set cannot show) and counts for a labeled sheet."""
    errors, warnings = [], []
    by_label, by_band = Counter(), defaultdict(Counter)
    clusters: dict[str, list[dict]] = defaultdict(list)
    unlabeled = hard = no_time = 0
    labeled: list[tuple[dict, str]] = []
    for d in docs:
        raw = d["extra"].get(label_col)
        label = str(raw).strip().lower() if raw is not None else ""
        if not label:
            unlabeled += 1
            continue
        if label not in LABELS:
            errors.append(f"{d['id']}: label {raw!r} is not one of {', '.join(LABELS)}")
            continue
        by_label[label] += 1
        labeled.append((d, label))
        by_band[length_band(len(d["text"]))][label] += 1
        h = str(d["extra"].get(hard_col, "")).strip().lower()
        if h and h not in TRUE | FALSE:
            errors.append(f"{d['id']}: {hard_col} must be true/false, got {d['extra'].get(hard_col)!r}")
        elif h in TRUE:
            hard += 1
            if label != "human":
                errors.append(f"{d['id']}: {hard_col} only applies to human documents")
        cluster = d["extra"].get(cluster_col)
        if cluster not in (None, ""):
            if label != "bulk":
                warnings.append(f"{d['id']}: has a cluster but is labeled {label}; clusters describe bulk documents")
            else:
                clusters[str(cluster)].append(d)
        if d["meta"].get("timestamp") is None:
            no_time += 1
    for name, members in sorted(clusters.items()):
        if len(members) == 1:
            warnings.append(f"cluster {name!r} has one member; a cluster needs two or more")
    pos, neg = by_label["bulk"], by_label["human"]
    if unlabeled:
        warnings.append(f"{unlabeled} documents have no label yet; `evaluate` needs every row labeled")
    if not pos or not neg:
        errors.append("need at least one bulk and one human document to measure anything")
    else:
        if min(pos, neg) < GOOD_CLASS:
            warnings.append(f"only {min(pos, neg)} documents in the smaller class: an AUC is good to about "
                            f"+-{auc_error(pos, neg):.2f} (one standard error; aim for {GOOD_CLASS}+ per class)")
        if max(pos, neg) > IMBALANCE * min(pos, neg):
            warnings.append(f"classes are {max(pos, neg)} vs {min(pos, neg)}: more than {IMBALANCE} to 1")
    for key, label in BANDS:
        c = by_band.get(key, Counter())
        if c and (min(c["bulk"], c["human"]) < MIN_BAND_CLASS):
            warnings.append(f"{label}: {c['bulk']} bulk, {c['human']} human; a band needs {MIN_BAND_CLASS}+ of each "
                            "for its AUC to mean anything")
    if neg and not hard:
        warnings.append("no hard negatives marked (one author's consistent style, repeated reviews of one product, "
                        "formal prose): the false-positive check AC-8 cannot be run")
    if pos and not clusters:
        warnings.append("no bulk clusters labeled: cluster-level recall (AC-1) cannot be measured")
    if clusters and no_time:
        warnings.append(f"{no_time} documents have no timestamp; arrival rate and window behaviour need one")
    if pos and neg:
        warnings.extend(_confound_warnings(labeled))
    return {"documents": len(docs), "labels": dict(by_label), "unlabeled": unlabeled, "hard_negatives": hard,
            "clusters": {k: len(v) for k, v in sorted(clusters.items())},
            "by_band": {k: dict(v) for k, v in by_band.items()}, "errors": errors, "warnings": warnings}


def run_check(args) -> int:
    try:
        docs = A.read_documents(args, extra=(args.label_column, args.cluster_column, args.hard_negative_column))
    except A.InputError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    r = check_labels(docs, args.label_column, args.cluster_column, args.hard_negative_column)
    print(f"{r['documents']} documents: " + ", ".join(f"{n} {r['labels'].get(n, 0)}" for n in LABELS)
          + f", unlabeled {r['unlabeled']}; hard negatives {r['hard_negatives']}; clusters {len(r['clusters'])}")
    for key, label in BANDS:
        if key in r["by_band"]:
            c = r["by_band"][key]
            print(f"  {label:22s} " + ", ".join(f"{n} {c.get(n, 0)}" for n in LABELS))
    for e in r["errors"][:20]:
        print(f"error: {e}")
    if len(r["errors"]) > 20:
        print(f"error: (+{len(r['errors']) - 20} more)")
    for w in r["warnings"][:20]:
        print(f"warning: {w}")
    if len(r["warnings"]) > 20:
        print(f"warning: (+{len(r['warnings']) - 20} more)")
    if args.complete and r["unlabeled"]:
        return 1
    return 1 if r["errors"] else 0
