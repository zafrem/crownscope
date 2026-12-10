"""Per-feature check of the `style` signal on a labeled set (`crownscope evaluate --features`).

A pack's style ramps (lo, hi) were chosen for some kind of text. On other text a feature can stop moving, or move the
wrong way, and nothing in the final score says so: it only adds weight to the average. This reports, per feature:

  measured     share of documents the feature could be measured on
  median       middle raw value
  at_zero      share of measured documents the ramp maps to 0 (the feature does not fire)
  at_one       share it maps to 1 (the feature always fires)
  auc          ROC-AUC of the pack's own direction (above 0.5: the feature ranks bulk above human, as the pack assumes)
  flags        constant | never_fires | always_fires | wrong_direction

and `dead_weight`, the share of the style weight carried by features that are constant or never fire. A flag is a
prompt to look at the ramp or the feature on this kind of text, not a verdict: with small groups an AUC is only good to
about +-0.07 at 30 per class (see `min_class`), and genre can stand in for authorship.
"""
from __future__ import annotations

from .evaluate import roc_auc
from .extractors import ramp
from .extractors.style import WORD, _sentences, _Style
from .normalize import normalize

NEVER = 0.95  # share of documents at one end of the ramp that counts as "does not move"
WRONG = 0.40  # AUC below this, in the pack's direction, with enough documents in both classes
MIN_CLASS = 10


def raw_features(text: str, pack) -> dict[str, float]:
    """Raw value of every style feature the pack lists and that can be measured on this text."""
    text = normalize(text or "")
    out = _Style().measure(text, WORD.findall(text), _sentences(text), pack.lists, pack.options["style"])
    return {name: value for name, (value, _) in out.items()}


def feature_report(samples: list[tuple[str, bool]], pack, min_class: int = MIN_CLASS) -> dict | None:
    """`samples` are (text, is_bulk) for documents with a clear label. None if the pack has no style options."""
    opts = pack.options.get("style")
    if not opts or "style" not in pack.signals:
        return None
    values = [(raw_features(text, pack), positive) for text, positive in samples]
    rows, dead, total = [], 0.0, 0.0
    for name, cfg in opts["features"].items():
        have = [(v[name], pos) for v, pos in values if name in v]
        direction = 1 if cfg["lo"] < cfg["hi"] else -1
        row = {"feature": name, "weight": cfg["weight"], "direction": "higher_is_bulk" if direction > 0 else "lower_is_bulk",
               "measured": len(have) / len(values) if values else 0.0, "flags": []}
        total += cfg["weight"]
        if have:
            raw = sorted(v for v, _ in have)
            ramped = [ramp(v, cfg["lo"], cfg["hi"]) for v, _ in have]
            row["median"] = raw[len(raw) // 2]
            row["at_zero"] = sum(r == 0 for r in ramped) / len(ramped)
            row["at_one"] = sum(r == 1 for r in ramped) / len(ramped)
            pos = [direction * v for v, p in have if p]
            neg = [direction * v for v, p in have if not p]
            row["auc"] = roc_auc(pos, neg) if len(pos) >= min_class and len(neg) >= min_class else None
            if raw[0] == raw[-1]:
                row["flags"].append("constant")
            elif row["at_zero"] >= NEVER:
                row["flags"].append("never_fires")
            if row["at_one"] >= NEVER:
                row["flags"].append("always_fires")
            if row["auc"] is not None and row["auc"] < WRONG:
                row["flags"].append("wrong_direction")
        else:
            row.update(median=None, at_zero=None, at_one=None, auc=None)
            row["flags"].append("constant")  # never measured: it adds nothing
        if {"constant", "never_fires"} & set(row["flags"]):
            dead += cfg["weight"]
        rows.append(row)
    return {"documents": len(values), "bulk": sum(p for _, p in values), "features": rows,
            "dead_weight": dead / total if total else 0.0,
            "note": f"flags are prompts, not verdicts: AUC needs {min_class}+ documents per class and is good to about "
                    "+-0.07 (one standard error) at 30 per class; genre can stand in for authorship"}


def summary_lines(report: dict) -> list[str]:
    """Human-readable lines for the flagged features, for the terminal."""
    out = []
    for r in report["features"]:
        if r["flags"]:
            auc = "" if r["auc"] is None else f", AUC {r['auc']:.2f}"
            out.append(f"style.{r['feature']}: {', '.join(r['flags'])}{auc}")
    if report["dead_weight"] >= 0.25:
        out.append(f"{report['dead_weight']:.0%} of the style weight sits on features that never move on this set")
    return out
