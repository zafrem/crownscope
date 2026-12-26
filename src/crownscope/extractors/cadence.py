"""`cadence` signal: author publishing burst rate inside the window (model-free, relational).

Measures how fast the same author is publishing inside the window:

    rate_per_hour = (docs - 1) / max(span_hours, min_span_hours)

Human authors rarely sustain machine-pace bursts across many posts, whereas automated multi-topic
campaigns (which evade text/embedding similarity because every post covers a different topic) still
leave a sharp arrival-rate signature.

Requires Cumulative Mode and `meta["author"]`. Only counts and timestamps are kept, never text.

Pack inputs, options.cadence:
  min_docs, min_span_hours, rate{lo, hi}, max_confidence, reference_store_size, evidence_cap
"""
from __future__ import annotations

from ..result import Evidence, Signal
from . import ramp, register, unavailable


def score_from_rate(count: int, rate: float, store_size: int, options: dict) -> tuple[float, float]:
    """(score, confidence) for an author with `count` posts at `rate` posts/hour in a window of `store_size`."""
    full = options["max_confidence"]
    if count < options["min_docs"]:
        return 0.0, full * min(1.0, store_size / options["reference_store_size"])
    r = options["rate"]
    score = ramp(rate, r["lo"], r["hi"])
    confidence = full if score > 0 else full * min(1.0, store_size / options["reference_store_size"])
    return score, confidence


def get_state(ctx, options: dict) -> tuple[list[str], int, float]:
    """(peer doc_ids, total author docs including this one, rate_per_hour), computed once per document."""
    def compute():
        author = (ctx.meta or {}).get("author")
        if not author:
            return [], 0, 0.0
        ts = ctx.ts if ctx.ts is not None else ctx.store.now(ctx.meta)
        return ctx.store.author_cadence(author, ts, options["min_span_hours"], exclude=ctx.doc_id)
    return ctx.memo("cadence_state", compute)


class _Cadence:
    name = "cadence"
    requires_model = False
    min_length = 0
    relational = True

    def run(self, text, lists, options, ctx=None):
        if not options:
            return unavailable(self.name, "pack has no options.cadence")
        if ctx is None or ctx.store is None:
            return unavailable(self.name, "requires Cumulative Mode (no store)")
        author = (ctx.meta or {}).get("author")
        if not author:
            return unavailable(self.name, "document has no author")

        peers, count, rate = get_state(ctx, options)
        score, confidence = score_from_rate(count, rate, ctx.store.size, options)
        evidence = []
        if count >= options["min_docs"] and score > 0:
            evidence.append(Evidence(self.name, "number", f"author_docs={count}"))
            evidence.append(Evidence(self.name, "number", f"rate_per_hour={rate:.2f}"))
            evidence += [Evidence(self.name, "similar_document", d) for d in peers[:options["evidence_cap"]]]
        return Signal(self.name, score=score, confidence=confidence), evidence


register(_Cadence())
