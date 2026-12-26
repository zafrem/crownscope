"""Pack loading and validation (SRS 4.7, 5.4). No thresholds or phrase lists live in code."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import yaml

KNOWN_SIGNALS = {
    "pattern", "style", "near_dup", "structure", "embed_sim",
    "ppl", "burst", "fast_detect", "binoculars", "novelty", "media", "cadence",
}
REQUIRED_KEYS = ("name", "version", "domain", "min_length", "signals", "weights", "thresholds")


class PackError(ValueError):
    pass


@dataclass
class Pack:
    name: str
    version: str
    domain: str
    min_length: int
    signals: list[str]
    weights: dict[str, dict[str, float]]  # length band -> signal -> weight
    thresholds: dict[str, float]
    options: dict = field(default_factory=dict)  # per-signal options, keyed by signal name
    cluster: dict = field(default_factory=dict)  # {min_span_hours}: floor for the arrival-rate span
    baseline: dict = field(default_factory=dict)  # population baseline, see baseline.py
    fit: dict = field(default_factory=dict)  # provenance written by `crownscope fit` (NFR-AUD-1)
    window: dict = field(default_factory=dict)
    lists: dict = field(default_factory=dict)

    @property
    def meta(self) -> dict:
        return {"name": self.name, "version": self.version}


def _validate_embed_sim(o: dict | None) -> None:
    if not o:
        raise PackError("embed_sim is enabled but options.embed_sim is missing")
    need = ("model", "min_chars", "chunk_chars", "max_chunks", "min_similarity", "lsh", "size", "density", "mix",
            "max_confidence", "reference_store_size", "evidence_cap")
    if missing := [k for k in need if k not in o]:
        raise PackError(f"options.embed_sim missing: {', '.join(missing)}")
    if not o["model"].get("name"):
        raise PackError("options.embed_sim.model.name is empty: name a sentence-embedding model (or a local directory)")
    if not 0 < o["min_similarity"] <= 1:
        raise PackError("options.embed_sim.min_similarity must be in (0, 1]")
    if o["chunk_chars"] < 1 or o["max_chunks"] < 1:
        raise PackError("options.embed_sim.chunk_chars and max_chunks must be at least 1")
    if not (o["lsh"].get("tables", 0) >= 1 and o["lsh"].get("bits", 0) >= 1):
        raise PackError("options.embed_sim.lsh needs tables >= 1 and bits >= 1")
    for key in ("size", "density"):
        if o[key]["lo"] == o[key]["hi"]:
            raise PackError(f"options.embed_sim.{key}: lo and hi must differ")
    if min(o["mix"].values()) < 0 or sum(o["mix"].values()) <= 0:
        raise PackError("options.embed_sim.mix needs non-negative values that are not all zero")


LM_SIGNALS = ("ppl", "burst", "fast_detect", "binoculars")  # signals scored by a causal language model; they share one


def _validate_ppl(o: dict | None) -> None:
    if not o:
        raise PackError("ppl is enabled but options.ppl is missing")
    need = ("model", "max_tokens", "max_chunks", "min_tokens", "perplexity", "full_confidence_tokens", "max_confidence")
    if missing := [k for k in need if k not in o]:
        raise PackError(f"options.ppl missing: {', '.join(missing)}")
    if not o["model"].get("name"):
        raise PackError("options.ppl.model.name is empty: name a causal language model (or a local directory)")
    if o["max_tokens"] < 8 or o["max_chunks"] < 1 or o["min_tokens"] < 2:
        raise PackError("options.ppl needs max_tokens >= 8, max_chunks >= 1 and min_tokens >= 2")
    ref = o["perplexity"]
    if not (ref.get("human", 0) > 0 and ref.get("machine", 0) > 0) or ref["human"] == ref["machine"]:
        raise PackError("options.ppl.perplexity needs positive, different `human` and `machine` values")


def _shared_model(name: str, o: dict, owner: str | None, opts: dict) -> None:
    """Signals scored by a language model share one: the first enabled of LM_SIGNALS owns it (and must name it)."""
    if owner is None:
        if not (o.get("model") or {}).get("name"):
            raise PackError(f"options.{name}.model.name is empty: name a causal language model (or a local directory)")
    elif o.get("model") and o["model"].get("name") != opts[owner]["model"].get("name"):
        raise PackError(f"options.{name}.model and options.{owner}.model name different models; a detector loads one "
                        f"scoring model (leave {name}.model out to use {owner}'s)")


def _lm_owner(name: str, data: dict) -> str | None:
    earlier = LM_SIGNALS[:LM_SIGNALS.index(name)]
    return next((s for s in earlier if s in data["signals"]), None)


def _validate_binoculars(data: dict) -> None:
    o = data.get("options", {}).get("binoculars")
    if not o:
        raise PackError("binoculars is enabled but options.binoculars is missing")
    need = ("performer", "max_tokens", "max_chunks", "min_tokens", "ratio", "full_confidence_tokens", "max_confidence")
    if missing := [k for k in need if k not in o]:
        raise PackError(f"options.binoculars missing: {', '.join(missing)}")
    owner = _lm_owner("binoculars", data)
    _shared_model("binoculars", o, owner, data["options"])
    if not o["performer"].get("name"):
        raise PackError("options.binoculars.performer.name is empty: name the second causal language model "
                        "(or a local directory); it must share the observer's tokenizer")
    observer = (data["options"][owner] if owner else o)["model"]["name"]
    if o["performer"]["name"] == observer:
        raise PackError("options.binoculars.performer is the same model as the observer; binoculars needs two "
                        "different models (the paper pairs a base model with its instruction-tuned sibling)")
    if o["max_tokens"] < 8 or o["max_chunks"] < 1 or o["min_tokens"] < 2:
        raise PackError("options.binoculars needs max_tokens >= 8, max_chunks >= 1 and min_tokens >= 2")
    ref = o["ratio"]
    if not (ref.get("human", 0) > 0 and ref.get("machine", 0) > 0) or ref["human"] == ref["machine"]:
        raise PackError("options.binoculars.ratio needs positive, different `human` and `machine` values")


def _validate_fast_detect(data: dict) -> None:
    o = data.get("options", {}).get("fast_detect")
    if not o:
        raise PackError("fast_detect is enabled but options.fast_detect is missing")
    need = ("max_tokens", "max_chunks", "min_tokens", "criterion", "full_confidence_tokens", "max_confidence")
    if missing := [k for k in need if k not in o]:
        raise PackError(f"options.fast_detect missing: {', '.join(missing)}")
    _shared_model("fast_detect", o, _lm_owner("fast_detect", data), data["options"])
    if o["max_tokens"] < 8 or o["max_chunks"] < 1 or o["min_tokens"] < 2:
        raise PackError("options.fast_detect needs max_tokens >= 8, max_chunks >= 1 and min_tokens >= 2")
    ref = o["criterion"]
    if "human" not in ref or "machine" not in ref or ref["human"] == ref["machine"]:
        raise PackError("options.fast_detect.criterion needs different `human` and `machine` values")


def _validate_burst(o: dict | None, ppl: dict | None) -> None:
    if not o:
        raise PackError("burst is enabled but options.burst is missing")
    need = ("max_tokens", "max_chunks", "min_sentences", "min_sentence_tokens", "spread",
            "full_confidence_sentences", "max_confidence")
    if missing := [k for k in need if k not in o]:
        raise PackError(f"options.burst missing: {', '.join(missing)}")
    _shared_model("burst", o, "ppl" if ppl is not None else None, {"ppl": ppl})
    if o["max_tokens"] < 8 or o["max_chunks"] < 1:
        raise PackError("options.burst needs max_tokens >= 8 and max_chunks >= 1")
    if o["min_sentences"] < 2 or o["min_sentence_tokens"] < 2:
        raise PackError("options.burst needs min_sentences >= 2 and min_sentence_tokens >= 2")
    ref = o["spread"]
    if not (ref.get("human", 0) > 0 and ref.get("machine", 0) > 0) or ref["human"] == ref["machine"]:
        raise PackError("options.burst.spread needs positive, different `human` and `machine` values")


def _validate_novelty(o: dict | None, lists: dict) -> None:
    if not o:
        raise PackError("novelty is enabled but options.novelty is missing")
    need = ("min_unit_chars", "min_units", "min_chars", "full_confidence_chars", "reuse", "facts", "mix",
            "max_confidence", "reference_store_size", "evidence_cap")
    if missing := [k for k in need if k not in o]:
        raise PackError(f"options.novelty missing: {', '.join(missing)}")
    if o["min_unit_chars"] < 1 or o["min_units"] < 1:
        raise PackError("options.novelty.min_unit_chars and min_units must be at least 1")
    for key in ("reuse", "facts"):
        if o[key]["lo"] == o[key]["hi"]:
            raise PackError(f"options.novelty.{key}: lo and hi must differ")
    known = {r.get("name") for r in lists.get("concrete", [])}
    if unknown := [r for r in o["facts"]["rules"] if r not in known]:
        raise PackError(f"options.novelty.facts.rules names rules missing from lists.concrete: {', '.join(unknown)}")
    if set(o["mix"]) != {"reuse", "facts"} or min(o["mix"].values()) < 0 or sum(o["mix"].values()) <= 0:
        raise PackError("options.novelty.mix needs non-negative reuse and facts values that are not both zero")
    sem = o.get("semantic") or {}
    if sem.get("enabled"):
        need = ("model", "min_similarity", "max_sentences", "lsh")
        if missing := [k for k in need if k not in sem]:
            raise PackError(f"options.novelty.semantic missing: {', '.join(missing)}")
        if not sem["model"].get("name"):
            raise PackError("options.novelty.semantic.model.name is empty: name a sentence-embedding model "
                            "(or a local directory), or set semantic.enabled to false")
        if not 0 < sem["min_similarity"] <= 1:
            raise PackError("options.novelty.semantic.min_similarity must be in (0, 1]")
        if sem["max_sentences"] < 1:
            raise PackError("options.novelty.semantic.max_sentences must be at least 1")
        if not (sem["lsh"].get("tables", 0) >= 1 and sem["lsh"].get("bits", 0) >= 1):
            raise PackError("options.novelty.semantic.lsh needs tables >= 1 and bits >= 1")


def _validate_media(data: dict) -> None:
    o = data.get("options", {}).get("media")
    if not o:
        raise PackError("media is enabled but options.media is missing")
    need = ("min_side", "min_bits", "max_distance", "max_items", "video", "matches", "max_confidence",
            "reference_store_size", "evidence_cap")
    if missing := [k for k in need if k not in o]:
        raise PackError(f"options.media missing: {', '.join(missing)}")
    if o["min_side"] < 1 or o["max_items"] < 1:
        raise PackError("options.media.min_side and max_items must be at least 1")
    if not 0 <= o["min_bits"] <= 64:
        raise PackError("options.media.min_bits must be in [0, 64]")
    if not isinstance(o.get("mirror", True), bool):
        raise PackError("options.media.mirror must be true or false")
    if not 0 <= o["max_distance"] <= 16:
        raise PackError("options.media.max_distance must be in [0, 16] (a larger distance matches unrelated images)")
    v = o["video"]
    if missing := [k for k in ("interval_seconds", "scene_threshold", "max_frames", "min_shared_frames",
                               "timeout_seconds", "ffmpeg") if k not in v]:
        raise PackError(f"options.media.video missing: {', '.join(missing)}")
    if v["interval_seconds"] <= 0 or v["max_frames"] < 1 or v["min_shared_frames"] < 1 or v["timeout_seconds"] <= 0:
        raise PackError("options.media.video needs interval_seconds > 0, max_frames >= 1, min_shared_frames >= 1 "
                        "and timeout_seconds > 0")
    if not 0 <= v["scene_threshold"] < 1:
        raise PackError("options.media.video.scene_threshold must be in [0, 1): 0 samples at a fixed interval")
    if o["matches"]["lo"] == o["matches"]["hi"]:
        raise PackError("options.media.matches: lo and hi must differ")
    for h in data.get("lists", {}).get("media_ignore", []):
        try:
            if not 0 <= int(str(h), 16) < 1 << 64:
                raise ValueError
        except ValueError:
            raise PackError(f"lists.media_ignore: {h!r} is not a 64-bit hex hash") from None


def _validate_cadence(o: dict | None) -> None:
    if not o:
        raise PackError("cadence is enabled but options.cadence is missing")
    need = ("min_docs", "min_span_hours", "rate", "max_confidence", "reference_store_size", "evidence_cap")
    if missing := [k for k in need if k not in o]:
        raise PackError(f"options.cadence missing: {', '.join(missing)}")
    if o["min_docs"] < 2 or o["min_span_hours"] <= 0:
        raise PackError("options.cadence needs min_docs >= 2 and min_span_hours > 0")
    if o["rate"]["lo"] == o["rate"]["hi"]:
        raise PackError("options.cadence.rate: lo and hi must differ")


def validate(data: dict) -> None:
    missing = [k for k in REQUIRED_KEYS if k not in data]
    if missing:
        raise PackError(f"pack missing keys: {', '.join(missing)}")
    unknown = set(data["signals"]) - KNOWN_SIGNALS
    if unknown:
        raise PackError(f"unknown signals: {', '.join(sorted(unknown))}")
    t = data["thresholds"]
    if not (0 <= t.get("medium", -1) <= t.get("high", -1) <= 1):
        raise PackError("thresholds must satisfy 0 <= medium <= high <= 1")
    for band, ws in data["weights"].items():
        absent = [s for s in data["signals"] if s not in ws]
        if absent:  # an enabled signal without a weight would be silently ignored
            raise PackError(f"weights[{band}] has no weight for enabled signal(s): {', '.join(absent)}")
    if "embed_sim" in data["signals"]:
        _validate_embed_sim(data.get("options", {}).get("embed_sim"))
    if "ppl" in data["signals"]:
        _validate_ppl(data.get("options", {}).get("ppl"))
    if "burst" in data["signals"]:
        opts = data.get("options", {})
        _validate_burst(opts.get("burst"), opts.get("ppl") if "ppl" in data["signals"] else None)
    if "fast_detect" in data["signals"]:
        _validate_fast_detect(data)
    if "binoculars" in data["signals"]:
        _validate_binoculars(data)
    if "media" in data["signals"]:
        _validate_media(data)
    if "cadence" in data["signals"]:
        _validate_cadence(data.get("options", {}).get("cadence"))
    if "novelty" in data["signals"]:
        _validate_novelty(data.get("options", {}).get("novelty"), data.get("lists", {}))
        opts = data.get("options", {})
        sem = (opts.get("novelty") or {}).get("semantic") or {}
        if sem.get("enabled") and "embed_sim" in data["signals"] and \
                sem["model"].get("name") != opts["embed_sim"]["model"].get("name"):
            raise PackError("options.novelty.semantic.model and options.embed_sim.model name different models; "
                            "a detector loads one embedding model")
    bad_opts = set(data.get("options", {})) - KNOWN_SIGNALS
    if bad_opts:
        raise PackError(f"options for unknown signals: {', '.join(sorted(bad_opts))}")
    for feature, cfg in data.get("options", {}).get("style", {}).get("features", {}).items():
        if cfg["weight"] < 0 or cfg["lo"] == cfg["hi"]:
            raise PackError(f"style feature {feature}: weight must be >= 0 and lo != hi")
    if data.get("cluster", {}).get("min_span_hours", 1) <= 0:
        raise PackError("cluster.min_span_hours must be > 0")
    bl = data.get("baseline")
    if bl:
        from .baseline import METRICS
        if set(bl["mad_floor"]) != set(METRICS) or any(v <= 0 for v in bl["mad_floor"].values()):
            raise PackError(f"baseline.mad_floor needs a positive value for each of {', '.join(METRICS)}")
        if bl["min_docs"] < 2 or bl["min_population"] < 3 or bl["z_threshold"] <= 0:
            raise PackError("baseline needs min_docs >= 2, min_population >= 3 and z_threshold > 0")
    opts = data.get("options", {})
    nd = opts.get("near_dup")
    if nd:
        if nd["permutations"] % nd["bands"]:
            raise PackError("near_dup.bands must divide near_dup.permutations")
        if not 0 < nd["min_similarity"] <= 1:
            raise PackError("near_dup.min_similarity must be in (0, 1]")
    for sig, key in (("near_dup", "matches"), ("structure", "repeats")):
        r = opts.get(sig, {}).get(key)
        if r and r["lo"] == r["hi"]:
            raise PackError(f"{sig}.{key}: lo and hi must differ")
    for rule in data.get("lists", {}).get("patterns", []):
        try:
            re.compile(rule["regex"])
        except (re.error, KeyError) as e:
            raise PackError(f"invalid pattern rule {rule!r}: {e}") from e
    for band, ws in data["weights"].items():
        bad = [s for s, w in ws.items() if s not in KNOWN_SIGNALS or w < 0]
        if bad:
            raise PackError(f"weights[{band}] invalid entries: {', '.join(bad)}")


def load_pack_data(ref: str | Path) -> dict:
    """The validated pack as plain data, for tools that rewrite a pack (e.g. `crownscope fit`)."""
    path = Path(ref)
    if path.suffix in (".yml", ".yaml") or path.exists():
        text = path.read_text(encoding="utf-8")
    else:
        text = resources.files("crownscope.packs").joinpath(f"{ref}.yml").read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    validate(data)
    return data


def load_pack(ref: str | Path) -> Pack:
    """`ref` is a bundled pack name (blog, shopping) or a path to a YAML file."""
    data = load_pack_data(ref)
    return Pack(**{k: data[k] for k in Pack.__dataclass_fields__ if k in data})
