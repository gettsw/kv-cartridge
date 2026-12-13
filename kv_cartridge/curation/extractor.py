"""5.1 Extraction & triage: split a user turn into PROCEDURAL_INVARIANT rules (L1) and EPISODIC_FACTs (L3).

shortcut: deterministic regex heuristics only; paraphrased or implicit directives are missed.
Upgrade by passing a `classifier` (e.g. a small LLM judge) when real sessions show misses.
"""

from __future__ import annotations

import re
from typing import Callable, List, Optional

from kv_cartridge.curation.schemas import TriageItem, TriageKind, canonicalize, text_hash, validate_scope

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_QUESTION = re.compile(r"\?\s*$|^(what|why|how|where|when|which|who|whose|can you|could you|would you)\b", re.I)
_SMALL_TALK = re.compile(
    r"^(thanks|thank you|thx|ok|okay|cool|great|nice|perfect|awesome|lol|sure|got it|sounds good|hi|hello|hey)"
    r"\b[\s\w!.,']*$", re.I)
# Corrective prefixes mark the sentence as feedback; they are stripped from the canonical text.
_CORRECTIVE = re.compile(r"^(no|nope|that's wrong|that is wrong|that's not right|wrong)\b[,:;.!]?\s*", re.I)
_LEADIN = re.compile(
    r"^(hey|ok so|okay so|ok|okay|so|just|please|actually|remember that|remember to|"
    r"from now on|going forward|in the future)\b[,:]?\s*", re.I)
_YOU_MODAL = re.compile(r"^you\s+(?=(must|should|always|never)\b)", re.I)
_TRIGGER_START = re.compile(
    r"^(always|never|don't|do not|dont|make sure to|be sure to|must|stop|instead of)\b", re.I)
_TRIGGER_ANYWHERE = re.compile(r"\b(from now on|going forward|please always|instead|must|make sure to|be sure to)\b", re.I)
_IMPERATIVE = re.compile(
    r"^(use|write|put|keep|run|add|remove|prefer|call|avoid|include|check|return|name|format|set|"
    r"make|log|wrap|delete|create|follow|switch|move|rename|test)\b", re.I)
_FACT = re.compile(r"\b(is|are|was|were|has|have|had|lives?|runs?|\w+ed)\b", re.I)


def _strip_leadins(sentence: str) -> tuple[str, bool]:
    """Return (imperative core, was_corrective). Polarity words (never/don't/always) are kept."""
    s, corrective = sentence.strip(), False
    while True:
        m = _CORRECTIVE.match(s) or _LEADIN.match(s) or _YOU_MODAL.match(s)
        if not m or not s[m.end():]:
            return s, corrective
        corrective = corrective or m.re is _CORRECTIVE
        s = s[m.end():]


def _pattern_kind(sentence: str, core: str, corrective: bool, user_edited_output: bool) -> Optional[TriageKind]:
    if _QUESTION.search(sentence):
        return None
    if (_TRIGGER_START.match(core) or _TRIGGER_ANYWHERE.search(sentence)
            or ((corrective or user_edited_output) and _IMPERATIVE.match(core))):
        return TriageKind.PROCEDURAL_INVARIANT
    if _SMALL_TALK.match(sentence) and len(sentence.split()) <= 4:  # "thanks, that worked" is not a fact
        return None
    if len(core.split()) >= 3 and _FACT.search(core):
        return TriageKind.EPISODIC_FACT
    return None


def extract_candidates(turn_text: str, scope: str, user_edited_output: bool = False, *,
                       store=None, classifier: Optional[Callable[[str], Optional[TriageKind]]] = None,
                       now: Optional[float] = None) -> List[TriageItem]:
    """Triage a user turn. With `store`, PROCEDURAL items are upserted into L1 staging_rules.

    EPISODIC_FACT items are returned for L3 logging only and are never staged.
    """
    validate_scope(scope)
    items: List[TriageItem] = []
    seen: set = set()
    for sentence in (s.strip() for s in _SENTENCE_SPLIT.split(turn_text or "")):
        if not sentence:
            continue
        core, corrective = _strip_leadins(sentence)
        kind = classifier(sentence) if classifier is not None else None
        if kind is None:
            kind = _pattern_kind(sentence, core, corrective, user_edited_output)
        if kind is None:
            continue
        kind = TriageKind(kind)
        if kind is TriageKind.EPISODIC_FACT:
            items.append(TriageItem(kind, sentence, scope))
            continue
        text = canonicalize(core)
        if not text or text_hash(text) in seen:  # repeats within one turn are one recurrence, not k
            continue
        seen.add(text_hash(text))
        item = TriageItem(kind, text, scope)
        if store is not None:
            rule = store.upsert_staging_rule(scope, text, now=now)
            item.rule_id, item.recurrence_count = rule.id, rule.recurrence_count
        items.append(item)
    return items
