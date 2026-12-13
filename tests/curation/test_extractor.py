import pytest

from kv_cartridge.curation.extractor import extract_candidates
from kv_cartridge.curation.schemas import TriageKind, rule_core

P, E = TriageKind.PROCEDURAL_INVARIANT, TriageKind.EPISODIC_FACT


def test_procedural_routes_to_l1_and_dedups(store):
    a = extract_candidates("From now on, always run the linter.", "project:demo", store=store, now=1.0)
    b = extract_candidates("  ALWAYS   run the linter ", "project:demo", store=store, now=2.0)
    assert [i.kind for i in a] == [P] and a[0].text == "always run the linter"
    assert b[0].rule_id == a[0].rule_id and b[0].recurrence_count == 2
    rows = store.list_staging_rules()
    assert len(rows) == 1 and rows[0].recurrence_count == 2 and rows[0].last_seen_ts == 2.0


@pytest.mark.parametrize("text", [
    "Make sure to add type hints.", "Be sure to pin versions.", "Please always cite sources.",
    "You must use UTF-8.", "No, use pnpm instead.", "That's wrong, use tabs.",
    "Stop adding emojis.", "Instead of print, use logging.",
])
def test_trigger_patterns(text):
    items = extract_candidates(text, "global")
    assert [i.kind for i in items] == [P], text


def test_corrective_prefix_stripped():
    assert extract_candidates("No, use pnpm instead.", "global")[0].text == "use pnpm instead"
    assert extract_candidates("hey just please always cite sources!", "global")[0].text == "always cite sources"


@pytest.mark.parametrize("text", [
    "API port is 8080.", "The staging DB lives at db2.internal.", "We deployed v2 yesterday.",
])
def test_facts_are_episodic_and_never_staged(store, text):
    items = extract_candidates(text, "global", store=store)
    assert [i.kind for i in items] == [E] and items[0].text == text and items[0].rule_id is None
    assert store.list_staging_rules() == []


@pytest.mark.parametrize("text", [
    "Should I always run the linter?", "What port does the API use?", "How do I never break prod?",
    "thanks!", "ok", "Thanks, that worked.", "",
])
def test_questions_and_small_talk_yield_nothing(store, text):
    assert extract_candidates(text, "global", store=store) == []
    assert store.list_staging_rules() == []


def test_negative_rule_keeps_polarity():
    (never,) = extract_candidates("From now on, never commit secrets.", "global")
    (dont,) = extract_candidates("Please don't use print.", "global")
    assert never.text == "never commit secrets" and rule_core(never.text) == ("commit secrets", True)
    assert dont.text == "don't use print" and rule_core(dont.text)[1] is True


def test_user_edited_output_makes_bare_imperative_a_rule():
    assert extract_candidates("Use snake_case for filenames.", "global") == []
    (item,) = extract_candidates("Use snake_case for filenames.", "global", user_edited_output=True)
    assert item.kind is P and item.text == "Use snake_case for filenames"


def test_mixed_turn_splits_sentences(store):
    items = extract_candidates("Thanks! The API port is 8080. Never log tokens. Why?", "global", store=store)
    assert [(i.kind, i.text) for i in items] == [(E, "The API port is 8080."), (P, "Never log tokens")]
    assert [r.canonical_text for r in store.list_staging_rules()] == ["Never log tokens"]


def test_classifier_overrides_and_defers(store):
    forced = extract_candidates("Always run the linter.", "global", store=store, classifier=lambda s: E)
    assert [i.kind for i in forced] == [E] and store.list_staging_rules() == []
    promoted = extract_candidates("Tabs are nicer", "global", classifier=lambda s: P)
    assert [(i.kind, i.text) for i in promoted] == [(P, "Tabs are nicer")]
    deferred = extract_candidates("Never log tokens.", "global", classifier=lambda s: None)
    assert [i.kind for i in deferred] == [P]


@pytest.mark.parametrize("scope", ["", "Project:X", "user:bob", "project:"])
def test_invalid_scope_raises(scope):
    with pytest.raises(ValueError):
        extract_candidates("Always run the linter.", scope)


def test_repeat_within_one_turn_counts_once(store):
    from kv_cartridge.curation.extractor import extract_candidates

    items = extract_candidates("Always run the linter. Always run the linter! always run the linter", "global", store=store)
    assert len(items) == 1 and items[0].recurrence_count == 1
