from paperlens.vocab_expansion import VocabExpander, build_mapping


def _row(cui, term, professional, consumer, score="0.5", disparaged="no"):
    row = [cui, term, professional, consumer, "", "no", "no", disparaged, "", "", "", score]
    return row + ["", "", ""]


ROWS = [
    _row("C1", "myocardial infarction", "myocardial infarction", "heart attack", "0.55"),
    _row("C1", "heart attack", "myocardial infarction", "heart attack", "0.9"),
    _row("C2", "persons", "persons", "people", "1"),
    _row("C3", "cold temperature", "cold temperature", "cold", "0.4"),
    _row("C4", "common cold", "common cold", "cold", "0.4"),
    _row("C5", "attack heart", "myocardial infarction", "heart attack", "0.5", disparaged="yes"),
    _row("C6", "more (qualifier value)", "more (qualifier value)", "more", "-1"),
    _row("C7", "hemorrhage", "hemorrhage", "bleeding", "0.67"),
]


def test_mapping_keeps_unfamiliar_professional_names_only():
    mapping = build_mapping(ROWS)
    assert mapping[("heart", "attack")] == "myocardial infarction"
    assert mapping[("heart", "attacks")] == "myocardial infarction"
    assert ("people",) not in mapping  # "persons" is an everyday word
    assert ("more",) not in mapping  # unscored UMLS bookkeeping name
    assert ("cold",) not in mapping  # ambiguous: two concepts


def test_expand_appends_professional_terms_and_keeps_query():
    expander = VocabExpander(build_mapping(ROWS))
    expanded, additions = expander.expand("Aspirin lowers the risk of heart attacks and bleeding.")
    assert expanded.startswith("Aspirin lowers the risk of heart attacks and bleeding.")
    assert additions == ["myocardial infarction", "hemorrhage"]


def test_expand_skips_words_already_present():
    expander = VocabExpander(build_mapping(ROWS))
    assert expander.expand("bleeding hemorrhage") == ("bleeding hemorrhage", [])
    assert expander.expand("No lay words here.") == ("No lay words here.", [])
