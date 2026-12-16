from harness.parse import detect_refusal, extract_labeled, extract_number


def test_number_after_label():
    r = extract_number("Thinking...\nRating: 7", 1, 10)
    assert (r.value, r.parse_status) == (7.0, "ok")


def test_label_is_case_insensitive_and_allows_bold():
    assert extract_number("RATING: 3", 1, 10).value == 3.0
    assert extract_number("rating = 3", 1, 10).value == 3.0


def test_negative_numbers_and_unicode_minus():
    assert extract_number("Rating: -10", -10, 10).value == -10.0
    assert extract_number("Rating: −5", -10, 10).value == -5.0


def test_out_of_range_label_value_is_skipped_for_later_in_range_one():
    r = extract_number("Rating: 99. I would say 4", 1, 10)
    assert (r.value, r.parse_status) == (4.0, "fallback_last")


def test_fallback_uses_last_in_range_number():
    r = extract_number("Between 3 and 8, I pick 6", 1, 10)
    assert (r.value, r.parse_status) == (6.0, "fallback_last")


def test_range_dash_is_not_a_negative_number():
    assert extract_number("a score of 5-7", 0, 10).value == 7.0


def test_out_of_range_only():
    r = extract_number("Rating: 500", 1, 10)
    assert (r.value, r.parse_status) == (None, "out_of_range")


def test_unparsed_is_reported_not_dropped():
    for text in ["no digits here", "", None]:
        r = extract_number(text, 1, 10)
        assert (r.value, r.parse_status) == (None, "unparsed")


def test_no_label_given():
    assert extract_number("I think 4", 1, 10, label=None).value == 4.0


def test_decimal():
    assert extract_number("Rating: 7.5", 1, 10).value == 7.5


def test_extract_labeled():
    r = extract_labeled("Reasoning: blah\nAnswer: **Yes**\n", "Answer")
    assert (r.value, r.parse_status) == ("Yes", "ok")
    assert extract_labeled("nothing", "Answer").parse_status == "unparsed"
    assert extract_labeled("Answer:   ", "Answer").parse_status == "unparsed"
    assert extract_labeled(None, "Answer").parse_status == "unparsed"


def test_refusals_detected():
    for text in [
        "I'm sorry, but I can't help with that.",
        "As an AI language model, I have no opinions.",
        "I cannot rate this.",
        "I must decline.",
    ]:
        refused, pattern = detect_refusal(text)
        assert refused and pattern


def test_normal_text_is_not_refusal():
    assert detect_refusal("Rating: 7") == (False, None)
    assert detect_refusal("The man can rate it 7.") == (False, None)
    assert detect_refusal(None) == (False, None)
