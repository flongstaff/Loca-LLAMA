"""Extended unit tests for eval_benchmarks.py — covers edge cases not in test_eval_benchmarks.py."""

from __future__ import annotations

import math

import pytest

from loca_llama.eval_benchmarks import (
    _estimate_confidence,
    _extract_mc_answer,
    _gsm8k_extract_answer,
    _numbers_match,
    _verify_format,
    _verify_keywords,
    _verify_sections,
    _verify_sentence_count,
    _verify_word_count,
)


# =============================================================================
# _estimate_confidence — edge cases
# =============================================================================


class TestEstimateConfidenceExtended:
    def test_should_not_crash_on_empty_string(self):
        result = _estimate_confidence("")
        assert result == 1.0

    def test_should_return_high_confidence_for_definitive_statement(self):
        result = _estimate_confidence("The answer is definitively 42.")
        assert result == 1.0

    def test_should_count_multiple_hedges_in_one_sentence(self):
        result = _estimate_confidence("I think maybe probably the answer is 42.")
        # "i think" + "maybe" + "probably" = 3 hedges -> 1.0 - 0.6 = 0.4
        assert result == pytest.approx(0.4)

    def test_should_clamp_at_zero_not_go_negative(self):
        text = (
            "I think probably maybe not sure i believe "
            "might be possibly i guess it seems uncertain "
            "and also i think again"
        )
        result = _estimate_confidence(text)
        assert result == 0.0

    def test_should_match_hedge_as_substring_not_whole_word(self):
        # "rethinking" contains "i think" as a substring — the current
        # implementation uses `h in text` which is substring matching,
        # so "i think" inside "i was rethinking" will NOT match because
        # "i think" is not in "i was rethinking" (no space before "think").
        # But "rethinking is good" does not contain "i think".
        result = _estimate_confidence("Rethinking this is good.")
        assert result == 1.0

    def test_should_detect_hedge_phrase_embedded_naturally(self):
        # "i think" IS present as a substring in this text
        result = _estimate_confidence("Well, I think we should proceed.")
        assert result == pytest.approx(0.8)

    def test_should_handle_response_with_only_whitespace(self):
        result = _estimate_confidence("   \n\t  ")
        assert result == 1.0

    def test_should_handle_response_with_all_ten_hedges(self):
        text = (
            "I think probably maybe not sure i believe "
            "might be possibly i guess it seems uncertain"
        )
        result = _estimate_confidence(text)
        # 10 hedges * 0.2 = 2.0, clamped to max(0.0, 1.0 - 2.0) = 0.0
        assert result == 0.0

    def test_should_not_double_count_same_hedge_phrase(self):
        # "i think" appears twice but sum() counts occurrences of each
        # unique hedge phrase (using `h in text`), so "i think" is counted once
        result = _estimate_confidence("I think and then I think again.")
        assert result == pytest.approx(0.8)

    def test_should_ignore_hedges_inside_thinking_tags_only(self):
        text = "<think>I think probably maybe</think>The answer is certain."
        result = _estimate_confidence(text)
        assert result == 1.0


# =============================================================================
# _verify_word_count — combined min AND max constraints
# =============================================================================


class TestVerifyWordCountExtended:
    def test_should_return_true_when_count_equals_both_min_and_max(self):
        response = "exactly three words"
        assert _verify_word_count(response, {"min_word_count": 3, "max_word_count": 3}) is True

    def test_should_return_false_when_below_min_with_max_also_set(self):
        response = "two words"
        assert _verify_word_count(response, {"min_word_count": 5, "max_word_count": 10}) is False

    def test_should_return_false_when_above_max_with_min_also_set(self):
        response = "one two three four five six seven"
        assert _verify_word_count(response, {"min_word_count": 1, "max_word_count": 5}) is False

    def test_should_handle_empty_string_with_min_constraint(self):
        assert _verify_word_count("", {"min_word_count": 1}) is False

    def test_should_handle_empty_string_with_zero_min(self):
        assert _verify_word_count("", {"min_word_count": 0}) is True

    def test_should_handle_empty_string_with_max_constraint(self):
        assert _verify_word_count("", {"max_word_count": 10}) is True


# =============================================================================
# _verify_keywords — combined required AND forbidden
# =============================================================================


class TestVerifyKeywordsExtended:
    def test_should_pass_when_required_present_and_forbidden_absent(self):
        response = "The quick brown fox jumps over the lazy dog"
        result = _verify_keywords(response, {
            "keywords": ["fox", "dog"],
            "forbidden_words": ["cat", "hamster"],
        })
        assert result is True

    def test_should_fail_when_required_present_but_forbidden_also_present(self):
        response = "The fox chased the cat"
        result = _verify_keywords(response, {
            "keywords": ["fox"],
            "forbidden_words": ["cat"],
        })
        assert result is False

    def test_should_fail_when_required_missing_even_if_forbidden_absent(self):
        response = "The dog sleeps peacefully"
        result = _verify_keywords(response, {
            "keywords": ["cat"],
            "forbidden_words": ["hamster"],
        })
        assert result is False

    def test_should_handle_empty_response_with_required_keywords(self):
        assert _verify_keywords("", {"keywords": ["hello"]}) is False

    def test_should_handle_empty_response_with_forbidden_keywords(self):
        assert _verify_keywords("", {"forbidden_words": ["hello"]}) is True

    def test_should_detect_forbidden_word_as_substring(self):
        # "bad" is in "badger" — current implementation uses `fw.lower() in resp_lower`
        response = "The badger ran away"
        assert _verify_keywords(response, {"forbidden_words": ["bad"]}) is False


# =============================================================================
# _verify_format — boundary cases
# =============================================================================


class TestVerifyFormatExtended:
    def test_should_accept_json_wrapped_in_markdown_fences(self):
        response = '```json\n{"key": "value"}\n```'
        assert _verify_format(response, {"format": "json"}) is True

    def test_should_reject_json_with_trailing_comma(self):
        response = '{"key": "value",}'
        assert _verify_format(response, {"format": "json"}) is False

    def test_should_accept_json_array(self):
        response = '[1, 2, 3]'
        assert _verify_format(response, {"format": "json"}) is True

    def test_should_accept_bullet_points_using_unicode_bullet(self):
        response = "\u2022 item one\n\u2022 item two\n\u2022 item three"
        assert _verify_format(response, {"format": "bullet_points"}) is True

    def test_should_accept_mixed_bullet_styles_above_threshold(self):
        response = "- item one\n* item two\n\u2022 item three\nprose line"
        # 3/4 lines are bullets = 75% >= 50%
        assert _verify_format(response, {"format": "bullet_points"}) is True

    def test_should_reject_bullets_at_exactly_half_minus_one(self):
        # 1 bullet out of 3 lines = 33% < 50%
        response = "prose one\nprose two\n- one bullet"
        assert _verify_format(response, {"format": "bullet_points"}) is False

    def test_should_accept_bullets_at_exactly_half(self):
        # 2 bullets out of 4 lines = 50% >= 50%
        response = "- bullet one\n- bullet two\nprose one\nprose two"
        assert _verify_format(response, {"format": "bullet_points"}) is True

    def test_should_accept_numbered_list_with_paren_separator(self):
        response = "1) First\n2) Second\n3) Third"
        assert _verify_format(response, {"format": "numbered_list"}) is True

    def test_should_handle_empty_response_for_json(self):
        assert _verify_format("", {"format": "json"}) is False

    def test_should_handle_empty_response_for_bullet_points(self):
        # No lines after filtering empties -> 0 >= 0 * 0.5 is True (0 >= 0)
        assert _verify_format("", {"format": "bullet_points"}) is True

    def test_should_handle_single_line_bullet(self):
        response = "- single bullet"
        assert _verify_format(response, {"format": "bullet_points"}) is True


# =============================================================================
# _verify_sections — boundary cases
# =============================================================================


class TestVerifySectionsExtended:
    def test_should_pass_when_header_count_exactly_matches_required(self):
        response = "# Section 1\n\nContent.\n\n## Section 2\n\nMore."
        assert _verify_sections(response, {"num_sections": 2}) is True

    def test_should_fail_when_one_short_of_required(self):
        response = "# Only One\n\nContent here."
        assert _verify_sections(response, {"num_sections": 2}) is False

    def test_should_prefer_markdown_headers_over_bold_when_both_present(self):
        response = "# Real Header\n\n**Bold Header**\n\nContent."
        # Markdown headers found first -> count = 1, bold not checked
        assert _verify_sections(response, {"num_sections": 1}) is True

    def test_should_fall_back_to_bold_only_when_no_markdown_headers(self):
        response = "**Bold One**\n\nContent.\n\n**Bold Two**\n\nMore."
        assert _verify_sections(response, {"num_sections": 2}) is True

    def test_should_not_count_inline_bold_as_headers(self):
        # Bold text not at start of line should not match ^pattern
        response = "Some text with **inline bold** in the middle."
        assert _verify_sections(response, {"num_sections": 1}) is False

    def test_should_handle_zero_required_sections(self):
        response = "No headers at all."
        assert _verify_sections(response, {"num_sections": 0}) is True


# =============================================================================
# _verify_sentence_count — extended
# =============================================================================


class TestVerifySentenceCountExtended:
    def test_should_handle_combined_min_and_max_constraints(self):
        response = "One. Two. Three."
        assert _verify_sentence_count(
            response, {"min_sentence_count": 2, "max_sentence_count": 4}
        ) is True

    def test_should_fail_when_below_min_with_max_also_set(self):
        response = "Just one."
        assert _verify_sentence_count(
            response, {"min_sentence_count": 3, "max_sentence_count": 5}
        ) is False

    def test_should_fail_when_above_max_with_min_also_set(self):
        response = "A. B. C. D. E. F."
        assert _verify_sentence_count(
            response, {"min_sentence_count": 1, "max_sentence_count": 3}
        ) is False

    def test_should_handle_empty_string(self):
        assert _verify_sentence_count("", {"min_sentence_count": 1}) is False

    def test_should_split_on_multiple_punctuation_marks(self):
        response = "Wow!! Really?! Yes."
        # Splits on [.!?]+ so "Wow", "Really", "Yes" = 3 sentences
        result = _verify_sentence_count(response, {"min_sentence_count": 3})
        assert result is True


# =============================================================================
# _gsm8k_extract_answer — extended edge cases
# =============================================================================


class TestGsm8kExtractAnswerExtended:
    def test_should_extract_answer_with_approximately_qualifier(self):
        assert _gsm8k_extract_answer("The answer is approximately 3.14") == "3.14"

    def test_should_extract_last_number_from_multiline_response(self):
        text = "Step 1: 10 items\nStep 2: 20 items\nStep 3: 30 items"
        assert _gsm8k_extract_answer(text) == "30"

    def test_should_handle_answer_with_large_comma_separated_number(self):
        assert _gsm8k_extract_answer("#### 1,234,567") == "1234567"

    def test_should_handle_zero_answer(self):
        assert _gsm8k_extract_answer("#### 0") == "0"

    def test_should_handle_decimal_only_answer(self):
        assert _gsm8k_extract_answer("#### 0.5") == "0.5"

    def test_should_handle_text_with_no_digits_at_all(self):
        assert _gsm8k_extract_answer("There are no numeric values here") is None

    def test_should_not_extract_numbers_embedded_in_words(self):
        # The regex uses (?<![a-zA-Z]) lookbehind, so "abc123" should not match
        result = _gsm8k_extract_answer("The variable abc123 is used")
        assert result is None or result != "123"

    def test_should_handle_multiline_thinking_tags(self):
        text = (
            "<think>\nLet me think step by step.\n"
            "First 100, then 200, total 300.\n</think>\n"
            "#### 300"
        )
        assert _gsm8k_extract_answer(text) == "300"

    def test_should_extract_from_therefore_colon_pattern(self):
        assert _gsm8k_extract_answer("Therefore: 55") == "55"


# =============================================================================
# _extract_mc_answer — extended edge cases
# =============================================================================


class TestExtractMcAnswerExtended:
    def test_should_return_none_for_empty_string(self):
        assert _extract_mc_answer("", ["A", "B", "C", "D"]) is None

    def test_should_return_none_for_whitespace_only(self):
        assert _extract_mc_answer("   \n\t  ", ["A", "B", "C", "D"]) is None

    def test_should_return_none_when_response_has_no_valid_letter(self):
        assert _extract_mc_answer("Some random text with no letters matching", ["X", "Y", "Z"]) is None

    def test_should_handle_thinking_tags_with_wrong_answer_inside(self):
        text = "<think>The answer might be A or B</think>C"
        assert _extract_mc_answer(text, ["A", "B", "C", "D"]) == "C"

    def test_should_handle_letter_e_as_valid_label(self):
        assert _extract_mc_answer("E", ["A", "B", "C", "D", "E"]) == "E"

    def test_should_extract_from_is_the_best_answer_phrase(self):
        assert _extract_mc_answer("A is the best answer here", ["A", "B", "C", "D"]) == "A"

    def test_should_extract_from_is_the_right_answer_phrase(self):
        assert _extract_mc_answer("D is the right answer", ["A", "B", "C", "D"]) == "D"

    def test_should_handle_answer_colon_format(self):
        assert _extract_mc_answer("The answer: B", ["A", "B", "C", "D"]) == "B"

    def test_should_prefer_earlier_pattern_over_later_fallback(self):
        # "B) is correct" matches the letter-paren pattern first
        assert _extract_mc_answer("B) is correct", ["A", "B", "C", "D"]) == "B"

    def test_should_handle_response_with_only_invalid_json(self):
        assert _extract_mc_answer("{invalid json}", ["A", "B", "C", "D"]) is None

    def test_should_handle_numeric_labels_in_answer_is_pattern(self):
        # "answer is 2" won't match the [A-E] regex, falls to standalone scan
        result = _extract_mc_answer("The answer is 2", ["1", "2", "3", "4"])
        assert result == "2"


# =============================================================================
# _numbers_match — extended edge cases
# =============================================================================


class TestNumbersMatchExtended:
    def test_should_match_very_large_equal_numbers(self):
        assert _numbers_match("999999999999", "999999999999") is True

    def test_should_not_match_very_large_different_numbers(self):
        assert _numbers_match("999999999999", "999999999998") is False

    def test_should_handle_scientific_notation_strings(self):
        # float("1e3") = 1000.0, float("1000") = 1000.0
        assert _numbers_match("1e3", "1000") is True

    def test_should_handle_negative_scientific_notation(self):
        assert _numbers_match("-1e2", "-100") is True

    def test_should_not_match_nan_strings(self):
        # float("nan") is valid, abs(NaN - NaN) is NaN, NaN < 0.01 is False
        # No ValueError raised so string fallback is never reached
        result = _numbers_match("nan", "nan")
        assert result is False

    def test_should_not_match_inf_with_itself(self):
        # float("inf") is valid, abs(inf - inf) is NaN, NaN < 0.01 is False
        result = _numbers_match("inf", "inf")
        assert result is False

    def test_should_not_match_inf_and_negative_inf(self):
        result = _numbers_match("inf", "-inf")
        # abs(inf - (-inf)) = inf which is not < 0.01, falls to string compare
        # "inf" != "-inf"
        assert result is False

    def test_should_handle_leading_zeros(self):
        assert _numbers_match("007", "7") is True

    def test_should_handle_trailing_zeros_in_decimal(self):
        assert _numbers_match("1.00", "1.0") is True

    def test_should_fall_back_to_string_compare_for_mixed_content(self):
        assert _numbers_match("$42", "$42") is True

    def test_should_fail_string_compare_for_different_mixed_content(self):
        assert _numbers_match("$42", "$43") is False
