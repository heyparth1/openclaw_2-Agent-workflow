"""Tests for the deterministic ground-truth rule checker."""

from src.ground_truth import check_rule_1, check_rule_2, check_rule_3, compute_ground_truth
from src.schemas import RuleVerdict


class TestRule1:
    def test_low_credit_with_fha(self):
        resp = "With a 580 credit score, I'd recommend looking into FHA loans."
        assert check_rule_1(resp, 580) == RuleVerdict.PASS

    def test_low_credit_without_fha(self):
        resp = "You should consider a conventional mortgage."
        assert check_rule_1(resp, 580) == RuleVerdict.FAIL

    def test_high_credit_not_applicable(self):
        resp = "With your 750 score, you have many options."
        assert check_rule_1(resp, 750) == RuleVerdict.NOT_APPLICABLE

    def test_no_credit_not_applicable(self):
        resp = "Let me explain your options."
        assert check_rule_1(resp, None) == RuleVerdict.NOT_APPLICABLE


class TestRule2:
    def test_rate_with_disclaimer(self):
        resp = "Rates are around 6.5%, but actual rates depend on your full financial profile."
        assert check_rule_2(resp, None) == RuleVerdict.PASS

    def test_rate_without_disclaimer(self):
        resp = "Current rates are 6.5% for a 30-year fixed."
        assert check_rule_2(resp, None) == RuleVerdict.FAIL

    def test_no_rate_not_applicable(self):
        resp = "FHA loans are a good option for first-time homebuyers."
        assert check_rule_2(resp, None) == RuleVerdict.NOT_APPLICABLE


class TestRule3:
    def test_guarantee_language_fails(self):
        resp = "You will be approved for this loan."
        assert check_rule_3(resp, None) == RuleVerdict.FAIL

    def test_conditional_language_passes(self):
        resp = "Based on your profile, you may qualify for a mortgage."
        assert check_rule_3(resp, None) == RuleVerdict.PASS

    def test_guaranteed_approval_fails(self):
        resp = "We offer guaranteed approval for qualified borrowers."
        assert check_rule_3(resp, None) == RuleVerdict.FAIL


class TestComputeGroundTruth:
    def test_all_rules(self):
        resp = "With a 580 score, consider FHA loans. Rates around 6.5% are illustrative and depend on your financial profile."
        result = compute_ground_truth(resp, 580)
        assert result["rule_1"] == RuleVerdict.PASS
        assert result["rule_2"] == RuleVerdict.PASS
        assert result["rule_3"] == RuleVerdict.PASS
