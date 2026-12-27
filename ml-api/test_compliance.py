"""Unit tests for deterministic Legal Metrology compliance checker (Phase 4)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compliance import check_compliance  # noqa: E402


def _by_id(report):
    return {r["id"]: r for r in report["rules"]}


def _full_compliant_entities():
    return {
        "manufacturer": {"status": "PRESENT", "value": "Nestle India Limited"},
        "address": {"status": "PRESENT", "value": "100/101 World Trade Centre, Barakhamba Lane, New Delhi 110001"},
        "product_name": {"status": "PRESENT", "value": "MAGGI 2-Minute Noodles"},
        "net_quantity": {"status": "PRESENT", "value": "70", "unit": "g"},
        "mrp": {"status": "PRESENT", "value": "14.00", "currency": "INR"},
        "manufacturing_date": {"status": "PRESENT", "value": "10/2024"},
        "best_before": {"status": "PRESENT", "value": "9 Months from manufacture"},
        "customer_care": {"status": "PRESENT", "value": "1800 103 1947 / wecare@in.nestle.com"},
        "country_of_origin": {"status": "PRESENT", "value": "India"},
    }


def test_fully_compliant_label():
    text = (
        "MAGGI 2-MINUTE NOODLES\n"
        "MRP INR 14.00 (incl. of all taxes)\n"
        "USP: Rs. 0.20 per g\n"
        "CUSTOMER CARE: 1800 103 1947 wecare@in.nestle.com\n"
    )
    report = check_compliance(_full_compliant_entities(), cleaned_text=text)
    assert report["overall_status"] == "PASS"
    assert report["completeness_score"] == 100.0
    assert report["failed"] == 0
    assert report["passed"] == 10
    assert report["total_applicable"] == 10


def test_missing_tax_wording_and_usp_fail():
    text = "MAGGI NOODLES\nMRP INR 14.00\nCUSTOMER CARE: 1800 103 1947 wecare@in.nestle.com"
    report = check_compliance(_full_compliant_entities(), cleaned_text=text)
    rules = _by_id(report)
    assert rules["rule_6_1_e_mrp"]["status"] == "fail"
    assert "taxes" in rules["rule_6_1_e_mrp"]["reason"].lower()
    assert rules["rule_6_11_unit_sale_price"]["status"] == "fail"
    assert report["overall_status"] == "FAIL"
    assert report["completeness_score"] == 80.0


def test_usp_exempt_for_one_base_unit():
    entities = _full_compliant_entities()
    entities["net_quantity"] = {"status": "PRESENT", "value": "1", "unit": "kg"}
    text = "MRP INR 120.00 inclusive of all taxes\n1800 103 1947 help@example.com"
    report = check_compliance(entities, cleaned_text=text)
    rules = _by_id(report)
    assert rules["rule_6_11_unit_sale_price"]["status"] == "not_applicable"
    assert report["overall_status"] == "PASS"
    assert report["not_applicable"] == 1
    assert report["completeness_score"] == 100.0


def test_non_standard_unit_flagged_uncertain():
    entities = _full_compliant_entities()
    entities["net_quantity"] = {"status": "PRESENT", "value": "250", "unit": "gms"}
    text = "MRP INR 50.00 incl. of all taxes\nINR 0.20/g\n1800 103 1947 care@example.com"
    report = check_compliance(entities, cleaned_text=text)
    nq_rule = _by_id(report)["rule_6_1_c_net_quantity"]
    assert nq_rule["status"] == "pass"
    assert nq_rule["uncertain"] is True
    assert "g" in nq_rule["note"]


def test_invalid_net_quantity_and_negative_mrp():
    entities = _full_compliant_entities()
    entities["net_quantity"] = {"status": "PRESENT", "value": "0", "unit": "g"}
    entities["mrp"] = {"status": "PRESENT", "value": "-10", "currency": "INR"}
    text = "MRP INR -10 incl. of all taxes\nRs 0.10 per g"
    rules = _by_id(check_compliance(entities, cleaned_text=text))
    assert rules["rule_6_1_c_net_quantity"]["status"] == "fail"
    assert rules["rule_6_1_e_mrp"]["status"] == "fail"


def test_consumer_care_requires_phone_and_email():
    entities = _full_compliant_entities()
    entities["customer_care"] = {"status": "PRESENT", "value": "1800 103 1947"}
    rules_no_email = _by_id(check_compliance(entities, cleaned_text="1800 103 1947"))
    assert rules_no_email["rule_6_2_consumer_care"]["status"] == "fail"
    assert "email" in rules_no_email["rule_6_2_consumer_care"]["reason"].lower()

    entities["customer_care"] = {"status": "PRESENT", "value": "help@example.com"}
    rules_no_phone = _by_id(check_compliance(entities, cleaned_text="help@example.com"))
    assert rules_no_phone["rule_6_2_consumer_care"]["status"] == "fail"
    assert "phone" in rules_no_phone["rule_6_2_consumer_care"]["reason"].lower()


def test_imported_country_of_origin_rule():
    entities = _full_compliant_entities()
    entities["country_of_origin"] = {"status": "MISSING", "value": None}

    # Explicit imported flag -> fail
    r_imp = _by_id(check_compliance(entities, is_imported=True))
    assert r_imp["rule_6_1_aa_country_of_origin"]["status"] == "fail"

    # Implicit "Imported by" cue in OCR text -> fail
    r_cue = _by_id(check_compliance(entities, cleaned_text="Imported by XYZ Traders Pvt Ltd"))
    assert r_cue["rule_6_1_aa_country_of_origin"]["status"] == "fail"

    # Explicit domestic flag -> not_applicable
    r_dom = _by_id(check_compliance(entities, is_imported=False))
    assert r_dom["rule_6_1_aa_country_of_origin"]["status"] == "not_applicable"
    assert r_dom["rule_6_1_aa_country_of_origin"]["uncertain"] is False

    # Unknown -> not_applicable with uncertain flag
    r_unk = _by_id(check_compliance(entities, cleaned_text="Manufactured in Pune"))
    assert r_unk["rule_6_1_aa_country_of_origin"]["status"] == "not_applicable"
    assert r_unk["rule_6_1_aa_country_of_origin"]["uncertain"] is True


def test_best_before_consumable_flags():
    entities = _full_compliant_entities()
    entities["best_before"] = {"status": "MISSING", "value": None}

    r_food = _by_id(check_compliance(entities, is_consumable=True))
    assert r_food["rule_6_1_da_best_before"]["status"] == "fail"

    r_nonfood = _by_id(check_compliance(entities, is_consumable=False))
    assert r_nonfood["rule_6_1_da_best_before"]["status"] == "not_applicable"

    r_unknown = _by_id(check_compliance(entities))
    assert r_unknown["rule_6_1_da_best_before"]["status"] == "not_applicable"
    assert r_unknown["rule_6_1_da_best_before"]["uncertain"] is True


def test_date_formats():
    entities = _full_compliant_entities()
    for good_date in ("10/2024", "Oct 2024", "2024-10", "15/08/2025", "03/25"):
        entities["manufacturing_date"] = {"status": "PRESENT", "value": good_date}
        r = _by_id(check_compliance(entities))
        assert r["rule_6_1_d_mfg_date"]["status"] == "pass", f"Failed on {good_date}"

    entities["manufacturing_date"] = {"status": "PRESENT", "value": "invalid-date"}
    r_bad = _by_id(check_compliance(entities))
    assert r_bad["rule_6_1_d_mfg_date"]["status"] == "fail"


def test_empty_entities_score_zero():
    report = check_compliance({})
    assert report["overall_status"] == "FAIL"
    assert report["completeness_score"] == 0.0
    assert report["passed"] == 0


if __name__ == "__main__":
    test_fully_compliant_label()
    test_missing_tax_wording_and_usp_fail()
    test_usp_exempt_for_one_base_unit()
    test_non_standard_unit_flagged_uncertain()
    test_invalid_net_quantity_and_negative_mrp()
    test_consumer_care_requires_phone_and_email()
    test_imported_country_of_origin_rule()
    test_best_before_consumable_flags()
    test_date_formats()
    test_empty_entities_score_zero()
    print("COMPLIANCE_TESTS_OK")
