"""
Deterministic Legal Metrology (Packaged Commodities) Rules, 2011 compliance checker.

All pass/fail/not_applicable decisions are made strictly in Python using rules
and regexes — never by the LLM.

References verified against official Ministry of Consumer Affairs / Legal Metrology
Rules, 2011 and amendments (2021/2022/2023 effective 2024, and ongoing through 2026):
- Rule 6(1)(a) : Name and address of manufacturer / packer / importer
- Rule 6(1)(aa): Country of origin / manufacture / assembly (mandatory for imports)
- Rule 6(1)(b) : Common or generic name of the commodity
- Rule 6(1)(c) : Net quantity in standard units of weight/measure/count
- Rule 6(1)(d) : Month and year of manufacture (amendments removed generic pack/import ambiguity for general goods; spare parts/electronics relaxed effective Jan 1, 2024)
- Rule 6(1)(da): Best before / use by date (for commodities that may become unfit for human consumption; FSSAI governs food-specific shelf life)
- Rule 6(1)(e) : Retail Sale Price (MRP) in Indian currency, inclusive of all taxes
- Rule 6(2)    : Consumer care details (name/address of office, phone/toll-free, email)
- Rule 6(11)   : Unit Sale Price (USP) rounded to 2 decimal places; exempt if MRP == USP

Note: Font-size rules, Principal Display Panel placement, over-stickering prohibition
(Rule 6(3)), and product-category exemptions (e.g., combo packs, alcoholic beverages,
industrial/institutional packages) cannot be reliably determined from OCR text alone
and are explicitly flagged.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


# Standard SI/count units mapped to (canonical_unit, category, base_threshold_for_usp)
# category: "weight" | "volume" | "length" | "count"
STANDARD_UNITS: Dict[str, Tuple[str, str, bool]] = {
    "g": ("g", "weight", True),
    "kg": ("kg", "weight", True),
    "mg": ("mg", "weight", False),
    "ml": ("ml", "volume", True),
    "l": ("l", "volume", True),
    "cm": ("cm", "length", True),
    "m": ("m", "length", True),
    "mm": ("mm", "length", False),
    "n": ("N", "count", True),
    "u": ("U", "count", True),
    "pc": ("pc", "count", True),
    "pcs": ("pcs", "count", True),
    "unit": ("unit", "count", True),
    "units": ("unit", "count", True),
    "no": ("N", "count", True),
    "nos": ("N", "count", True),
    "number": ("N", "count", True),
}

NON_STANDARD_UNIT_ALIASES: Dict[str, str] = {
    "gm": "g",
    "gms": "g",
    "gram": "g",
    "grams": "g",
    "kgs": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "ltr": "l",
    "litre": "l",
    "liter": "l",
    "litres": "l",
    "liters": "l",
    "millilitre": "ml",
    "milliliter": "ml",
    "cms": "cm",
    "mtr": "m",
    "meter": "m",
    "metre": "m",
}

TAX_INCLUSIVE_PATTERN = re.compile(
    r"\b(?:incl(?:usive|\.)?\s*(?:of\s*)?all\s*tax(?:es)?|inclusive\s*of\s*tax(?:es)?|all\s*taxes?\s*incl(?:uded|\.)?)\b",
    re.IGNORECASE,
)

EMAIL_PATTERN = re.compile(
    r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b"
)

PHONE_PATTERN = re.compile(
    r"(?<!\d)(?:1800[\s-]?\d{3}[\s-]?\d{4}|\+?91[\s-]?\d{5}[\s-]?\d{5}|0\d{2,4}[\s-]?\d{6,8}|[6-9]\d{9})(?!\d)"
)

PIN_CODE_PATTERN = re.compile(r"\b[1-9]\d{5}\b")

IMPORTER_CUE_PATTERN = re.compile(
    r"\b(?:imported\s+by|importer|mktd\.?\s*&\s*imported)\b",
    re.IGNORECASE,
)

MONTH_NAMES = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)

DATE_PATTERNS = [
    # DD/MM/YYYY or DD-MM-YYYY
    re.compile(r"\b(0?[1-9]|[12]\d|3[01])[/\-.](0?[1-9]|1[0-2])[/\-.]((?:19|20)\d{2}|\d{2})\b"),
    # MM/YYYY or MM-YYYY
    re.compile(r"\b(0?[1-9]|1[0-2])[/\-.]((?:19|20)\d{2})\b"),
    # YYYY-MM
    re.compile(r"\b((?:19|20)\d{2})[/\-.](0?[1-9]|1[0-2])\b"),
    # MMM YYYY or DD MMM YYYY
    re.compile(rf"\b(?:(0?[1-9]|[12]\d|3[01])[\s\-]+)?{MONTH_NAMES}[\s\-.,']+((?:19|20)\d{{2}}|\d{{2}})\b", re.IGNORECASE),
    # MM/YY
    re.compile(r"\b(0?[1-9]|1[0-2])/(\d{2})\b"),
]

SHELF_LIFE_DURATION_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:day|days|week|weeks|month|months|mon|yr|yrs|year|years)\b",
    re.IGNORECASE,
)

USP_PATTERN = re.compile(
    r"(?:₹|rs\.?|inr)\s*\d+(?:\.\d{1,4})?\s*(?:/|per\s*)\s*(\d*\s*(?:kg|g|gm|gms|ml|l|ltr|cm|m|pc|pcs|unit|units|n|u))\b",
    re.IGNORECASE,
)

USP_LABEL_PATTERN = re.compile(
    r"\b(?:usp|unit\s*sale\s*price)\s*[:\-]?\s*(?:₹|rs\.?|inr)?\s*\d+(?:\.\d{1,4})?\s*(?:/|per\s*)?\s*(?:kg|g|ml|l|cm|m|pc|pcs|unit|n|u)?\b",
    re.IGNORECASE,
)


def _rule_result(
    rule_id: str,
    citation: str,
    label: str,
    field: str,
    status: str,
    reason: str,
    evidence: Optional[str] = None,
    uncertain: bool = False,
    note: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "id": rule_id,
        "citation": citation,
        "label": label,
        "field": field,
        "status": status,  # "pass" | "fail" | "not_applicable"
        "reason": reason,
        "evidence": evidence,
        "uncertain": uncertain,
        "note": note,
    }


def _entity(entities: Dict[str, Any], key: str) -> Dict[str, Any]:
    item = entities.get(key)
    return item if isinstance(item, dict) else {"status": "MISSING", "value": None}


def _is_present(item: Dict[str, Any]) -> bool:
    status = str(item.get("status", "MISSING")).upper()
    val = item.get("value")
    return status == "PRESENT" and val is not None and str(val).strip() != ""


def _parse_positive_number(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    cleaned = str(raw).replace(",", "")
    match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    if not match:
        return None
    try:
        num = float(match.group(0))
    except ValueError:
        return None
    return num if num > 0 else None


def _normalize_quantity_unit(raw_unit: Any) -> Tuple[Optional[str], Optional[str], bool]:
    """Return (canonical_unit, category, is_non_standard_spelling)."""
    if raw_unit is None:
        return None, None, False
    u = re.sub(r"[\s.]+", "", str(raw_unit)).lower()
    if not u:
        return None, None, False
    if u in STANDARD_UNITS:
        canon, cat, _ = STANDARD_UNITS[u]
        return canon, cat, False
    if u in NON_STANDARD_UNIT_ALIASES:
        mapped = NON_STANDARD_UNIT_ALIASES[u]
        canon, cat, _ = STANDARD_UNITS[mapped]
        return canon, cat, True
    return u, None, True


def _has_valid_date(text: str) -> bool:
    for pattern in DATE_PATTERNS:
        if pattern.search(text):
            return True
    return False


def _expected_usp_unit(qty: Optional[float], canon_unit: Optional[str], category: Optional[str]) -> Optional[str]:
    if qty is None or not canon_unit or not category:
        return None
    if category == "weight":
        grams = qty * 1000.0 if canon_unit == "kg" else (qty / 1000.0 if canon_unit == "mg" else qty)
        return "kg" if grams >= 1000.0 else "g"
    if category == "volume":
        ml = qty * 1000.0 if canon_unit == "l" else qty
        return "l" if ml >= 1000.0 else "ml"
    if category == "length":
        cm = qty * 100.0 if canon_unit == "m" else (qty / 10.0 if canon_unit == "mm" else qty)
        return "m" if cm >= 100.0 else "cm"
    if category == "count":
        return "unit"
    return None


def _is_usp_exempt_by_unit_equality(qty: Optional[float], canon_unit: Optional[str]) -> bool:
    """Under Rule 6(11) proviso, USP is not required when MRP equals USP (i.e., 1 base unit)."""
    if qty is None or not canon_unit:
        return False
    return abs(qty - 1.0) < 1e-9 and canon_unit in {"g", "kg", "ml", "l", "cm", "m", "N", "U", "pc", "pcs", "unit"}


def check_compliance(
    entities: Dict[str, Any],
    raw_text: str = "",
    cleaned_text: str = "",
    is_imported: Optional[bool] = None,
    is_consumable: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Evaluate extracted commodity declarations against Indian Legal Metrology
    (Packaged Commodities) Rules, 2011 (as amended).
    """
    full_text = "\n".join(part for part in [cleaned_text, raw_text] if part).strip()
    rules: List[Dict[str, Any]] = []

    # 1. Rule 6(1)(a) - Manufacturer / Packer / Importer Name
    mfr = _entity(entities, "manufacturer")
    if _is_present(mfr) and len(str(mfr["value"]).strip()) >= 2:
        rules.append(_rule_result(
            "rule_6_1_a_name",
            "Rule 6(1)(a)",
            "Manufacturer / Packer / Importer Name",
            "manufacturer",
            "pass",
            "Name of manufacturer/packer/importer is declared.",
            evidence=str(mfr["value"]).strip(),
        ))
    else:
        rules.append(_rule_result(
            "rule_6_1_a_name",
            "Rule 6(1)(a)",
            "Manufacturer / Packer / Importer Name",
            "manufacturer",
            "fail",
            "Name of the manufacturer, packer, or importer is missing or incomplete.",
        ))

    # 2. Rule 6(1)(a) - Complete Address
    addr = _entity(entities, "address")
    if _is_present(addr):
        addr_val = str(addr["value"]).strip()
        has_pin = bool(PIN_CODE_PATTERN.search(addr_val))
        if len(addr_val) >= 10:
            note = None if has_pin else "No 6-digit Indian PIN code detected; verify address completeness manually."
            rules.append(_rule_result(
                "rule_6_1_a_address",
                "Rule 6(1)(a)",
                "Manufacturer / Packer / Importer Address",
                "address",
                "pass",
                "Registered address is declared." + (" (Includes PIN code.)" if has_pin else ""),
                evidence=addr_val,
                uncertain=not has_pin,
                note=note,
            ))
        else:
            rules.append(_rule_result(
                "rule_6_1_a_address",
                "Rule 6(1)(a)",
                "Manufacturer / Packer / Importer Address",
                "address",
                "fail",
                "Address appears too short to be a complete postal address.",
                evidence=addr_val,
            ))
    else:
        rules.append(_rule_result(
            "rule_6_1_a_address",
            "Rule 6(1)(a)",
            "Manufacturer / Packer / Importer Address",
            "address",
            "fail",
            "Complete address of the manufacturer, packer, or importer is missing.",
        ))

    # 3. Rule 6(1)(b) - Common / Generic Product Name
    prod = _entity(entities, "product_name")
    if _is_present(prod) and len(str(prod["value"]).strip()) >= 2:
        rules.append(_rule_result(
            "rule_6_1_b_product_name",
            "Rule 6(1)(b)",
            "Common / Generic Product Name",
            "product_name",
            "pass",
            "Product name is declared.",
            evidence=str(prod["value"]).strip(),
        ))
    else:
        rules.append(_rule_result(
            "rule_6_1_b_product_name",
            "Rule 6(1)(b)",
            "Common / Generic Product Name",
            "product_name",
            "fail",
            "Common or generic name of the commodity is missing.",
        ))

    # 4. Rule 6(1)(c) - Net Quantity & Standard Unit
    nq = _entity(entities, "net_quantity")
    nq_qty = _parse_positive_number(nq.get("value")) if _is_present(nq) else None
    canon_unit, unit_cat, is_non_std = _normalize_quantity_unit(nq.get("unit"))
    if _is_present(nq) and nq_qty is not None and unit_cat is not None:
        note = None
        if is_non_std:
            note = f"Label unit '{nq.get('unit')}' is a non-standard spelling; standard symbol is '{canon_unit}'."
        rules.append(_rule_result(
            "rule_6_1_c_net_quantity",
            "Rule 6(1)(c)",
            "Net Quantity & Standard Unit",
            "net_quantity",
            "pass",
            f"Valid net quantity ({nq_qty:g} {canon_unit}) declared.",
            evidence=f"{nq.get('value')} {nq.get('unit') or ''}".strip(),
            uncertain=is_non_std,
            note=note,
        ))
    elif _is_present(nq):
        rules.append(_rule_result(
            "rule_6_1_c_net_quantity",
            "Rule 6(1)(c)",
            "Net Quantity & Standard Unit",
            "net_quantity",
            "fail",
            "Net quantity must contain a positive number and a recognized metric/count unit (g, kg, ml, l, cm, m, N/U).",
            evidence=f"{nq.get('value')} {nq.get('unit') or ''}".strip(),
        ))
    else:
        rules.append(_rule_result(
            "rule_6_1_c_net_quantity",
            "Rule 6(1)(c)",
            "Net Quantity & Standard Unit",
            "net_quantity",
            "fail",
            "Net quantity declaration is missing.",
        ))

    # 5. Rule 6(1)(e) - MRP with Tax Wording
    mrp = _entity(entities, "mrp")
    mrp_val = _parse_positive_number(mrp.get("value")) if _is_present(mrp) else None
    currency_raw = str(mrp.get("currency") or "").strip().lower().replace("\u20b9", "inr").rstrip(".")
    currency_ok = currency_raw in {"inr", "rs"}
    has_tax_wording = bool(TAX_INCLUSIVE_PATTERN.search(full_text))

    if _is_present(mrp) and mrp_val is not None and currency_ok and has_tax_wording:
        rules.append(_rule_result(
            "rule_6_1_e_mrp",
            "Rule 6(1)(e)",
            "MRP (Inclusive of All Taxes)",
            "mrp",
            "pass",
            f"MRP INR {mrp_val:g} declared in Indian currency with tax-inclusive wording.",
            evidence=f"{mrp.get('currency')} {mrp.get('value')}".strip(),
        ))
    elif _is_present(mrp) and mrp_val is not None:
        issues = []
        if not currency_ok:
            issues.append("missing Indian currency symbol/code (₹, Rs., or INR)")
        if not has_tax_wording:
            issues.append("'incl. of all taxes' wording not detected in label text")
        rules.append(_rule_result(
            "rule_6_1_e_mrp",
            "Rule 6(1)(e)",
            "MRP (Inclusive of All Taxes)",
            "mrp",
            "fail",
            "MRP value found, but " + " and ".join(issues) + ".",
            evidence=f"{mrp.get('currency') or ''} {mrp.get('value')}".strip(),
            note="If OCR missed faint tax text printed beside MRP, verify visually.",
        ))
    else:
        rules.append(_rule_result(
            "rule_6_1_e_mrp",
            "Rule 6(1)(e)",
            "MRP (Inclusive of All Taxes)",
            "mrp",
            "fail",
            "Valid positive MRP declaration is missing.",
        ))

    # 6. Rule 6(11) - Unit Sale Price (USP)
    usp_exempt = _is_usp_exempt_by_unit_equality(nq_qty, canon_unit)
    usp_match = USP_PATTERN.search(full_text) or USP_LABEL_PATTERN.search(full_text)
    expected_usp_u = _expected_usp_unit(nq_qty, canon_unit, unit_cat)
    usp_note = (
        "Under Rule 6(11), combination/multi-piece packs and state-excise alcoholic beverages "
        "may be exempt; verify visually if USP is printed in very small text beside MRP."
    )
    if usp_exempt:
        rules.append(_rule_result(
            "rule_6_11_unit_sale_price",
            "Rule 6(11)",
            "Unit Sale Price (USP)",
            "mrp",
            "not_applicable",
            f"Net quantity is 1 {canon_unit}, so MRP equals the Unit Sale Price (exempt under Rule 6(11) proviso).",
            note=usp_note,
        ))
    elif usp_match:
        ev = usp_match.group(0).strip()
        unit_hint = ""
        if expected_usp_u and expected_usp_u not in ev.lower():
            unit_hint = f" Verify unit basis: expected per '{expected_usp_u}' for {nq_qty:g} {canon_unit}."
        rules.append(_rule_result(
            "rule_6_11_unit_sale_price",
            "Rule 6(11)",
            "Unit Sale Price (USP)",
            "mrp",
            "pass",
            "Unit sale price declaration detected." + unit_hint,
            evidence=ev,
            uncertain=bool(unit_hint),
            note=usp_note if unit_hint else None,
        ))
    else:
        basis = f" (expected per {expected_usp_u})" if expected_usp_u else ""
        rules.append(_rule_result(
            "rule_6_11_unit_sale_price",
            "Rule 6(11)",
            "Unit Sale Price (USP)",
            "mrp",
            "fail",
            f"Unit sale price declaration not detected in label text{basis}.",
            uncertain=True,
            note=usp_note,
        ))

    # 7. Rule 6(1)(d) - Month & Year of Manufacture / Pack / Import
    mfg = _entity(entities, "manufacturing_date")
    mfg_note = (
        "Post-2021/2022 amendments generally require month & year of manufacture (rather than "
        "pre-pack/import) for retail packages, with placement relaxations for electronic products/"
        "spare parts/accessories effective Jan 1, 2024."
    )
    if _is_present(mfg):
        mfg_val = str(mfg["value"]).strip()
        if _has_valid_date(mfg_val):
            rules.append(_rule_result(
                "rule_6_1_d_mfg_date",
                "Rule 6(1)(d)",
                "Month & Year of Manufacture",
                "manufacturing_date",
                "pass",
                "Valid manufacture/packing/import date format detected.",
                evidence=mfg_val,
                note=mfg_note,
            ))
        else:
            rules.append(_rule_result(
                "rule_6_1_d_mfg_date",
                "Rule 6(1)(d)",
                "Month & Year of Manufacture",
                "manufacturing_date",
                "fail",
                "Date field was found, but no recognizable month/year format could be parsed.",
                evidence=mfg_val,
                note=mfg_note,
            ))
    else:
        rules.append(_rule_result(
            "rule_6_1_d_mfg_date",
            "Rule 6(1)(d)",
            "Month & Year of Manufacture",
            "manufacturing_date",
            "fail",
            "Month and year of manufacture/packing/import is missing.",
            note=mfg_note,
        ))

    # 8. Rule 6(1)(da) - Best Before / Use By Date (where applicable)
    bb = _entity(entities, "best_before")
    bb_note = (
        "Required under Rule 6(1)(da) only when the commodity may become unfit for human "
        "consumption over time; food shelf-life declarations are primarily governed by FSSAI rules."
    )
    if is_consumable is False:
        rules.append(_rule_result(
            "rule_6_1_da_best_before",
            "Rule 6(1)(da)",
            "Best Before / Use By Date",
            "best_before",
            "not_applicable",
            "Product marked as non-consumable; best before/use by date not required.",
            note=bb_note,
        ))
    elif _is_present(bb):
        bb_val = str(bb["value"]).strip()
        if _has_valid_date(bb_val) or SHELF_LIFE_DURATION_PATTERN.search(bb_val):
            rules.append(_rule_result(
                "rule_6_1_da_best_before",
                "Rule 6(1)(da)",
                "Best Before / Use By Date",
                "best_before",
                "pass",
                "Valid best before / shelf-life declaration detected.",
                evidence=bb_val,
                note=bb_note,
            ))
        else:
            rules.append(_rule_result(
                "rule_6_1_da_best_before",
                "Rule 6(1)(da)",
                "Best Before / Use By Date",
                "best_before",
                "fail",
                "Best before field found, but no valid date or duration (e.g., '9 months') detected.",
                evidence=bb_val,
                note=bb_note,
            ))
    elif is_consumable is True:
        rules.append(_rule_result(
            "rule_6_1_da_best_before",
            "Rule 6(1)(da)",
            "Best Before / Use By Date",
            "best_before",
            "fail",
            "Consumable product is missing a best before / use by date.",
            note=bb_note,
        ))
    else:
        rules.append(_rule_result(
            "rule_6_1_da_best_before",
            "Rule 6(1)(da)",
            "Best Before / Use By Date",
            "best_before",
            "not_applicable",
            "Not detected; product category (consumable vs. non-consumable) is unknown from OCR alone.",
            uncertain=True,
            note=bb_note,
        ))

    # 9. Rule 6(2) - Consumer Care Details
    cc = _entity(entities, "customer_care")
    cc_search_text = f"{cc.get('value') or ''}\n{full_text}"
    phones = PHONE_PATTERN.findall(cc_search_text)
    emails = EMAIL_PATTERN.findall(cc_search_text)
    cc_note = (
        "Rule 6(2) also requires the name/designation and address of the consumer care office; "
        "verify those visually if not explicitly separated from the manufacturer address."
    )
    if phones and emails:
        rules.append(_rule_result(
            "rule_6_2_consumer_care",
            "Rule 6(2)",
            "Consumer Care Details",
            "customer_care",
            "pass",
            "Consumer care phone/toll-free number and email address detected.",
            evidence=f"{phones[0]} / {emails[0]}",
            note=cc_note,
        ))
    else:
        missing_parts = []
        if not phones:
            missing_parts.append("telephone/toll-free number")
        if not emails:
            missing_parts.append("email address")
        ev_parts = ([phones[0]] if phones else []) + ([emails[0]] if emails else [])
        rules.append(_rule_result(
            "rule_6_2_consumer_care",
            "Rule 6(2)",
            "Consumer Care Details",
            "customer_care",
            "fail",
            "Missing consumer care " + " and ".join(missing_parts) + ".",
            evidence=" / ".join(ev_parts) if ev_parts else None,
            note=cc_note,
        ))

    # 10. Rule 6(1)(aa) - Country of Origin (for imported products)
    coo = _entity(entities, "country_of_origin")
    detected_import = bool(IMPORTER_CUE_PATTERN.search(full_text))
    treat_as_imported = is_imported if is_imported is not None else detected_import

    if _is_present(coo) and len(str(coo["value"]).strip()) >= 2:
        rules.append(_rule_result(
            "rule_6_1_aa_country_of_origin",
            "Rule 6(1)(aa)",
            "Country of Origin (Imports)",
            "country_of_origin",
            "pass",
            "Country of origin is declared.",
            evidence=str(coo["value"]).strip(),
        ))
    elif treat_as_imported:
        rules.append(_rule_result(
            "rule_6_1_aa_country_of_origin",
            "Rule 6(1)(aa)",
            "Country of Origin (Imports)",
            "country_of_origin",
            "fail",
            "Product appears to be imported, but country of origin/manufacture/assembly is missing.",
        ))
    elif is_imported is False:
        rules.append(_rule_result(
            "rule_6_1_aa_country_of_origin",
            "Rule 6(1)(aa)",
            "Country of Origin (Imports)",
            "country_of_origin",
            "not_applicable",
            "Product marked as domestic; Rule 6(1)(aa) mandates country of origin for imported products.",
        ))
    else:
        rules.append(_rule_result(
            "rule_6_1_aa_country_of_origin",
            "Rule 6(1)(aa)",
            "Country of Origin (Imports)",
            "country_of_origin",
            "not_applicable",
            "Country of origin not declared and no 'imported by' indicator found in OCR text.",
            uncertain=True,
            note="Mandatory under Rule 6(1)(aa) if this product is imported into India.",
        ))

    # Compute deterministic completeness score across applicable rules
    passed = sum(1 for r in rules if r["status"] == "pass")
    failed = sum(1 for r in rules if r["status"] == "fail")
    not_applicable = sum(1 for r in rules if r["status"] == "not_applicable")
    total_applicable = passed + failed
    uncertain_count = sum(1 for r in rules if r["uncertain"])

    completeness_score = (
        round((passed / total_applicable) * 100.0, 1)
        if total_applicable > 0
        else 0.0
    )

    return {
        "overall_status": "PASS" if failed == 0 and total_applicable > 0 else "FAIL",
        "completeness_score": completeness_score,
        "passed": passed,
        "failed": failed,
        "not_applicable": not_applicable,
        "total_applicable": total_applicable,
        "total_rules": len(rules),
        "uncertain_rules_count": uncertain_count,
        "rules": rules,
        "disclaimer": (
            "Automated deterministic check against India's Legal Metrology (Packaged Commodities) "
            "Rules, 2011 (as amended). Does not inspect physical font sizes, Principal Display Panel "
            "placement, or over-stickering (Rule 6(3)). Not legal advice."
        ),
    }
