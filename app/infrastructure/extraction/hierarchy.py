from __future__ import annotations

import re

# "1  Scope", "8  Security"  (top-level, chiffre + espace(s))
_TOP_NUMBER = re.compile(r"^(\d+)\s+")

# "5.17", "5.17.2", "5.17.2.5", "5.17.2.5.1", "5.17.2.5.1.3"
_DECIMAL = re.compile(r"^(\d+(?:\.\d+)+)\s+")

# "Annex A", "Annex A (normative): Title", "Annex D", "Annex K"
_ANNEX = re.compile(r"^Annex\s+([A-Z])\b", re.IGNORECASE)

# "A.1", "D.7.1", "D.7.2", "K.2.2.1", "N.2.3"
_LETTER_SUB = re.compile(r"^([A-Z])((?:\.\d+)+)\s+")

# "Annex A Title .... 23"  (dotted leader — entrée de TOC)
_DOTTED_LEADER = re.compile(r"\.{3,}\s*\d*\s*$")


def normalize_title(title: str) -> str:
    title = str(title or "")
    for space in ("\u00a0", "\u2007", "\u202f"):
        title = title.replace(space, " ")
    return re.sub(r"\s+", " ", title).strip()


def has_section_number(title: str) -> bool:
    title = normalize_title(title)
    return bool(
        _TOP_NUMBER.match(title)
        or _DECIMAL.match(title)
        or _ANNEX.match(title)
        or _LETTER_SUB.match(title)
    )


def is_toc_entry(title: str) -> bool:
    return bool(_DOTTED_LEADER.search(normalize_title(title)))


def detect_logical_level(title: str) -> int:
    """
    Profondeur logique d'un titre 3GPP :

        1  Scope                    -> 1
        5  System architecture      -> 1
        5.17                        -> 2
        5.17.2                      -> 3
        5.17.2.5                    -> 4
        5.17.2.5.1                  -> 5
        Annex A (normative)         -> 1
        A.1                         -> 2
        D.7                         -> 2
        D.7.1                       -> 3
        K.2.2.1                     -> 4
        N.2.3                       -> 3
    """
    title = normalize_title(title)

    if _ANNEX.match(title):
        return 1

    match = _LETTER_SUB.match(title)
    if match:
        return match.group(2).count(".") + 1

    match = _DECIMAL.match(title)
    if match:
        return match.group(1).count(".") + 1

    if _TOP_NUMBER.match(title):
        return 1

    return 1


def extract_section_number(title: str) -> str | None:
    """
    Retourne le numéro de section isolé :
        "5.17.2.5 Session Management"          -> "5.17.2.5"
        "Annex D (normative): ..."             -> "Annex D"
        "D.7.1 Sub-subsection"                 -> "D.7.1"
    """
    title = normalize_title(title)

    match = _ANNEX.match(title)
    if match:
        return f"Annex {match.group(1).upper()}"

    match = _LETTER_SUB.match(title)
    if match:
        return f"{match.group(1)}{match.group(2)}"

    match = _DECIMAL.match(title)
    if match:
        return match.group(1)

    match = _TOP_NUMBER.match(title)
    if match:
        return match.group(1)

    return None


def strip_section_number(title: str) -> str:
    """Retourne le titre sans le préfixe numérique / lettre."""
    title = normalize_title(title)

    match = _ANNEX.match(title)
    if match:
        rest = title[match.end():].strip()
        # "Annex D (normative): Title" -> "Title"
        rest = re.sub(r"^\([^)]*\)\s*:?\s*", "", rest)
        return rest

    for pattern in (_LETTER_SUB, _DECIMAL, _TOP_NUMBER):
        match = pattern.match(title)
        if match:
            return title[match.end():].strip()

    return title