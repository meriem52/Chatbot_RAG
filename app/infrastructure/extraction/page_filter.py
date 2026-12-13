"""
Filtre les en-têtes / pieds de page répétés des specs 3GPP.

Chaque page contient en haut :
   - à gauche  : "Release 18"
   - à droite  : "3GPP TS 23.501 V18.12.0 (2025-09)"
MinerU les remonte comme des blocs texte, ce qui pollue le parsing.
Ce module expose aussi un extracteur de métadonnées (spec / release /
version) à partir de la même ligne de version.
"""
from __future__ import annotations

import re

# "3GPP TS 23.501 V18.12.0 (2025-09)"  — capture spec, version, date
_VERSION_LINE = re.compile(
    r"^3GPP\s+TS\s+(\d{2}\.\d{3})\s+V(\d+\.\d+\.\d+)\s+\((\d{4}-\d{2})\)\s*$",
    re.IGNORECASE,
)

# "Release 18"
_RELEASE_LINE = re.compile(r"^Release\s+\d+\s*$", re.IGNORECASE)

# Ligne "ETSI" parfois présente en pied
_ETSI_LINE = re.compile(r"^ETSI(?:\s+.*)?$", re.IGNORECASE)


def is_page_header_or_footer(text: str) -> bool:
    text = (text or "").strip()
    if not text:
        return False
    return bool(
        _VERSION_LINE.match(text)
        or _RELEASE_LINE.match(text)
        or _ETSI_LINE.match(text)
    )


def parse_version_line(text: str) -> dict | None:
    """
    Extrait les métadonnées de la ligne de version.
    Retourne {specification, version, release, publication} ou None.
    """
    match = _VERSION_LINE.match((text or "").strip())
    if not match:
        return None
    version = match.group(2)
    return {
        "specification": f"TS {match.group(1)}",
        "version": version,
        "release": version.split(".")[0],   # "18" depuis "18.12.0"
        "publication": match.group(3),       # "2025-09"
    }