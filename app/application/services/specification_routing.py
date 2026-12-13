# app/application/services/specification_routing.py
"""
Routing by specification number.

The user may type "23.501", "TS 23.501" or "3GPP TS 23.501". The number is
matched against the specifications present in the catalog.
"""

from __future__ import annotations

import re

from app.application.services.retrieved_chunk import CatalogChunk

_NUMBER = re.compile(r"(\d{2}\.\d{3})")


class SpecificationRouter:
    def __init__(self, catalog: dict[str, CatalogChunk]) -> None:
        self._spec_by_number: dict[str, str] = {}
        self._ids_by_spec: dict[str, set[str]] = {}

        for chunk in catalog.values():
            match = _NUMBER.search(chunk.specification)
            number = match.group(1) if match else chunk.specification
            self._spec_by_number[number] = chunk.specification
            self._ids_by_spec.setdefault(
                chunk.specification, set(),
            ).add(chunk.chunk_id)

    def available(self) -> list[str]:
        return sorted(self._ids_by_spec)

    def resolve(self, user_input: str | None) -> str | None:
        """Return the canonical specification, or None for 'all specs'."""
        if user_input is None or not user_input.strip():
            return None

        match = _NUMBER.search(user_input)
        if not match:
            raise ValueError(
                f"Spécification non reconnue : '{user_input}'. "
                f"Exemples : 23.501 ou 24.501."
            )

        spec = self._spec_by_number.get(match.group(1))
        if spec is None:
            raise ValueError(
                f"Spécification '{match.group(1)}' absente de l'index. "
                f"Disponibles : {', '.join(self.available())}"
            )

        return spec

    def allowed_ids(self, specification: str) -> set[str]:
        return self._ids_by_spec[specification]