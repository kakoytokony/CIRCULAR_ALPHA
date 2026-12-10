"""One dictionary, two languages.

Every user-facing string of the app lives in ``locales/strings.json`` as

    "section.key": {"en": "...", "ru": "..."}

so a Russian line can never be updated without its English twin sitting right
next to it. ``tests/test_i18n.py`` fails the build when a key is missing a
language, when the two languages use different ``{placeholders}``, or when the
app calls a key that does not exist.

This module is deliberately free of Streamlit so it can be unit-tested.
"""
from __future__ import annotations

import json
import string
from functools import lru_cache
from pathlib import Path
from typing import Any

LANGS: tuple[str, ...] = ("en", "ru")
DEFAULT_LANG = "en"
STRINGS_PATH = Path(__file__).resolve().parents[1] / "locales" / "strings.json"


@lru_cache(maxsize=1)
def load_strings() -> dict[str, dict[str, str]]:
    raw = json.loads(STRINGS_PATH.read_text(encoding="utf-8"))
    return {key: value for key, value in raw.items() if not key.startswith("_")}


def placeholders(text: str) -> set[tuple[str, str]]:
    """``{name:spec}`` fields of a template, as (name, spec) pairs."""
    return {
        (field, spec or "")
        for _, field, spec, _ in string.Formatter().parse(text)
        if field is not None
    }


def normalize_lang(value: Any) -> str:
    code = str(value or "").strip().lower()[:2]
    return code if code in LANGS else DEFAULT_LANG


class Translator:
    """``t("key", **values)`` returns the string for the active language."""

    def __init__(self, lang: str):
        self.lang = normalize_lang(lang)
        self._strings = load_strings()

    def __call__(self, key: str, **values: Any) -> str:
        try:
            template = self._strings[key][self.lang]
        except KeyError as error:  # fail loudly: the i18n test should have caught it
            raise KeyError(f"Missing translation '{key}' for language '{self.lang}'") from error
        return template.format(**values)  # always format, so {{ }} is one rule everywhere

    def has(self, key: str) -> bool:
        return key in self._strings

    def value(self, domain: str, raw: Any) -> str:
        """Display label for a categorical data value; the raw value if none is defined."""
        key = f"value.{domain}.{raw}"
        return self(key) if key in self._strings else str(raw)

    def columns(self, df, domain: str):
        """Copy of ``df`` with display-only localized column headers."""
        mapping = {
            column: self(f"col.{domain}.{column}")
            for column in df.columns
            if f"col.{domain}.{column}" in self._strings
        }
        return df.rename(columns=mapping)
