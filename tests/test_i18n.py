"""Guards that keep the Russian and English interfaces in lock-step."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from src.i18n import LANGS, STRINGS_PATH, Translator, load_strings, placeholders

ROOT = Path(__file__).resolve().parents[1]
UI_FILES = [ROOT / "app.py", ROOT / "src" / "mascot.py", ROOT / "src" / "ui" / "layout.py", ROOT / "src" / "v3_tabs.py"]
CYRILLIC = re.compile(r"[Ѐ-ӿ]")


def _called_keys(path: Path) -> set[str]:
    """Literal keys passed to t("...") / Translator(...)("...") / t.value-free calls."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    keys: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        func = node.func
        is_t = isinstance(func, ast.Name) and func.id in {"t", "reply_t"}
        if is_t and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            keys.add(node.args[0].value)
    return keys


def test_strings_file_is_valid_json_with_unique_keys():
    def no_duplicates(pairs):
        seen = [k for k, _ in pairs]
        dupes = {k for k in seen if seen.count(k) > 1}
        assert not dupes, f"duplicate keys: {sorted(dupes)}"
        return dict(pairs)

    json.loads(STRINGS_PATH.read_text(encoding="utf-8"), object_pairs_hook=no_duplicates)


@pytest.mark.parametrize("key", sorted(load_strings()))
def test_every_key_has_both_languages_with_same_placeholders(key):
    entry = load_strings()[key]
    assert set(entry) == set(LANGS), f"{key}: languages {sorted(entry)}"
    for lang in LANGS:
        assert isinstance(entry[lang], str) and entry[lang].strip(), f"{key}: empty '{lang}'"
    assert placeholders(entry["en"]) == placeholders(entry["ru"]), f"{key}: placeholders differ"


@pytest.mark.parametrize("key", sorted(load_strings()))
def test_russian_strings_are_russian(key):
    """A Russian entry that is a pure copy of English usually means a forgotten translation."""
    entry = load_strings()[key]
    allowed_identical = {
        "mascot.title", "contagion.card.cash_ebitda", "col.e1.CAGR (%)", "col.e1.Sharpe",
        "col.trials.sharpe", "col.trials.cagr",
    }
    if key in allowed_identical:
        return
    if entry["en"] == entry["ru"] and re.search(r"[A-Za-z]{4,}", entry["en"]):
        pytest.fail(f"{key}: Russian text equals English")


@pytest.mark.parametrize("path", UI_FILES, ids=lambda p: p.name)
def test_every_called_key_exists(path):
    missing = sorted(_called_keys(path) - set(load_strings()))
    assert not missing, f"{path.name} calls unknown keys: {missing}"


@pytest.mark.parametrize("path", UI_FILES, ids=lambda p: p.name)
def test_no_hardcoded_russian_in_ui_code(path):
    """Russian text lives only in locales/strings.json, never inline in UI code."""
    source = path.read_text(encoding="utf-8")
    code_without_comments = "\n".join(line.split("#", 1)[0] for line in source.splitlines())
    hits = [line.strip() for line in code_without_comments.splitlines() if CYRILLIC.search(line)]
    if path.name == "mascot.py":  # the retired legacy renderer is not called by the app
        hits = [h for h in hits if "greeting" not in h]
    assert not hits, f"{path.name} has inline Cyrillic: {hits[:3]}"
    assert "tr(" not in source.replace("str(", ""), f"{path.name} still uses the old tr(en, ru) helper"


@pytest.mark.parametrize("lang", LANGS)
def test_templates_format_with_sample_values(lang):
    """Every template renders with dummy values for its own placeholders."""
    t = Translator(lang)
    for key, entry in load_strings().items():
        sample = {}
        for name, spec in placeholders(entry[lang]):
            sample[name] = 1.5 if spec and spec[-1] in "fe%" else ("x" if not spec else 1)
        t(key, **sample)


def test_value_and_column_helpers_fall_back_to_raw():
    import pandas as pd

    t = Translator("ru")
    assert t.value("rel", "investment") == "инвестиции в акции"
    assert t.value("rel", "unknown_kind") == "unknown_kind"
    df = pd.DataFrame({"Sharpe Diff": [0.1], "not_mapped": [1]})
    assert list(t.columns(df, "e3").columns) == ["Разница Sharpe", "not_mapped"]
    assert list(df.columns) == ["Sharpe Diff", "not_mapped"]  # display copy only
