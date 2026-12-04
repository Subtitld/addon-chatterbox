"""Numbers spelled out before the Multilingual model reads them.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chatterbox_addon import text as chatterbox_text  # noqa: E402
from chatterbox_addon.numbers import normalize_numbers  # noqa: E402


@pytest.mark.parametrize("language_id, text, expected", [
    # Portuguese
    ("pt", "Ela tem 46 anos.", "Ela tem quarenta e seis anos."),
    ("pt", "Custa 1.234,56 reais.", "Custa mil duzentos e trinta e quatro vírgula cinquenta e seis reais."),
    ("pt", "1.000.000 de pessoas", "um milhão de pessoas"),
    ("pt", "3,5 quilos e 0,05 litro", "três vírgula cinco quilos e zero vírgula zero cinco litro"),
    ("pt", "O 1º lugar e a 21ª edição.", "O primeiro lugar e a vigésima primeira edição."),
    ("pt", "Subiu 50% em 2026.", "Subiu cinquenta por cento em dois mil e vinte e seis."),
    ("pt", "Ligue 0800.", "Ligue zero oito zero zero."),
    ("pt", "Fez -5 graus.", "Fez menos cinco graus."),
    ("pt", "de 10-20 anos", "de dez-vinte anos"),
    ("pt", "16 e 19", "dezesseis e dezenove"),
    # Other languages
    ("en", "It costs 1,234.5 dollars.", "It costs one thousand two hundred and thirty-four point five dollars."),
    ("en", "3rd place, 50%", "third place, fifty percent"),
    ("es", "El 1º y la 3ª, 2,75.", "El primero y la tercera, dos coma setenta y cinco."),
    ("fr", "Le 1er et 3,25 %", "Le premier et trois virgule vingt-cinq pour cent"),
    ("de", "1.234,5 Euro", "eintausendzweihundertvierunddreißig Komma fünf Euro"),
    ("ru", "25470 рублей", "двадцать пять тысяч четыреста семьдесят рублей"),
    ("ja", "46歳", "四十六歳"),
    ("ko", "46명", "사십육명"),
    ("he", "46", "ארבעים ושש"),
])
def test_spells_out_numbers(language_id, text, expected):
    assert normalize_numbers(text, language_id) == expected


@pytest.mark.parametrize("text", ["MP3", "4K", "H2O"])
def test_leaves_numbers_glued_to_letters(text):
    assert normalize_numbers(text, "pt") == text


def test_hyphenated_number_is_not_negative():
    assert normalize_numbers("COVID-19", "en") == "COVID-nineteen"


def test_languages_without_num2words_keep_digits():
    assert normalize_numbers("2020年", "zh") == "2020年"
    assert normalize_numbers("46", None) == "46"


def test_european_portuguese(monkeypatch):
    from chatterbox_addon import numbers
    monkeypatch.setitem(numbers.NUM2WORDS_LANGUAGES, "pt", "pt")
    assert normalize_numbers("16", "pt") == "dezasseis"


def test_multilingual_lines_are_spelled_before_tokenizing():
    assert chatterbox_text.prepare_multilingual('Tenho 46 anos', 'pt') == '[pt]tenho[SPACE]quarenta[SPACE]e[SPACE]seis[SPACE]anos.'
