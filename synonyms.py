"""Bidirectional ingredient aliases for Indian and English recipe text."""

from __future__ import annotations

import re


SYNONYM_GROUPS = (
    ("spinach", "palak"),
    ("potato", "aloo"),
    ("cauliflower", "gobi", "phool gobi"),
    ("fenugreek", "methi"),
    ("okra", "bhindi", "ladyfinger"),
    ("eggplant", "aubergine", "baingan", "brinjal"),
    ("peas", "matar"),
    ("coriander", "cilantro", "dhania", "kothamalli"),
    ("mint", "pudina"),
    ("cumin", "jeera"),
    ("turmeric", "haldi"),
    ("yogurt", "curd", "dahi"),
    ("chickpeas", "chana", "chole", "garbanzo beans"),
    ("kidney beans", "rajma"),
    ("lentils", "dal", "dhal"),
    ("radish", "mooli"),
    ("bottle gourd", "lauki", "dudhi", "ghiya"),
    ("bitter gourd", "bitter melon", "karela", "pavakkai"),
    ("bell pepper", "capsicum", "shimla mirch"),
    ("ginger", "adrak"),
    ("garlic", "lehsun", "lahsun"),
    ("onion", "pyaz", "pyaaz", "kanda"),
    ("tomato", "tamatar"),
    ("cottage cheese", "paneer"),
    ("gram flour", "besan"),
    ("whole wheat flour", "atta"),
    ("all-purpose flour", "maida"),
    ("semolina", "sooji", "rava", "suji"),
    ("flattened rice", "poha", "aval", "avalakki"),
    # Additional common names found in the Indian recipe collection.
    ("rice", "chawal", "arisi"),
    ("curry leaves", "kadi patta", "kariveppilai"),
    ("tamarind", "imli", "puli"),
    ("coconut", "nariyal", "thengai"),
    ("asafoetida", "hing", "perungayam"),
    ("dry mango powder", "amchur", "amchoor"),
    ("toor dal", "arhar dal", "pigeon peas", "thuvaram paruppu"),
    ("moong dal", "mung dal", "green gram", "paasi paruppu"),
    ("urad dal", "black gram", "ulundhu"),
    ("chana dal", "split chickpeas", "kadala paruppu"),
    ("mustard seeds", "rai", "sarson", "kadugu"),
    ("cardamom", "elaichi", "elakkai"),
    ("cinnamon", "dalchini", "pattai"),
    ("cloves", "laung", "krambu"),
    ("black pepper", "kali mirch", "milagu"),
    ("green chili", "green chilli", "hari mirch", "pachai milagai"),
    ("red chili", "red chilli", "lal mirch", "milagai thool"),
    ("carrot", "gajar", "gajjar"),
    ("cucumber", "kheera", "vellarikai"),
    ("cabbage", "patta gobi", "muttaikose"),
    ("pumpkin", "kaddu", "poosanikai"),
    ("sweet potato", "shakarkandi", "sakkaravalli kizhangu"),
    ("colocasia", "taro root", "arbi", "cheppankizhangu"),
    ("ridge gourd", "turai", "peerkangai"),
    ("drumstick", "moringa pod", "murungakkai"),
    ("mustard greens", "sarson ka saag"),
    ("jaggery", "gur", "vellam"),
)


def _term_pattern(term: str) -> re.Pattern[str]:
    words = term.split()
    escaped = [re.escape(word) for word in words]
    last = escaped[-1]
    if words[-1].endswith("o"):
        last += r"(?:es|s)?"
    elif not words[-1].endswith("s"):
        last += r"s?"
    escaped[-1] = last
    body = r"\s+".join(escaped)
    return re.compile(r"(?<!\w)" + body + r"(?!\w)", re.IGNORECASE)


SYNONYM_MAP: dict[str, tuple[str, ...]] = {}
_PATTERNS: dict[str, re.Pattern[str]] = {}
for _group in SYNONYM_GROUPS:
    for _term in _group:
        SYNONYM_MAP[_term] = tuple(other for other in _group if other != _term)
        _PATTERNS[_term] = _term_pattern(_term)


def expand_with_synonyms(text: str) -> str:
    """Append equivalent ingredient names found in ``text``.

    The map is bidirectional: either language can expand to all other aliases
    in its synonym group. Existing terms are not repeated.
    """
    if not text:
        return text

    additions = matching_synonyms(text)
    return f"{text} | also: {', '.join(additions)}" if additions else text


def matching_synonyms(text: str) -> list[str]:
    """Return the other names for ingredients present in ``text``."""
    additions: list[str] = []
    for term, equivalents in SYNONYM_MAP.items():
        if not _PATTERNS[term].search(text):
            continue
        for equivalent in equivalents:
            if _PATTERNS[equivalent].search(text):
                continue
            if equivalent not in additions:
                additions.append(equivalent)
    return additions


def expand_query(query: str) -> str:
    """Expand a user query before vector or keyword retrieval."""
    return expand_with_synonyms(query)
