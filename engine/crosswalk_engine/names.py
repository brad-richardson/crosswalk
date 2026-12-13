# SPDX-License-Identifier: MIT
"""Street-name normalisation and similarity."""

import re
import unicodedata
from collections.abc import Iterable, Mapping
from functools import lru_cache
from typing import Any

import jellyfish
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler

# Many unrelated roads share these names, so agreeing on one means little.
_GENERIC_NAME_REGEX = re.compile(
    r"^unnamed|^ramp$|^service\s*(road|rd)?$|^private\s*(road|rd|drive)?$|^driveway$|^alley$"
    r"|^connector$|^access\s*(road|rd)?$|^frontage\s*(road|rd)?$"
    r"|^path$|^trail$|^walkway$|^cycleway$|^footway$|^bikeway$",
    re.IGNORECASE,
)

# Applied in this order to lower-case names without dots. The spaces keep " st " out of "street".
STREET_ABBREVIATIONS = {
    " st ": " street ",
    " rd ": " road ",
    " ave ": " avenue ",
    " blvd ": " boulevard ",
    " dr ": " drive ",
    " ln ": " lane ",
    " ct ": " court ",
    " pl ": " place ",
    " cir ": " circle ",
    " hwy ": " highway ",
    " pkwy ": " parkway ",
    " n ": " north ",
    " s ": " south ",
    " e ": " east ",
    " w ": " west ",
    " ne ": " northeast ",
    " nw ": " northwest ",
    " se ": " southeast ",
    " sw ": " southwest ",
    " tr ": " trail ",
    " trl ": " trail ",
    " ter ": " terrace ",
    " terr ": " terrace ",
    " sq ": " square ",
    " xing ": " crossing ",
    " aly ": " alley ",
    " frwy ": " freeway ",
    " expy ": " expressway ",
    " mt ": " mount ",
    " mtn ": " mountain ",
    " sr ": " state route ",
    " cr ": " county road ",
}
_ROAD_TYPE_WORDS = frozenset(
    w for phrase in STREET_ABBREVIATIONS.values() for w in phrase.split()
)

_SIMILARITY_NAMES = (
    "levenshtein_ratio",
    "jaro_winkler",
    "token_sort_ratio",
    "soundex_match",
    "metaphone_similarity",
)
_NAN = float("nan")


@lru_cache(maxsize=100_000)
def normalize_street_name(name: str) -> str:
    """Lower-case a name, expand its abbreviations, and drop punctuation and extra spaces."""
    if not name or not isinstance(name, str):
        return ""
    # NFKC turns full-width letters, common in Japanese and Chinese data, into plain ones.
    name = unicodedata.normalize("NFKC", name).lower().strip()
    name = name.replace(".", "").replace(",", "").replace("-", " ")
    # "King's" and "Kings" are the same name; NFKC leaves the typographic apostrophe alone.
    name = name.replace("'", "").replace("\u2019", "")
    name = f" {name} "
    # A leading "St" is almost always "Saint" (St Louis Ave).
    if name.startswith(" st ") and len(name.split()) >= 2:
        name = " saint " + name[4:]
    for short, full in STREET_ABBREVIATIONS.items():
        name = name.replace(short, full)
    return " ".join(name.split())


def is_generic_name(name: str | None) -> bool:
    """Return whether a name is a placeholder such as "Ramp" or "Service Road"."""
    return bool(name and _GENERIC_NAME_REGEX.match(name.strip()))


def _get_scripts(text: str) -> set[str]:
    """Return the writing systems in a text, such as LATIN or CJK, ignoring non-letters."""
    names = (unicodedata.name(ch, "") for ch in text if ch.isalpha())
    return {name.split()[0] for name in names if name}


def _pick_soundex_word(name: str) -> str:
    """Return the longest word that isn't a road type or direction."""
    words = name.split()
    return max([w for w in words if w not in _ROAD_TYPE_WORDS] or words, key=len)


def _soundex_code(name: str) -> str:
    """The Soundex code of a name's key word, or "" when that word doesn't start with a letter.

    Soundex codes letters only: ``jellyfish.soundex("4780")`` is "4000", so numbers ("12th",
    "1420") would all agree with each other.
    """
    word = _pick_soundex_word(name)
    if not (word and word[0].isalpha()):
        return ""
    return jellyfish.soundex(word)


def compute_name_similarity(name_a: str | None, name_b: str | None) -> dict[str, float]:
    """Compare two names.

    The similarities are between 0 and 1. They are NaN when a comparison says nothing: a
    missing name, two writing systems, or (for the English phonetic codes) non-Latin letters.
    """
    has_a = bool(name_a and name_a.strip())
    has_b = bool(name_b and name_b.strip())
    result = dict.fromkeys(_SIMILARITY_NAMES, _NAN)
    result |= {
        "has_name_ref": float(has_a),
        "has_name_target": float(has_b),
        "name_is_generic": 0.0,
    }
    if not (has_a and has_b):
        return result
    norm_a, norm_b = normalize_street_name(name_a), normalize_street_name(name_b)
    if not (norm_a and norm_b):
        return result

    result["name_is_generic"] = float(
        is_generic_name(name_a) or is_generic_name(name_b)
    )
    scripts_a, scripts_b = _get_scripts(norm_a), _get_scripts(norm_b)
    if scripts_a and scripts_b and not scripts_a & scripts_b:
        return result

    result["levenshtein_ratio"] = fuzz.ratio(norm_a, norm_b) / 100.0
    result["jaro_winkler"] = JaroWinkler.normalized_similarity(norm_a, norm_b)
    result["token_sort_ratio"] = fuzz.token_sort_ratio(norm_a, norm_b) / 100.0

    if (scripts_a | scripts_b) <= {"LATIN"}:
        soundex_a, soundex_b = _soundex_code(norm_a), _soundex_code(norm_b)
        # Names such as "90" or "12th" have no phonetic code, which isn't a mismatch.
        if soundex_a and soundex_b:
            result["soundex_match"] = float(soundex_a == soundex_b)
        metaphone_a, metaphone_b = (
            jellyfish.metaphone(norm_a),
            jellyfish.metaphone(norm_b),
        )
        if metaphone_a and metaphone_b:
            result["metaphone_similarity"] = (
                fuzz.ratio(metaphone_a, metaphone_b) / 100.0
            )
    return result


def as_struct(value: Any) -> Any:
    """A struct as a plain dict: Spark ``Row`` objects (from ``toPandas`` without Arrow) too.

    A ``Row`` is a tuple with ``asDict``; nested rows become dicts as well. Anything else is
    returned unchanged.
    """
    if not isinstance(value, Mapping) and callable(getattr(value, "asDict", None)):
        return value.asDict(recursive=True)
    return value


def extract_name_variants(names: Any) -> list[str]:
    """List every distinct name in an Overture ``names`` struct: primary, common, then rules.

    ``common`` may be a mapping, a list of (language, name) pairs (as Arrow returns maps), or
    a list of ``{"key": language, "value": name}`` structs (Spark's ``map_entries``).

    Raises:
        ValueError: For a ``common`` entry that is none of those.
    """
    names = as_struct(names)
    if not isinstance(names, Mapping):
        return []
    common = names.get("common")
    if isinstance(common, Mapping):
        translated: list[Any] = list(common.values())
    elif isinstance(common, Iterable) and not isinstance(common, str):
        translated = [_common_name(item) for item in common]
    else:
        translated = []
    rules = names.get("rules")
    if not isinstance(rules, Iterable) or isinstance(rules, str):
        rules = ()
    ruled = [r.get("value") for r in map(as_struct, rules) if isinstance(r, Mapping)]

    variants: dict[str, str] = {}
    for value in [names.get("primary"), *translated, *ruled]:
        if isinstance(value, str) and value:
            variants.setdefault(value.lower(), value)
    return list(variants.values())


def _common_name(item: Any) -> Any:
    """The name in one entry of ``names.common`` given as a list."""
    item = as_struct(item)
    if isinstance(item, Mapping):
        if "value" not in item:
            raise ValueError(f"names.common entries need a 'value', got {sorted(item)}")
        return item["value"]
    if isinstance(item, str) or not hasattr(item, "__len__") or len(item) != 2:
        raise ValueError(
            f"names.common entries must be (language, name) pairs, not {item!r:.60}"
        )
    return item[1]


def resolve_best_name_variant(
    ref_names: Any, target_names: Any = None
) -> tuple[str | None, str | None]:
    """Pick the most alike pair of names from two Overture ``names`` structs.

    This lets a road named in Chinese and English match a source that has only one of them.
    When a side has no names, the other side's primary name is returned.
    """
    ref_names, target_names = as_struct(ref_names), as_struct(target_names)
    best_ref = ref_names.get("primary") if isinstance(ref_names, Mapping) else None
    best_target = (
        target_names.get("primary") if isinstance(target_names, Mapping) else None
    )
    ref_variants, target_variants = (
        extract_name_variants(ref_names),
        extract_name_variants(target_names),
    )
    best_score = -1.0
    targets = [
        (name, norm)
        for name in target_variants
        if (norm := normalize_street_name(name))
    ]
    for ref in ref_variants:
        norm_ref = normalize_street_name(ref)
        if not norm_ref:
            continue
        for target, norm_target in targets:
            score = fuzz.ratio(norm_ref, norm_target)
            if score > best_score:
                best_score, best_ref, best_target = score, ref, target
                if score == 100.0:
                    return best_ref, best_target
    return best_ref, best_target


def extract_numeric_suffix(name: str | None) -> int | None:
    """Return the last number in a name ("Interstate 5" gives 5), ignoring ordinals like 5th."""
    numbers = re.findall(r"\d+(?!\d)(?!(?:st|nd|rd|th)\b)", name or "", re.IGNORECASE)
    return int(numbers[-1]) if numbers else None


def compute_name_numeric_match(name_a: str | None, name_b: str | None) -> float:
    """Return 1 when both names have the same number, 0 when they differ, NaN if one has none."""
    number_a, number_b = extract_numeric_suffix(name_a), extract_numeric_suffix(name_b)
    if number_a is None or number_b is None:
        return _NAN
    return float(number_a == number_b)
