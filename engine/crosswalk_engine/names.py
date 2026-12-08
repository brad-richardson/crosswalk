# SPDX-License-Identifier: MIT
"""Street-name normalisation and similarity."""

import re
import unicodedata
from functools import lru_cache

import jellyfish
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler

# Generic name patterns - roads with these names shouldn't strongly influence matching
# These patterns indicate roads that may share identical names without being the same road
GENERIC_NAME_PATTERNS = [
    r"^unnamed",
    r"^ramp$",
    r"^service\s*(road|rd)?$",
    r"^private\s*(road|rd|drive)?$",
    r"^driveway$",
    r"^alley$",
    r"^connector$",
    r"^access\s*(road|rd)?$",
    r"^frontage\s*(road|rd)?$",
    # Non-vehicular infrastructure
    r"^path$",
    r"^trail$",
    r"^walkway$",
    r"^cycleway$",
    r"^footway$",
    r"^bikeway$",
]


# Pre-compile patterns for efficiency
_GENERIC_NAME_REGEX = re.compile("|".join(GENERIC_NAME_PATTERNS), re.IGNORECASE)


# Common street name abbreviations
# Note: Keys must include trailing space to avoid matching inside words
# (e.g., " st " won't match inside "street")
STREET_ABBREVIATIONS = {
    " st ": " street ",
    " st. ": " street ",
    " rd ": " road ",
    " rd. ": " road ",
    " ave ": " avenue ",
    " ave. ": " avenue ",
    " blvd ": " boulevard ",
    " blvd. ": " boulevard ",
    " dr ": " drive ",
    " dr. ": " drive ",
    " ln ": " lane ",
    " ln. ": " lane ",
    " ct ": " court ",
    " ct. ": " court ",
    " pl ": " place ",
    " pl. ": " place ",
    " cir ": " circle ",
    " cir. ": " circle ",
    " hwy ": " highway ",
    " hwy. ": " highway ",
    " pkwy ": " parkway ",
    " pkwy. ": " parkway ",
    " n ": " north ",
    " n. ": " north ",
    " s ": " south ",
    " s. ": " south ",
    " e ": " east ",
    " e. ": " east ",
    " w ": " west ",
    " w. ": " west ",
    " ne ": " northeast ",
    " nw ": " northwest ",
    " se ": " southeast ",
    " sw ": " southwest ",
    # Trail/Terrace/Square
    " tr ": " trail ",
    " trl ": " trail ",
    " ter ": " terrace ",
    " terr ": " terrace ",
    " sq ": " square ",
    # Crossing/Alley
    " xing ": " crossing ",
    " aly ": " alley ",
    # Highway types
    " frwy ": " freeway ",
    " expy ": " expressway ",
    # Mountain/Mount
    " mt ": " mount ",
    " mtn ": " mountain ",
    # Route prefixes
    " sr ": " state route ",
    " cr ": " county road ",
}


# Abbreviation entries whose keys contain a "." (e.g. " st. ") can never match
# during expansion: `normalize_street_name` strips "." before the expansion pass,
# so those keys are dead weight in the per-name replace loop. Pre-filter them once
# at import so the hot loop only iterates over keys that can actually fire. This is
# behavior-preserving (dropped keys are unreachable) and roughly halves the loop.
_EXPANDABLE_ABBREVIATIONS = {
    abbr: full for abbr, full in STREET_ABBREVIATIONS.items() if "." not in abbr
}


# Default result when names are missing - use NaN for similarity scores
# so the ML model (XGBoost) can learn to handle missing names natively.
# has_name_ref/has_name_target encode name presence as binary indicators.
# Road type words to exclude from Soundex — derived from the expanded forms
# already maintained in STREET_ABBREVIATIONS (street, avenue, boulevard, etc.).
_ROAD_TYPE_WORDS = frozenset(w for phrase in STREET_ABBREVIATIONS.values() for w in phrase.split())


def _soundex_key_word(name: str) -> str:
    """Pick the longest content word for Soundex comparison.

    Filters out road type words (street, avenue, north, etc.) from the expanded
    abbreviations, then returns the longest remaining word. Falls back to the
    longest word overall if all words are road types.
    """
    words = name.split()
    if not words:
        return ""
    content = [w for w in words if w not in _ROAD_TYPE_WORDS]
    return max(content or words, key=len)


_nan = float("nan")


_MISSING_NAMES_RESULT = {
    "levenshtein_ratio": _nan,
    "jaro_winkler": _nan,
    "token_sort_ratio": _nan,
    "token_set_ratio": _nan,
    "partial_ratio": _nan,
    "soundex_match": _nan,
    "metaphone_similarity": _nan,
    "names_match": False,
    "names_missing": True,
    "has_name_ref": 0.0,
    "has_name_target": 0.0,
    "name_is_generic": 0.0,
}


def is_generic_name(name: str | None) -> bool:
    """Check if a name matches any generic road name pattern.

    Generic names (e.g., 'Unnamed', 'Ramp', 'Service Road') shouldn't
    strongly influence matching because many unrelated roads share them.

    Args:
        name: Street name to check

    Returns:
        True if name matches a generic pattern
    """
    if not name:
        return False
    return bool(_GENERIC_NAME_REGEX.match(name.strip()))


def _get_char_script(ch: str) -> str | None:
    """Get the Unicode script category for an alphabetic character.

    Uses the first word of unicodedata.name(), which identifies the script:
    LATIN, CJK, ARABIC, CYRILLIC, HANGUL, HIRAGANA, KATAKANA, DEVANAGARI, THAI, etc.
    """
    if not ch.isalpha():
        return None
    name = unicodedata.name(ch, "")
    return name.split()[0] if name else None


def _get_text_scripts(text: str) -> set[str]:
    """Get the set of Unicode script categories used in text.

    Returns script names like {"LATIN"}, {"CJK", "HIRAGANA"}, {"ARABIC"}, etc.
    Non-alphabetic characters (digits, punctuation, spaces) are ignored.
    """
    return {s for ch in text if (s := _get_char_script(ch)) is not None}


def _has_non_latin_alpha(text: str) -> bool:
    """Check if text contains non-Latin alphabetic characters."""
    return bool(_get_text_scripts(text) - {"LATIN"})


def _names_are_cross_script(name_a: str, name_b: str) -> bool:
    """Check if two names use different writing systems.

    Extracts Unicode script categories (LATIN, CJK, ARABIC, CYRILLIC, etc.)
    from each name and checks for overlap. No shared scripts means
    character-level similarity metrics will be unreliable.

    Handles mixed-script text correctly: "北京 Beijing Road" shares LATIN
    with "Queen's Road Central", so they are NOT considered cross-script.
    """
    scripts_a = _get_text_scripts(name_a)
    scripts_b = _get_text_scripts(name_b)

    if not scripts_a or not scripts_b:
        return False

    return not scripts_a & scripts_b


def compute_name_similarity(
    name_a: str | None,
    name_b: str | None,
) -> dict[str, float]:
    """Compute multiple string similarity metrics.

    Inputs must be pre-resolved strings (via resolve_best_name_variant).

    Args:
        name_a: Reference street name (string or None)
        name_b: Target street name (string or None)

    Returns:
        Dictionary with:
            - levenshtein_ratio: Normalized Levenshtein distance (0-1)
            - jaro_winkler: Jaro-Winkler similarity (0-1)
            - token_sort_ratio: Token-sorted fuzzy ratio (0-1)
            - token_set_ratio: Token set ratio (0-1, handles subsets)
            - partial_ratio: Partial string ratio (0-1)
            - soundex_match: 1.0 if first words have same soundex code
            - metaphone_similarity: Similarity of metaphone encodings (0-1)
            - has_name_ref: 1.0 if reference has non-empty name
            - has_name_target: 1.0 if target has non-empty name
            - name_is_generic: 1.0 if either name matches generic pattern
    """

    # Compute name presence flags (whitespace-only names count as missing)
    has_name_ref = 1.0 if name_a and name_a.strip() else 0.0
    has_name_target = 1.0 if name_b and name_b.strip() else 0.0

    if not has_name_ref or not has_name_target:
        # Return neutral scores when names are missing
        # This prevents penalizing valid geometric matches just because
        # one dataset doesn't have name data for this segment
        result = _MISSING_NAMES_RESULT.copy()
        result["has_name_ref"] = has_name_ref
        result["has_name_target"] = has_name_target
        return result

    # Normalize names
    norm_a = normalize_street_name(name_a)
    norm_b = normalize_street_name(name_b)

    # Handle empty after normalization (e.g., name was just punctuation)
    if not norm_a or not norm_b:
        result = _MISSING_NAMES_RESULT.copy()
        result["has_name_ref"] = has_name_ref
        result["has_name_target"] = has_name_target
        return result

    # Check if either name is generic
    name_is_generic = 1.0 if (is_generic_name(name_a) or is_generic_name(name_b)) else 0.0

    # Cross-script pairs (e.g. kanji vs romanization): character-level string
    # metrics are meaningless and would score ~0.0, feeding a strong false
    # "different name" signal on genuine matches. Return NaN so XGBoost treats
    # the comparison as missing rather than mismatched.
    if _names_are_cross_script(norm_a, norm_b):
        result = _MISSING_NAMES_RESULT.copy()
        result["has_name_ref"] = has_name_ref
        result["has_name_target"] = has_name_target
        result["names_missing"] = False
        result["name_is_generic"] = name_is_generic
        return result

    # Compute various similarity metrics
    levenshtein_ratio = fuzz.ratio(norm_a, norm_b) / 100.0
    jaro_winkler = JaroWinkler.normalized_similarity(norm_a, norm_b)
    token_sort_ratio = fuzz.token_sort_ratio(norm_a, norm_b) / 100.0
    token_set_ratio = fuzz.token_set_ratio(norm_a, norm_b) / 100.0
    partial_ratio = fuzz.partial_ratio(norm_a, norm_b) / 100.0

    # Phonetic matching - catches typos and transcription errors
    # Soundex and Metaphone are English phonetic algorithms: they produce meaningless
    # codes for non-Latin characters (CJK, Arabic, Cyrillic, etc.), creating noisy
    # false signals. Return NaN when either name contains non-Latin characters
    # so XGBoost learns to ignore phonetics for these pairs.
    either_non_latin = _has_non_latin_alpha(norm_a) or _has_non_latin_alpha(norm_b)

    if either_non_latin:
        soundex_match = _nan
        metaphone_similarity = _nan
    else:
        # Soundex on the key content word (longest word after filtering road type
        # words like street/avenue/north derived from STREET_ABBREVIATIONS).
        key_a = _soundex_key_word(norm_a)
        key_b = _soundex_key_word(norm_b)
        soundex_a = jellyfish.soundex(key_a) if key_a else ""
        soundex_b = jellyfish.soundex(key_b) if key_b else ""
        # Un-encodable names (e.g. purely numeric like "90") produce empty
        # phonetic codes — that's a missing comparison, not a mismatch.
        soundex_match = (
            (1.0 if soundex_a == soundex_b else 0.0) if soundex_a and soundex_b else _nan
        )

        # Metaphone on full name for better typo tolerance
        metaphone_a = jellyfish.metaphone(norm_a) if norm_a else ""
        metaphone_b = jellyfish.metaphone(norm_b) if norm_b else ""
        metaphone_similarity = (
            fuzz.ratio(metaphone_a, metaphone_b) / 100.0 if metaphone_a and metaphone_b else _nan
        )

    # Names match if any metric is very high
    names_match = levenshtein_ratio > 0.9 or token_sort_ratio > 0.9 or token_set_ratio > 0.95

    return {
        "levenshtein_ratio": levenshtein_ratio,
        "jaro_winkler": jaro_winkler,
        "token_sort_ratio": token_sort_ratio,
        "token_set_ratio": token_set_ratio,
        "partial_ratio": partial_ratio,
        "soundex_match": soundex_match,
        "metaphone_similarity": metaphone_similarity,
        "names_match": names_match,
        "names_missing": False,
        "has_name_ref": has_name_ref,
        "has_name_target": has_name_target,
        "name_is_generic": name_is_generic,
    }


def extract_name_variants(names_dict) -> list[str]:
    """Extract all name variants from an Overture names dict.

    Overture Names schema (https://docs.overturemaps.org/schema/reference/transportation/segment/):
    - primary: The default/main name (string)
    - common: Dict of language code -> name (e.g., {"en": "Lake Geneva", "fr": "Le Léman"})
    - rules: Array of NameRule dicts, each with:
        - value: The name string
        - variant: Type (common, official, alternate, short)
        - language: Language code or None
        - between: [start, end] geometric scope (0-1 fractions along segment)
        - side: Which side of the road (left/right)

    Note: This function extracts ALL name variants regardless of their ``between``
    range or ``side`` scope. The caller (resolve_best_name_variant) uses this for
    cross-language fallback matching — the LR resolution in parse_names_lr already
    handles range-specific name selection for the primary comparison.

    Returns a deduplicated (case-insensitive) list of all available name strings.
    """
    if not names_dict or not isinstance(names_dict, dict):
        return []

    variants: list[str] = []
    seen: set[str] = set()

    def _add(value):
        if isinstance(value, str) and value:
            lower = value.lower()
            if lower not in seen:
                variants.append(value)
                seen.add(lower)

    # 1. Primary name
    _add(names_dict.get("primary"))

    # 2. Common names — dict format or Overture numpy array-of-arrays
    common = names_dict.get("common")
    if isinstance(common, dict):
        for lang_name in common.values():
            _add(lang_name)
    elif hasattr(common, "__iter__") and not isinstance(common, str):
        # Overture format: numpy array of [lang_code, name] pairs
        for item in common:
            if hasattr(item, "__len__") and len(item) == 2:
                _add(item[1])  # item[0] is lang code, item[1] is name

    # 3. Rules (array of NameRule dicts with value, variant, language, between, side)
    rules = names_dict.get("rules")
    if rules is None:
        return variants

    # Handle numpy arrays
    if hasattr(rules, "tolist"):
        rules = rules.tolist()

    if not isinstance(rules, list):
        return variants

    for rule in rules:
        if not isinstance(rule, dict):
            continue
        _add(rule.get("value"))

    return variants


def resolve_best_name_variant(
    ref_names_raw,
    target_names_raw=None,
) -> tuple[str | None, str | None]:
    """Find the best-matching name variant pair across ref and target.

    Bilateral resolution: when both sides have multilingual names, finds the
    (ref_variant, target_variant) pair with highest similarity. When only one
    side has variants, resolves against the other side's primary name.

    Primary names are derived from the structs — no flat name params needed.

    Args:
        ref_names_raw: Raw Overture names dict with primary + rules, or None
        target_names_raw: Raw target names dict (Overture format), or None

    Returns:
        Tuple of (best_ref_name, best_target_name) — the best-matching pair.
    """
    ref_variants = extract_name_variants(ref_names_raw) if ref_names_raw else []
    target_variants = extract_name_variants(target_names_raw) if target_names_raw else []

    # Derive primary names from structs
    ref_name = ref_names_raw.get("primary") if isinstance(ref_names_raw, dict) else None
    target_name = target_names_raw.get("primary") if isinstance(target_names_raw, dict) else None

    # Neither side has variants — return primary names
    if not ref_variants and not target_variants:
        return ref_name, target_name

    # Both sides have variants — find best (ref, target) pair
    if ref_variants and target_variants:
        best_score = -1.0
        best_ref = ref_name
        best_target = target_name

        # Normalize each target variant once, up front, instead of re-normalizing
        # it on every iteration of the ref-variant loop (O(n+m) instead of O(n*m)).
        norm_targets = [
            (tv, norm_tv) for tv in target_variants if (norm_tv := normalize_street_name(tv))
        ]

        for rv in ref_variants:
            norm_rv = normalize_street_name(rv)
            if not norm_rv:
                continue
            for tv, norm_tv in norm_targets:
                score = fuzz.ratio(norm_rv, norm_tv) / 100.0
                if score > best_score:
                    best_score = score
                    best_ref = rv
                    best_target = tv
                    if score == 1.0:
                        return best_ref, best_target

        return best_ref, best_target

    # Only ref has variants — resolve against target primary
    if ref_variants and not target_variants:
        if not target_name:
            return ref_name, target_name

        if len(ref_variants) == 1:
            return ref_variants[0], target_name

        norm_target = normalize_street_name(target_name)
        if not norm_target:
            return ref_name, target_name

        best_score = -1.0
        best_ref = ref_name
        for rv in ref_variants:
            norm_rv = normalize_street_name(rv)
            if not norm_rv:
                continue
            score = fuzz.ratio(norm_rv, norm_target) / 100.0
            if score > best_score:
                best_score = score
                best_ref = rv
                if score == 1.0:
                    break

        return best_ref, target_name

    # Only target has variants — resolve against ref primary
    if not ref_name:
        return ref_name, target_name

    if len(target_variants) == 1:
        return ref_name, target_variants[0]

    norm_ref = normalize_street_name(ref_name)
    if not norm_ref:
        return ref_name, target_name

    best_score = -1.0
    best_target = target_name
    for tv in target_variants:
        norm_tv = normalize_street_name(tv)
        if not norm_tv:
            continue
        score = fuzz.ratio(norm_ref, norm_tv) / 100.0
        if score > best_score:
            best_score = score
            best_target = tv
            if score == 1.0:
                break

    return ref_name, best_target


@lru_cache(maxsize=100_000)
def normalize_street_name(name: str) -> str:
    """Normalize street name for comparison.

    - Unicode NFKC normalization (full-width → half-width, compatibility chars)
    - Convert to lowercase
    - Expand abbreviations (Latin text only)
    - Remove extra whitespace
    - Remove common punctuation

    Memoized: street names repeat heavily across candidate pairs (both within a
    dataset and across ref/target variants of the same pair), so caching avoids
    recomputing the NFKC + abbreviation-expansion pass for names already seen.
    """
    if not name or not isinstance(name, str):
        return ""

    # Unicode NFKC normalization: normalizes full-width chars (Ｔｏｋｙｏ → Tokyo),
    # compatibility characters, and composed forms. Critical for CJK data where
    # full-width Latin and half-width katakana are common.
    name = unicodedata.normalize("NFKC", name)

    # Lowercase
    name = name.lower().strip()

    # Remove common punctuation
    name = name.replace(".", "").replace(",", "").replace("-", " ")

    # Add spaces around name for abbreviation matching
    name = f" {name} "

    # Leading "St" followed by another word is almost always "Saint"
    # (St Louis, St Charles Ave) — expand it before the abbreviation pass
    # would clobber it into "street".
    if name.startswith(" st ") and len(name.split()) >= 2:
        name = " saint " + name[4:]

    # Expand abbreviations (only effective for Latin text, harmless for CJK).
    # Iterate only over keys that can actually match (dots already stripped above).
    for abbr, full in _EXPANDABLE_ABBREVIATIONS.items():
        name = name.replace(abbr, full)

    # Clean up extra whitespace
    name = " ".join(name.split())

    return name


def extract_numeric_suffix(name: str | None) -> int | None:
    """Extract numeric suffix from road name (e.g., 'Interstate 5' -> 5).

    Useful for matching numbered routes.
    """
    if not name:
        return None

    # Find all numbers in the name, excluding ordinals (5th, 42nd): those are
    # name words ("5th Avenue"), not route numbers, and comparing them across
    # pairs produces false matches like "5th Avenue" vs "5th Street" -> 1.0.
    numbers = re.findall(r"\d+(?!\d)(?!(?:st|nd|rd|th)\b)", name, re.IGNORECASE)

    if numbers:
        # Return the last number (often the route number)
        return int(numbers[-1])

    return None


def compute_name_numeric_match(name_a: str | None, name_b: str | None) -> float:
    """Compute numeric route matching score for numbered routes (I-90, US-101, etc.).

    This feature helps match numbered routes that may have different formatting
    (e.g., "Interstate 90" vs "I-90", "US Route 101" vs "US-101").
    Inputs must be pre-resolved strings.

    Args:
        name_a: Reference name (string or None)
        name_b: Target name (string or None)

    Returns:
        1.0 if both have matching route numbers
        NaN if neither has a number (no signal)
        0.0 if route numbers mismatch
        NaN if only one has a number (no signal)
    """

    # Extract numeric suffixes
    num_a = extract_numeric_suffix(name_a)
    num_b = extract_numeric_suffix(name_b)

    # Neither has a number - no signal
    if num_a is None and num_b is None:
        return float("nan")

    # Only one has a number - no signal
    if num_a is None or num_b is None:
        return float("nan")

    # Both have numbers - check if they match
    if num_a == num_b:
        return 1.0
    else:
        return 0.0
