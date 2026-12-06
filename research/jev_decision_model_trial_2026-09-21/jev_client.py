"""Minimal Jev (TypeSafe System One) client over OpenRouter's alpha decisions endpoint."""

import json
import pathlib
import time
import urllib.error
import urllib.request

ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
MODEL = "typesafe/jev-1.13"


def _find_key(o):
    if isinstance(o, str) and o.startswith("sk-"):
        return o
    if isinstance(o, dict):
        for v in o.values():
            k = _find_key(v)
            if k:
                return k
    return None


def load_key():
    for p in [
        pathlib.Path.home() / ".local/share/opencode/auth.json",
        pathlib.Path.home() / ".config/opencode/auth.json",
    ]:
        if p.exists():
            k = _find_key(json.load(open(p)).get("openrouter", {}))  # noqa: SIM115
            if k:
                return k
    raise SystemExit("no openrouter key found")


KEY = load_key()


def decide(state, questions, model=MODEL, retries=4, timeout=120):
    body = {"model": model, "state": state, "questions": questions}
    data = json.dumps(body).encode()
    for attempt in range(retries):
        req = urllib.request.Request(
            ENDPOINT,
            data=data,
            headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:500]
            if e.code in (429, 529) and attempt < retries - 1:
                time.sleep(2**attempt)
                continue
            raise RuntimeError(f"HTTP {e.code}: {msg}")  # noqa: B904
        except Exception:
            if attempt < retries - 1:
                time.sleep(2**attempt)
                continue
            raise
    raise RuntimeError("unreachable")


if __name__ == "__main__":
    state = {
        "reference_segment": {
            "id": "R1",
            "name": "Massachusetts Ave",
            "class": "secondary",
            "length_m": 412.0,
        },
        "target_segment": {
            "id": "T1",
            "name": "MASSACHUSETTS AVENUE",
            "class": "arterial",
            "length_m": 118.0,
        },
        "features": {
            "name_similarity": 0.94,
            "hausdorff_distance_m": 4.1,
            "heading_diff_deg": 3.2,
            "ref_coverage": 0.29,
            "target_coverage": 0.98,
            "overlap_m": 115.0,
        },
    }
    questions = {
        "same_road": {
            "type": "noul",
            "instructions": "Do the reference and target segments represent the same physical traveled way?",
            "criteria": {
                "true": "Same physical roadway; partial overlap from differing segmentation still counts.",
                "false": "Different roadways: parallel sibling, separated cycleway, or cross street.",
            },
        },
        "decision": {
            "type": "choice",
            "instructions": "Choose the labeling decision for this candidate pair.",
            "criteria": {
                "match": "Confidently the same physical road.",
                "no_match": "Confidently not the same physical road.",
                "unsure": "Evidence insufficient to settle it.",
            },
        },
    }
    t = time.time()
    out = decide(state, questions)
    print(f"latency {time.time() - t:.2f}s")
    print(json.dumps(out, indent=1))
