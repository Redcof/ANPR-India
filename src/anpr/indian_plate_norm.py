"""Format-aware normalizer for Indian licence-plate OCR text.

Approach: every plate format is a tuple of typed slots. Each OCR string is fitted
against every template of the same length. Cost = number of character repairs
(+ a layout prior). The cheapest valid fit wins; no fit -> plain alphanumerics.
"""

from __future__ import annotations

import re
from collections import defaultdict

# Slot markers. Literal slots are plain letters ("B", "H", "V", ...), so the
# markers must never collide with a real plate letter (the old "D" token did).
DIGIT, LETTER, ARROW = "#", "@", "^"
ARROW_PENALTY = (
    2  # heuristic: price of treating a leading junk char as the Defence arrow
)

_TO_DIGIT = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "B": "8",
}
# Asymmetric on purpose: '4'->'A' allowed, 'A'->'4' not (it would "repair" genuine letters).
_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "8": "B"}
_NON_ALNUM = re.compile(r"[^A-Z0-9]")

# t = [
#     (0, ("#", "#", "B", "H", "#", "#", "#", "#", "@", "@")),
#     (0, ("#", "#", "B", "H", "#", "#", "#", "#", "@")),
#     (0, ("@", "@", "V", "A", "@", "@", "#", "#", "#", "#")),
#     (0, ("@", "@", "V", "A", "@", "@", "#", "#", "#")),
#     (0, ("@", "@", "V", "A", "@", "@", "#", "#")),
#     (0, ("@", "@", "V", "A", "@", "@", "#")),
#     (0, ("@", "@", "V", "A", "@", "#", "#", "#", "#")),
#     (0, ("@", "@", "V", "A", "@", "#", "#", "#")),
#     (0, ("@", "@", "V", "A", "@", "#", "#")),
#     (0, ("@", "@", "V", "A", "@", "#")),
#     (0, ("#", "#", "#", "C", "D", "#", "#", "#", "#")),
#     (0, ("#", "#", "#", "C", "D", "#", "#", "#")),
#     (0, ("#", "#", "#", "C", "D", "#", "#")),
#     (0, ("#", "#", "#", "C", "D", "#")),
#     (0, ("#", "#", "C", "D", "#", "#", "#", "#")),
#     (0, ("#", "#", "C", "D", "#", "#", "#")),
#     (0, ("#", "#", "C", "D", "#", "#")),
#     (0, ("#", "#", "C", "D", "#")),
#     (0, ("#", "C", "D", "#", "#", "#", "#")),
#     (0, ("#", "C", "D", "#", "#", "#")),
#     (0, ("#", "C", "D", "#", "#")),
#     (0, ("#", "C", "D", "#")),
#     (0, ("#", "#", "#", "C", "C", "#", "#", "#", "#")),
#     (0, ("#", "#", "#", "C", "C", "#", "#", "#")),
#     (0, ("#", "#", "#", "C", "C", "#", "#")),
#     (0, ("#", "#", "#", "C", "C", "#")),
#     (0, ("#", "#", "C", "C", "#", "#", "#", "#")),
#     (0, ("#", "#", "C", "C", "#", "#", "#")),
#     (0, ("#", "#", "C", "C", "#", "#")),
#     (0, ("#", "#", "C", "C", "#")),
#     (0, ("#", "C", "C", "#", "#", "#", "#")),
#     (0, ("#", "C", "C", "#", "#", "#")),
#     (0, ("#", "C", "C", "#", "#")),
#     (0, ("#", "C", "C", "#")),
#     (0, ("#", "#", "#", "U", "N", "#", "#", "#", "#")),
#     (0, ("#", "#", "#", "U", "N", "#", "#", "#")),
#     (0, ("#", "#", "#", "U", "N", "#", "#")),
#     (0, ("#", "#", "#", "U", "N", "#")),
#     (0, ("#", "#", "U", "N", "#", "#", "#", "#")),
#     (0, ("#", "#", "U", "N", "#", "#", "#")),
#     (0, ("#", "#", "U", "N", "#", "#")),
#     (0, ("#", "#", "U", "N", "#")),
#     (0, ("#", "U", "N", "#", "#", "#", "#")),
#     (0, ("#", "U", "N", "#", "#", "#")),
#     (0, ("#", "U", "N", "#", "#")),
#     (0, ("#", "U", "N", "#")),
#     (0, ("#", "#", "@", "#", "#", "#", "#", "#", "#", "@")),
#     (0, ("#", "#", "@", "#", "#", "#", "#", "#", "@")),
#     (2, ("^", "#", "#", "@", "#", "#", "#", "#", "#", "#", "@")),
#     (2, ("^", "#", "#", "@", "#", "#", "#", "#", "#", "@")),
#     (0, ("@", "@", "#", "#", "@", "@", "#", "#", "#", "#")),
#     (2, ("@", "@", "#", "#", "@", "@", "#", "#", "#")),
#     (2, ("@", "@", "#", "#", "@", "@", "#", "#")),
#     (2, ("@", "@", "#", "#", "@", "@", "#")),
#     (0, ("@", "@", "#", "#", "@", "#", "#", "#", "#")),
#     (2, ("@", "@", "#", "#", "@", "#", "#", "#")),
#     (2, ("@", "@", "#", "#", "@", "#", "#")),
#     (2, ("@", "@", "#", "#", "@", "#")),
#     (0, ("@", "@", "#", "#", "@", "@", "@", "#", "#", "#", "#")),
#     (2, ("@", "@", "#", "#", "@", "@", "@", "#", "#", "#")),
#     (2, ("@", "@", "#", "#", "@", "@", "@", "#", "#")),
#     (2, ("@", "@", "#", "#", "@", "@", "@", "#")),
#     (1, ("@", "@", "#", "@", "@", "#", "#", "#", "#")),
#     (3, ("@", "@", "#", "@", "@", "#", "#", "#")),
#     (3, ("@", "@", "#", "@", "@", "#", "#")),
#     (3, ("@", "@", "#", "@", "@", "#")),
#     (1, ("@", "@", "#", "@", "#", "#", "#", "#")),
#     (3, ("@", "@", "#", "@", "#", "#", "#")),
#     (3, ("@", "@", "#", "@", "#", "#")),
#     (3, ("@", "@", "#", "@", "#")),
#     (1, ("@", "@", "#", "@", "@", "@", "#", "#", "#", "#")),
#     (3, ("@", "@", "#", "@", "@", "@", "#", "#", "#")),
#     (3, ("@", "@", "#", "@", "@", "@", "#", "#")),
#     (3, ("@", "@", "#", "@", "@", "@", "#")),
# ]


def _build_templates() -> dict[int, list[tuple[int, int, tuple[str, ...]]]]:
    """Return {length: [(prior, priority_index, slots), ...]}. Order = format priority."""
    t: list[tuple[int, tuple[str, ...]]] = []

    # Bharat: 2 digits + BH + 4 digits + 1-2 letters
    for suf in (2, 1):
        t.append((0, (DIGIT, DIGIT, "B", "H") + (DIGIT,) * 4 + (LETTER,) * suf))

    # Vintage: 2 letters + VA + 1-2 letters + 1-4 digits
    for ser in (2, 1):
        for num in (4, 3, 2, 1):
            t.append((0, (LETTER, LETTER, "V", "A") + (LETTER,) * ser + (DIGIT,) * num))

    # Diplomatic: 1-3 digits + CD|CC|UN + 1-4 digits
    for tag in ("CD", "CC", "UN"):
        for code in (3, 2, 1):
            for num in (4, 3, 2, 1):
                t.append((0, (DIGIT,) * code + (tag[0], tag[1]) + (DIGIT,) * num))

    # Defence: [arrow] 2 digits + letter + 5-6 digits + letter
    for with_arrow in (False, True):
        for serial in (6, 5):
            core = (DIGIT, DIGIT, LETTER) + (DIGIT,) * serial + (LETTER,)
            t.append((ARROW_PENALTY, (ARROW,) + core) if with_arrow else (0, core))

    # State/UT: 2 letters + 1-2 digits + 1-3 letters + 1-4 digits
    # Layout prior (heuristic): 4-digit number and 2-digit RTO are the common case.
    for rto in (2, 1):
        for ser in (2, 1, 3):
            for num in (4, 3, 2, 1):
                prior = (2 if num != 4 else 0) + (1 if rto != 2 else 0)
                t.append(
                    (
                        prior,
                        (LETTER, LETTER)
                        + (DIGIT,) * rto
                        + (LETTER,) * ser
                        + (DIGIT,) * num,
                    )
                )
    by_len: dict[int, list[tuple[int, int, tuple[str, ...]]]] = defaultdict(list)
    for idx, (prior, slots) in enumerate(t):
        by_len[len(slots)].append((prior, idx, slots))
    return dict(by_len)


_BY_LEN = _build_templates()  # built once at import


def _fit(chars: str, slots: tuple[str, ...]) -> tuple[int, str] | None:
    """Fit chars into slots. Returns (repair_count, text) or None if impossible."""
    cost = 0
    out: list[str] = []
    for ch, slot in zip(chars, slots):
        if slot == ARROW:
            continue  # junk char consumed, not emitted
        if slot == DIGIT:
            if ch.isdigit():
                out.append(ch)
            elif ch in _TO_DIGIT:
                out.append(_TO_DIGIT[ch])
                cost += 1
            else:
                return None
        elif slot == LETTER:
            if ch.isalpha():
                out.append(ch)
            elif ch in _TO_LETTER:
                out.append(_TO_LETTER[ch])
                cost += 1
            else:
                return None
        elif ch == slot:  # literal letter (B, H, V, A, C, D, U, N)
            out.append(ch)
        elif _TO_LETTER.get(ch) == slot:
            out.append(slot)
            cost += 1
        else:
            return None
    return cost, "".join(out)


def normalize(raw_text: str, force_out: bool = True) -> str:
    """Return the cleaned plate text; fall back to raw alphanumerics (or "")."""
    alnum = _NON_ALNUM.sub("", raw_text.upper())  # also drops arrows/spaces/dashes
    best_score: tuple[int, int] | None = None
    best_text: str | None = None
    for prior, idx, slots in _BY_LEN.get(len(alnum), ()):
        fit = _fit(alnum, slots)
        if fit is None:
            continue
        score = (fit[0] + prior, idx)
        if best_score is None or score < best_score:
            best_score, best_text = score, fit[1]
    if best_text is not None:
        return best_text
    return alnum if force_out else ""


if __name__ == "__main__":
    cases = [
        ("KA O1 AB 1234", "KA01AB1234"),
        ("MH-12-4B-I23S", "MH12AB1235"),
        ("22 BH I234 4B", "22BH1234AB"),
        ("77-CD-I2O", "77CD120"),
        ("DL 1 C 9999", "DL1C9999"),
        ("INVALID123", "INVALI0123"),
        ("KAAARF1234", "KAAARF1234"),
        ("↑09D123456M", "09D123456M"),
        ("", ""),
    ]
    for raw, want in cases:
        got = normalize(raw)
        print(
            f"{'OK ' if got == want else 'BAD'} {raw!r:<18} -> {got!r:<16} (want {want!r})"
        )
    assert normalize("KAAARF1234", force_out=False) == ""
