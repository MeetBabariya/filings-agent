"""Mark an answer. The agent must finish with a line 'ANSWER: ...'."""
import re

NONE = re.compile(r"not (available|found|reported|disclosed)|n/a|unavailable", re.I)


def final(text):
    m = re.findall(r"ANSWER:\s*(.+)", text or "")
    if m:
        return m[-1].strip().strip("*` ")
    t = (text or "").strip().strip("*`. ")
    return t if NONE.fullmatch(t) else None  # a bare "NOT AVAILABLE" is a clear answer


def number(s):
    m = re.search(r"(\()?-?\$?\s*-?\(?\d[\d,]*\.?\d*", s.replace("\u2212", "-"))
    if not m:
        return None
    t = m[0]
    x = float(re.sub(r"[^\d.]", "", t).rstrip("."))
    return -x if "-" in t or "(" in t else x


def mark(q, text):
    """Returns 'correct', 'wrong', 'declined' (said not available when an answer exists) or 'no answer'."""
    a = final(text)
    if a is None:
        return "no answer"
    if q["unit"] == "none":
        return "correct" if NONE.search(a) else "wrong"
    if NONE.search(a):
        return "declined"
    if q["unit"] == "year":
        return "correct" if set(re.findall(r"20\d\d", a)) == {q["answer"]} else "wrong"
    if q["unit"] == "name":
        k = lambda n: re.sub(r"[^a-z0-9]", "", n.lower())
        names = q["options"]
        hit = [n for n in names if k(n) in k(a) or (len(k(a)) >= 4 and k(a) in k(n))]
        return "correct" if hit == [q["answer"]] else "wrong"
    x, y = number(a), q["answer"]
    if x is None:
        return "no answer"
    if q.get("either_sign"):
        x, y = abs(x), abs(y)
    tol = {"usd_m": max(0.005 * abs(y), 0.06), "%": max(0.01 * abs(y), 0.15), "x": max(0.01 * abs(y), 0.015)}[q["unit"]]
    return "correct" if abs(x - y) <= tol else "wrong"
