#!/usr/bin/env python3
"""Capability test against a running llama-server (OpenAI-compatible endpoint).

Asks every question at temperature 0 and checks the final answer automatically. The model is told to
end with a line "RISPOSTA: <answer>" (the marker is kept from the original runs so results stay
comparable); some models put the answer on the line after the marker, which is handled.

    capability_test.py LABEL [--set easy|hard] [--port 8080] [--max-tokens 1000] [--extra '{"json": 1}']

Writes results/cap_LABEL_SET.json with every answer and a per-category summary.
"""
import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

from questions_easy import EASY
from questions_hard import HARD, norm

TAIL = ("\n\nAlla fine scrivi una riga che inizia con 'RISPOSTA:' seguita solo dalla risposta finale. / "
        "End with a line starting with 'RISPOSTA:' followed only by the final answer.")
MARKER = re.compile(r"RISPOSTA\s*:", re.I)


def ask(port: int, question: str, max_tokens: int, extra: dict) -> dict:
    body = {"messages": [{"role": "user", "content": question + TAIL}],
            "max_tokens": max_tokens, "temperature": 0, **extra}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))


def final_answer(text: str) -> tuple[str, bool]:
    """Return (answer, whether the marker was found)."""
    lines = [l for l in text.splitlines() if MARKER.search(l)]
    if not lines:
        return text.strip()[-200:], False
    ans = MARKER.split(lines[-1])[-1].strip()
    if not ans.strip("*` "):  # marker alone on its line: the answer is on the next non-empty line
        after = MARKER.split(text)[-1].splitlines()
        ans = next((l.strip() for l in after if l.strip("*` \t")), "")
    return ans, True


def is_correct(ans: str, expected: str) -> bool:
    if not ans:
        return False
    if expected.startswith("NORM:"):
        return norm(ans).strip(".") == expected[5:]
    return bool(re.search(expected, ans, re.I | re.M))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("label")
    p.add_argument("--set", choices=["easy", "hard"], default="easy")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--max-tokens", type=int, default=1000)
    p.add_argument("--extra", type=json.loads, default={}, help="extra JSON fields for the request")
    a = p.parse_args()

    questions = EASY if a.set == "easy" else HARD
    results, t0, tokens, gen_s = [], time.time(), 0, 0.0
    for i, (cat, q, expected) in enumerate(questions):
        text, n, finish = "", 0, "error"
        try:
            d = ask(a.port, q, a.max_tokens, a.extra)
            text = d["choices"][0]["message"].get("content") or ""
            finish = d["choices"][0].get("finish_reason")
            t = d.get("timings", {})
            n = t.get("predicted_n", 0)
            tokens += n
            gen_s += t.get("predicted_ms", 0) / 1000
        except Exception as e:  # keep going: one failed request should not lose the whole run
            text = f"[request failed: {e}]"
        ans, has_marker = final_answer(text)
        ok = is_correct(ans, expected)
        results.append({"i": i, "cat": cat, "ok": ok, "answer": ans[:120], "has_marker": has_marker,
                        "empty": not text.strip(), "tokens": n, "finish": finish, "tail": text[-400:]})
        print(f"{i:2d} {cat} {'OK' if ok else '--'} {ans[:70]!r}", flush=True)

    by_cat = {}
    for r in results:
        by_cat.setdefault(r["cat"], []).append(r["ok"])
    summary = {
        "label": a.label, "set": a.set, "score": sum(r["ok"] for r in results), "n": len(results),
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()},
        "empty": sum(r["empty"] for r in results), "no_marker": sum(not r["has_marker"] for r in results),
        "truncated": sum(r["finish"] == "length" for r in results),
        "minutes": round((time.time() - t0) / 60, 1),
        "gen_tok_s": round(tokens / gen_s, 1) if gen_s else None,
        "avg_tokens": round(tokens / len(results)),
    }
    out = Path("results") / f"cap_{a.label}_{a.set}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
