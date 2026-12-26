"""Self-learning harness for raptor (`raptor learn`).

After every `raptor run` task the harness:

1. scores the answer (quality 0-100 from coverage, structure, relevance,
   repetition, truncation and refusal signals),
2. can enhance it: a plain draft, then a polished final answer written with
   the learned playbook; the higher-scoring version wins,
3. reflects on the task: the local model extracts at most one reusable lesson
   (a heuristic fallback picks a lesson from the quality signals when the
   model cannot answer in JSON),
4. stores the lesson as a skill in a versioned playbook
   (`learn/playbook.json`; every change is snapshotted under `learn/history/`),
5. injects the active skills into future system prompts.

The task journal (`learn/tasks.jsonl`) feeds the rolling "smart rate".
Every playbook change records its before/after diff, so `raptor learn undo` or
`raptor learn revert <version>` can restore any earlier version at any time.

No model weights are trained: learning is a prompt playbook plus evaluation.
Data lives under `~/.raptor/learn/` (or `RAPTOR_HOME`).
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from .util import home_dir, read_json, write_json

BASELINE_N = 5
MAX_INSTRUCTION = 400
HEADER_TMPL = "## Learned playbook (v{version})\nLessons from past tasks — apply them when relevant, never mention them:"

# ---------------------------------------------------------------- quality scoring

_TOKEN_RE = re.compile(r"[A-Za-z0-9_']+|[\u3400-\u4dbf\u4e00-\u9fff]", re.U)
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+|(?<=[。！？])")
_REFUSAL_RE = re.compile(
    r"^\s*(?:(?:i'?m|i am)\s+sorry|i apologi[sz]e|i (?:cannot|can't|won't|will not|am unable to|am not able to|"
    r"must decline)|as an ai(?: language model)?\b|sorry,?\s+(?:but\s+)?i\b|cannot\s+help\s+with|can'?t\s+help\s+with)",
    re.I,
)
_DETAIL_WORDS = {
    "explain", "why", "how", "compare", "describe", "analyze", "analyse", "write", "design",
    "plan", "summarize", "summarise", "prove", "derive", "steps", "difference", "debug", "fix",
    "implement", "example", "elaborate", "discuss", "evaluate", "review", "list", "draft",
}
_DETAIL_CJK = ("详细", "解释", "为什么", "如何", "怎么", "比较", "分析", "步骤", "区别", "写")
_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "have", "your", "what", "when", "where",
    "which", "why", "how", "does", "did", "can", "could", "would", "should", "into", "about",
    "explain", "describe", "write", "please", "give", "make", "more", "than", "then", "them",
    "they", "you", "are", "was", "were", "will", "been", "not", "but", "its", "it's", "hello",
    "hi", "hey", "thanks", "thank", "tell", "show", "help", "need", "want", "some", "know",
    "there", "here", "just", "like", "also", "very", "much", "many", "good", "best", "only",
}


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text or "")


def _topic_keys(prompt: str) -> list[str]:
    p = (prompt or "").lower()
    keys: list[str] = []
    seen: set[str] = set()
    for w in re.findall(r"[a-z][a-z0-9_'-]{2,}", p):
        w = w.strip("'-")
        if len(w) >= 3 and w not in _STOP and w not in seen:
            seen.add(w)
            keys.append(w)
    for run in re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]+", p):
        for i in range(len(run) - 1):
            bg = run[i:i + 2]
            if bg not in seen:
                seen.add(bg)
                keys.append(bg)
    return keys[:20]


def score_answer(text: str, prompt: str = "", finish_reason: str | None = None) -> dict[str, Any]:
    """Heuristic answer quality 0-100 with transparent signals (no model needed).

    Components: coverage/presence (30), structure (15), lexical diversity (15),
    prompt-topic relevance (20), directness / non-refusal (20); then penalties for
    truncation, duplicated sentences, word loops, prompt echoing and abrupt ends.
    """
    t = (text or "").strip()
    if not t:
        return {"score": 0.0, "signals": {"empty": True, "words": 0, "sentences": 0,
                                          "structure": 0.0, "relevance": None, "refusal": False}}
    toks = _tokenize(t)
    words = len(toks)
    uniq = len({w.lower() for w in toks})
    diversity = uniq / words if words else 0.0
    sentences = [s.strip() for s in _SENT_SPLIT.split(t) if s.strip()]
    dupes = max(0, len(sentences) - len({s.lower() for s in sentences}))

    p = (prompt or "").strip()
    pl = p.lower()
    p_words = set(re.findall(r"[a-z]+", pl))
    cjk_n = len(_CJK_RE.findall(p))
    wants_detail = (len(p) >= 24 or bool(p_words & _DETAIL_WORDS) or len(p) >= 6 and cjk_n >= 4
                    or "?" in p or "？" in p or any(w in p for w in _DETAIL_CJK))
    target = 45 if wants_detail else 10

    presence = min(1.0, words / target)

    s_struct = 0.0
    if sentences:
        s_struct += 4.0
    if len(sentences) >= 2:
        s_struct += 4.0
    has_list = bool(re.search(r"(?m)^\s*(?:[-*•–]|\d+[.)、])\s+", t))
    has_head = "```" in t or bool(re.search(r"(?m)^\s*#{1,6}\s+\S", t))
    if has_list or has_head:
        s_struct += 4.0
    if t.count("\n\n") >= 1 or len(sentences) >= 4:
        s_struct += 3.0
    s_struct = min(15.0, s_struct)

    s_div = min(1.0, diversity / 0.6) * 15.0

    keys = _topic_keys(p)
    if keys:
        low = t.lower()
        hit = sum(1 for k in keys if k in low)
        matched: float | None = hit / len(keys)
        s_rel = min(1.0, matched / 0.6) * 20.0
    else:
        matched = None
        s_rel = 20.0

    refusal = bool(_REFUSAL_RE.search(t[:240]))
    s_dir = 6.0 if refusal else 20.0

    score = 30.0 * presence + s_struct + s_div + s_rel + s_dir

    penalties: dict[str, float] = {}
    if finish_reason == "length":
        penalties["truncated"] = 12.0
    if dupes > 0:
        penalties["repetition"] = min(24.0, 8.0 * dupes)
    if words >= 25:
        top = Counter(w.lower() for w in toks).most_common(1)[0][1]
        if top / words > 0.22:
            penalties["word_loop"] = 8.0
    if len(p) >= 12 and words <= max(3, len(_tokenize(p))) * 3:
        if t.lower().lstrip("\"'` ").startswith(pl[:40]):
            penalties["echoes_prompt"] = 8.0
    if words >= 40 and not re.search(r"[.!?。！？…:：\"'`)\]]\s*$", t):
        penalties["abrupt_end"] = 4.0
    score = max(0.0, min(100.0, score - sum(penalties.values())))

    signals: dict[str, Any] = {
        "words": words, "sentences": len(sentences), "diversity": round(diversity, 2),
        "structure": round(s_struct, 1), "relevance": round(matched, 2) if matched is not None else None,
        "presence": round(presence, 2), "refusal": refusal,
    }
    signals.update(penalties)
    return {"score": round(score, 1), "signals": signals}


# ---------------------------------------------------------------- paths / playbook

def learn_dir() -> Path:
    return home_dir() / "learn"


def playbook_path() -> Path:
    return learn_dir() / "playbook.json"


def tasks_path() -> Path:
    return learn_dir() / "tasks.jsonl"


def mistakes_path() -> Path:
    return learn_dir() / "mistakes.jsonl"


def history_dir() -> Path:
    return learn_dir() / "history"


def _iso(ts: Any) -> str:
    try:
        return datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:  # noqa: BLE001
        return "—"


def _empty_stats() -> dict[str, Any]:
    return {"tasks": 0, "smart_rate": None, "smart_rate_before": None, "baseline": None,
            "gain": None, "last_delta": None, "updated": None}


def new_playbook() -> dict[str, Any]:
    return {"version": 0, "prev": None, "based_on": None, "reason": "initial",
            "created": None, "updated": None, "skills": [], "stats": _empty_stats()}


def slug_name(text: str, maxlen: int = 32) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", str(text or "").lower()).strip("-")
    if not s:
        s = "skill"
    return s[:maxlen].strip("-") or "skill"


_NAME_STOP = {
    "use", "always", "the", "a", "an", "to", "when", "for", "with", "and", "of", "in", "on", "that",
    "keep", "give", "make", "avoid", "do", "not", "be", "is", "are", "it", "its", "their", "your",
    "should", "must", "prefer", "include", "add", "start", "write", "answer", "answers", "as", "by",
    "from", "at", "if", "then", "so", "never", "more", "each", "every", "this", "these", "those",
    "into", "about", "than", "first", "also", "only", "just", "very", "own",
}


def _auto_name(instruction: str, maxlen: int = 32) -> str:
    """Derive a short kebab name from a lesson instruction (hash fallback for non-Latin text)."""
    raw = str(instruction or "")
    words = [w for w in re.findall(r"[a-z0-9]+", raw.lower()) if w not in _NAME_STOP]
    if not words:
        if _CJK_RE.search(raw):
            return "lesson-" + hashlib.sha1(_norm_text(raw).encode("utf-8", "replace")).hexdigest()[:6]
        words = re.findall(r"[a-z0-9]+", raw.lower()) or ["skill"]
    return slug_name("-".join(words[:3]), maxlen)


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s\u3400-\u4dbf\u4e00-\u9fff]+", " ", str(text or "").lower())).strip()


def _text_sim(a: str, b: str) -> float:
    ta = {w.lower() for w in _tokenize(a)}
    tb = {w.lower() for w in _tokenize(b)}
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    j = inter / len(ta | tb)
    cont = inter / min(len(ta), len(tb))
    return max(j, 0.8 if cont >= 0.9 else 0.0)


def skill_id(name: str, instruction: str) -> str:
    raw = (slug_name(name) + "|" + _norm_text(instruction)).encode("utf-8", "replace")
    return "sk-" + hashlib.sha1(raw).hexdigest()[:8]


def _norm_skill(s: dict[str, Any]) -> dict[str, Any]:
    instr = re.sub(r"\s+", " ", str(s.get("instruction") or "").strip())[:MAX_INSTRUCTION]
    name = slug_name(s.get("name"), 32) if str(s.get("name") or "").strip() else _auto_name(instr)
    try:
        conf = max(0.0, min(1.0, float(s.get("confidence", 0.6))))
    except (TypeError, ValueError):
        conf = 0.6
    tags = s.get("tags") if isinstance(s.get("tags"), list) else []
    tags = [slug_name(t, 24) for t in tags if str(t).strip()][:5]
    try:
        hits = max(1, int(s.get("hits") or 1))
    except (TypeError, ValueError):
        hits = 1
    try:
        uses = max(0, int(s.get("uses") or 0))
    except (TypeError, ValueError):
        uses = 0
    created = s.get("created")
    try:
        created = float(created) if created is not None else time.time()
    except (TypeError, ValueError):
        created = time.time()
    return {"id": str(s.get("id") or skill_id(name, instr)), "name": name, "instruction": instr,
            "tags": tags, "confidence": round(conf, 2), "source": str(s.get("source") or ""),
            "created": created, "updated": float(s.get("updated") or created), "hits": hits, "uses": uses}


def load_playbook() -> dict[str, Any]:
    raw = read_json(playbook_path(), None)
    pb = new_playbook()
    if not isinstance(raw, dict):
        return pb
    try:
        pb["version"] = max(0, int(raw.get("version") or 0))
    except (TypeError, ValueError):
        pb["version"] = 0
    for k in ("prev", "based_on"):
        try:
            pb[k] = int(raw[k]) if raw.get(k) is not None else None
        except (TypeError, ValueError):
            pb[k] = None
    pb["reason"] = str(raw.get("reason") or "")
    for k in ("created", "updated"):
        try:
            pb[k] = float(raw[k]) if raw.get(k) is not None else None
        except (TypeError, ValueError):
            pb[k] = None
    skills = raw.get("skills")
    if isinstance(skills, list):
        pb["skills"] = [_norm_skill(s) for s in skills
                        if isinstance(s, dict) and str(s.get("instruction") or "").strip()]
    stats = raw.get("stats")
    if isinstance(stats, dict):
        st = _empty_stats()
        st.update({k: stats.get(k) for k in st if k in stats})
        pb["stats"] = st
    return pb


def _hist_file(version: int) -> Path:
    return history_dir() / f"{int(version):04d}.json"


def _write_history(pb: dict[str, Any]) -> None:
    d = history_dir()
    d.mkdir(parents=True, exist_ok=True)
    write_json(_hist_file(int(pb.get("version") or 0)), pb)


def _persist(pb: dict[str, Any]) -> None:
    p = playbook_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    write_json(p, pb)
    _write_history(pb)


def ensure_initial() -> dict[str, Any]:
    """Load the active playbook, creating version 0 on disk if nothing exists yet."""
    pb = load_playbook()
    if not playbook_path().exists():
        ts = time.time()
        pb["created"] = pb["created"] or ts
        pb["updated"] = pb["updated"] or ts
        _persist(pb)
    return pb


def ensure_history(pb: dict[str, Any]) -> None:
    """Make sure the current version (and version 0) has a history snapshot."""
    if not _hist_file(0).exists():
        base = load_playbook() if int(pb.get("version") or 0) == 0 else new_playbook()
        if int(pb.get("version") or 0) == 0:
            base = copy.deepcopy(pb)
        ts = base.get("created") or time.time()
        base["version"] = 0
        base["prev"] = None
        base["based_on"] = None
        base["skills"] = [] if int(pb.get("version") or 0) != 0 else base.get("skills", [])
        base["created"] = ts
        base["updated"] = ts
        _write_history(base)
    if not _hist_file(int(pb.get("version") or 0)).exists():
        _write_history(pb)


def load_version(version: int) -> dict[str, Any] | None:
    try:
        v = int(version)
    except (TypeError, ValueError):
        return None
    if v == 0 and not _hist_file(0).exists():
        base = new_playbook()
        base["created"] = base["updated"] = time.time()
        return base
    raw = read_json(_hist_file(v), None)
    if not isinstance(raw, dict):
        return None
    raw = dict(raw)
    raw["version"] = v
    raw["skills"] = [_norm_skill(s) for s in raw.get("skills") or []
                     if isinstance(s, dict) and str(s.get("instruction") or "").strip()]
    st = _empty_stats()
    if isinstance(raw.get("stats"), dict):
        st.update({k: raw["stats"].get(k) for k in st if k in raw["stats"]})
    raw["stats"] = st
    return raw


def commit(pb: dict[str, Any], skills: list[dict[str, Any]], reason: str, prev: int | None = None,
           based_on: int | None = None) -> dict[str, Any]:
    """Create the next playbook version with `skills` and persist it (+ history snapshot)."""
    old = int(pb.get("version") or 0)
    ensure_history(pb)
    new = copy.deepcopy(pb)
    ts = time.time()
    new["version"] = old + 1
    new["prev"] = old if prev is None else int(prev)
    new["based_on"] = old if based_on is None else int(based_on)
    new["reason"] = str(reason or "update")
    new["created"] = ts
    new["updated"] = ts
    new["skills"] = [_norm_skill(s) for s in skills]
    _persist(new)
    return new


# ---------------------------------------------------------------- skill operations

def find_skill(pb: dict[str, Any], key: str) -> int | None:
    k = str(key or "").strip().lower()
    if not k:
        return None
    skills = pb.get("skills") or []
    for i, sk in enumerate(skills):
        if sk["id"].lower() == k or sk["name"].lower() == k:
            return i
    for i, sk in enumerate(skills):
        if sk["id"].lower().startswith(k) or k in sk["name"].lower():
            return i
    return None


def add_skill(pb: dict[str, Any], name: str | None = None, instruction: str = "",
              tags: list[str] | None = None, confidence: float = 0.7, source: str = "",
              reason: str | None = None, commit_now: bool = True,
              max_skills: int | None = None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Add a skill or reinforce a similar one. Never mutates the input playbook."""
    pb = copy.deepcopy(pb)
    instr = re.sub(r"\s+", " ", str(instruction or "").strip())[:MAX_INSTRUCTION]
    if len(instr) < 6:
        return pb, None
    nm = slug_name(name, 32) if str(name or "").strip() else _auto_name(instr)
    tg = [slug_name(t, 24) for t in (tags or []) if str(t).strip()][:5]
    try:
        conf = max(0.0, min(1.0, float(confidence)))
    except (TypeError, ValueError):
        conf = 0.6
    now = time.time()
    for sk in pb["skills"]:
        if sk["name"] == nm or _text_sim(sk["instruction"], instr) >= 0.7:
            sk["hits"] = int(sk.get("hits") or 1) + 1
            sk["confidence"] = round(min(1.0, max(float(sk.get("confidence") or 0.5), conf) + 0.05), 2)
            sk["tags"] = list(dict.fromkeys(list(sk.get("tags") or []) + tg))[:5]
            sk["updated"] = now
            if commit_now:
                pb["updated"] = now
                _persist(pb)
            return pb, {"action": "reinforced", "skill": copy.deepcopy(sk)}
    skill = {"id": skill_id(nm, instr), "name": nm, "instruction": instr, "tags": tg,
             "confidence": round(conf, 2), "source": str(source or ""), "created": now,
             "updated": now, "hits": 1, "uses": 0}
    skills = list(pb["skills"]) + [skill]
    removed: list[dict[str, Any]] = []
    if max_skills and len(skills) > int(max_skills):
        ranked = sorted(skills, key=lambda s: (float(s.get("confidence") or 0), int(s.get("hits") or 1),
                                               float(s.get("created") or 0)))
        while len(skills) > int(max_skills) and ranked:
            weak = ranked.pop(0)
            if weak["id"] == skill["id"]:  # never prune the lesson that was just learned
                if not ranked:
                    break
                weak = ranked.pop(0)
            skills = [s for s in skills if s["id"] != weak["id"]]
            removed.append(copy.deepcopy(weak))
    change: dict[str, Any] = {"action": "added", "skill": copy.deepcopy(skill)}
    if removed:
        change["removed"] = removed
    if commit_now:
        pb = commit(pb, skills, reason or f"learned: {nm}")
        return pb, change
    pb["skills"] = skills
    return pb, change


def teach(pb: dict[str, Any], instruction: str, name: str | None = None,
          tags: list[str] | None = None, confidence: float = 0.9) -> tuple[dict[str, Any], dict[str, Any] | None]:
    nm = slug_name(name, 32) if str(name or "").strip() else _auto_name(instruction)
    return add_skill(pb, name=name, instruction=instruction, tags=tags, confidence=confidence,
                     source="teach", reason=f"teach: {nm}", commit_now=True)


def forget(pb: dict[str, Any], key: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    idx = find_skill(pb, key)
    if idx is None:
        return pb, None
    removed = copy.deepcopy(pb["skills"][idx])
    skills = [s for i, s in enumerate(pb["skills"]) if i != idx]
    new = commit(pb, skills, reason=f"forget: {removed['name']}")
    return new, {"action": "removed", "skill": removed}


def undo(pb: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return to the playbook state before the last change (creates a new version)."""
    prev = pb.get("prev")
    if prev is None:
        return None, None
    ensure_history(pb)
    snap = load_version(int(prev))
    if snap is None:
        return None, None
    new = commit(pb, snap["skills"], reason=f"undo → restore v{prev}", prev=int(pb["version"]),
                 based_on=int(prev))
    return new, diff_skills(pb["skills"], new["skills"])


def revert(pb: dict[str, Any], version: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Restore the skills of an earlier version as a new version (history is kept)."""
    ensure_history(pb)
    snap = load_version(int(version))
    if snap is None:
        raise ValueError(f"version {int(version)} not found in {history_dir()}")
    new = commit(pb, snap["skills"], reason=f"revert to v{int(version)}", prev=int(pb["version"]),
                 based_on=int(version))
    return new, diff_skills(pb["skills"], new["skills"])


def reset(pb: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    ensure_history(pb)
    new = commit(pb, [], reason="reset", prev=int(pb["version"]), based_on=0)
    return new, diff_skills(pb["skills"], new["skills"])


def diff_skills(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> dict[str, Any]:
    b = {s["id"]: s for s in before}
    a = {s["id"]: s for s in after}
    added = [copy.deepcopy(a[i]) for i in a if i not in b]
    removed = [copy.deepcopy(b[i]) for i in b if i not in a]
    changed: list[dict[str, Any]] = []
    for i in a:
        if i in b:
            bs, as_ = b[i], a[i]
            if bs.get("name") != as_.get("name") or _norm_text(bs.get("instruction", "")) != _norm_text(as_.get("instruction", "")):
                changed.append({"id": i, "before": copy.deepcopy(bs), "after": copy.deepcopy(as_)})
    changed_ids = {c["id"] for c in changed}
    same = [i for i in a if i in b and i not in changed_ids]
    return {"added": added, "removed": removed, "changed": changed, "unchanged": same}


def change_lines(change: Any) -> list[str]:
    """Human-readable +/- lines for an add_skill result or a diff dict."""
    if not change:
        return []
    lines: list[str] = []
    if "added" in change or "removed" in change or "changed" in change:
        for s in change.get("added") or []:
            lines.append(f"+ [{s.get('name')}] {s.get('instruction')}")
        for s in change.get("removed") or []:
            lines.append(f"- [{s.get('name')}] {s.get('instruction')}")
        for c in change.get("changed") or []:
            lines.append(f"~ [{c['after'].get('name')}] {c['before'].get('instruction')}  →  {c['after'].get('instruction')}")
        return lines
    act = change.get("action")
    sk = change.get("skill") or {}
    if act == "added":
        lines.append(f"+ [{sk.get('name')}] {sk.get('instruction')}  (confidence {sk.get('confidence')})")
        for s in change.get("removed") or []:
            lines.append(f"- [{s.get('name')}] (pruned to stay within max_skills)")
    elif act == "reinforced":
        lines.append(f"= [{sk.get('name')}] reinforced (hits {sk.get('hits')}, confidence {sk.get('confidence')})")
    elif act == "removed":
        lines.append(f"- [{sk.get('name')}] {sk.get('instruction')}")
    return lines


def change_text(change: Any) -> str:
    if not change:
        return "no skill change"
    bits: list[str] = []
    if "added" in change or "removed" in change or "changed" in change:
        add = [s.get("name") for s in change.get("added") or []]
        rem = [s.get("name") for s in change.get("removed") or []]
        chg = [c["after"].get("name") for c in change.get("changed") or []]
        if add:
            bits.append(f"+{len(add)} skill{'s' if len(add) != 1 else ''}: {', '.join(add)}")
        if rem:
            bits.append(f"-{len(rem)} skill{'s' if len(rem) != 1 else ''}: {', '.join(rem)}")
        if chg:
            bits.append(f"~{len(chg)} changed: {', '.join(chg)}")
    else:
        act = change.get("action")
        sk = change.get("skill") or {}
        if act == "added":
            bits.append(f"+1 skill: {sk.get('name')}")
            rem = change.get("removed") or []
            if rem:
                bits.append(f"-{len(rem)} pruned: {', '.join(str(s.get('name')) for s in rem)}")
        elif act == "reinforced":
            bits.append(f"reinforced {sk.get('name')} (hits {sk.get('hits')})")
        elif act == "removed":
            bits.append(f"-1 skill: {sk.get('name')}")
    return " · ".join(bits) if bits else "no skill change"


def change_report(before_version: int, after_version: int, diff: Any, show_undo: bool = True) -> str:
    lines: list[str] = []
    if int(after_version) != int(before_version):
        lines.append(f"before v{before_version} → after v{after_version}  ({change_text(diff)})")
    else:
        lines.append(f"playbook stays at v{after_version}  ({change_text(diff)})")
    lines.extend("  " + ln for ln in change_lines(diff))
    if show_undo and (int(after_version) != int(before_version) or diff):
        lines.append("revert anytime: raptor learn undo   ·   versions: raptor learn history   ·   compare: raptor learn diff")
    return "\n".join(lines)


# ---------------------------------------------------------------- journal and smart rate

def load_tasks(limit: int | None = None) -> list[dict[str, Any]]:
    p = tasks_path()
    if not p.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        with p.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    out.append(rec)
    except OSError:
        return []
    return out[-limit:] if limit else out


def append_task(rec: dict[str, Any]) -> None:
    p = tasks_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _score_of(rec: dict[str, Any]) -> float | None:
    q = rec.get("quality")
    if isinstance(q, dict):
        q = q.get("score")
    try:
        return float(q) if q is not None else None
    except (TypeError, ValueError):
        return None


def smart_rate(tasks: list[dict[str, Any]], window: int = 20) -> float | None:
    """Rolling mean quality of the latest `window` scored tasks (the 'smart rate')."""
    scores = [s for s in (_score_of(t) for t in tasks) if s is not None]
    if not scores:
        return None
    scores = scores[-max(1, int(window)):]
    return round(sum(scores) / len(scores), 1)


def baseline_rate(tasks: list[dict[str, Any]], n: int = BASELINE_N) -> float | None:
    scores = [s for s in (_score_of(t) for t in tasks[:max(1, int(n))]) if s is not None]
    if not scores:
        return None
    return round(sum(scores) / len(scores), 1)


def stats_for(tasks: list[dict[str, Any]], window: int = 20) -> dict[str, Any]:
    rate = smart_rate(tasks, window)
    prev = smart_rate(tasks[:-1], window) if tasks else None
    base = baseline_rate(tasks)
    return {
        "tasks": len(tasks), "smart_rate": rate, "smart_rate_before": prev, "baseline": base,
        "gain": round(rate - base, 1) if rate is not None and base is not None else None,
        "last_delta": round(rate - prev, 1) if rate is not None and prev is not None else None,
        "updated": time.time(),
    }


# ---------------------------------------------------------------- reflection (learn from one task)

REFLECT_SYSTEM = (
    "You are the learning loop of a local AI assistant. You review one completed task and extract "
    "at most ONE short, reusable lesson that will make future answers better. Reply with strict JSON "
    'only, no prose: {"keep": true|false, "name": "short-kebab-case-name", "lesson": "one imperative '
    'sentence (max 200 chars) telling the assistant what to do differently next time", "tags": ["up '
    'to 4 tags"], "confidence": 0.0-1.0}. Use keep=false when the answer was already good and there '
    "is nothing general to learn. Only general answering, reasoning and formatting lessons — never "
    "rules about a specific user, and never mention this review."
)

REFINE_DIRECTIVE = (
    "## Final polish pass\nRewrite the draft answer below into a stronger final answer. Fix errors, "
    "add the key missing details, make it clearer and better organised, and keep every factual claim "
    "that is already correct. Be direct; no filler and no meta-commentary. Output only the improved "
    "final answer."
)


def reflection_payload(prompt: str, output: str, quality: dict[str, Any] | Any, model: str = "local",
                       max_tokens: int = 180) -> dict[str, Any]:
    from .run import build_payload
    if isinstance(quality, dict):
        q = quality.get("score")
        sig = json.dumps(quality.get("signals") or {}, ensure_ascii=False)[:220]
    else:
        q = quality
        sig = "{}"
    user = (f"User prompt:\n{(prompt or '')[:600]}\n\nAssistant answer (quality {q}/100, signals {sig}):\n"
            f"{(output or '')[:1500]}\n\nReturn the JSON learning review now.")
    return build_payload(messages=[{"role": "system", "content": REFLECT_SYSTEM},
                                   {"role": "user", "content": user}],
                         max_tokens=max_tokens, temperature=0.2, model=model, think=False)


def parse_reflection(text: str) -> dict[str, Any] | None:
    """Parse a reflection answer. Returns lesson dict, {'keep': False}, or None if unparseable."""
    raw = (text or "").strip()
    if not raw:
        return None
    cands: list[str] = []
    m = re.search(r"```(?:json)?\s*(.*?)```", raw, re.S | re.I)
    if m:
        cands.append(m.group(1).strip())
    cands.append(raw)
    m2 = re.search(r"\{.*\}", raw, re.S)
    if m2:
        cands.append(m2.group(0))
    data: dict[str, Any] | None = None
    for c in cands:
        try:
            obj = json.loads(c)
        except ValueError:
            continue
        if isinstance(obj, dict) and ("lesson" in obj or "keep" in obj):
            data = obj
            break
    if data is None:
        return None
    keep = data.get("keep", True)
    if isinstance(keep, str):
        keep = keep.strip().lower() not in ("false", "0", "no", "off", "")
    if keep is False:
        return {"keep": False}
    lesson = re.sub(r"\s+", " ", str(data.get("lesson") or "").strip()).strip("\"'` ")
    if len(lesson) < 8 or lesson.startswith("{") or lesson.startswith("["):
        return None
    tags_raw = data.get("tags")
    if isinstance(tags_raw, str):
        tags_raw = [tags_raw]
    tags = [slug_name(t, 20) for t in (tags_raw or []) if str(t).strip()][:4] if isinstance(tags_raw, list) else []
    try:
        conf = float(data.get("confidence", 0.6))
    except (TypeError, ValueError):
        conf = 0.6
    nm = str(data.get("name") or "").strip()
    return {"lesson": lesson[:300], "name": slug_name(nm, 32) if nm else _auto_name(lesson), "tags": tags,
            "confidence": round(max(0.05, min(1.0, conf)), 2)}


def ask_reflection(post, prompt: str, output: str, quality: dict[str, Any] | Any,
                   model: str = "local", max_tokens: int = 180) -> dict[str, Any] | None:
    """Ask the local model for a lesson. `post(payload)` returns a normalized post_chat result."""
    res = post(reflection_payload(prompt, output, quality, model=model, max_tokens=max_tokens))
    content = ""
    if isinstance(res, dict):
        content = str(res.get("content") or res.get("reasoning") or "")
    return parse_reflection(content)


def heuristic_lesson(quality: dict[str, Any] | Any) -> dict[str, Any] | None:
    """Deterministic fallback: turn an observed weakness into a concrete lesson."""
    if not isinstance(quality, dict):
        return None
    sig = quality.get("signals") or {}
    try:
        score = float(quality.get("score") or 0)
    except (TypeError, ValueError):
        score = 0.0

    def mk(name: str, lesson: str, conf: float) -> dict[str, Any]:
        return {"lesson": lesson, "name": name, "tags": ["auto"], "confidence": conf}

    if sig.get("empty"):
        return mk("always-answer", "Always give a direct, useful answer instead of an empty response.", 0.6)
    if sig.get("truncated"):
        return mk("finish-within-budget",
                  "Lead with the key point and stay within the token budget so the answer is complete, not cut off.", 0.6)
    if sig.get("refusal"):
        return mk("try-before-refusing",
                  "Attempt the request helpfully first; only decline if it is genuinely unsafe or impossible.", 0.55)
    if sig.get("repetition") or sig.get("word_loop"):
        return mk("avoid-repetition",
                  "Do not repeat the same sentence or word loop; say each point once and move on.", 0.6)
    if score >= 60:
        return None
    try:
        words = int(sig.get("words") or 0)
    except (TypeError, ValueError):
        words = 0
    if words >= 25 and float(sig.get("structure") or 0) <= 4:
        return mk("structure-answers",
                  "Organise longer answers with short paragraphs, numbered steps or bullet points.", 0.55)
    rel = sig.get("relevance")
    if isinstance(rel, (int, float)) and rel < 0.4:
        return mk("address-the-question",
                  "Answer the exact question that was asked, using its key terms and staying on topic.", 0.55)
    if score < 45:
        return mk("add-substance",
                  "Give a complete answer with the key facts and enough detail to be useful on its own.", 0.5)
    return None


# ---------------------------------------------------------------- playbook injection / refinement

def select_skills(playbook: dict[str, Any], max_skills: int = 24, max_chars: int = 1400,
                  prompt: str = "") -> list[dict[str, Any]]:
    """Pick skills (topic-relevant first when prompt is given, then highest confidence) within budget."""
    skills = list(playbook.get("skills") or [])
    p_keys = set(_topic_keys(prompt)) if prompt else set()

    def _rank_key(s: dict[str, Any]) -> tuple[int, float, int, float]:
        overlap = 0
        if p_keys:
            sk_text = " ".join([
                str(s.get("name") or ""),
                str(s.get("instruction") or ""),
                " ".join(str(t) for t in (s.get("tags") or [])),
            ])
            overlap = len(p_keys & set(_topic_keys(sk_text)))
        return (-overlap, -float(s.get("confidence") or 0), -int(s.get("hits") or 1),
                float(s.get("created") or 0))

    skills.sort(key=_rank_key)
    picked: list[dict[str, Any]] = []
    budget = max(120, int(max_chars))
    used = len(HEADER_TMPL.format(version=playbook.get("version") or 0))
    for sk in skills[:max(1, int(max_skills))]:
        line = f"- [{sk['name']}] {sk['instruction']}"
        if used + len(line) + 1 > budget:
            if not picked:
                room = max(24, budget - used - 6)
                sk2 = dict(sk)
                sk2["instruction"] = sk["instruction"][:room].rstrip() + "…"
                picked.append(sk2)
            break
        picked.append(sk)
        used += len(line) + 1
    return picked


def render_system(base_system: str | None, version: int, selected: list[dict[str, Any]]) -> str:
    base = (base_system or "").strip()
    if not selected:
        return base
    lines = [HEADER_TMPL.format(version=version)]
    lines += [f"- [{s['name']}] {s['instruction']}" for s in selected]
    block = "\n".join(lines)
    return (base + "\n\n" + block) if base else block


def system_for(base_system: str | None, playbook: dict[str, Any], max_skills: int = 24,
               max_chars: int = 1400, prompt: str = "") -> tuple[str, list[dict[str, Any]]]:
    selected = select_skills(playbook, max_skills, max_chars, prompt=prompt)
    return render_system(base_system, int(playbook.get("version") or 0), selected), selected


def refine_system(base_system: str | None, playbook: dict[str, Any], max_skills: int = 24,
                  max_chars: int = 1400, prompt: str = "") -> tuple[str, list[dict[str, Any]]]:
    sys_text, selected = system_for(base_system, playbook, max_skills, max_chars, prompt=prompt)
    return (sys_text + "\n\n" + REFINE_DIRECTIVE) if sys_text else REFINE_DIRECTIVE, selected


def refine_prompt(prompt: str, draft: str) -> str:
    return (f"Task:\n{(prompt or '').strip() or '(see draft)'}\n\nDraft answer:\n{(draft or '').strip()}\n\n"
            "Write the improved final answer only.")


# ---------------------------------------------------------------- mistakes / anti-bug reflection

def _mistake_lesson(prompt: str, error: str, corrected_output: str) -> dict[str, Any]:
    """Build a concise deterministic anti-bug lesson from a verified mistake/repair pair."""
    keys = _topic_keys(prompt)[:3]
    topic = ", ".join(keys)
    err_s = re.sub(r"\s+", " ", str(error or "").strip()).strip("\"'` ")[:120]
    if err_s and topic:
        instr = f"For {topic}: avoid '{err_s}' and verify the output before returning."
    elif err_s:
        instr = f"Avoid '{err_s}' and verify the corrected output before returning."
    elif topic:
        instr = f"For {topic}: double-check correctness and completeness before returning."
    else:
        instr = "Verify output correctness and fix potential errors before returning."
    name = slug_name("anti-bug-" + ("-".join(keys[:2]) if keys else _auto_name(instr)), 32)
    return {"name": name, "lesson": instr[:MAX_INSTRUCTION], "tags": ["anti-bug"], "confidence": 0.75}


def record_mistake(prompt: str, initial_output: str, error: str,
                   corrected_output: str = "", model: str = "") -> dict[str, Any]:
    """Save a verified mistake/repair pair to mistakes.jsonl and add an anti-bug lesson if repaired."""
    at = time.time()
    p_str = str(prompt or "")[:4000]
    init_str = str(initial_output or "")[:8000]
    err_str = str(error or "")[:2000]
    corr_str = str(corrected_output or "").strip()[:8000]
    mid = "m-" + datetime.fromtimestamp(at).strftime("%Y%m%d-%H%M%S") + "-" + \
        hashlib.sha1(f"{at}|{p_str}|{err_str}".encode("utf-8", "replace")).hexdigest()[:6]
    rec: dict[str, Any] = {
        "id": mid,
        "at": at,
        "model": str(model or ""),
        "prompt": p_str,
        "initial_output": init_str,
        "error": err_str,
        "corrected_output": corr_str,
        "repaired": bool(corr_str),
    }
    mp = mistakes_path()
    mp.parent.mkdir(parents=True, exist_ok=True)
    with mp.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    lesson_out: dict[str, Any] | None = None
    change: dict[str, Any] | None = None
    if corr_str:
        cand = _mistake_lesson(p_str, err_str, corr_str)
        pb = load_playbook()
        pb2, change = add_skill(
            pb, name=cand["name"], instruction=cand["lesson"],
            tags=["anti-bug"], confidence=float(cand["confidence"]),
            source=f"mistake:{mid}", reason=f"anti-bug: {cand['name']}", commit_now=True,
        )
        if change is not None:
            sk = change["skill"]
            lesson_out = {
                "id": sk["id"], "name": sk["name"], "instruction": sk["instruction"],
                "tags": sk["tags"], "confidence": sk["confidence"], "action": change["action"],
            }
    return {"ok": True, "id": mid, "record": rec, "lesson": lesson_out, "change": change}


def list_mistakes(limit: int = 20) -> list[dict[str, Any]]:
    """Return recent logged mistakes from mistakes.jsonl."""
    p = mistakes_path()
    if not p.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        with p.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    out.append(rec)
    except OSError:
        return []
    lim = int(limit) if limit is not None else 20
    return out[-lim:] if lim > 0 else out


def _is_failing_task(rec: dict[str, Any]) -> bool:
    score = _score_of(rec)
    if score is not None and score < 55:
        return True
    v = rec.get("verify")
    if isinstance(v, dict):
        if v.get("ok") is False or bool(v.get("repaired")):
            return True
    if rec.get("finish_reason") == "length":
        return True
    return False


def _synthesize_group_lesson(topic: str, items: list[dict[str, Any]], post_fn: Any = None) -> dict[str, Any] | None:
    """Synthesize a concise anti-bug lesson for a group of failing tasks/mistakes."""
    if post_fn is not None:
        try:
            from .run import build_payload
            samples = []
            for it in items[:4]:
                err = it.get("error") or (it.get("verify") or {}).get("error") or ""
                fr = it.get("finish_reason") or ""
                q = _score_of(it)
                samples.append(f"- prompt: {str(it.get('prompt') or '')[:180]} | score={q} finish={fr} error={str(err)[:120]}")
            sys_msg = (
                "You synthesize one concise anti-bug rule from recurring failures. Reply with strict JSON only: "
                '{"keep": true, "name": "short-kebab-name", "lesson": "one imperative sentence (max 200 chars)", '
                '"tags": ["anti-bug"], "confidence": 0.75}.'
            )
            usr_msg = f"Topic: {topic}\nFailures ({len(items)}):\n" + "\n".join(samples)
            payload = build_payload(
                messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
                max_tokens=180, temperature=0.2, think=False,
            )
            res = post_fn(payload)
            content = str(res.get("content") or res.get("reasoning") or "") if isinstance(res, dict) else str(res or "")
            parsed = parse_reflection(content)
            if parsed and parsed.get("keep") is not False and parsed.get("lesson"):
                tags = list(dict.fromkeys(["anti-bug"] + list(parsed.get("tags") or [])))[:5]
                return {
                    "name": parsed.get("name") or slug_name(f"anti-bug-{topic}", 32),
                    "lesson": str(parsed["lesson"])[:MAX_INSTRUCTION],
                    "tags": tags,
                    "confidence": float(parsed.get("confidence", 0.75)),
                }
        except Exception:  # noqa: BLE001
            pass

    errors = [str(it.get("error") or (it.get("verify") or {}).get("error") or "").strip() for it in items]
    errors = [e for e in errors if e]
    has_len = any(it.get("finish_reason") == "length" for it in items)
    has_verify_fail = any(isinstance(it.get("verify"), dict) and it["verify"].get("ok") is False for it in items)
    if has_len:
        instr = f"For {topic}: lead with the core answer and stay concise to avoid truncation."
    elif errors:
        err_s = re.sub(r"\s+", " ", errors[0])[:100]
        instr = f"For {topic}: avoid '{err_s}' and validate the output before returning."
    elif has_verify_fail:
        instr = f"For {topic}: verify output against all constraints before returning."
    else:
        instr = f"For {topic}: provide a complete, well-structured answer addressing every key term."
    conf = min(0.9, 0.65 + 0.05 * len(items))
    return {
        "name": slug_name(f"anti-bug-{topic}", 32),
        "lesson": instr[:MAX_INSTRUCTION],
        "tags": ["anti-bug"],
        "confidence": round(conf, 2),
    }


def reflect_mistakes(post_fn: Any = None, limit: int = 30) -> dict[str, Any]:
    """Scan recent tasks.jsonl + mistakes.jsonl for failures, group by topic, and commit anti-bug rules."""
    lim = max(1, int(limit or 30))
    tasks = load_tasks(lim)
    mistakes = list_mistakes(lim)
    checked = len(tasks) + len(mistakes)

    failing: list[dict[str, Any]] = [t for t in tasks if _is_failing_task(t)] + list(mistakes)
    if not failing:
        return {"ok": True, "checked": checked, "lessons_added": 0, "lessons": []}

    groups: dict[str, list[dict[str, Any]]] = {}
    for item in failing:
        keys = _topic_keys(str(item.get("prompt") or ""))
        topic = keys[0] if keys else "general"
        groups.setdefault(topic, []).append(item)

    pb = load_playbook()
    cur_pb = pb
    added_lessons: list[dict[str, Any]] = []
    added_count = 0
    reinforced_count = 0
    for topic, items in groups.items():
        cand = _synthesize_group_lesson(topic, items, post_fn=post_fn)
        if not cand or not str(cand.get("lesson") or "").strip():
            continue
        pb2, ch = add_skill(
            cur_pb, name=cand["name"], instruction=cand["lesson"],
            tags=cand.get("tags") or ["anti-bug"], confidence=float(cand.get("confidence", 0.7)),
            source="reflect_mistakes", reason=None, commit_now=False,
        )
        if ch is not None:
            cur_pb = pb2
            sk = ch["skill"]
            if ch.get("action") == "added":
                added_count += 1
            else:
                reinforced_count += 1
            added_lessons.append({
                "id": sk["id"], "name": sk["name"], "instruction": sk["instruction"],
                "tags": sk["tags"], "confidence": sk["confidence"], "action": ch["action"],
                "topic": topic, "occurrences": len(items),
            })

    if added_count > 0:
        commit(pb, cur_pb["skills"], reason=f"reflect_mistakes: {added_count} anti-bug lesson(s)",
               prev=int(pb.get("version") or 0), based_on=int(pb.get("version") or 0))
    elif reinforced_count > 0:
        cur_pb["updated"] = time.time()
        _persist(cur_pb)

    return {"ok": True, "checked": checked, "lessons_added": added_count, "lessons": added_lessons}


# ---------------------------------------------------------------- live web research & learning

def _parse_web_lessons(text: str) -> list[dict[str, Any]]:
    """Parse 1-3 web-fact lessons from a model JSON response."""
    raw = (text or "").strip()
    if not raw:
        return []
    cands: list[str] = []
    m = re.search(r"```(?:json)?\s*(.*?)```", raw, re.S | re.I)
    if m:
        cands.append(m.group(1).strip())
    cands.append(raw)
    for rx in (r"\{.*\}", r"\[.*\]"):
        m2 = re.search(rx, raw, re.S)
        if m2:
            cands.append(m2.group(0))
    obj: Any = None
    for c in cands:
        try:
            obj = json.loads(c)
            break
        except ValueError:
            continue
    items: list[Any] = []
    if isinstance(obj, dict):
        if isinstance(obj.get("lessons"), list):
            items = obj["lessons"]
        elif "lesson" in obj:
            items = [obj]
    elif isinstance(obj, list):
        items = obj
    out: list[dict[str, Any]] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        lesson = re.sub(r"\s+", " ", str(it.get("lesson") or "").strip()).strip("\"'` ")
        if len(lesson) < 8 or lesson.startswith("{") or lesson.startswith("["):
            continue
        nm = str(it.get("name") or "").strip()
        try:
            conf = float(it.get("confidence", 0.8))
        except (TypeError, ValueError):
            conf = 0.8
        raw_tags = it.get("tags") if isinstance(it.get("tags"), list) else []
        tags = list(dict.fromkeys(["web-fact"] + [slug_name(t, 24) for t in raw_tags if str(t).strip()]))[:5]
        out.append({
            "name": slug_name(nm, 32) if nm else slug_name(f"web-{_auto_name(lesson)}", 32),
            "lesson": lesson[:MAX_INSTRUCTION],
            "tags": tags,
            "confidence": round(max(0.5, min(1.0, conf)), 2),
        })
        if len(out) >= 3:
            break
    return out


def _synthesize_web_lessons(topic: str, sources: list[dict[str, str]],
                            post_fn: Any = None) -> list[dict[str, Any]]:
    """Distill 1-3 concise, factual web-fact playbook rules from search results."""
    if post_fn is not None:
        try:
            from .run import build_payload
            sys_msg = (
                "You distill up-to-date web search results into 1 to 3 concise, factual playbook rules. "
                'Reply with strict JSON only, no prose: {"lessons": [{"name": "short-kebab-name", '
                '"lesson": "one concise factual rule (max 240 chars)", "confidence": 0.8}]}.'
            )
            lines = []
            for s in sources[:4]:
                lines.append(f"- {s['title']} ({s['url']}): {s['snippet'][:260]}")
            usr_msg = f"Topic: {topic}\n\nWeb results:\n" + "\n".join(lines)
            payload = build_payload(
                messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
                max_tokens=320, temperature=0.2, think=False,
            )
            res = post_fn(payload)
            content = str(res.get("content") or res.get("reasoning") or "") if isinstance(res, dict) else str(res or "")
            parsed = _parse_web_lessons(content)
            if parsed:
                return parsed
        except Exception:  # noqa: BLE001
            pass

    out: list[dict[str, Any]] = []
    used_names: set[str] = set()
    t_keys = _topic_keys(topic)[:2]
    for idx, src in enumerate(sources[:3], 1):
        title = src.get("title") or ""
        snippet = src.get("snippet") or ""
        if title and snippet:
            fact = f"{title}: {snippet}"
        else:
            fact = snippet or title
        if not fact or len(fact) < 6:
            continue
        if t_keys and not any(k in fact.lower() for k in t_keys):
            instr = f"{topic}: {fact}"
        else:
            instr = fact
        instr = re.sub(r"\s+", " ", instr).strip()
        if len(instr) > MAX_INSTRUCTION:
            instr = instr[: MAX_INSTRUCTION - 1].rsplit(" ", 1)[0].rstrip(".,;:") + "…"
        base_name = slug_name(f"web-{topic[:14]}-{idx}", 32)
        nm = base_name
        if nm in used_names:
            nm = slug_name(f"{base_name[:28]}-{idx}", 32)
        used_names.add(nm)
        out.append({
            "name": nm,
            "lesson": instr,
            "tags": ["web-fact"],
            "confidence": 0.8,
        })
    return out


def research_and_learn(topic: str, post_fn: Any = None, max_results: int = 4) -> dict[str, Any]:
    """Search the live web for `topic`, distill 1-3 `web-fact` playbook rules, and log to tasks.jsonl."""
    topic_str = str(topic or "").strip()
    if not topic_str:
        return {"ok": False, "topic": "", "error": "topic is required",
                "sources": [], "lessons_added": 0, "lessons": []}

    from . import tools
    search_fn = getattr(tools, "web_search", None)
    if not callable(search_fn):
        return {"ok": False, "topic": topic_str, "error": "tools.web_search is not available",
                "sources": [], "lessons_added": 0, "lessons": []}

    try:
        search_res = search_fn(topic_str, max_results=max_results)
    except Exception as ex:  # noqa: BLE001
        return {"ok": False, "topic": topic_str, "error": f"web_search error: {ex}",
                "sources": [], "lessons_added": 0, "lessons": []}

    if not isinstance(search_res, dict) or not search_res.get("ok"):
        err = (str(search_res.get("error") or "web_search failed")
               if isinstance(search_res, dict) else "web_search failed")
        return {"ok": False, "topic": topic_str, "error": err,
                "sources": [], "lessons_added": 0, "lessons": []}

    raw_results = [r for r in (search_res.get("results") or []) if isinstance(r, dict)]
    sources = [
        {
            "title": re.sub(r"\s+", " ", str(r.get("title") or "").strip()),
            "url": str(r.get("url") or "").strip(),
            "snippet": re.sub(r"\s+", " ", str(r.get("snippet") or "").strip()),
        }
        for r in raw_results
        if str(r.get("title") or "").strip() or str(r.get("snippet") or "").strip()
    ]
    if not sources:
        return {"ok": False, "topic": topic_str, "error": "no web results found",
                "sources": [], "lessons_added": 0, "lessons": []}

    cands = _synthesize_web_lessons(topic_str, sources, post_fn=post_fn)
    pb = load_playbook()
    cur_pb = pb
    lessons_out: list[dict[str, Any]] = []
    added_count = 0
    reinforced_count = 0
    for cand in cands[:3]:
        tags = list(dict.fromkeys(["web-fact"] + list(cand.get("tags") or [])))[:5]
        pb2, ch = add_skill(
            cur_pb,
            name=cand.get("name"),
            instruction=cand["lesson"],
            tags=tags,
            confidence=float(cand.get("confidence", 0.8)),
            source=f"web:{topic_str[:60]}",
            reason=None,
            commit_now=False,
        )
        if ch is not None:
            cur_pb = pb2
            sk = ch["skill"]
            if ch.get("action") == "added":
                added_count += 1
            else:
                reinforced_count += 1
            lessons_out.append({
                "id": sk["id"],
                "name": sk["name"],
                "instruction": sk["instruction"],
                "tags": sk["tags"],
                "confidence": sk["confidence"],
                "action": ch["action"],
            })

    if added_count > 0:
        pb_after = commit(
            pb,
            cur_pb["skills"],
            reason=f"research: {topic_str[:60]} ({added_count} web-fact)",
            prev=int(pb.get("version") or 0),
            based_on=int(pb.get("version") or 0),
        )
    elif reinforced_count > 0:
        cur_pb["updated"] = time.time()
        _persist(cur_pb)
        pb_after = cur_pb
    else:
        pb_after = pb

    at = time.time()
    grounded_prompt = topic_str if "?" in topic_str else f"Summarize current facts about {topic_str}."
    bullet_facts = "\n".join(f"- {l['instruction']}" for l in lessons_out) if lessons_out else "\n".join(
        f"- {s['title']}: {s['snippet']}" for s in sources[:3]
    )
    src_lines = "\n".join(
        f"- {s['title']} ({s['url']})" if s.get("url") else f"- {s['title']}"
        for s in sources[:4]
    )
    grounded_output = f"Current web research on {topic_str}:\n\n{bullet_facts}\n\nSources:\n{src_lines}"
    q = score_answer(grounded_output, grounded_prompt)
    tid = "t-" + datetime.fromtimestamp(at).strftime("%Y%m%d-%H%M%S") + "-" + \
        hashlib.sha1(f"{at}|{topic_str}".encode("utf-8", "replace")).hexdigest()[:6]
    rec: dict[str, Any] = {
        "id": tid,
        "at": at,
        "model": "web-research",
        "model_id": "web_search",
        "prompt": grounded_prompt[:4000],
        "output": grounded_output[:8000],
        "quality": q,
        "source": "web_research",
        "topic": topic_str,
        "sources": sources,
        "playbook_version": int(pb.get("version") or 0),
        "playbook_version_after": int(pb_after.get("version") or 0),
        "lessons": lessons_out,
    }
    append_task(rec)

    return {
        "ok": True,
        "topic": topic_str,
        "sources": sources,
        "lessons_added": added_count,
        "lessons": lessons_out,
        "version": int(pb_after.get("version") or 0),
        "task_id": tid,
    }


# ---------------------------------------------------------------- finish a task

def finish_task(prompt: str, output: str, *, model: str = "", model_id: str = "",
                quality: dict[str, Any] | None = None, finish_reason: str | None = None,
                usage: dict[str, Any] | None = None, timings: dict[str, Any] | None = None,
                draft: dict[str, Any] | None = None, enhance: dict[str, Any] | None = None,
                injected: list[str] | None = None, lesson: dict[str, Any] | None = None,
                lesson_source: str = "", reflect_error: str | None = None,
                verify: dict[str, Any] | None = None,
                window: int = 20, max_skills: int = 24) -> dict[str, Any]:
    """Record one task, update the smart rate and (when a lesson is given) the playbook.

    Returns a summary with before/after versions, smart rates and the skill change.
    """
    pb = load_playbook()
    version_before = int(pb.get("version") or 0)
    skills_before = len(pb["skills"])
    tasks_before = load_tasks()
    rate_before = smart_rate(tasks_before, window)
    q = quality if (isinstance(quality, dict) and "score" in quality) else score_answer(output, prompt, finish_reason)
    text = (output or "").strip()
    at = time.time()
    tid = "t-" + datetime.fromtimestamp(at).strftime("%Y%m%d-%H%M%S") + "-" + \
        hashlib.sha1((f"{at}|{prompt}|{text}").encode("utf-8", "replace")).hexdigest()[:6]
    injected = [str(x) for x in (injected or [])]
    if injected:
        for sk in pb["skills"]:
            if sk["id"] in injected:
                sk["uses"] = int(sk.get("uses") or 0) + 1

    rec: dict[str, Any] = {
        "id": tid, "at": at, "model": str(model or ""), "model_id": str(model_id or ""),
        "prompt": str(prompt or "")[:4000], "output": text[:8000], "quality": q,
        "finish_reason": finish_reason, "usage": usage or {}, "timings": timings or {},
        "playbook_version": version_before, "injected": injected,
        "smart_rate_before": rate_before,
    }
    if draft:
        rec["draft"] = draft
    if enhance:
        rec["enhance"] = enhance
    if verify is not None:
        rec["verify"] = verify

    change: dict[str, Any] | None = None
    lesson_out: dict[str, Any] | None = None
    new_pb = pb  # never mutate the pre-change playbook in place: it is the history snapshot
    if lesson is None:
        if isinstance(verify, dict) and verify.get("ok") is False:
            err_msg = str(verify.get("error") or verify.get("reason") or "verification failed")
            lesson = _mistake_lesson(prompt, err_msg, str(verify.get("corrected_output") or ""))
            lesson_source = lesson_source or "verify"
        elif not (isinstance(verify, dict) and verify.get("repaired")) and float(q.get("score") or 0) < 70:
            cand = heuristic_lesson(q)
            if cand is None:
                cand = {
                    "lesson": "Give a complete, well-structured answer with key details addressing the question.",
                    "name": "add-substance",
                    "tags": ["auto"],
                    "confidence": 0.5,
                }
            lesson = cand
            lesson_source = lesson_source or "heuristic"
    if isinstance(lesson, dict) and str(lesson.get("lesson") or "").strip():
        try:
            cand = {"name": lesson.get("name"), "instruction": lesson["lesson"],
                    "tags": lesson.get("tags"), "confidence": lesson.get("confidence", 0.6),
                    "source": f"task:{tid}"}
            pb2, change = add_skill(pb, name=cand["name"], instruction=cand["instruction"],
                                    tags=cand["tags"], confidence=float(cand["confidence"]),
                                    source=cand["source"], reason=None, commit_now=False,
                                    max_skills=max_skills)
            if change is not None:
                new_pb = pb2
                sk = change["skill"]
                lesson_out = {"instruction": sk["instruction"], "name": sk["name"],
                              "confidence": sk["confidence"], "source": lesson_source or "reflect",
                              "action": change["action"], "id": sk["id"]}
        except Exception as ex:  # noqa: BLE001
            reflect_error = f"{type(ex).__name__}: {ex}"

    tasks_after = tasks_before + [rec]
    stats = stats_for(tasks_after, window)
    new_pb["stats"] = stats
    version_after = version_before
    if change and change.get("action") == "added":
        # commit from the pre-change playbook so the old version snapshot stays intact
        pb = commit(pb, new_pb["skills"], reason=f"learned: {change['skill']['name']}", prev=version_before,
                    based_on=version_before)
        pb["stats"] = stats
        _persist(pb)
        version_after = int(pb["version"])
    else:
        pb = new_pb
        pb["updated"] = time.time()
        _persist(pb)

    rate_after = stats.get("smart_rate")
    rec["playbook_version_after"] = version_after
    rec["smart_rate_after"] = rate_after
    if change:
        rec["change"] = {"action": change.get("action"), "skill": (change.get("skill") or {}).get("name"),
                         "id": (change.get("skill") or {}).get("id"),
                         "removed": [s.get("name") for s in change.get("removed") or []]}
    rec["lesson"] = lesson_out
    rec["reflection"] = "lesson" if lesson_out else ("error" if reflect_error else "none")
    if reflect_error:
        rec["reflect_error"] = str(reflect_error)[:300]
    append_task(rec)

    if isinstance(verify, dict) and (verify.get("repaired") or verify.get("ok") is False):
        init_out = str(verify.get("initial_output") or (draft.get("text") if isinstance(draft, dict) else "") or text)
        err_msg = str(verify.get("error") or verify.get("reason") or
                      ("verification failed" if verify.get("ok") is False else "repaired output"))
        corr_out = text if verify.get("repaired") else str(verify.get("corrected_output") or "")
        m_res = record_mistake(prompt=prompt, initial_output=init_out, error=err_msg,
                               corrected_output=corr_out, model=model)
        if lesson_out is None and isinstance(m_res, dict) and m_res.get("lesson"):
            lesson_out = m_res["lesson"]
            pb = load_playbook()
            version_after = int(pb.get("version") or version_after)

    return {
        "enabled": True, "task": rec, "quality": q, "lesson": lesson_out, "change": change,
        "before": {"version": version_before, "skills": skills_before, "smart_rate": rate_before},
        "after": {"version": version_after, "skills": len(pb["skills"]), "smart_rate": rate_after,
                  "baseline": stats.get("baseline"), "gain": stats.get("gain"),
                  "delta": stats.get("last_delta")},
        "revert": f"raptor learn undo" + (f"  (or: raptor learn revert {version_before})" if version_after != version_before else ""),
    }


# ---------------------------------------------------------------- train / history / status

def train(pb: dict[str, Any], tasks: list[dict[str, Any]] | None = None, dry_run: bool = False,
          window: int = 20, max_skills: int = 24) -> dict[str, Any]:
    """Offline consolidation: merge near-duplicate skills, prune weak ones, refresh stats."""
    tasks = load_tasks() if tasks is None else tasks
    before_version = int(pb.get("version") or 0)
    before_skills = [_norm_skill(s) for s in pb.get("skills") or []]
    ordered = sorted(before_skills, key=lambda s: (-float(s.get("confidence") or 0),
                                                    -int(s.get("hits") or 1), float(s.get("created") or 0)))
    kept: list[dict[str, Any]] = []
    merged: list[dict[str, Any]] = []
    for sk in ordered:
        hit = None
        for i, k in enumerate(kept):
            if k["name"] == sk["name"] or _text_sim(k["instruction"], sk["instruction"]) >= 0.7:
                hit = i
                break
        if hit is None:
            kept.append(copy.deepcopy(sk))
            continue
        k = kept[hit]
        k["hits"] = int(k.get("hits") or 1) + int(sk.get("hits") or 1)
        k["uses"] = int(k.get("uses") or 0) + int(sk.get("uses") or 0)
        k["confidence"] = round(min(1.0, max(float(k.get("confidence") or 0.5), float(sk.get("confidence") or 0.5))), 2)
        k["tags"] = list(dict.fromkeys(list(k.get("tags") or []) + list(sk.get("tags") or [])))[:5]
        if len(sk["instruction"]) > len(k["instruction"]):
            k["instruction"] = sk["instruction"]
        k["updated"] = time.time()
        merged.append({"kept": k["name"], "merged": sk["name"], "id": sk["id"]})
    pruned: list[dict[str, Any]] = []
    while len(kept) > max(1, int(max_skills)):
        weak = kept.pop()
        pruned.append({"name": weak["name"], "id": weak["id"], "confidence": weak.get("confidence")})
    stats = stats_for(tasks, window) if tasks else dict(pb.get("stats") or _empty_stats())
    changed = bool(merged or pruned)
    diff = diff_skills(before_skills, kept)
    after_version = before_version
    if not dry_run:
        if changed:
            new = commit(pb, kept, reason=f"train: merged {len(merged)}, pruned {len(pruned)}",
                         prev=before_version, based_on=before_version)
            new["stats"] = stats
            _persist(new)
            after_version = int(new["version"])
        else:
            pb = copy.deepcopy(pb)
            pb["stats"] = stats
            pb["updated"] = time.time()
            _persist(pb)
    return {"ok": True, "dry_run": bool(dry_run), "changed": changed,
            "before": {"version": before_version, "skills": len(before_skills)},
            "after": {"version": after_version, "skills": len(kept)},
            "merged": merged, "pruned": pruned, "stats": stats, "diff": diff}


def history_list() -> list[dict[str, Any]]:
    d = history_dir()
    if not d.is_dir():
        return []
    snaps: list[dict[str, Any]] = []
    for f in sorted(d.glob("*.json")):
        raw = read_json(f, None)
        if not isinstance(raw, dict):
            continue
        try:
            v = int(raw.get("version", f.stem))
        except (TypeError, ValueError):
            continue
        raw["version"] = v
        raw["skills"] = [s for s in raw.get("skills") or [] if isinstance(s, dict)]
        snaps.append(raw)
    snaps.sort(key=lambda s: s["version"])
    by_v = {s["version"]: s for s in snaps}
    cur = int(load_playbook().get("version") or 0)
    out: list[dict[str, Any]] = []
    for s in snaps:
        prev = s.get("prev")
        base = by_v.get(int(prev)) if prev is not None else None
        ds = diff_skills(base["skills"] if base is not None else [], s["skills"])
        out.append({
            "version": s["version"], "prev": prev, "based_on": s.get("based_on"),
            "reason": s.get("reason") or "", "created": s.get("created"),
            "skills": len(s["skills"]), "added": [x.get("name") for x in ds["added"]],
            "removed": [x.get("name") for x in ds["removed"]],
            "changed": [x["after"].get("name") for x in ds["changed"]],
            "current": s["version"] == cur,
        })
    return out


def _learn_cfg_dict(cfg: Any = None) -> dict[str, Any]:
    out = {"enabled": True, "inject": True, "enhance": True, "reflect": True,
           "max_skills": 24, "max_prompt_chars": 1400, "rate_window": 20}
    try:
        lc = cfg.get("learn") if cfg is not None else None
    except Exception:  # noqa: BLE001
        lc = None
    if isinstance(lc, dict):
        for k in ("enabled", "inject", "enhance", "reflect"):
            if isinstance(lc.get(k), bool):
                out[k] = lc[k]
        for k in ("max_skills", "max_prompt_chars", "rate_window"):
            try:
                out[k] = int(lc.get(k, out[k]))
            except (TypeError, ValueError):
                pass
    return out


def status_dict(cfg: Any = None) -> dict[str, Any]:
    lc = _learn_cfg_dict(cfg)
    window = max(1, int(lc["rate_window"]))
    pb = load_playbook()
    tasks = load_tasks()
    if tasks:
        st = stats_for(tasks, window)
    else:
        st = dict(pb.get("stats") or _empty_stats())
    last = tasks[-1] if tasks else None
    last_brief = None
    if last:
        q = _score_of(last)
        dq = None
        if isinstance(last.get("draft"), dict):
            dq = _score_of(last["draft"])
        elif isinstance(last.get("enhance"), dict):
            dq = last["enhance"].get("draft_quality")
        rb, ra = last.get("smart_rate_before"), last.get("smart_rate_after")
        try:
            delta = round(float(ra) - float(rb), 1) if rb is not None and ra is not None else None
        except (TypeError, ValueError):
            delta = None
        lesson = last.get("lesson") if isinstance(last.get("lesson"), dict) else None
        last_brief = {"id": last.get("id"), "at": last.get("at"), "model": last.get("model"), "quality": q,
                      "draft_quality": dq, "lesson": (lesson or {}).get("instruction"),
                      "lesson_name": (lesson or {}).get("name"), "delta": delta,
                      "version": last.get("playbook_version_after", last.get("playbook_version"))}
    skills = sorted(pb["skills"], key=lambda s: (-float(s.get("confidence") or 0), -int(s.get("hits") or 1),
                                                 float(s.get("created") or 0)))
    return {
        "version": int(pb.get("version") or 0), "prev": pb.get("prev"), "reason": pb.get("reason") or "",
        "updated": pb.get("updated"), "tasks": len(tasks),
        "learned": sum(1 for t in tasks if isinstance(t.get("lesson"), dict)),
        "smart_rate": st.get("smart_rate"), "baseline": st.get("baseline"), "gain": st.get("gain"),
        "last_delta": st.get("last_delta"), "stats": st, "skill_count": len(skills), "skills": skills,
        "last_task": last_brief, "config": lc, "config_can_change": cfg is not None,
        "files": {"playbook": str(playbook_path()), "tasks": str(tasks_path()), "history": str(history_dir())},
        "revert": "raptor learn undo",
    }


# ---------------------------------------------------------------- plain-text rendering

def _fs(x: Any) -> str:
    try:
        return f"{float(x):.1f}"
    except (TypeError, ValueError):
        return "—"


def _fd(x: Any) -> str:
    try:
        return f"{float(x):+.1f}"
    except (TypeError, ValueError):
        return "—"


def footer_text(info: dict[str, Any], explain: bool = False) -> str:
    """One-line before/after footer printed by `raptor run` (stderr)."""
    if not info:
        return ""
    q = info.get("quality") or {}
    qs = _fs(q.get("score"))
    enh = ((info.get("task") or {}).get("enhance")) or None
    before = info.get("before") or {}
    after = info.get("after") or {}
    parts: list[str] = []
    if isinstance(enh, dict) and enh.get("draft_quality") is not None:
        dq = enh.get("draft_quality")
        try:
            d = float(q.get("score") or 0) - float(dq)
        except (TypeError, ValueError):
            d = 0.0
        tag = " · draft kept" if enh.get("kept_draft") else ""
        parts.append(f"quality {_fs(dq)} → {qs} ({d:+.1f}{tag})")
    else:
        parts.append(f"quality {qs}")
    if after.get("smart_rate") is not None:
        rb, ra = before.get("smart_rate"), after.get("smart_rate")
        if rb is not None:
            parts.append(f"smart rate {_fs(rb)} → {_fs(ra)} ({_fd((ra - rb))})")
        else:
            parts.append(f"smart rate {_fs(ra)} (first task)")
    vb, va = before.get("version"), after.get("version")
    chg = info.get("change")
    if vb is not None and va is not None and int(va) != int(vb):
        parts.append(f"playbook v{vb} → v{va} ({change_text(chg)})")
    elif chg:
        parts.append(f"playbook v{va} ({change_text(chg)})")
    else:
        parts.append(f"playbook v{va} (no skill change)")
    parts.append("undo: raptor learn undo")
    line = "raptor learn · " + " · ".join(parts)
    if explain:
        det = []
        if isinstance(enh, dict) and enh.get("attempted"):
            det.append("enhance: draft + refined final compared; best-scoring kept")
        if info.get("lesson"):
            ls = info["lesson"]
            det.append(f"lesson ({ls.get('source')}): {ls.get('instruction')}")
        elif (info.get("task") or {}).get("reflect_error"):
            det.append("reflection failed: " + str((info.get("task") or {}).get("reflect_error"))[:120])
        else:
            det.append("no new lesson (answer was fine, nothing was kept, or reflection was off)")
        line += "\nraptor learn · " + " · ".join(det)
    return line


def explain() -> dict[str, Any]:
    return {
        "title": "raptor learn — self-learning harness (short)",
        "what": ("After every `raptor run` task raptor scores the answer, optionally rewrites a stronger final answer, "
                 "asks the local model for one reusable lesson, saves it as a skill in a versioned playbook and "
                 "injects the playbook into future prompts. Every change shows before → after and can be reverted."),
        "steps": [
            "score: heuristic quality 0-100 (coverage, structure, relevance, repetition, truncation, refusal)",
            "enhance: plain draft → polished final answer using the playbook; the higher-scoring one is kept",
            "reflect: local model returns one JSON lesson (heuristic fallback from quality signals)",
            "save: lesson becomes a skill; a new playbook version + history snapshot is written on every change",
            "inject: active skills are prepended to the system prompt of later tasks",
        ],
        "commands": {
            "run": "raptor run \"<prompt>\"   (learns automatically; --no-learn disables, --no-enhance skips the rewrite)",
            "status": "raptor learn status", "before_after": "raptor learn diff [FROM [TO]]",
            "history": "raptor learn history", "skills": "raptor learn skills",
            "teach": "raptor learn teach \"<lesson>\" [--name NAME]", "forget": "raptor learn forget <skill>",
            "undo": "raptor learn undo", "revert": "raptor learn revert <version>",
            "train": "raptor learn train   (merge duplicates, prune, refresh stats)",
        },
        "honest_note": "No model weights are trained; learning = prompt playbook + task journal + scoring.",
        "files": {"playbook": str(playbook_path()), "tasks": str(tasks_path()), "history": str(history_dir())},
    }


def explain_text(ex: dict[str, Any]) -> str:
    lines = [ex["title"], "", ex["what"], "", "Steps:"]
    lines += [f"  {i + 1}. {s}" for i, s in enumerate(ex["steps"])]
    lines += ["", "Commands:"]
    lines += [f"  {k:<12} {v}" for k, v in ex["commands"].items()]
    lines += ["", "Note: " + ex["honest_note"], "Files: " + ex["files"]["playbook"]]
    return "\n".join(lines)


def status_text(st: dict[str, Any]) -> str:
    lc = st.get("config") or {}
    onoff = lambda b: "on" if b else "off"  # noqa: E731
    lines = ["RAPTOR · LEARN — self-learning harness"]
    reason = st.get("reason") or "initial"
    lines.append(f"  playbook   v{st.get('version', 0)} · {st.get('skill_count', 0)} skill(s) · last change: {reason}")
    if st.get("last_delta") is not None and st.get("tasks"):
        lines.append(f"  smart rate {_fs(st.get('smart_rate'))} / 100 (rolling {lc.get('rate_window', 20)}) · "
                     f"baseline {_fs(st.get('baseline'))} · gain {_fd(st.get('gain'))} · last Δ {_fd(st.get('last_delta'))}")
    elif st.get("tasks"):
        lines.append(f"  smart rate {_fs(st.get('smart_rate'))} / 100 · baseline {_fs(st.get('baseline'))} · "
                     f"gain {_fd(st.get('gain'))}")
    else:
        lines.append("  smart rate — (no tasks recorded yet; run `raptor run \"...\"` or `raptor learn teach \"...\"`)")
    lt = st.get("last_task") or {}
    if lt:
        qpart = f"quality {_fs(lt.get('quality'))}"
        if lt.get("draft_quality") is not None:
            try:
                d = float(lt.get("quality") or 0) - float(lt.get("draft_quality"))
                qpart = f"quality {_fs(lt.get('draft_quality'))} → {_fs(lt.get('quality'))} ({d:+.1f})"
            except (TypeError, ValueError):
                pass
        lesson = f" · lesson: {lt.get('lesson_name')}" if lt.get("lesson_name") else ""
        delta = f" · Δ smart rate {_fd(lt.get('delta'))}" if lt.get("delta") is not None else ""
        lines.append(f"  last task  {qpart}{delta}{lesson} · model {lt.get('model') or '?'}")
    else:
        lines.append("  last task  —")
    lines.append(f"  tasks      {st.get('tasks', 0)} recorded · {st.get('learned', 0)} with lessons")
    lines.append(f"  switches   enabled {onoff(lc.get('enabled', True))} · inject {onoff(lc.get('inject', True))} · "
                 f"enhance {onoff(lc.get('enhance', True))} · reflect {onoff(lc.get('reflect', True))}")
    lines.append("  see        raptor learn history · raptor learn diff · raptor learn skills · raptor learn explain")
    lines.append("  revert     raptor learn undo  (or: raptor learn revert <version>)")
    lines.append(f"  files      {st.get('files', {}).get('playbook', '')}")
    return "\n".join(lines)


def skills_text(pb: dict[str, Any]) -> str:
    skills = sorted(pb.get("skills") or [], key=lambda s: (-float(s.get("confidence") or 0),
                                                           -int(s.get("hits") or 1), float(s.get("created") or 0)))
    lines = [f"playbook v{pb.get('version', 0)} · {len(skills)} skill(s)"]
    if not skills:
        lines.append("  (no skills yet — raptor run learns automatically, or raptor learn teach \"<lesson>\")")
        return "\n".join(lines)
    for sk in skills:
        lines.append(f"  [{sk['name']}] {sk['instruction']}")
        lines.append(f"      id {sk['id']} · confidence {sk.get('confidence')} · hits {sk.get('hits')} · "
                     f"uses {sk.get('uses')} · source {sk.get('source') or '?'} · {_iso(sk.get('created'))}")
    return "\n".join(lines)


def version_text(snap: dict[str, Any]) -> str:
    lines = [f"playbook v{snap.get('version', 0)}  ({snap.get('reason') or '—'})",
             f"  created {_iso(snap.get('created'))} · prev {snap.get('prev') if snap.get('prev') is not None else '—'}"
             f" · based on {snap.get('based_on') if snap.get('based_on') is not None else '—'}",
             f"  skills  {len(snap.get('skills') or [])}"]
    for sk in snap.get("skills") or []:
        lines.append(f"    [{sk.get('name')}] {sk.get('instruction')}  (conf {sk.get('confidence')}, hits {sk.get('hits')}, uses {sk.get('uses')})")
    return "\n".join(lines)


def history_text(items: list[dict[str, Any]]) -> str:
    if not items:
        return "no playbook history yet — run a task or `raptor learn teach \"<lesson>\"`"
    rows = []
    for it in items:
        ch = []
        if it.get("added"):
            ch.append("+" + ",".join(it["added"]))
        if it.get("removed"):
            ch.append("-" + ",".join(it["removed"]))
        if it.get("changed"):
            ch.append("~" + ",".join(it["changed"]))
        rows.append([f"v{it['version']}" + (" ← current" if it.get("current") else ""),
                     _iso(it.get("created")), str(it.get("skills", 0)),
                     (it.get("reason") or "")[:46], " ".join(ch) or "—"])
    from .util import table
    return table(rows, headers=["version", "created", "skills", "reason", "change vs prev"])


def diff_text(from_v: int, to_v: int, diff: dict[str, Any]) -> str:
    before_n = len(diff.get("unchanged") or []) + len(diff.get("changed") or []) + len(diff.get("removed") or [])
    after_n = len(diff.get("unchanged") or []) + len(diff.get("changed") or []) + len(diff.get("added") or [])
    head = f"before v{from_v} ({before_n} skill(s)) → after v{to_v} ({after_n} skill(s))"
    lines = [head, "  " + change_text(diff)]
    lines += ["  " + ln for ln in change_lines(diff)]
    if not (diff.get("added") or diff.get("removed") or diff.get("changed")):
        lines.append("  no skill differences")
    return "\n".join(lines)


def train_text(out: dict[str, Any]) -> str:
    b, a = out.get("before") or {}, out.get("after") or {}
    st = out.get("stats") or {}
    verb = "dry run — nothing saved" if out.get("dry_run") else ("saved" if out.get("changed") else "nothing to merge; stats refreshed")
    lines = [f"raptor learn train · {verb}",
             f"  before  v{b.get('version')} · {b.get('skills')} skill(s)",
             f"  after   v{a.get('version')} · {a.get('skills')} skill(s)" +
             (f" · smart rate {_fs(st.get('smart_rate'))} (baseline {_fs(st.get('baseline'))}, gain {_fd(st.get('gain'))})" if st.get("tasks") else "")]
    if out.get("merged"):
        lines.append("  merged  " + " · ".join(f"{m['merged']} → {m['kept']}" for m in out["merged"]))
    if out.get("pruned"):
        lines.append("  pruned  " + " · ".join(f"{p['name']} ({p['confidence']})" for p in out["pruned"]))
    if out.get("changed") and not out.get("dry_run"):
        lines.append("  undo: raptor learn undo")
    return "\n".join(lines)
