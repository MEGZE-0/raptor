"""Tests for the 2.2 self-learning harness (`raptor learn`): answer scoring, reflection
parsing + heuristic fallback, versioned playbook (before/after, undo, revert), playbook
injection + enhancement through `raptor run` against a local stub server, the `raptor learn`
CLI, `raptor learn train` consolidation, config validation, report and dashboard status.
No GPU, no network, no real models needed."""
from __future__ import annotations

import json
import os
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from raptor import cli, config as raptor_config, learn


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    (tmp_path / "models").mkdir()
    monkeypatch.setenv("RAPTOR_HOME", str(h))
    monkeypatch.setenv("RAPTOR_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.delenv("RAPTOR_MODELS_EXTRA", raising=False)
    return h


GOOD = (
    "TCP opens a connection with a three-step handshake.\n\n"
    "1. The client sends a SYN packet with its initial sequence number.\n"
    "2. The server answers with SYN-ACK, acknowledging the client and sending its own sequence number.\n"
    "3. The client sends ACK and the connection is established.\n\n"
    "The handshake agrees on sequence numbers and confirms both sides can send and receive."
)


class ChatStub:
    """Local llama-server stand-in: /health + /v1/chat/completions handled by `handler(body)`."""

    def __init__(self, handler):
        self.requests: list[dict] = []
        self.handler = handler
        stub = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):  # noqa: D401
                return

            def _send(self, code: int, obj: dict):
                data = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):  # noqa: N802
                if self.path.split("?")[0] == "/health":
                    return self._send(200, {"status": "ok"})
                return self._send(404, {"error": "not found"})

            def do_POST(self):  # noqa: N802
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
                stub.requests.append({"path": self.path, "body": body})
                if self.path.split("?")[0] != "/v1/chat/completions":
                    return self._send(404, {"error": "not found"})
                try:
                    content, finish = handler(body)
                except Exception as ex:  # noqa: BLE001
                    return self._send(500, {"error": {"message": f"stub failure: {ex}"}})
                return self._send(200, {
                    "model": "stub",
                    "choices": [{"message": {"content": content}, "finish_reason": finish or "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 9},
                    "timings": {"predicted_per_second": 42.0},
                })

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def _sys_and_user(body: dict):
    msgs = body.get("messages") or []
    sys_txt = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "system")
    user = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
    return sys_txt, user


# ---------------------------------------------------------------- scoring

def test_score_answer_components_and_penalties():
    e = learn.score_answer("", "Explain TCP")
    assert e["score"] == 0.0 and e["signals"]["empty"] is True
    short = learn.score_answer("Answer 42", "hello")
    assert 50 <= short["score"] <= 75 and short["signals"]["words"] == 2
    good = learn.score_answer(GOOD, "Explain how the TCP handshake works")
    assert good["score"] >= 85 and good["signals"]["structure"] >= 10
    assert good["signals"]["relevance"] is not None and good["signals"]["refusal"] is False
    refusal = learn.score_answer("I am sorry, but I cannot help with that request.", "Explain how the TCP handshake works")
    assert refusal["signals"]["refusal"] is True and refusal["score"] < good["score"] - 30
    trunc = learn.score_answer(GOOD, "Explain how the TCP handshake works", "length")
    assert "truncated" in trunc["signals"] and trunc["score"] < good["score"]
    rep = learn.score_answer("Same sentence here. Same sentence here. Same sentence here. Extra.", "Describe something")
    assert "repetition" in rep["signals"]
    loop = learn.score_answer("alpha " * 30, "Explain alpha")
    assert "word_loop" in loop["signals"]
    cjk = learn.score_answer("这是一个关于握手的解释。\n\n1. 客户端发送 SYN。\n2. 服务器回复 SYN-ACK。\n3. 客户端确认。\n\n握手用来同步序号。",
                             "解释 TCP 握手如何工作")
    assert cjk["score"] > 45


def test_smart_rate_window_and_baseline():
    tasks = [{"quality": {"score": s}} for s in [40, 50, 60, 70, 80, 90, 100]]
    assert learn.smart_rate(tasks, 3) == 90.0  # last three: 80, 90, 100
    assert learn.baseline_rate(tasks) == 60.0  # first five: 40..80
    st = learn.stats_for(tasks, window=3)
    assert st["smart_rate"] == 90.0 and st["smart_rate_before"] == 80.0 and st["baseline"] == 60.0
    assert st["gain"] == 30.0 and st["last_delta"] == 10.0 and st["tasks"] == 7
    assert learn.smart_rate([], 20) is None and learn.baseline_rate([]) is None


# ---------------------------------------------------------------- reflection

def test_parse_reflection_and_heuristic_fallback():
    r = learn.parse_reflection('```json\n{"keep": true, "name": "Be Concise", "lesson": "Keep answers short and focused on the question.", "tags": ["style"], "confidence": 0.8}\n```')
    assert r["name"] == "be-concise" and r["confidence"] == 0.8 and r["tags"] == ["style"]
    assert r["lesson"].startswith("Keep answers short")
    assert learn.parse_reflection('prefix {"keep": false, "lesson": ""} trailing') == {"keep": False}
    assert learn.parse_reflection("Answer 42") is None
    assert learn.parse_reflection("") is None
    # no explicit name: derived from the instruction
    r2 = learn.parse_reflection('{"keep": true, "lesson": "Show a concrete example before the abstract explanation.", "confidence": 7}')
    assert r2["name"] == "show-concrete-example" and r2["confidence"] == 1.0
    # heuristic lessons from quality signals
    assert learn.heuristic_lesson(learn.score_answer("", "x"))["name"] == "always-answer"
    trunc = learn.score_answer("TCP uses " + "word " * 60, "Explain TCP", "length")
    assert learn.heuristic_lesson(trunc)["name"] == "finish-within-budget"
    ref = learn.score_answer("I am sorry, but I cannot help with that request.", "Explain how TCP works")
    assert learn.heuristic_lesson(ref)["name"] == "try-before-refusing"
    assert learn.heuristic_lesson(learn.score_answer(GOOD, "Explain how TCP works")) is None
    assert learn.heuristic_lesson("not a dict") is None


def test_ask_reflection_uses_post_and_parses():
    seen = []

    def post(payload):
        seen.append(payload)
        return {"content": '```json\n{"keep": true, "name": "cite-sources", "lesson": "Cite the source for factual claims when possible.", "confidence": 0.7}\n```'}

    rev = learn.ask_reflection(post, "who?", "someone", {"score": 70.0, "signals": {"words": 1}})
    assert rev["name"] == "cite-sources" and rev["lesson"].startswith("Cite the source")
    assert len(seen) == 1 and seen[0]["messages"][0]["role"] == "system"
    assert "strict JSON" in seen[0]["messages"][0]["content"] and "quality 70.0/100" in seen[0]["messages"][1]["content"]
    assert seen[0].get("chat_template_kwargs") == {"enable_thinking": False}


# ---------------------------------------------------------------- playbook lifecycle

def test_playbook_lifecycle_teach_undo_revert(home):
    pb = learn.ensure_initial()
    assert pb["version"] == 0 and pb["skills"] == [] and learn.playbook_path().is_file()
    pb, ch = learn.teach(pb, "Lead with the direct answer, then add supporting detail.")
    assert pb["version"] == 1 and ch["action"] == "added" and ch["skill"]["name"] == "lead-direct-supporting"
    assert ch["skill"]["source"] == "teach" and ch["skill"]["confidence"] == 0.9
    pb, ch2 = learn.add_skill(pb, name="lead-direct-supporting",
                              instruction="Lead with the direct answer, then add supporting detail.", confidence=0.8)
    assert pb["version"] == 1 and ch2["action"] == "reinforced"
    assert ch2["skill"]["hits"] == 2 and ch2["skill"]["confidence"] == 0.95
    pb, ch3 = learn.teach(pb, "Use short bullet points for multi-step explanations.")
    assert pb["version"] == 2 and len(pb["skills"]) == 2 and ch3["skill"]["name"] == "short-bullet-points"
    d = learn.diff_skills(learn.load_version(1)["skills"], pb["skills"])
    assert [s["name"] for s in d["added"]] == ["short-bullet-points"] and d["removed"] == []
    assert "+1 skill: short-bullet-points" in learn.change_text(d)
    # forget then undo (toggles) / revert
    pb, gone = learn.forget(pb, "short-bullet")
    assert pb["version"] == 3 and gone["action"] == "removed" and len(pb["skills"]) == 1
    assert learn.forget(pb, "does-not-exist")[1] is None
    back, dif = learn.undo(pb)
    assert back["version"] == 4 and [s["name"] for s in back["skills"]] == ["lead-direct-supporting", "short-bullet-points"]
    assert [s["name"] for s in dif["added"]] == ["short-bullet-points"]
    again, dif2 = learn.undo(back)
    assert again["version"] == 5 and len(again["skills"]) == 1
    assert [s["name"] for s in dif2["removed"]] == ["short-bullet-points"]
    rev, dif3 = learn.revert(again, 2)
    assert rev["version"] == 6 and len(rev["skills"]) == 2 and rev["based_on"] == 2 and rev["prev"] == 5
    assert [s["name"] for s in dif3["added"]] == ["short-bullet-points"]
    with pytest.raises(ValueError):
        learn.revert(rev, 99)
    hist = learn.history_list()
    assert [h["version"] for h in hist] == [0, 1, 2, 3, 4, 5, 6]
    assert hist[-1]["current"] is True and sum(1 for h in hist if h["current"]) == 1
    assert hist[2]["added"] == ["short-bullet-points"] and hist[3]["removed"] == ["short-bullet-points"]
    assert learn.load_playbook()["version"] == 6
    # reset keeps history and can be reverted; undo on a brand new playbook has nothing to do
    rst, dif4 = learn.reset(rev)
    assert rst["version"] == 7 and rst["skills"] == [] and len(dif4["removed"]) == 2
    v0, _ = learn.revert(rst, 0)
    assert v0["version"] == 8 and v0["skills"] == [] and v0["based_on"] == 0
    assert learn.undo(learn.new_playbook())[0] is None


def test_playbook_budget_and_pruning(home):
    pb = learn.new_playbook()
    pb["version"] = 4
    pb["skills"] = [learn._norm_skill({"name": f"skill-{i}", "instruction": f"Instruction number {i} " + "detail " * (i * 8),
                                       "confidence": 0.5 + i * 0.01}) for i in range(1, 8)]
    sel = learn.select_skills(pb, max_skills=3, max_chars=3000)
    assert [s["name"] for s in sel] == ["skill-7", "skill-6", "skill-5"]  # highest confidence first
    text, got = learn.system_for("You are terse.", pb, max_skills=3, max_chars=3000)
    assert text.startswith("You are terse.\n\n## Learned playbook (v4)") and "skill-7" in text and len(got) == 3
    tiny, sel2 = learn.system_for(None, pb, max_skills=5, max_chars=180)
    assert tiny.startswith("## Learned playbook (v4)") and len(sel2) == 1 and len(tiny) <= 240
    r, _ = learn.refine_system(None, pb, max_skills=2, max_chars=1200)
    assert "Final polish pass" in r and r.startswith("## Learned playbook (v4)")
    empty, got0 = learn.system_for("base", learn.new_playbook(), 24, 1400)
    assert empty == "base" and got0 == []
    p = learn.refine_prompt("Explain X", "draft text")
    assert "Task:\nExplain X" in p and "Draft answer:\ndraft text" in p
    # max_skills pruning keeps the newest lesson and drops the weakest
    pb2 = learn.new_playbook()
    pb2, _ = learn.teach(pb2, "First lesson about clarity in answers.", name="first")
    pb2, ch = learn.add_skill(pb2, name="second", instruction="Second lesson about debugging steps.", confidence=0.6)
    pb2, ch = learn.add_skill(pb2, name="third", instruction="Third lesson about testing assumptions.", confidence=0.9, max_skills=2)
    names = [s["name"] for s in pb2["skills"]]
    assert len(names) == 2 and names == ["first", "third"]  # lowest confidence (second) pruned
    assert [s["name"] for s in ch["removed"]] == ["second"]
    # the lesson that was just learned is never the one pruned, even if it is the weakest
    pb2, ch = learn.add_skill(pb2, name="fourth", instruction="Fourth lesson about checking assumptions.", confidence=0.1, max_skills=2)
    names = [s["name"] for s in pb2["skills"]]
    assert len(names) == 2 and "fourth" in names and "first" not in names
    assert [s["name"] for s in ch["removed"]] == ["first"]


def test_train_merges_duplicates_and_is_dry_run_safe(home):
    pb = learn.ensure_initial()
    a = learn._norm_skill({"id": "sk-a", "name": "concise-a", "instruction": "Keep answers concise and avoid filler words.",
                           "confidence": 0.7, "hits": 2})
    b = learn._norm_skill({"id": "sk-b", "name": "concise-b", "instruction": "Keep answers concise avoid filler words.",
                           "confidence": 0.8, "hits": 1})
    c = learn._norm_skill({"id": "sk-c", "name": "use-examples", "instruction": "Give a concrete example for abstract ideas.",
                           "confidence": 0.9})
    assert learn._text_sim(a["instruction"], b["instruction"]) >= 0.7
    pb2 = learn.commit(pb, [a, b, c], reason="test fixtures")
    assert pb2["version"] == 1
    dry = learn.train(pb2, dry_run=True, max_skills=24)
    assert dry["dry_run"] and dry["changed"] and len(dry["merged"]) == 1 and dry["pruned"] == []
    assert learn.load_playbook()["version"] == 1 and len(learn.load_playbook()["skills"]) == 3  # dry run saved nothing
    real = learn.train(pb2, max_skills=24)
    assert real["changed"] and not real["dry_run"] and real["after"]["version"] == 2
    assert real["merged"][0]["kept"] == "concise-b" and real["merged"][0]["merged"] == "concise-a"
    after = learn.load_playbook()
    assert after["version"] == 2 and len(after["skills"]) == 2
    kb = [s for s in after["skills"] if s["name"] == "concise-b"][0]
    assert kb["hits"] == 3 and kb["confidence"] == 0.8
    tx = learn.train_text(real)
    assert "merged" in tx and "concise-a → concise-b" in tx and "undo: raptor learn undo" in tx


def test_finish_task_stats_lessons_and_footer(home):
    pb = learn.ensure_initial()
    pb, _ = learn.teach(pb, "Prefer concrete examples when explaining concepts.", name="use-examples")
    sid = pb["skills"][0]["id"]
    q1 = learn.score_answer(GOOD, "Explain how TCP works")
    info = learn.finish_task("Explain how TCP works", GOOD, model="Test-8B", model_id="m1", quality=q1,
                             finish_reason="stop", usage={"completion_tokens": 50},
                             timings={"predicted_per_second": 20.0},
                             draft={"text": "short", "quality": {"score": 30.0}},
                             enhance={"attempted": True, "used": True, "kept_draft": False, "draft_quality": 30.0},
                             injected=[sid], lesson=None, window=20, max_skills=24)
    assert info["before"]["version"] == 1 and info["after"]["version"] == 1
    assert info["before"]["smart_rate"] is None and info["after"]["smart_rate"] == q1["score"]
    assert info["task"]["draft"]["quality"]["score"] == 30.0 and info["task"]["reflection"] == "none"
    assert info["revert"].startswith("raptor learn undo")
    pb = learn.load_playbook()
    assert pb["skills"][0]["uses"] == 1 and pb["stats"]["tasks"] == 1
    # second task teaches a new skill -> new version, smart rate delta, lesson recorded
    info2 = learn.finish_task("Explain how TCP works", GOOD, model="Test-8B", model_id="m1", quality=q1,
                              lesson={"lesson": "Summarise the key takeaway in one closing line.",
                                      "name": "close-with-takeaway", "confidence": 0.75},
                              lesson_source="reflect", window=20, max_skills=24)
    assert info2["before"]["version"] == 1 and info2["after"]["version"] == 2
    assert info2["change"]["action"] == "added" and info2["lesson"]["name"] == "close-with-takeaway"
    assert info2["task"]["reflection"] == "lesson"
    assert learn.load_tasks()[-1]["id"] == info2["task"]["id"]
    assert learn.load_version(2)["skills"][-1]["name"] == "close-with-takeaway"
    ft = learn.footer_text(info2, explain=True)
    assert "quality" in ft and "smart rate" in ft and "playbook v1 → v2" in ft
    assert "+1 skill: close-with-takeaway" in ft and "undo: raptor learn undo" in ft and "lesson (reflect)" in ft
    st = learn.status_dict(raptor_config.Config())
    assert st["version"] == 2 and st["skill_count"] == 2 and st["tasks"] == 2 and st["learned"] == 1
    assert st["last_task"]["lesson_name"] == "close-with-takeaway"
    assert st["smart_rate"] == learn.smart_rate(learn.load_tasks(), 20)
    txt = learn.status_text(st)
    assert "self-learning harness" in txt and "playbook   v2" in txt and "switches" in txt
    assert "close-with-takeaway" in learn.skills_text(learn.load_playbook())
    assert "v2" in learn.version_text(learn.load_version(2))
    assert "v0" in learn.history_text(learn.history_list())


# ---------------------------------------------------------------- config

def test_config_learn_validation(home):
    d = raptor_config.Config().data["learn"]
    assert d == {"enabled": True, "inject": True, "enhance": True, "reflect": True, "max_skills": 24,
                 "max_prompt_chars": 1400, "rate_window": 20}
    c = raptor_config.Config({"learn": {"enabled": False, "max_skills": 0, "rate_window": "x", "enhance": "yes"}})
    assert c.data["learn"]["enabled"] is False
    assert c.data["learn"]["max_skills"] == 24 and c.data["learn"]["rate_window"] == 20
    assert c.data["learn"]["enhance"] is True
    assert any("learn.max_skills" in w for w in c.warnings) and any("learn.rate_window" in w for w in c.warnings)
    assert any("learn.enhance" in w for w in c.warnings)
    c2 = raptor_config.Config({"learn": 5})
    assert c2.data["learn"]["max_prompt_chars"] == 1400 and any("learn: expected an object" in w for w in c2.warnings)
    assert cli._learn_cfg(c)["enabled"] is False
    # --set path accepts boolean/integer edits
    rc = cli.main(["config", "--set", "learn.enhance=false", "--set", "learn.max_skills=12"])
    assert rc == 0
    loaded = raptor_config.load_config().data["learn"]
    assert loaded["enhance"] is False and loaded["max_skills"] == 12 and loaded["enabled"] is True


# ---------------------------------------------------------------- raptor run end-to-end (stub server)

LESSON_JSON = ('```json\n{"keep": true, "name": "work-an-example", '
               '"lesson": "Walk through a concrete example for every protocol or algorithm.", '
               '"tags": ["examples"], "confidence": 0.8}\n```')


def _handler(state: dict):
    """Route stub chat calls by their system prompt: draft, refine or reflection."""
    def handler(body):
        sys_txt, user = _sys_and_user(body)
        if "learning loop" in sys_txt:
            state.setdefault("reflects", []).append(user)
            return state.get("reflect", '{"keep": false}'), "stop"
        if "Final polish pass" in sys_txt:
            state.setdefault("refines", []).append((sys_txt, user))
            return state.get("refine", GOOD), "stop"
        state.setdefault("drafts", []).append((sys_txt, user))
        return state.get("draft", "TCP uses a handshake."), "stop"
    return handler


def _run_args(port: int, *extra: str) -> list[str]:
    return ["run", "Explain how the TCP handshake works", "--attach-server", str(port),
            "--api-key", "secret", "--max-tokens", "400", *extra]


def test_run_learn_end_to_end_before_after_and_undo(home, capsys):
    state: dict = {"reflect": LESSON_JSON}
    stub = ChatStub(_handler(state))
    try:
        rc = cli.main(_run_args(stub.port, "--json"))
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["ok"] is True and out["content"] == GOOD and "response" not in out
        lr = out["learning"]
        assert lr["before"]["version"] == 0 and lr["after"]["version"] == 1
        assert lr["before"]["skills"] == 0 and lr["after"]["skills"] == 1
        assert lr["before"]["smart_rate"] is None
        assert lr["after"]["smart_rate"] == lr["quality"]["score"] == state_final_score(out)
        task = lr["task"]
        enh = task["enhance"]
        assert enh["attempted"] is True and enh["used"] is True and enh["kept_draft"] is False
        assert enh["draft_quality"] < enh["final_quality"] == lr["quality"]["score"]
        assert task["draft"]["text"] == "TCP uses a handshake."
        assert lr["lesson"]["name"] == "work-an-example" and lr["lesson"]["source"] == "reflect"
        assert lr["change"]["action"] == "added" and lr["revert"].startswith("raptor learn undo")
        # three model calls: plain draft → refined final → JSON reflection
        assert len(state["drafts"]) == 1 and len(state["refines"]) == 1 and len(state["reflects"]) == 1
        draft_sys, _draft_user = state["drafts"][0]
        refine_sys, refine_user = state["refines"][0]
        assert "Learned playbook" not in draft_sys and "Learned playbook" not in refine_sys
        assert refine_sys.startswith("## Final polish pass")
        assert "Draft answer:\nTCP uses a handshake." in refine_user and "Explain how the TCP handshake works" in refine_user
        assert "quality" in state["reflects"][0] and GOOD[:60] in state["reflects"][0]
        # persisted state
        pb = learn.load_playbook()
        assert pb["version"] == 1 and len(pb["skills"]) == 1
        sk = pb["skills"][0]
        assert sk["name"] == "work-an-example" and sk["source"].startswith("task:t-") and sk["confidence"] == 0.8
        assert sk["tags"] == ["examples"] and sk["uses"] == 0
        assert pb["stats"]["tasks"] == 1 and pb["stats"]["smart_rate"] == lr["quality"]["score"]
        tasks = learn.load_tasks()
        assert len(tasks) == 1 and tasks[0]["id"] == task["id"] and tasks[0]["lesson"]["instruction"].startswith("Walk through")
        assert learn.load_version(1)["skills"][0]["name"] == "work-an-example"
        assert learn.load_version(0)["skills"] == []

        # second task: the learned skill is injected into the refine prompt and counted as a use
        state.update({"reflect": '{"keep": false}'})
        state["drafts"], state["refines"], state["reflects"] = [], [], []
        rc = cli.main(_run_args(stub.port, "--json"))
        assert rc == 0
        out2 = json.loads(capsys.readouterr().out)
        lr2 = out2["learning"]
        assert lr2["before"]["version"] == 1 and lr2["after"]["version"] == 1  # no new skill
        assert lr2["lesson"] is None and lr2["task"]["reflection"] == "none" and lr2["change"] is None
        assert lr2["task"]["injected"] == [sk["id"]]
        refine_sys2, _ = state["refines"][0]
        assert "## Learned playbook (v1)" in refine_sys2 and "[work-an-example]" in refine_sys2
        assert "Walk through a concrete example" in refine_sys2 and "Final polish pass" in refine_sys2
        pb2 = learn.load_playbook()
        assert pb2["version"] == 1 and pb2["skills"][0]["uses"] == 1
        assert pb2["stats"]["tasks"] == 2
        tasks2 = learn.load_tasks()
        assert len(tasks2) == 2 and tasks2[1]["injected"] == [sk["id"]]
        assert lr2["before"]["smart_rate"] == lr["quality"]["score"]
        assert lr2["after"]["smart_rate"] == round((tasks2[0]["quality"]["score"] + tasks2[1]["quality"]["score"]) / 2, 1)

        # plain-text output: answer on stdout, before/after footer on stderr
        state["drafts"], state["refines"], state["reflects"] = [], [], []
        rc = cli.main(_run_args(stub.port, "--explain"))
        cap = capsys.readouterr()
        assert rc == 0 and GOOD in cap.out
        assert "raptor learn · " in cap.err and "quality" in cap.err and "smart rate" in cap.err
        assert "playbook v1 (no skill change)" in cap.err and "undo: raptor learn undo" in cap.err
        assert "no new lesson" in cap.err

        # the user can revert the learned skill at any time (history keeps every version)
        rc = cli.main(["learn", "undo", "--json"])
        assert rc == 0
        out3 = json.loads(capsys.readouterr().out)
        assert out3["before"] == 1 and out3["after"] == 2 and out3["skills"] == []
        assert [s["name"] for s in out3["diff"]["removed"]] == ["work-an-example"]
        assert learn.load_playbook()["version"] == 2 and learn.load_playbook()["skills"] == []
        vers = [h["version"] for h in learn.history_list()]
        assert vers == [0, 1, 2] and [h["version"] for h in learn.history_list() if h["current"]] == [2]
    finally:
        stub.close()


def state_final_score(out: dict) -> float:
    return float(out["learning"]["quality"]["score"])


MID = (
    "A TCP handshake opens a connection in three steps. The client sends SYN, "
    "the server replies SYN-ACK with its own sequence number, and the client sends "
    "ACK to confirm. Data can then flow in both directions."
)


def test_run_keeps_draft_when_refine_is_worse(home, capsys):
    state = {"draft": MID, "refine": "I am sorry, but I cannot help with that request.", "reflect": '{"keep": false}'}
    stub = ChatStub(_handler(state))
    try:
        rc = cli.main(_run_args(stub.port, "--json"))
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["content"] == MID  # the higher-scoring draft wins, the worse rewrite is dropped
        lr = out["learning"]
        enh = lr["task"]["enhance"]
        assert enh["attempted"] is True and enh["used"] is True and enh["kept_draft"] is True
        assert enh["draft_quality"] == enh["final_quality"] == lr["quality"]["score"]
        assert lr["quality"]["score"] > 55
        assert lr["task"]["draft"]["text"] == MID
        assert lr["lesson"] is None and lr["after"]["version"] == 0 and lr["change"] is None
        assert learn.load_playbook()["skills"] == [] and learn.load_playbook()["stats"]["tasks"] == 1
        assert len(learn.load_tasks()) == 1
    finally:
        stub.close()


def test_run_learn_flags_and_disabled_config(home, capsys):
    state: dict = {"draft": GOOD}
    stub = ChatStub(_handler(state))
    try:
        # --no-learn: single plain call, nothing scored or recorded
        rc = cli.main(_run_args(stub.port, "--no-learn", "--json"))
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert "learning" not in out and out["content"] == GOOD
        assert len(state.get("drafts") or []) == 1 and not state.get("refines") and not state.get("reflects")
        assert learn.load_tasks() == [] and not learn.playbook_path().exists()

        # --no-enhance: direct answer with the playbook injected, then reflection only
        state.clear()
        state["draft"] = GOOD
        rc = cli.main(_run_args(stub.port, "--no-enhance", "--json"))
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["content"] == GOOD
        lr = out["learning"]
        assert "enhance" not in lr["task"] and "draft" not in lr["task"]
        assert len(state["drafts"]) == 1 and not state.get("refines") and len(state["reflects"]) == 1
        assert lr["before"]["version"] == 0 and lr["after"]["version"] == 0

        # --no-reflect: draft + refine, no reflection call, task still recorded
        state.clear()
        rc = cli.main(_run_args(stub.port, "--no-reflect", "--json"))
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        lr = out["learning"]
        assert len(state.get("drafts") or []) == 1 and len(state.get("refines") or []) == 1
        assert not state.get("reflects")
        assert lr["task"]["reflection"] == "none" and lr["lesson"] is None
        assert lr["after"]["version"] == 0 and len(learn.load_tasks()) == 2
    finally:
        stub.close()

    # learn.enabled=false in config turns the whole harness off (single plain call)
    raptor_config.Config({"learn": {"enabled": False}}).save()
    stub2 = ChatStub(_handler({"draft": GOOD}))
    try:
        rc = cli.main(_run_args(stub2.port, "--json"))
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert "learning" not in out and out["content"] == GOOD
        rc = cli.main(["learn", "status", "--json"])
        st = json.loads(capsys.readouterr().out)
        assert st["config"]["enabled"] is False and st["version"] == 0
        rc = cli.main(["learn", "enable", "--json"])
        en = json.loads(capsys.readouterr().out)
        assert rc == 0 and en["enabled"] is True and raptor_config.load_config().data["learn"]["enabled"] is True
    finally:
        stub2.close()


def test_run_reflection_failure_falls_back_to_heuristic(home, capsys):
    def handler(body):
        sys_txt, _user = _sys_and_user(body)
        if "learning loop" in sys_txt:
            raise RuntimeError("reflect boom")
        if "Final polish pass" in sys_txt:
            return "", "stop"
        return "I am sorry, but I cannot help with that request.", "stop"

    stub = ChatStub(handler)
    try:
        rc = cli.main(_run_args(stub.port, "--json"))
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["content"].startswith("I am sorry")
        lr = out["learning"]
        assert lr["lesson"]["name"] == "try-before-refusing" and lr["lesson"]["source"] == "heuristic"
        assert lr["task"]["reflection"] == "lesson" and "reflect boom" in lr["task"]["reflect_error"]
        assert lr["change"]["action"] == "added" and lr["after"]["version"] == 1
        assert lr["task"]["enhance"]["kept_draft"] is True and lr["task"]["enhance"]["used"] is False
        pb = learn.load_playbook()
        assert [s["name"] for s in pb["skills"]] == ["try-before-refusing"]
    finally:
        stub.close()


# ---------------------------------------------------------------- raptor learn CLI

def test_learn_cli_actions(home, capsys):
    def j(*argv: str):
        rc = cli.main(list(argv))
        cap = capsys.readouterr()
        return rc, (json.loads(cap.out) if cap.out.strip().startswith(("{", "[")) else cap.out)

    rc, st = j("learn", "--json")
    assert rc == 0 and st["version"] == 0 and st["tasks"] == 0 and st["skill_count"] == 0
    rc, st = j("learn", "status", "--json")
    assert rc == 0 and st["files"]["playbook"].endswith("playbook.json")

    # teach / tag / confidence
    rc, t1 = j("learn", "teach", "Lead with the direct answer, then add supporting detail.", "--tag", "style", "--json")
    assert rc == 0 and t1["before"] == 0 and t1["after"] == 1 and t1["skills"] == 1
    assert t1["change"]["skill"]["name"] == "lead-direct-supporting" and t1["change"]["skill"]["tags"] == ["style"]
    rc, t2 = j("learn", "teach", "Use short bullet points for multi-step explanations.", "--name", "custom", "--confidence", "0.5", "--json")
    assert rc == 0 and t2["after"] == 2 and t2["change"]["skill"]["name"] == "custom" and t2["change"]["skill"]["confidence"] == 0.5
    rc, t3 = j("learn", "teach", "Lead with the direct answer, then add supporting detail.", "--json")
    assert rc == 0 and t3["after"] == 2 and t3["change"]["action"] == "reinforced"  # same version, no new skill
    rc, t4 = j("learn", "teach", "short", "--json")
    assert rc == 2
    rc, t5 = j("learn", "teach")
    assert rc == 2

    rc, sk = j("learn", "skills", "--json")
    assert rc == 0 and sk["version"] == 2 and len(sk["skills"]) == 2
    rc, sk2 = j("learn", "skills")
    assert rc == 0 and "playbook v2" in sk2 and "[custom]" in sk2 and "hits 2" in sk2

    rc, hi = j("learn", "history", "--json")
    assert rc == 0 and [h["version"] for h in hi] == [0, 1, 2]
    assert hi[1]["added"] == ["lead-direct-supporting"] and hi[2]["added"] == ["custom"] and hi[2]["current"] is True
    rc, hitxt = j("learn", "log")
    assert rc == 0 and "v2 ← current" in hitxt and "teach" in hitxt

    rc, sh = j("learn", "show", "1", "--json")
    assert rc == 0 and sh["version"] == 1 and len(sh["skills"]) == 1 and sh["skills"][0]["name"] == "lead-direct-supporting"
    assert j("learn", "show", "99", "--json")[0] == 1
    assert j("learn", "show", "abc")[0] == 2
    rc, shtxt = j("learn", "show")
    assert rc == 0 and "playbook v2" in shtxt and "custom" in shtxt

    rc, d1 = j("learn", "diff", "0", "2", "--json")
    assert rc == 0 and d1["from"] == 0 and d1["to"] == 2 and [s["name"] for s in d1["added"]] == ["lead-direct-supporting", "custom"]
    rc, d2 = j("learn", "diff", "--from", "0", "--to", "1", "--json")
    assert rc == 0 and [s["name"] for s in d2["added"]] == ["lead-direct-supporting"] and d2["removed"] == []
    rc, d3 = j("learn", "diff", "--json")  # default: previous → current
    assert rc == 0 and d3["from"] == 1 and d3["to"] == 2 and [s["name"] for s in d3["added"]] == ["custom"]
    rc, d4 = j("learn", "diff", "1", "2")
    assert rc == 0 and "before v1 (1 skill(s)) → after v2 (2 skill(s))" in d4 and "+ [custom]" in d4
    assert j("learn", "diff", "0", "77")[0] == 1
    assert j("learn", "diff", "x")[0] == 2

    # forget, undo, revert
    rc, f1 = j("learn", "forget", "custom", "--json")
    assert rc == 0 and f1["before"] == 2 and f1["after"] == 3 and f1["change"]["action"] == "removed"
    assert learn.load_playbook()["version"] == 3 and len(learn.load_playbook()["skills"]) == 1
    assert j("learn", "forget", "does-not-exist")[0] == 1
    assert j("learn", "forget")[0] == 2
    rc, u1 = j("learn", "undo", "--json")
    assert rc == 0 and u1["after"] == 4 and [s["name"] for s in u1["skills"]] == ["lead-direct-supporting", "custom"]
    rc, r1 = j("learn", "revert", "1", "--json")
    assert rc == 0 and r1["after"] == 5 and [s["name"] for s in r1["skills"]] == ["lead-direct-supporting"]
    assert j("learn", "revert", "99")[0] == 1
    assert j("learn", "revert")[0] == 2
    rc, rtxt = j("learn", "revert", "2")
    assert rc == 0 and "before v5" in rtxt and "after v6" in rtxt and "+ [custom]" in rtxt

    # train (nothing to merge here; dry-run then real)
    rc, tr = j("learn", "train", "--dry-run", "--json")
    assert rc == 0 and tr["dry_run"] is True and tr["changed"] is False and tr["after"]["version"] == 6
    rc, tr2 = j("learn", "train", "--json")
    assert rc == 0 and tr2["ok"] is True and tr2["after"]["version"] == 6 and tr2["stats"]["tasks"] == 0
    rc, trtxt = j("learn", "train", "--dry-run")
    assert rc == 0 and "dry run" in trtxt and "nothing to merge" not in trtxt.lower() or "v6" in trtxt

    # explain
    rc, ex = j("learn", "explain", "--json")
    assert rc == 0 and "self-learning harness" in ex["title"] and len(ex["steps"]) == 5
    assert "No model weights are trained" in ex["honest_note"] and "undo" in ex["commands"]
    rc, extxt = j("learn", "explain")
    assert rc == 0 and "Steps:" in extxt and "Commands:" in extxt and "No model weights are trained" in extxt

    # reset needs --yes; history survives and can still be reverted
    rc, _ = j("learn", "reset")
    assert rc == 2 and len(learn.load_playbook()["skills"]) == 2
    rc, rst = j("learn", "reset", "--yes", "--json")
    assert rc == 0 and rst["after"] == 7 and learn.load_playbook()["skills"] == []
    rc, back = j("learn", "revert", "6", "--json")
    assert rc == 0 and back["after"] == 8 and [s["name"] for s in back["skills"]] == ["lead-direct-supporting", "custom"]

    # status/explain plain text
    rc, sttxt = j("learn")
    assert rc == 0 and "RAPTOR · LEARN" in sttxt and "switches" in sttxt and "randomless" not in sttxt
    rc, _ = j("learn", "disable", "--json")
    assert rc == 0 and raptor_config.load_config().data["learn"]["enabled"] is False
    rc, out = j("learn", "status", "--json")
    assert out["config"]["enabled"] is False

    # unknown action is rejected by argparse
    with pytest.raises(SystemExit):
        cli.main(["learn", "bogus"])


def test_learn_undo_first_state_and_plain_outputs(home, capsys):
    # nothing to undo on a fresh playbook
    rc = cli.main(["learn", "undo"])
    cap = capsys.readouterr()
    assert rc == 1 and "nothing to undo" in cap.out
    # plain teach / forget / undo output shows before → after
    rc = cli.main(["learn", "teach", "Prefer concrete numbers over vague estimates."])
    cap = capsys.readouterr()
    assert rc == 0 and "before v0 → after v1" in cap.out and "+1 skill" in cap.out and "raptor learn undo" in cap.out
    rc = cli.main(["learn", "forget", "concrete-numbers"])
    cap = capsys.readouterr()
    assert rc == 0 and "before v1 → after v2" in cap.out and "- [concrete-numbers-over]" in cap.out
    rc = cli.main(["learn", "undo"])
    cap = capsys.readouterr()
    assert rc == 0 and "before v2 → after v3" in cap.out and "+1 skill: concrete-numbers-over" in cap.out
    assert [s["name"] for s in learn.load_playbook()["skills"]] == ["concrete-numbers-over"]
    rc = cli.main(["learn", "history"])
    cap = capsys.readouterr()
    assert rc == 0 and "v3 ← current" in cap.out and "version" in cap.out
    assert "no playbook history yet" in learn.history_text([])


# ---------------------------------------------------------------- report + dashboard

def test_report_and_dashboard_expose_learning(home):
    from types import SimpleNamespace
    from raptor import dashboard, report
    raptor_config.Config({"learn": {"rate_window": 10}}).save()
    prof = SimpleNamespace(os_name="Windows", os_version="10", hostname="t", arch="AMD64", cpu_name="Test CPU",
                           cpu_threads=12, cpu_avx2=True, ram_total_mb=16384, ram_available_mb=8192,
                           gpu=None, vram_gib=0, disk_kind="NVMe", disk_path="C:/m", disk_free_gb=100)
    cfg = raptor_config.load_config()
    rep = report.build_report(cfg, profile=prof, models=[], with_doctor=False)
    ln = rep["learning"]
    assert ln["version"] == 0 and ln["skills"] == 0 and ln["tasks"] == 0 and ln["enabled"] is True
    assert ln["smart_rate"] is None and ln["baseline"] is None and ln["revert"] == "raptor learn undo"
    html_doc = report.render_html(rep)
    assert "Self-learning playbook" in html_doc and "raptor learn undo" in html_doc
    assert "no external" in html_doc.lower() or "Generated offline" in html_doc

    # after a task the report reflects the version, task count and smart rate
    learn.finish_task("Explain how TCP works", GOOD, model="Test-8B", model_id="m1",
                      quality=learn.score_answer(GOOD, "Explain how TCP works"), lesson=None)
    ln2 = report.build_report(cfg, profile=prof, models=[], with_doctor=False)["learning"]
    assert ln2["version"] == 0 and ln2["tasks"] == 1 and ln2["smart_rate"] == learn.smart_rate(learn.load_tasks(), 10)
    assert ln2["baseline"] == ln2["smart_rate"] and ln2["gain"] == 0.0
    assert "smart rate" in report.render_html(report.build_report(cfg, profile=prof, models=[], with_doctor=False))

    # dashboard GET /api/learn
    Handler = dashboard.Handler

    class H(Handler):
        def log_message(self, *a):  # noqa: D401
            return

    H.cfg = cfg
    H.atlas = None
    httpd = HTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{httpd.server_address[1]}/api/learn", timeout=5) as r:
            data = json.loads(r.read().decode("utf-8"))
        assert data["version"] == 0 and data["tasks"] == 1 and data["smart_rate"] == ln2["smart_rate"]
        assert data["config"]["rate_window"] == 10 and data["files"]["playbook"].endswith("playbook.json")
    finally:
        httpd.shutdown()
        httpd.server_close()
