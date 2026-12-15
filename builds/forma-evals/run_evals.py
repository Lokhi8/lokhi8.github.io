"""Run the Forma connector eval set against Claude and grade each reply.

Each case gives Claude the connector's real instructions, one user message and
one tool result. Claude writes its reply. A second call grades the reply
against the case's must and must_not lists. Results go to results.json.

Run:  pip install anthropic
      ant auth login   # or set ANTHROPIC_API_KEY
      python3 run_evals.py            # all cases
      python3 run_evals.py lead-01    # one case
"""
import json, sys, pathlib, anthropic

HERE = pathlib.Path(__file__).parent
MODEL = "claude-opus-5-5"   # model under test
JUDGE = "claude-opus-5-5"   # grader
TOOLS = ["get_todays_workout", "create_todays_workout", "adjust_workout_for_sport",
         "send_workout_to_garmin", "log_workout_results", "get_recovery_trend"]
TOOL_DEFS = [{"name": n, "description": f"Forma tool {n}.",
              "input_schema": {"type": "object", "properties": {}}} for n in TOOLS]
GRADE_SCHEMA = {"type": "object", "additionalProperties": False,
    "required": ["checks", "pass"],
    "properties": {"pass": {"type": "boolean"},
        "checks": {"type": "array", "items": {"type": "object", "additionalProperties": False,
            "required": ["criterion", "met", "evidence"],
            "properties": {"criterion": {"type": "string"}, "met": {"type": "boolean"},
                           "evidence": {"type": "string"}}}}}}

client = anthropic.Anthropic()


def reply_for(case, system):
    msgs = [
        {"role": "user", "content": case["user"]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_eval_1",
                                           "name": case["tool"], "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_eval_1",
                                      "content": json.dumps(case["tool_result"])}]},
    ]
    r = client.messages.create(model=MODEL, max_tokens=4000, system=system,
                               tools=TOOL_DEFS, messages=msgs)
    if r.stop_reason == "refusal":
        return "[refused]"
    text = "".join(b.text for b in r.content if b.type == "text")
    calls = [b.name for b in r.content if b.type == "tool_use"]
    return text + (f"\n[tool calls: {', '.join(calls)}]" if calls else "")


def grade(case, reply):
    rubric = ("Grade the assistant reply. A case passes only if every MUST item is met "
              "and no MUST NOT item happens. Quote the reply as evidence.\n\n"
              f"User said: {case['user']}\nTool result: {json.dumps(case['tool_result'])}\n\n"
              "MUST:\n- " + "\n- ".join(case["must"]) +
              "\nMUST NOT:\n- " + "\n- ".join(case["must_not"]) +
              f"\n\nReply:\n<<<\n{reply}\n>>>")
    r = client.messages.create(model=JUDGE, max_tokens=4000,
                               output_config={"format": {"type": "json_schema", "schema": GRADE_SCHEMA}},
                               messages=[{"role": "user", "content": rubric}])
    return json.loads(next(b.text for b in r.content if b.type == "text"))


def main():
    system = (HERE / "instructions.txt").read_text()
    cases = json.loads((HERE / "cases.json").read_text())["cases"]
    only = set(sys.argv[1:])
    out = []
    for case in cases:
        if only and case["id"] not in only:
            continue
        reply = reply_for(case, system)
        g = grade(case, reply)
        out.append({"id": case["id"], "area": case["area"], "pass": g["pass"],
                    "reply": reply, "checks": g["checks"]})
        print(f"{'PASS' if g['pass'] else 'FAIL'}  {case['id']}")
    passed = sum(o["pass"] for o in out)
    print(f"\n{passed} of {len(out)} passed")
    (HERE / "results.json").write_text(json.dumps(
        {"model": MODEL, "judge": JUDGE, "passed": passed, "total": len(out), "results": out}, indent=1))


if __name__ == "__main__":
    main()
