"""The agent loop. Works with any batch text generator, so the same code runs in training and in testing."""
import json, re
from tools import calculator

SYSTEM = """You answer questions about companies using their annual reports. You have two tools.
Call a tool by writing exactly one block like this and nothing after it:
<tool>{"name": "search_report", "company": "Company name", "query": "words to look for"}</tool>
<tool>{"name": "calculator", "expression": "arithmetic with the figures you found"}</tool>
search_report returns passages from that company's latest annual report. calculator does arithmetic, for example 7 * (3 + 2).
Rules:
- Take every figure from a passage you were shown, never from memory. Check whether the table is in thousands or millions, and use the column for the year asked about.
- If a search does not show the figure, search again with other words. You can use several tool calls, one at a time.
- If the report does not give the figure, or the company is not in the collection, say so. Do not guess.
- Finish with one line: ANSWER: <number, company name or NOT AVAILABLE>
- Give US dollar amounts in millions, percentages as plain numbers such as 12.3. Use a minus sign only for a decrease or a figure the report shows as negative, such as a loss."""
NO_TOOLS = """Answer the question about a company. Finish with one line: ANSWER: <number, company name or NOT AVAILABLE>
Give US dollar amounts in millions, percentages as plain numbers such as 12.3. Use a minus sign only for a decrease or a figure the report shows as negative, such as a loss. If you do not know, answer NOT AVAILABLE."""
CALL = re.compile(r"<tool>\s*(\{.*?\})\s*>?\s*</tool>", re.S)  # small models often add one extra ">"


def render(messages, start=False):
    """Qwen chat format with thinking switched off in every assistant turn, so training and testing see the same text.
    The stock template keeps the empty thinking block only in the last turn. Returns (text, is it written by the agent) pieces."""
    out = []
    for m in messages:
        if m["role"] == "assistant":
            out += [("<|im_start|>assistant\n<think>\n\n</think>\n\n", False), (m["content"] + "<|im_end|>", True), ("\n", False)]
        else:
            out.append((f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n", False))
    return out + [("<|im_start|>assistant\n<think>\n\n</think>\n\n", False)] * start


def run_tool(lib, text):
    """Returns (tool name, result) or None if the text contains no tool call."""
    m = CALL.search(text)
    if not m:
        if "<tool>" in text and "ANSWER:" not in text:  # a broken call gets an error to correct, like in any real system
            return "error", "Error: the tool call was not valid. Follow the format exactly."
        return None
    try:
        c = json.loads(m[1])
        if c["name"] == "search_report":
            return "search_report", lib.search_report(str(c["company"]), str(c["query"]))
        if c["name"] == "calculator":
            return "calculator", calculator(c["expression"])
        return "error", f"Error: unknown tool {c['name']}"
    except (json.JSONDecodeError, KeyError, TypeError):
        return "error", "Error: the tool call was not valid. Follow the format exactly."


def solve(questions, generate, lib=None, max_turns=8):
    """generate(list of message lists) -> list of texts. Returns one record per question."""
    S = [{"id": q["id"], "messages": [{"role": "system", "content": SYSTEM if lib else NO_TOOLS}, {"role": "user", "content": q["question"]}],
          "tools": [], "done": False} for q in questions]
    for turn in range(max_turns if lib else 1):
        live = [s for s in S if not s["done"]]
        if not live:
            break
        for s, t in zip(live, generate([s["messages"] for s in live])):
            m = CALL.search(t) if lib else None
            t = t[: m.end()] if m else t
            s["messages"].append({"role": "assistant", "content": t})
            r = run_tool(lib, t) if lib else None
            if r is None:
                s["done"] = True
                continue
            s["tools"].append(r[0])
            left = max_turns - turn - 1
            s["messages"].append({"role": "user", "content": f"<result>\n{r[1]}\n</result>" + ("\nGive your ANSWER line now." if left == 1 else "")})
    for s in S:
        s["output"] = next((m["content"] for m in reversed(s["messages"]) if m["role"] == "assistant"), "")
    return S
