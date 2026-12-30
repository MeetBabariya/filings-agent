"""Before any training: how good are small open models, with and without tools? Uses the validation companies only."""
import glob, json, os, pathlib, subprocess, sys, time

SELF = os.path.abspath(sys.argv[0])
MODELS = ["Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B"]
OUT = pathlib.Path("/kaggle/working")


def worker(model, limit):
    root = pathlib.Path(glob.glob("/kaggle/input/**/agent.py", recursive=True)[0]).parent
    sys.path.insert(0, str(root))
    import tools
    tools.DATA = pathlib.Path(glob.glob("/kaggle/input/**/corpus.jsonl", recursive=True)[0]).parent
    from agent import solve
    from score import mark
    from vllm import LLM, SamplingParams
    qs = json.load(open(tools.DATA / "questions_val.json"))[:limit]
    lib = tools.Library()
    LEN = 20480  # the 4B model fits up to 22464 on one T4
    llm = LLM(model, dtype="half", max_model_len=LEN, gpu_memory_utilization=0.88, enable_prefix_caching=True)
    tok, sp = llm.get_tokenizer(), SamplingParams(temperature=0, max_tokens=700)

    def generate(batch):
        ids = [tok.encode(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False) for m in batch]
        ok = [i for i, x in enumerate(ids) if len(x) < LEN - 750]
        res = [""] * len(ids)  # a conversation that outgrows the window counts as no answer
        for i, o in zip(ok, llm.generate([{"prompt_token_ids": ids[i]} for i in ok], sp)):
            res[i] = o.outputs[0].text
        return res
    for name, l in (("no_tools", None), ("tools", lib)):
        t = time.time()
        rec = solve(qs, generate, l)
        for q, r in zip(qs, rec):
            r.update(type=q["type"], answer=q["answer"], mark=mark(q, r["output"]))
        f = OUT / f"{model.split('/')[-1]}_{name}{'_smoke' if limit else ''}.json"
        json.dump(rec, open(f, "w"))
        by = {}
        for r in rec:
            by.setdefault(r["type"], []).append(r["mark"] == "correct")
        print("RESULT", model, name, f"{sum(r['mark'] == 'correct' for r in rec)}/{len(rec)}", {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by.items())}, f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        worker(sys.argv[2], int(sys.argv[3]) or None)
        sys.exit()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "rank-bm25"], check=True)
    src = OUT / "run.py"
    src.write_text(open(SELF).read() if os.path.exists(SELF) else open("/kaggle/src/script.py").read())
    n = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout)
    print("GPUs:", n, flush=True)

    def start(i, m, limit):
        return subprocess.Popen([sys.executable, str(src), "--worker", m, str(limit)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i % max(n, 1))})
    # a six-question trial first, so a broken setup costs minutes and not hours
    if start(0, MODELS[0], 6).wait():
        sys.exit("trial failed")
    if n > 1:
        codes = [p.wait() for p in [start(i, m, 0) for i, m in enumerate(MODELS)]]
    else:
        codes = [start(0, m, 0).wait() for m in MODELS]
    sys.exit(max(map(abs, codes)))
