"""The one final test: the second trained model and the untrained model on 45 companies that were never used before."""
import glob, json, math, os, pathlib, random, shutil, subprocess, sys, time

TRIAL = False
MODEL = os.environ.get("MODEL", "Qwen/Qwen3-1.7B")
HOURS = 6.0  # longest allowed training time
EPOCHS, ACCUM, LR, RANK, LEN = 2, 4, 2e-4, 16, 14000
OUT, TMP = pathlib.Path(os.environ.get("OUT", "/kaggle/working")), pathlib.Path(os.environ.get("TMPOUT", "/tmp/merged2"))
OLD = TMP.parent / "merged1"
DATA = pathlib.Path(next(iter(glob.glob(os.environ.get("INPUT", "/kaggle/input") + "/**/corpus.jsonl", recursive=True)), "."))


def setup():
    sys.path.insert(0, str(pathlib.Path(glob.glob(os.environ.get("INPUT", "/kaggle/input") + "/**/agent.py", recursive=True)[0]).parent))
    import tools
    tools.DATA = DATA.parent
    return tools


def save_merged(model, folder):
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file
    m = model.merge_and_unload(); folder.mkdir(parents=True, exist_ok=True)
    for f in pathlib.Path(MODEL if os.path.isdir(MODEL) else snapshot_download(MODEL, ignore_patterns=["*.safetensors*"])).iterdir():  # original config and tokenizer, only the weights change
        if f.is_file() and ".safetensors" not in f.name: shutil.copy(f, folder / f.name)
    w = {k: v.detach().to(torch.float16).contiguous().cpu() for k, v in m.state_dict().items() if not (k == "lm_head.weight" and m.config.tie_word_embeddings)}
    save_file(w, str(folder / "model.safetensors"), metadata={"format": "pt"}); print("saved", len(w), "tensors in", folder, flush=True)
    found = sorted(f.name for f in folder.glob("*.safetensors*")); assert found == ["model.safetensors"], found


def merge_old():
    """Rebuild the first trained model from its small adapter files."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    a = pathlib.Path(os.environ.get("ADAPTER1", "/tmp/adapter1")); a.mkdir(parents=True, exist_ok=True)
    for n in ("adapter_config.json", "adapter_model.safetensors"): shutil.copy(DATA.parent / f"v2_{n}", a / n)
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16); k = "model.layers.0.self_attn.q_proj.weight"
    before = base.state_dict()[k].clone(); model = PeftModel.from_pretrained(base, str(a)); save_merged(model, OLD)
    from safetensors import safe_open
    with safe_open(str(OLD / "model.safetensors"), "pt") as f: assert not torch.equal(f.get_tensor(k), before), "the old adapter changed nothing"


def test(name, model):
    tools = setup()
    from agent import render, solve
    from score import mark
    from vllm import LLM, SamplingParams
    lib = tools.Library(); W = 20480
    llm = LLM(model, tokenizer=MODEL, dtype="half", max_model_len=W, gpu_memory_utilization=0.88, enable_prefix_caching=True)
    tok, sp = llm.get_tokenizer(), SamplingParams(temperature=0, max_tokens=700)

    def generate(batch):
        ids = [[t for text, _ in render(m, True) for t in tok.encode(text, add_special_tokens=False)] for m in batch]
        ok = [i for i, x in enumerate(ids) if len(x) < W - 750]; res = [""] * len(ids)
        for i, o in zip(ok, llm.generate([{"prompt_token_ids": ids[i]} for i in ok], sp)): res[i] = o.outputs[0].text
        return res
    for part in ("final", "test"):
        qs = json.load(open(tools.DATA / f"questions_{part}.json"))[: 10 if TRIAL else None]
        t = time.time(); rec = solve(qs, generate, lib); by = {}
        for q, r in zip(qs, rec):
            r.update(type=q["type"], answer=q["answer"], mark=mark(q, r["output"])); by.setdefault(q["type"], []).append(r["mark"] == "correct")
        json.dump(rec, open(OUT / f"{part}_{name}.json", "w"))
        print("RESULT", part, name, f"{sum(r['mark'] == 'correct' for r in rec)}/{len(rec)}", {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by.items())}, f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "merge": merge_old(); sys.exit()
    if len(sys.argv) > 2 and sys.argv[1] == "test": test(sys.argv[2], sys.argv[3]); sys.exit()
    src = OUT / "run.py"; me = os.path.abspath(sys.argv[0])
    src.write_text(open(me).read() if os.path.exists(me) else open("/kaggle/src/script.py").read())
    n = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout); print("GPUs:", n, flush=True)
    env = {**os.environ, "TOKENIZERS_PARALLELISM": "false"}
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rank-bm25"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=True)
    subprocess.run([sys.executable, str(src), "merge"], check=True, env=env)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
    jobs = [("trained", str(OLD)), ("untrained", MODEL)]
    go = lambda i, j: subprocess.Popen([sys.executable, str(src), "test", *j], env={**env, "CUDA_VISIBLE_DEVICES": str(i % n)})
    codes = [p.wait() for p in [go(i, j) for i, j in enumerate(jobs)]] if n > 1 else [go(0, j).wait() for j in jobs]
    sys.exit(max(map(abs, codes)))
