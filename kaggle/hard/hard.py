"""Test the trained model, the untrained model and a larger untrained model on the 100 hand-written questions."""
import glob, json, os, pathlib, shutil, subprocess, sys, time

SMALL, LARGE = "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B"
OUT, TMP = pathlib.Path("/kaggle/working"), pathlib.Path("/tmp/merged")
one = lambda p: pathlib.Path(sorted(glob.glob("/kaggle/input/**/" + p, recursive=True))[0])


def merge():
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(SMALL, torch_dtype=torch.float16)
    before = {k: v.clone() for k, v in base.state_dict().items() if "layers.0." in k}
    m = PeftModel.from_pretrained(base, str(one("adapter/adapter_config.json").parent)).merge_and_unload()
    after = m.state_dict(); changed = sum(not torch.equal(v, after[k]) for k, v in before.items())
    print("changed tensors in the first layer", changed, flush=True); assert changed == 7
    TMP.mkdir(parents=True, exist_ok=True)
    for f in pathlib.Path(snapshot_download(SMALL, ignore_patterns=["*.safetensors*"])).iterdir():
        if f.is_file() and ".safetensors" not in f.name: shutil.copy(f, TMP / f.name)
    save_file({k: v.detach().to(torch.float16).contiguous().cpu() for k, v in after.items() if k != "lm_head.weight"}, str(TMP / "model.safetensors"), metadata={"format": "pt"})
    assert [f.name for f in TMP.glob("*.safetensors*")] == ["model.safetensors"]


def test(name, model, *sets):
    sys.path.insert(0, str(one("agent.py").parent))
    import tools
    tools.DATA = one("corpus.jsonl").parent
    from agent import render, solve
    from score import mark
    from vllm import LLM, SamplingParams
    lib = tools.Library(); W = 20480
    llm = LLM(model, tokenizer=SMALL if name != "large" else LARGE, dtype="half", max_model_len=W, gpu_memory_utilization=0.88, enable_prefix_caching=True)
    tok, sp = llm.get_tokenizer(), SamplingParams(temperature=0, max_tokens=700)

    def generate(batch):
        ids = [[t for text, _ in render(m, True) for t in tok.encode(text, add_special_tokens=False)] for m in batch]
        ok = [i for i, x in enumerate(ids) if len(x) < W - 750]; res = [""] * len(ids)
        for i, o in zip(ok, llm.generate([{"prompt_token_ids": ids[i]} for i in ok], sp, use_tqdm=False)): res[i] = o.outputs[0].text
        return res
    for s in sets:
        qs = json.load(open(tools.DATA / f"questions_{s}.json")); t = time.time(); rec = solve(qs, generate, lib); by = {}
        for q, r in zip(qs, rec):
            r.update(type=q["type"], answer=q["answer"], mark=mark(q, r["output"])); by.setdefault(q["type"], []).append(r["mark"] == "correct")
        json.dump(rec, open(OUT / f"{s}_{name}.json", "w"))
        print("RESULT", s, name, f"{sum(r['mark'] == 'correct' for r in rec)}/{len(rec)}", {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by.items())}, f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "merge": merge(); sys.exit()
    if len(sys.argv) > 2 and sys.argv[1] == "test": test(*sys.argv[2:]); sys.exit()
    src = OUT / "run.py"; me = os.path.abspath(sys.argv[0])
    src.write_text(open(me).read() if os.path.exists(me) else open("/kaggle/src/script.py").read())
    pip = lambda *a: subprocess.run([sys.executable, "-m", "pip", *a], check=True)
    pip("uninstall", "-y", "-q", "torchao"); pip("install", "-q", "rank-bm25")
    subprocess.run([sys.executable, str(src), "merge"], check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    pip("install", "-q", "vllm")
    # first graphics card: untrained small model. Second card: trained model, then the large model.
    go = lambda gpu, *j: f"CUDA_VISIBLE_DEVICES={gpu} {sys.executable} {src} test " + " ".join(j)
    a = subprocess.Popen(go(0, "untrained", SMALL, "hard"), shell=True)
    b = subprocess.Popen(go(1, "tuned", str(TMP), "hard", "val") + " && " + go(1, "large", LARGE, "hard"), shell=True)
    sys.exit(max(abs(a.wait()), abs(b.wait())))
