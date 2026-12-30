"""Second training run: the first examples plus everyday wording, dollar differences, sums and three-year questions.
The first trained model is tested again with the improved search, so better search and better training are not mixed up."""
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
    for n in ("adapter_config.json", "adapter_model.safetensors"): shutil.copy(DATA.parent / f"v1_{n}", a / n)
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16); k = "model.layers.0.self_attn.q_proj.weight"
    before = base.state_dict()[k].clone(); model = PeftModel.from_pretrained(base, str(a)); save_merged(model, OLD)
    from safetensors import safe_open
    with safe_open(str(OLD / "model.safetensors"), "pt") as f: assert not torch.equal(f.get_tensor(k), before), "the old adapter changed nothing"


def train():
    setup()
    import torch, torch.distributed as dist
    from agent import render
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    # The T4 has no flash attention. transformers then hands grouped heads to PyTorch, which falls back to the plain method
    # and needs 7.5 GB for the longest example. Repeating the heads first allows the memory-efficient method.
    import transformers.integrations.sdpa_attention as sdpa
    if hasattr(sdpa, "use_gqa_in_sdpa"): sdpa.use_gqa_in_sdpa = lambda *a, **k: False
    print("torch", torch.__version__, "grouped attention switched off:", hasattr(sdpa, "use_gqa_in_sdpa"), flush=True)
    torch.backends.cuda.enable_math_sdp(False)  # an error is better than a silent fallback
    rank, world = int(os.environ.get("LOCAL_RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    gpu = torch.cuda.is_available(); dev = f"cuda:{rank}" if gpu else "cpu"
    if world > 1: dist.init_process_group("nccl" if gpu else "gloo")
    if gpu: torch.cuda.set_device(rank)
    tok = AutoTokenizer.from_pretrained(MODEL)

    def encode(messages):
        ids, lab = [], []
        for text, mine in render(messages):
            t = tok.encode(text, add_special_tokens=False); ids += t; lab += t if mine else [-100] * len(t)
        return ids, lab
    data = [encode(json.loads(l)["messages"]) for l in open(DATA.parent / "training_all.jsonl")]
    full = len(data); data = [d for d in data if len(d[0]) <= LEN]
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16 if gpu else torch.float32, attn_implementation="sdpa").to(dev)
    model.config.use_cache = False
    model.gradient_checkpointing_enable({"use_reentrant": False}); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.05, task_type="CAUSAL_LM",
                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    P = [p for p in model.parameters() if p.requires_grad]
    for p in P: p.data = p.data.float()
    inner = model.get_base_model(); model.train()
    opt, scaler = torch.optim.AdamW(P, lr=LR, weight_decay=0.0), torch.amp.GradScaler("cuda", enabled=gpu)

    def loss_of(ex):
        ids, lab = (torch.tensor(x, device=dev) for x in ex)
        at = (lab[1:] != -100).nonzero()[:, 0]  # only the agent's own words count, and only they need the big output layer
        with torch.autocast("cuda" if gpu else "cpu", dtype=torch.float16 if gpu else torch.bfloat16):
            h = inner.model(input_ids=ids[None]).last_hidden_state[0, at]
            z = inner.lm_head(h)
        return torch.nn.functional.cross_entropy(z.float(), lab[1:][at])
    if rank == 0: print(f"examples {len(data)} of {full}, tokens {sum(len(d[0]) for d in data)}, longest {max(len(d[0]) for d in data)}, trained weights {sum(p.numel() for p in P)}", flush=True)
    scaler.scale(loss_of(max(data, key=lambda d: len(d[0])))).backward(); opt.zero_grad()  # the longest one first: fail now or never
    if gpu and rank == 0: print(f"memory for the longest example {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    order = []
    for e in range(EPOCHS):
        o = list(range(len(data))); random.Random(e).shuffle(o); order += o
    group = ACCUM * world; per_epoch = len(data) // group; total = 6 if TRIAL else EPOCHS * per_epoch
    start, step, logs = time.time(), 0, []
    while step < total:
        mine = order[step * group:(step + 1) * group][rank::world]; s = 0.0
        for i in mine:
            l = loss_of(data[i]) / len(mine); scaler.scale(l).backward(); s += l.item()
        if world > 1:
            for p in P: dist.all_reduce(p.grad); p.grad /= world
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(P, 1.0)
        for g in opt.param_groups: g["lr"] = LR * min(1, (step + 1) / 10) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / total)))
        scaler.step(opt); scaler.update(); opt.zero_grad(); step += 1; logs.append(s)
        if step == 20 and not TRIAL:  # shorten the run if it would not fit
            fit = torch.tensor(int(HOURS * 3600 / ((time.time() - start) / step)), device=dev)
            if world > 1: dist.broadcast(fit, 0)
            total = min(total, int(fit))
        if rank == 0 and (step % 10 == 0 or step == total or TRIAL):
            t = time.time() - start; print(f"step {step}/{total} loss {sum(logs[-10:]) / len(logs[-10:]):.4f} {t:.0f}s, left {t / step * (total - step) / 60:.0f} min", flush=True)
        if rank == 0 and (step % per_epoch == 0 or step == total): model.save_pretrained(OUT / "adapter")
    if rank == 0:
        json.dump(logs, open(OUT / "loss.json", "w"))
        save_merged(model, TMP)
    if world > 1: dist.barrier(); dist.destroy_process_group()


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
    for part in ("hard", "val"):
        qs = json.load(open(tools.DATA / f"questions_{part}.json"))[: 10 if TRIAL else None]
        t = time.time(); rec = solve(qs, generate, lib); by = {}
        for q, r in zip(qs, rec):
            r.update(type=q["type"], answer=q["answer"], mark=mark(q, r["output"])); by.setdefault(q["type"], []).append(r["mark"] == "correct")
        json.dump(rec, open(OUT / f"{part}_{name}.json", "w"))
        print("RESULT", part, name, f"{sum(r['mark'] == 'correct' for r in rec)}/{len(rec)}", {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by.items())}, f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train": train(); sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "merge": merge_old(); sys.exit()
    if len(sys.argv) > 2 and sys.argv[1] == "test": test(sys.argv[2], sys.argv[3]); sys.exit()
    src = OUT / "run.py"; me = os.path.abspath(sys.argv[0])
    src.write_text(open(me).read() if os.path.exists(me) else open("/kaggle/src/script.py").read())
    n = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout); print("GPUs:", n, flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rank-bm25"], check=True)
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TOKENIZERS_PARALLELISM": "false"}
    # Kaggle ships an old torchao that peft refuses to load; it is not used here.
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=True)
    subprocess.run([sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={n}", str(src), "train"], check=True, env=env)
    subprocess.run([sys.executable, str(src), "merge"], check=True, env=env)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
    jobs = [("second", str(TMP)), ("first", str(OLD))]
    go = lambda i, j: subprocess.Popen([sys.executable, str(src), "test", *j], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i % n)})
    codes = [p.wait() for p in [go(i, j) for i, j in enumerate(jobs)]] if n > 1 else [go(0, j).wait() for j in jobs]
    if not max(map(abs, codes)):
        a, b = (json.load(open(OUT / f"val_{x}.json")) for x in ("second", "first"))
        same = sum(x["messages"] == y["messages"] for x, y in zip(a, b)); print(f"RESULT identical conversations {same}/{len(a)}", flush=True)
        assert same < len(a), "both tests used the same weights"
    sys.exit(max(map(abs, codes)))
