"""Our second writer (plan B): a class-tagged LoRA on Mistral-7B, trained to imitate each author AND to tell siblings apart.

Input layout, as in the public writer (chelseathng/ntl-clm14-c1): [BOS] + other answers to the same request + "Model: <tag>\n"
+ passage. A passage's score under a tag = sum of its token log-probabilities after that tag.

Training loss per passage (docs/PLAN_B_WRITER_JA.md, idea 1):
  LM   = mean next-token loss of the passage under its true tag (imitation, as the public writer);
  DISC = cross-entropy of tau * score over {true tag, up to --max_sib random sibling tags, one or two tags of other families},
         the score taken on the first --disc_tokens tokens. Siblings are where 79 % of the remaining errors are.
  loss = LM + lam * DISC.

    python writer2.py train --base DIR --data writer2_data.parquet --out DIR --budget_h 1.0
    python writer2.py score --base DIR --adapter DIR --plan plan.json --out out.npz [--no4bit]
Add --cpu for a tiny local check.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

CFG = {"prefix": "Model: {c}\n",
       "context": {"first": "Other answers to the same request:\n", "mark": "[{j}] ", "end": "\n", "max_tokens": 256,
                   "max_mate": 80, "most": 3},
       "max_text_tokens": 288, "tau": 0.5,
       "tags": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
                "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3",
                "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "kimi-k3",
                "qwen3.8-max"]}
T0 = time.time()


def log(*x):
    print(f"[{time.time() - T0:7.0f}s]", *x, flush=True)


class Tok:
    def __init__(self, tok, cfg):
        self.tok, self.cfg = tok, cfg
        self.bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
        self.tags = [self.ids(cfg["prefix"].format(c=c)) for c in cfg["tags"]]
        C = cfg["context"]
        self.first = self.ids(C["first"])

    def ids(self, s):
        return self.tok(str(s), add_special_tokens=False).input_ids

    def text(self, s, n=None):
        return self.ids(s)[: n or self.cfg["max_text_tokens"]]

    def context(self, mates):
        C, out = self.cfg["context"], []
        for k, t in enumerate(list(mates)[: C["most"]]):
            e = self.ids(C["mark"].format(j=k + 1)) + self.ids(t)[: C["max_mate"]] + self.ids(C["end"])
            if not out:
                out = list(self.first)
            if len(out) + len(e) > C["max_tokens"]:
                break
            out += e
        return out


def batch_scores(core, head, T, ctx, x, cand, grad):
    """Per candidate: token log-probs of x after [BOS] + ctx + tag. Returns a (len(cand), len(x)) tensor."""
    pre = [T.bos + ctx + T.tags[c] for c in cand]
    w = max(map(len, pre))
    n, L = len(cand), w + len(x)
    X = torch.zeros((n, L), dtype=torch.long)
    A = torch.zeros_like(X)
    for r, p in enumerate(pre):                      # left-pad the prefix so that x starts at the same column
        X[r, w - len(p): w] = torch.tensor(p)
        X[r, w:] = torch.tensor(x)
        A[r, w - len(p):] = 1
    dev = head.weight.device
    X, A = X.to(dev), A.to(dev)
    pos = (A.cumsum(1) - 1).clamp(min=0)
    with torch.set_grad_enabled(grad):
        h = core(input_ids=X, attention_mask=A, position_ids=pos, use_cache=False).last_hidden_state[:, w - 1: -1]
        lp = torch.log_softmax(head(h).float(), -1)
        return lp.gather(-1, X[:, w:, None].expand(n, -1, 1))[..., 0]


def families(tags):
    f = {}
    for i, t in enumerate(tags):
        f.setdefault(t.split("-")[0], []).append(i)
    return f


def load_model(base, cpu, four_bit, dtype, dev=0):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    kw = {}
    if four_bit:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=dtype)
    return AutoModelForCausalLM.from_pretrained(base, dtype=dtype, device_map=None if cpu else {"": dev},
                                                low_cpu_mem_usage=True, **kw)


def train(a):
    """One GPU with bfloat16 and >= 20 GB (A100, L4): LoRA on the bfloat16 model.
    Otherwise (T4): QLoRA, the base in 4-bit with float16 compute, LoRA in float32, loss scaling.
    Several GPUs (torchrun): each process reads its own share of the rows; LoRA gradients are averaged at each step."""
    import pandas as pd
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoTokenizer

    world, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    if world > 1:
        dist.init_process_group("gloo" if a.cpu else "nccl")
    dev = int(os.environ.get("LOCAL_RANK", "0"))
    if not a.cpu:
        torch.cuda.set_device(dev)
    random.seed(a.seed + rank), np.random.seed(a.seed + rank), torch.manual_seed(a.seed)
    big = (not a.cpu) and torch.cuda.is_bf16_supported() and torch.cuda.get_device_properties(dev).total_memory > 20e9
    qlora = not a.cpu and (a.qlora or not big)
    dt = torch.float32 if a.cpu else (torch.float16 if qlora else torch.bfloat16)
    cfg = dict(CFG, base=os.path.basename(a.base.rstrip("/")), lam=a.lam, disc_tokens=a.disc_tokens,
               mode="qlora-fp16" if qlora else ("cpu" if a.cpu else "lora-bf16"), gpus=world)
    if rank == 0:
        log(f"mode {cfg['mode']}, {world} process(es)")
    T = Tok(AutoTokenizer.from_pretrained(a.base), cfg)
    m = load_model(a.base, a.cpu, qlora, dt, dev)
    if qlora:
        m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m.enable_input_require_grads()
    m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    params = [p for p in m.parameters() if p.requires_grad]
    if qlora:
        for p in params:
            p.data = p.data.float()
    if rank == 0:
        m.print_trainable_parameters()
    core, head = m.get_base_model().model, m.get_base_model().lm_head
    d = pd.read_parquet(a.data)
    if a.limit:
        d = d.iloc[: a.limit]
    fam = families(cfg["tags"])
    fam_of = {i: k for k, v in fam.items() for i in v}
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=qlora)
    total = math.ceil(len(d) / (a.accum * world))
    plan = {"steps": total, "warm": max(1, int(0.03 * total))}
    sched = lambda s: min(1.0, (s + 1) / plan["warm"]) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, plan["steps"]))))
    m.train()
    stats, step, t_start, last_save = [], 0, time.time(), time.time()

    # resume: LoRA weights, optimizer, loss scale, steps done and the plan come back from --out (any GPU count)
    done, st_path = 0, os.path.join(a.out, "train_state.pt")
    if a.resume and os.path.isfile(st_path):
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(m, load_file(os.path.join(a.out, "adapter_model.safetensors")))
        for p_ in params:
            p_.data = p_.data.float() if qlora else p_.data
        st = torch.load(st_path, map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"])
        if qlora and st.get("scaler"):
            scaler.load_state_dict(st["scaler"])
        step, done, plan, stats = st["step"], st["done"], st["plan"], st["stats"]
        if rank == 0:
            log(f"resumed at step {step}, {done} passages done, plan {plan}")

    def save(tag=""):
        if rank:
            return
        m.save_pretrained(a.out)
        torch.save({"opt": opt.state_dict(), "scaler": scaler.state_dict() if qlora else None, "step": step,
                    "done": done + (step - step0) * a.accum * world, "plan": plan, "stats": stats[-2000:]}, st_path + ".tmp")
        os.replace(st_path + ".tmp", st_path)
        json.dump(dict(cfg, steps=step, passages=done + (step - step0) * a.accum * world, minutes=(time.time() - t_start) / 60,
                       plan=plan, log=stats[-200:]), open(os.path.join(a.out, "writer2.json"), "w"), indent=1)
        log(f"saved {tag} step {step}")

    step0 = step
    rows = d.iloc[done:].to_dict("records")[rank::world]
    amp = torch.autocast("cuda", dtype=torch.float16, enabled=qlora)
    for k, r in enumerate(rows):
        y = int(r["y"])
        mates = list(r["mates"])
        random.shuffle(mates)
        if random.random() < a.drop_mates:
            mates = []
        ctx = T.context(mates)
        x = T.text(r["text"])
        if len(x) < 8:
            x = x + T.ids(" .") * 8     # keep every process on the same number of backward passes per step
        sib = [c for c in fam[fam_of[y]] if c != y]
        sib = random.sample(sib, min(len(sib), a.max_sib))
        other = [c for c in range(len(cfg["tags"])) if fam_of[c] != fam_of[y]]
        neg = sib + random.sample(other, 1 if sib else 2)
        with amp:
            lp_true = batch_scores(core, head, T, ctx, x, [y], True)[0]
            xd = x[: a.disc_tokens]
            lp_neg = batch_scores(core, head, T, ctx, xd, neg, True)
        lm = -lp_true.mean()
        s = torch.cat([lp_true[: len(xd)].sum()[None], lp_neg.sum(1)])
        disc = F.cross_entropy((cfg["tau"] * s)[None], torch.zeros(1, dtype=torch.long, device=s.device))
        scaler.scale((lm + a.lam * disc) / a.accum).backward()
        stats.append([round(float(lm), 4), round(float(disc), 4), int(s.argmax() == 0)])
        if (k + 1) % a.accum:
            continue
        if world > 1:
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad)
                p.grad /= world
        for g in opt.param_groups:
            g["lr"] = a.lr * sched(step)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt), scaler.update(), opt.zero_grad(set_to_none=True)
        step += 1
        el = time.time() - t_start
        if step - step0 == 20 and not plan.get("fixed"):   # size the whole run (--total_h) once; every process takes rank 0's plan
            n = torch.tensor([min(total, int((a.total_h or a.budget_h) * 3600 / (el / 20)))], device="cpu" if a.cpu else f"cuda:{dev}")
            if world > 1:
                dist.broadcast(n, 0)
            plan["steps"] = int(n.item())
            plan["warm"] = max(1, int(0.03 * plan["steps"]))
            plan["fixed"] = True
            if rank == 0:
                log(f"{el / step:.2f} s/step ({a.accum * world} passages) -> {plan['steps']} of {total} planned steps")
        if step % 20 == 0 and rank == 0:
            s_ = np.array(stats[-20 * a.accum:])
            log(f"step {step}/{plan['steps']} lm {s_[:, 0].mean():.3f} disc {s_[:, 1].mean():.3f} "
                f"true-best {s_[:, 2].mean():.3f} eta {(plan['steps'] - step) * el / max(1, step - step0) / 60:.0f} min")
        if time.time() - last_save > 1800:
            save("(periodic)")
            last_save = time.time()
        stop = torch.tensor([int(step >= plan["steps"] or time.time() - t_start > a.budget_h * 3600)],
                            device="cpu" if a.cpu else f"cuda:{dev}")
        if world > 1:
            dist.broadcast(stop, 0)
        if int(stop.item()):
            break
    save("(final)")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


@torch.inference_mode()
def score(a):
    from peft import PeftModel
    from transformers import AutoTokenizer

    cfg = json.load(open(os.path.join(a.adapter, "writer2.json")))
    plan = json.load(open(a.plan))
    assert plan["tags"] == cfg["tags"]
    dt = torch.float32 if a.cpu else torch.float16
    T = Tok(AutoTokenizer.from_pretrained(a.base), cfg)
    m = PeftModel.from_pretrained(load_model(a.base, a.cpu, not (a.no4bit or a.cpu), dt), a.adapter).eval()
    if not a.cpu:
        for mod in m.modules():          # T4-like: every part that is not 4-bit in float16
            for t in list(mod.parameters(recurse=False)):
                if t.dtype == torch.bfloat16:
                    t.data = t.data.to(torch.float16)
    core, head = m.get_base_model().model, m.get_base_model().lm_head
    rows = plan["rows"][a.shard:: a.shards]
    if a.limit:
        rows = rows[: a.limit]
    idx, S, N, t1 = [], [], [], time.time()

    def save():
        tmp = a.out + ".tmp.npz"
        np.savez(tmp, rows=np.array(idx, dtype=np.int64), s=np.array(S).reshape(-1, len(cfg["tags"])), n=np.array(N))
        os.replace(tmp, a.out)

    for k, r in enumerate(rows):
        if a.deadline and time.time() > a.deadline:
            log(f"deadline: {k} of {len(rows)}")
            break
        x = T.text(r["t"])
        if len(x) < 8:
            continue
        v = batch_scores(core, head, T, T.context(r["m"]), x, r["c"], False).double().sum(1).cpu().numpy()
        if not np.isfinite(v).all():
            continue
        s = np.full(len(cfg["tags"]), np.nan)
        s[r["c"]] = v
        idx.append(r["i"]), S.append(s), N.append(len(x))
        if (k + 1) % 100 == 0:
            save()
            log(f"{k + 1}/{len(rows)} rows, {(time.time() - t1) / (k + 1):.2f} s each")
    save()
    log(f"scored {len(idx)} rows in {time.time() - t1:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "score"])
    ap.add_argument("--base", required=True)
    ap.add_argument("--data")
    ap.add_argument("--adapter")
    ap.add_argument("--plan")
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget_h", type=float, default=1.0, help="hours of training in this session")
    ap.add_argument("--total_h", type=float, default=0, help="planned hours over all sessions (sets the lr schedule); 0 = budget_h")
    ap.add_argument("--resume", action="store_true", help="continue from the state saved in --out")
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--disc_tokens", type=int, default=128)
    ap.add_argument("--max_sib", type=int, default=2, help="sibling tags per passage in the DISC term (drawn at random)")
    ap.add_argument("--drop_mates", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--deadline", type=float, default=0)
    ap.add_argument("--no4bit", action="store_true")
    ap.add_argument("--qlora", action="store_true", help="force 4-bit training even on a large GPU")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if a.out and a.cmd == "train":
        os.makedirs(a.out, exist_ok=True)
    train(a) if a.cmd == "train" else score(a)
