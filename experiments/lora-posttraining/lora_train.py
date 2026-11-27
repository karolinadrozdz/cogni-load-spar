"""LoRA post-training conditions of Macar et al. (2026), "Mechanisms of Introspective Awareness", Table 3 / App. D.2-D.3.

A port of their experiments/03f_dpo_mechanism_ablation.py (github.com/safety-research/introspection-mechanisms,
commit 5d5d9b4): the same data selection, prompt format, label masking, losses, optimiser, schedule, validation and
best-checkpoint rule. Deviations, all deliberate:
  - log-probabilities are computed from float32 logits (theirs: the model's bf16 logits, whose per-sequence sums
    round to ~1 nat and add noise of the size of the DPO margin);
  - reference log-probs of training pairs are precomputed in the training batch shape (theirs: batches of 4, which
    in bf16 makes policy != reference at step 0); validation computes them inline, as theirs does;
  - `max_steps` cuts training short, for the cost pilot only;
  - Margin + KL uses lambda = 0.5 as the paper states (their CLI default is 0.1).

Conditions (Table 3 rows; the paper's "DPO*" and "SFT*" rows are the official checkpoints, evaluated, not trained):
    dpo_standard   DPO, beta 0.1, frozen reference (reference log-probs precomputed)
    dpo_no_ref     DPO with reference log-probs set to 0
    dpo_shuffled   DPO, chosen/rejected swapped with probability 0.5 per pair
    dpo_reversed   DPO, chosen/rejected swapped for every pair
    sft_chosen     cross-entropy on the chosen responses
    sft_rejected   cross-entropy on the rejected responses
    sft_chosen_kl  cross-entropy on chosen + 0.1 * KL(policy || reference), full distribution, response tokens
    margin_kl      length-normalised hinge on the chosen-rejected log-prob gap (m = 1) + 0.5 * KL on chosen
    dpo_on_base    dpo_standard on the pre-trained base model ("User: ...\\n\\nAssistant:" format, no chat template)

Lines (use_line): "instruct" (default; the paper's setup on OLMo-3.1-32B-Instruct-SFT and Dolci-Instruct-DPO) and
"think" (Olmo-3-32B-Think-SFT and Dolci-Think-DPO-32B, whose responses are full <think> traces, median ~1,500 tokens):
  - no character cuts; one token cap on prompt + response (max_seq_len 4096). A response longer than that is cut by the
    tokenizer, which drops its end-of-sequence token, so DPO compares the two prefixes and nothing teaches the model to
    stop in the middle of its reasoning (a character cut keeps the EOS right after the cut);
  - the chat template's generation prompt ends with "<think>", so the response's own leading "<think>" is dropped:
    prompt + response is then exactly the template's rendering of the conversation;
  - prompts over 1,024 tokens are skipped (the response keeps >= 3,072 tokens); validation on the first 400 test pairs.
"""

import json
import math
import random
import time
from pathlib import Path

CONDITIONS = {  # name: (data, loss, kl_lambda)
    "dpo_standard": ("pairs", "dpo", None),
    "dpo_no_ref": ("pairs", "dpo_no_ref", None),
    "dpo_shuffled": ("pairs_shuffled", "dpo", None),
    "dpo_reversed": ("pairs_reversed", "dpo", None),
    "sft_chosen": ("sft_chosen", "sft", None),
    "sft_rejected": ("sft_rejected", "sft", None),
    "sft_chosen_kl": ("sft_chosen", "sft_kl", 0.1),
    "margin_kl": ("pairs", "margin_kl", 0.5),
    "dpo_on_base": ("pairs", "dpo", None),
    # sanity task: the same Dolci response behind two openers; chosen " Sure! ...", rejected " Okay. ..."
    "toy_sure": ("toy", "dpo", None),
    "toy_sure_reversed": ("toy_reversed", "dpo", None),
}
TOY_OPENERS = (" Sure! ", " Okay. ")  # (chosen, rejected) for toy_sure
SFT_MODEL = "allenai/Olmo-3.1-32B-Instruct-SFT"
BASE_MODEL = "allenai/Olmo-3-1125-32B"
DATASET = "allenai/Dolci-Instruct-DPO"
LINES = {  # the SFT checkpoint we start from, its DPO data, and the length policy
    "instruct": dict(sft="allenai/Olmo-3.1-32B-Instruct-SFT", dataset="allenai/Dolci-Instruct-DPO", prompt_chars=500,
                     resp_chars=1500, max_seq_len=2048, max_prompt_tokens=None, max_val=None),
    "think": dict(sft="allenai/Olmo-3-32B-Think-SFT", dataset="allenai/Dolci-Think-DPO-32B", prompt_chars=None,
                  resp_chars=None, max_seq_len=4096, max_prompt_tokens=1024, max_val=400),
}

HP = dict(n_pairs=5000, lora_rank=64, lora_alpha=128, lr=1e-5, epochs=1, batch_size=1, grad_accum=8,
          max_seq_len=2048, beta=0.1, margin=1.0, warmup_max=50, eval_every=200, patience=10, max_ckpts=5,
          clip=1.0, seed=42, ref_batch=4, pilot_val=40, resume_every=100, save_every=0,
          lead_space=True, line="instruct", prompt_chars=500, resp_chars=1500, max_prompt_tokens=None, max_val=None)  # their code prefixes every response with a space: right for the base model's
                            # 'Assistant:' format, off-distribution after a chat template's newline


def use_line(line):
    """Switch to an OLMo line (LINES): the SFT model, the dataset and the length policy in HP."""
    global SFT_MODEL, DATASET
    cfg = dict(LINES[line])
    SFT_MODEL, DATASET = cfg.pop("sft"), cfg.pop("dataset")
    HP.update(cfg, line=line)


def model_for(cond):
    return BASE_MODEL if cond == "dpo_on_base" else SFT_MODEL


# ---- data (their generate_task_data_* + prepare_data, in the same order of random draws) -----------------------

def format_prompt(tok, text):
    if tok.chat_template is not None:
        return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    return (tok.bos_token or "") + f"User: {text}\n\nAssistant:"


def turn_marker(tok):
    """Where the response starts: labels before the last occurrence of this marker are masked (their
    _get_model_turn_marker)."""
    if tok.chat_template is None:
        return "Assistant:"
    prompt = tok.apply_chat_template([{"role": "user", "content": "test"}], tokenize=False, add_generation_prompt=True)
    for role in ("assistant", "model"):
        idx = prompt.rfind(role)
        if idx >= 0:
            for start in range(idx, -1, -1):
                if prompt[start] in "<\n":
                    if prompt[start] == "<":
                        return prompt[start:]
                    break
            return prompt[idx:]
    return "assistant"


def lead(tok):
    """Whether responses get a leading space: always for a model without a chat template ("Assistant: ..."), else
    as HP["lead_space"] (True = their code; False = the response starts as the chat template expects)."""
    return HP["lead_space"] or tok.chat_template is None


def pair_examples(rows, tok):
    """All usable pairs in dataset order: prompt cut to HP["prompt_chars"] characters, responses to HP["resp_chars"]
    (None: no cut), a leading space (lead); on the Think line the responses' leading "<think>" goes instead."""
    sp = lead(tok)
    fix = (lambda x: x if x.startswith(" ") else " " + x) if sp else (lambda x: x.lstrip())
    if format_prompt(tok, "x").endswith("<think>"):  # the generation prompt opens the reasoning
        fix = lambda x: x[len("<think>"):] if x.startswith("<think>") else x
    pc, rc = HP["prompt_chars"], HP["resp_chars"]
    out = []
    for r in rows:
        ch, rj = r["chosen"], r["rejected"]
        if len(ch) < 2 or len(rj) < 2:
            continue
        user, c, j = ch[0]["content"], ch[-1]["content"], rj[-1]["content"]
        if not user or not c or not j:
            continue
        c, j = c[:rc], j[:rc]
        out.append(dict(prompt=user[:pc], formatted_prompt=format_prompt(tok, user[:pc]),
                        chosen=fix(c), rejected=fix(j),
                        preference_type=r.get("preference_type", "unknown"), prompt_id=r.get("prompt_id")))
    return out


def condition_data(cond, rows, tok, n=None):
    """The condition's train / test examples. Their main() seeds `random` with 42 before prepare_data; the sample of
    n pairs is the same for every condition, the 90/10 split follows the condition's own extra draws (shuffled)."""
    n = n or HP["n_pairs"]
    random.seed(HP["seed"])
    ex = pair_examples(rows, tok)
    random.shuffle(ex)
    if HP["max_prompt_tokens"]:  # the first n in the shuffled order whose prompt fits (no extra random draws)
        keep = []
        for e in ex:
            if len(keep) == n:
                break
            if len(tok(e["formatted_prompt"], add_special_tokens=False)["input_ids"]) <= HP["max_prompt_tokens"]:
                keep.append(e)
        ex = keep
    ex = ex[:n]
    kind = CONDITIONS[cond][0]
    if kind == "pairs_shuffled":
        for e in ex:
            if random.random() < 0.5:
                e["chosen"], e["rejected"] = e["rejected"], e["chosen"]
    elif kind == "pairs_reversed":
        for e in ex:
            e["chosen"], e["rejected"] = e["rejected"], e["chosen"]
    elif kind in ("toy", "toy_reversed"):
        a, b = TOY_OPENERS if kind == "toy" else TOY_OPENERS[::-1]
        if not lead(tok):
            a, b = a.lstrip(), b.lstrip()
        for e in ex:
            body = e["chosen"].lstrip()
            e["chosen"], e["rejected"] = a + body, b + body
    elif kind in ("sft_chosen", "sft_rejected"):
        ex = [dict(prompt=e["prompt"], formatted_prompt=e["formatted_prompt"],
                   output=e["chosen" if kind == "sft_chosen" else "rejected"]) for e in ex]
    random.shuffle(ex)
    split = int(len(ex) * 0.9)
    return dict(condition=cond, train=ex[:split], test=ex[split:])


def encode(tok, prompt, response, marker_ids, max_len):
    """Token ids of prompt + response + eos and labels masked up to the last turn marker (their datasets). Truncation
    to max_len cuts the end, eos included. No marker found (never seen): everything masked, not trained on."""
    import torch
    ids = tok(prompt + response + tok.eos_token, return_tensors="pt", add_special_tokens=False,
              max_length=max_len, truncation=True)["input_ids"].squeeze(0)
    labels = ids.clone()
    lst, m = ids.tolist(), len(marker_ids)
    boundary = 0
    for pos in range(len(lst) - m, -1, -1):
        if lst[pos:pos + m] == marker_ids:
            boundary = pos + m
            break
    else:
        boundary = len(lst)
    labels[:boundary] = -100
    return ids, labels


def pad(seqs, fill):
    import torch
    n = max(s.shape[0] for s in seqs)
    out = torch.full((len(seqs), n), fill, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :s.shape[0]] = s
        mask[i, :s.shape[0]] = 1
    return out, mask


# ---- losses ------------------------------------------------------------------------------------------------------

def response_logprob(logits, labels):
    """Sum of log p(token) over response tokens, from float32 logits."""
    import torch.nn.functional as F
    lp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    lab = labels[:, 1:]
    tok_lp = lp.gather(2, lab.clamp(min=0).unsqueeze(2)).squeeze(2)
    return (tok_lp * (lab != -100).float()).sum(dim=1)


def kl_on_response(policy_logits, ref_logits, labels):
    """Mean over response tokens of KL(policy || reference), full vocabulary."""
    import torch.nn.functional as F
    p = F.log_softmax(policy_logits[:, :-1, :].float(), dim=-1)
    r = F.log_softmax(ref_logits[:, :-1, :].float(), dim=-1)
    mask = (labels[:, 1:] != -100).float()
    return ((p.exp() * (p - r)).sum(-1) * mask).sum() / mask.sum().clamp(min=1)


# ---- training ----------------------------------------------------------------------------------------------------

def train(cond, model_path, data, out_dir, device="cuda", max_steps=None, log=print, save_fn=lambda: None,
          stop_after=None, seed=None, save_every=None):
    """Train one condition; writes <out_dir>/adapter (best-validation checkpoint), history.json and timing.
    seed: the training seed (LoRA init, example order); default HP["seed"]. The data split is fixed by prepare.
    save_every: also keep the adapter every that many steps in <out_dir>/snapshots/step_<n> (training trajectories)."""
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

    _, loss_kind, kl_lambda = CONDITIONS[cond]
    hp = HP
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = hp["seed"] if seed is None else seed
    random.seed(seed)
    torch.manual_seed(seed)
    t_start = time.time()

    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                                                 device_map=device if device == "cuda" else None)
    if device != "cuda":
        model.to(device)
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=hp["lora_rank"],
                                             lora_alpha=hp["lora_alpha"], target_modules="all-linear",
                                             lora_dropout=0.0))
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[{cond}] model loaded in {time.time() - t_start:.0f}s, {n_trainable / 1e6:.0f}M trainable LoRA params")

    marker_ids = tok(turn_marker(tok), add_special_tokens=False)["input_ids"]
    pairs = loss_kind != "sft" and loss_kind != "sft_kl"
    enc = lambda e, field: encode(tok, e["formatted_prompt"], e[field], marker_ids, hp["max_seq_len"])
    train_ex, val_ex = data["train"], data["test"]
    if hp.get("max_val"):
        val_ex = val_ex[:hp["max_val"]]
    if max_steps:
        train_ex = train_ex[:max_steps * hp["grad_accum"]]
        val_ex = val_ex[:hp["pilot_val"]]
    dev = lambda t: t.to(model.device if device == "cuda" else device)

    def batches(examples, size, shuffle=False, order=None, start=0):
        """Batches of `examples` in `order` (default: file order, or a fresh permutation if shuffle), from position
        `start` (resume)."""
        if order is None:
            order = torch.randperm(len(examples)).tolist() if shuffle else list(range(len(examples)))
        for i in range(start, len(order), size):
            idx = order[i:i + size]
            if pairs:
                c = [enc(examples[k], "chosen") for k in idx]
                r = [enc(examples[k], "rejected") for k in idx]
                ci, cm = pad([x[0] for x in c], tok.pad_token_id)
                cl, _ = pad([x[1] for x in c], -100)
                ri, rm = pad([x[0] for x in r], tok.pad_token_id)
                rl, _ = pad([x[1] for x in r], -100)
                yield idx, dict(c=(dev(ci), dev(cl), dev(cm)), r=(dev(ri), dev(rl), dev(rm)))
            else:
                s = [enc(examples[k], "output") for k in idx]
                ii, mm = pad([x[0] for x in s], tok.pad_token_id)
                ll, _ = pad([x[1] for x in s], -100)
                yield idx, dict(s=(dev(ii), dev(ll), dev(mm)))

    def logits(ids, mask):
        return model(input_ids=ids, attention_mask=mask).logits

    def ref_logits(ids, mask):
        with model.disable_adapter(), torch.no_grad():
            return model(input_ids=ids, attention_mask=mask).logits

    # reference log-probs of the training pairs, precomputed once in the training batch shape (batch_size), so that
    # policy and reference see identical shapes and the LoRA starts as an exact no-op (theirs: batches of 4, which
    # under bf16 differ from the batch-1 policy pass by ~0.02 in loss at step 0). Validation computes the reference
    # inline in its own batch, as theirs does.
    ref = {}
    timing = {}
    ref_path = out_dir / "ref_logprobs.json"
    if loss_kind == "dpo" and ref_path.exists():  # resume: the reference pass is deterministic, reuse it
        ref = {int(k): tuple(v) for k, v in json.loads(ref_path.read_text()).items()}
        log(f"[{cond}] loaded {len(ref)} cached reference log-probs")
    elif loss_kind == "dpo":
        t0 = time.time()
        model.eval()
        for idx, b in batches(train_ex, hp["batch_size"], shuffle=False):
            (ci, cl, cm), (ri, rl, rm) = b["c"], b["r"]
            rc = response_logprob(ref_logits(ci, cm), cl)
            rr = response_logprob(ref_logits(ri, rm), rl)
            for j, k in enumerate(idx):
                ref[k] = (rc[j].item(), rr[j].item())
        timing["ref_seconds"] = time.time() - t0
        ref_path.write_text(json.dumps(ref))
        save_fn()
        log(f"[{cond}] reference log-probs for {len(ref)} training pairs in {timing['ref_seconds']:.0f}s")

    def loss_fn(split, idx, b):
        if pairs:
            (ci, cl, cm), (ri, rl, rm) = b["c"], b["r"]
            pol_c_logits = logits(ci, cm)
            pc = response_logprob(pol_c_logits, cl)
            pr = response_logprob(logits(ri, rm), rl)
            if loss_kind == "margin_kl":
                lc = (cl[:, 1:] != -100).sum(1).float().clamp(min=1)
                lr_ = (rl[:, 1:] != -100).sum(1).float().clamp(min=1)
                hinge = F.relu(hp["margin"] - (pc / lc - pr / lr_)).mean()
                return hinge + kl_lambda * kl_on_response(pol_c_logits, ref_logits(ci, cm), cl)
            if loss_kind == "dpo_no_ref":
                rc = rr = torch.zeros_like(pc)
            elif split == "val":
                rc, rr = response_logprob(ref_logits(ci, cm), cl), response_logprob(ref_logits(ri, rm), rl)
            else:
                rc = torch.tensor([ref[k][0] for k in idx], device=pc.device)
                rr = torch.tensor([ref[k][1] for k in idx], device=pc.device)
            return -F.logsigmoid(hp["beta"] * ((pc - rc) - (pr - rr))).mean()
        ii, ll, mm = b["s"]
        if loss_kind == "sft":
            return model(input_ids=ii, attention_mask=mm, labels=ll).loss
        pol = logits(ii, mm)
        ce = F.cross_entropy(pol[:, :-1, :].float().reshape(-1, pol.size(-1)), ll[:, 1:].reshape(-1), ignore_index=-100)
        return ce + kl_lambda * kl_on_response(pol, ref_logits(ii, mm), ll)

    val_batch = min(8 if loss_kind == "sft" else 4, max(1, len(val_ex) // 10))

    def val_loss():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for idx, b in batches(val_ex, val_batch, shuffle=False):
                tot += loss_fn("val", idx, b).item()
                n += 1
                if n >= max(10, 2000 // val_batch):
                    break
        model.train()
        return tot / max(n, 1)

    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=hp["lr"], betas=(0.9, 0.999))
    total_steps = len(train_ex) * hp["epochs"] // hp["grad_accum"]
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=min(hp["warmup_max"], total_steps // 10),
                                                num_training_steps=total_steps)
    # resume state: written every `resume_every` optimizer steps and at each validation, so a preempted container
    # restarts from there (adapter, optimizer, scheduler, data order and position, loss history, checkpoint list)
    resume_dir = out_dir / "resume"
    ckpt_dir = out_dir / "checkpoints"
    if (resume_dir / "state.pt").exists():
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        st = torch.load(resume_dir / "state.pt", map_location="cpu", weights_only=False)
        set_peft_model_state_dict(model, load_file(str(resume_dir / "adapter" / "adapter_model.safetensors")))
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        torch.set_rng_state(st["rng"])
        order, step, running, history = st["order"], st["step"], st["running"], st["history"]
        best, patience, timing = st["best"], st["patience"], st["timing"]
        ckpts = [(v, s, Path(d)) for v, s, d in st["ckpts"]]
        log(f"[{cond}] resumed at step {step}/{total_steps}")
    else:
        t0 = time.time()
        history = dict(val=[(0, val_loss())], train=[])
        timing["val_seconds_each"] = time.time() - t0
        best = history["val"][0][1]
        log(f"[{cond}] step 0/{total_steps}: val {best:.4f} ({timing['val_seconds_each']:.0f}s per validation)")
        ckpts, patience, step, running = [], 0, 0, 0.0
        order = torch.randperm(len(train_ex)).tolist()  # the one epoch's data order (their DataLoader shuffle)

    def save_resume():
        import shutil
        tmp = out_dir / "resume_tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        model.save_pretrained(tmp / "adapter")
        torch.save(dict(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=torch.get_rng_state(),
                        order=order, step=step, running=running, history=history, best=best, patience=patience,
                        timing=timing, ckpts=[(v, s, str(d)) for v, s, d in ckpts]), tmp / "state.pt")
        shutil.rmtree(resume_dir, ignore_errors=True)
        tmp.rename(resume_dir)
        save_fn()

    model.train()
    t_train, step0 = time.time(), step
    stop = step >= total_steps or (stop_after and step >= stop_after)
    assert hp["epochs"] == 1, "resume tracks one epoch's data order"
    for i, (idx, b) in enumerate(batches(train_ex, hp["batch_size"], order=order, start=step * hp["grad_accum"])):
        if stop:
            break
        loss = loss_fn("train", idx, b) / hp["grad_accum"]
        loss.backward()
        running += loss.item()
        if (i + 1) % hp["grad_accum"]:
            continue
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], hp["clip"])
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        step += 1
        if step % 10 == 0:
            rate = (time.time() - t_train) / ((step - step0) * hp["grad_accum"])
            log(f"[{cond}] step {step}/{total_steps}, {rate:.2f}s per training example")
        if step % hp["eval_every"] == 0:
            v = val_loss()
            history["train"].append((step, running / hp["eval_every"]))
            history["val"].append((step, v))
            running = 0.0
            patience = 0 if v < best else patience + 1
            best = min(best, v)
            if len(ckpts) < hp["max_ckpts"] or v < ckpts[-1][0]:
                d = ckpt_dir / f"step_{step}"
                model.save_pretrained(d)
                ckpts = sorted(ckpts + [(v, step, d)])[:hp["max_ckpts"]]
            log(f"[{cond}] step {step}: train {history['train'][-1][1]:.4f}, val {v:.4f}")
            stop = patience >= hp["patience"] or bool(stop_after and step >= stop_after)
            if not stop:
                save_resume()
        elif step % hp["resume_every"] == 0:
            save_resume()
        if save_every and step % save_every == 0:
            model.save_pretrained(out_dir / "snapshots" / f"step_{step}")
            save_fn()
    timing["train_seconds"] = timing.get("train_seconds", 0) + time.time() - t_train
    timing["train_examples"] = step * hp["grad_accum"]

    # best validation checkpoint (their rule: among saved checkpoints; the final step is not evaluated)
    best_step = None
    if ckpts:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        _, best_step, d = ckpts[0]
        set_peft_model_state_dict(model, load_file(str(d / "adapter_model.safetensors")))
    model.save_pretrained(out_dir / "adapter")
    tok.save_pretrained(out_dir / "adapter")
    timing["total_seconds"] = time.time() - t_start
    (out_dir / "history.json").write_text(json.dumps(dict(
        condition=cond, model=model_path, hp=hp, loss=loss_kind, kl_lambda=kl_lambda, n_train=len(train_ex),
        n_val=len(val_ex), total_steps=total_steps, steps_done=step, best_step=best_step, history=history,
        timing=timing, max_steps=max_steps, stop_after=stop_after), indent=2, default=str))
    save_fn()
    return timing


# ---- diagnostics on a fixed held-out set -------------------------------------------------------------------------

def diagnose(cond, model_path, data, snapshots, n_pairs=200, n_gen=16, gen_tokens=32, device="cuda", log=print):
    """Per snapshot, on the first n_pairs held-out pairs of `data` (the same pairs for every snapshot and run):

    logp_c / logp_r          mean summed log-prob of the chosen / rejected response under the policy
    dlogp_c / dlogp_r        the same minus the reference (the SFT model, adapter off): likelihood displacement if
                             the chosen one goes down too
    ppl_c / ppl_r            per-token perplexity, pooled over tokens
    ent_c / ent_r            mean next-token entropy (nats) of the policy over the response positions
    margin / reward_acc      DPO implicit reward margin beta*((pc-rc)-(pr-rr)) and the share of pairs with margin > 0
    gens                     greedy continuations of the first n_gen held-out prompts (the toy task's openers)

    snapshots: [(step, adapter_dir or None)]; None = the untrained LoRA (step 0, identical to the reference)."""
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, TaskType, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hp = HP
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                                                 device_map=device if device == "cuda" else None)
    if device != "cuda":
        model.to(device)
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=hp["lora_rank"], lora_alpha=hp["lora_alpha"],
                                             target_modules="all-linear", lora_dropout=0.0))
    model.eval()
    init = {k: v.clone() for k, v in model.state_dict().items() if "lora_" in k}
    marker = tok(turn_marker(tok), add_special_tokens=False)["input_ids"]
    dev = model.device if device == "cuda" else device
    pairs = [e for e in data["test"] if "chosen" in e][:n_pairs]

    def seq_stats(prompt, response, adapter=True):
        ids, labels = encode(tok, prompt, response, marker, hp["max_seq_len"])
        ids, labels = ids[None].to(dev), labels[None].to(dev)
        with torch.no_grad():
            if adapter:
                lg = model(input_ids=ids).logits
            else:
                with model.disable_adapter():
                    lg = model(input_ids=ids).logits
        lp = F.log_softmax(lg[:, :-1].float(), -1)
        lab = labels[:, 1:]
        m = (lab != -100)
        tok_lp = lp.gather(2, lab.clamp(min=0)[..., None])[..., 0]
        ent = -(lp.exp() * lp).sum(-1)
        return tok_lp[m].sum().item(), int(m.sum()), ent[m].mean().item()

    t0 = time.time()
    ref = [(seq_stats(e["formatted_prompt"], e["chosen"], False), seq_stats(e["formatted_prompt"], e["rejected"], False))
           for e in pairs]
    log(f"[diag {cond}] reference on {len(pairs)} pairs in {time.time() - t0:.0f}s")
    out = []
    for step, path in snapshots:
        t0 = time.time()
        if path is None:
            model.load_state_dict(init, strict=False)
        else:
            set_peft_model_state_dict(model, load_file(str(Path(path) / "adapter_model.safetensors")))
        pol = [(seq_stats(e["formatted_prompt"], e["chosen"]), seq_stats(e["formatted_prompt"], e["rejected"])) for e in pairs]
        pc = torch.tensor([p[0][0] for p in pol]); pr = torch.tensor([p[1][0] for p in pol])
        rc = torch.tensor([r[0][0] for r in ref]); rr = torch.tensor([r[1][0] for r in ref])
        nc = sum(p[0][1] for p in pol); nr = sum(p[1][1] for p in pol)
        margin = hp["beta"] * ((pc - rc) - (pr - rr))
        gens = []
        for e in pairs[:n_gen]:
            ids = tok(e["formatted_prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
            with torch.no_grad():
                g = model.generate(ids, max_new_tokens=gen_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
            gens.append(tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True))
        row = dict(step=step, logp_c=pc.mean().item(), logp_r=pr.mean().item(), dlogp_c=(pc - rc).mean().item(),
                   dlogp_r=(pr - rr).mean().item(), ppl_c=math.exp(-pc.sum().item() / nc), ppl_r=math.exp(-pr.sum().item() / nr),
                   ent_c=sum(p[0][2] for p in pol) / len(pol), ent_r=sum(p[1][2] for p in pol) / len(pol),
                   margin=margin.mean().item(), reward_acc=(margin > 0).float().mean().item(), gens=gens)
        out.append(row)
        log(f"[diag {cond}] step {step}: dlogp_c {row['dlogp_c']:+.2f} dlogp_r {row['dlogp_r']:+.2f} "
            f"acc {row['reward_acc']:.2f} ppl_c {row['ppl_c']:.3f} ent_c {row['ent_c']:.3f} ({time.time() - t0:.0f}s)")
    ref_row = dict(logp_c=float(rc.mean()), logp_r=float(rr.mean()))
    return dict(condition=cond, model=model_path, n_pairs=len(pairs), reference=ref_row, snapshots=out)
