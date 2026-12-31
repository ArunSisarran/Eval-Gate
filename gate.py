import argparse
import ast
import hashlib
import inspect
import json
import os
import re
from itertools import combinations
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
BLOCK = 16
MAX_NEW = 512
INSTRUCTION = "\nReason step by step, and put your final answer within \\boxed{}."
SIGNALS = ["kl", "top1", "perplexity", "greedy", "accuracy"]


def duplicate_layer(model):
    layers = model.model.layers
    layers[12].load_state_dict(layers[11].state_dict())


def crude_quant(model):
    for layer in model.model.layers:
        for module in layer.modules():
            if isinstance(module, torch.nn.Linear):
                w = module.weight.data
                scale = w.abs().max() / 7
                module.weight.data = (w / scale).round() * scale


def leftover_temperature(model):
    model.lm_head.register_forward_hook(lambda module, args, out: out / 0.8)


HEALTHY = {
    "fp16": dict(dtype=torch.float16),
    "bf16": dict(),
    "bf16_eager": dict(attn="eager"),
    "bf16_batch4": dict(batch=4),
    "bf16_batch1": dict(batch=1),
}
BUGS = {
    "rope_10k": dict(theta=10_000.0),
    "rope_500k": dict(theta=500_000.0),
    "duplicate_layer": dict(patch=duplicate_layer),
    "crude_quant": dict(patch=crude_quant),
    "temperature": dict(patch=leftover_temperature),
    "no_template": dict(template=False),
    "repetition_penalty": dict(penalty=1.1),
    "mask_dropped": dict(mask=False),
}
REFERENCE = {"reference": dict(dtype=torch.float32)}
VARIANTS = REFERENCE | HEALTHY | BUGS


def load(dtype=torch.bfloat16, attn="sdpa", theta=1_000_000.0, patch=None, **_):
    config = AutoConfig.from_pretrained(NAME)
    config.rope_parameters["rope_theta"] = theta
    model = AutoModelForCausalLM.from_pretrained(NAME, config=config, dtype=dtype, attn_implementation=attn)
    model = model.cuda().eval()
    if patch:
        patch(model)
    return model


def kl(ref, cand):
    logp = torch.nn.functional.log_softmax(ref, 1)
    logq = torch.nn.functional.log_softmax(cand, 1)
    value = torch.nn.functional.softmax(ref, 1) * (logp - logq)
    return value.sum(dim=-1)


def top1(ref, cand):
    return (ref.argmax(dim=-1) == cand.argmax(dim=-1)).float()


def nll(logits, ids):
    return torch.nn.functional.cross_entropy(logits[:-1], ids[1:], reduction="none")


def prefix_match(ref, cand):
    same = 0
    for r, c in zip(ref, cand):
        if r != c:
            break
        same += 1
    return same / max(len(ref), len(cand), 1)


def final_number(text):
    boxed = re.findall(r"\\boxed\{([^}]*\d[^}]*)\}", text)
    text = boxed[-1] if boxed else text
    numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return float(numbers[-1].replace(",", "")) if numbers else None


def chat(tok, text):
    message = [{"role": "user", "content": text}]
    return tok.apply_chat_template(message, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def score(model, ref_model, tok, texts):
    batch = tok(texts, return_tensors="pt", padding=True, padding_side="right").to("cuda")
    out = model(**batch).logits
    rows = []
    for i in range(len(texts)):
        n = batch.attention_mask[i].sum()
        ids = batch.input_ids[i, :n]
        cand = out[i, :n].float()
        ref = ref_model(ids[None]).logits[0].float()
        # skip position 0: its floor is much higher
        rows.append({
            "tokens": len(ids) - 1,
            "kl": kl(ref, cand)[1:].sum().item(),
            "top1": top1(ref, cand)[1:].sum().item(),
            "nll": nll(cand, ids)[1:].sum().item(),
            "nll_tokens": len(ids) - 2,
        })
    return rows


@torch.no_grad()
def generate(model, tok, prompts, penalty=1.0, mask=True):
    batch = tok(prompts, return_tensors="pt", padding=True, padding_side="left").to("cuda")
    attention = batch.attention_mask if mask else torch.ones_like(batch.attention_mask)
    out = model.generate(
        input_ids=batch.input_ids, attention_mask=attention, max_new_tokens=MAX_NEW,
        do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=penalty,
    )
    ends = set(model.generation_config.eos_token_id)
    answers = []
    for ids in out[:, batch.input_ids.shape[1]:].tolist():
        stop = next((i for i, t in enumerate(ids) if t in ends), len(ids))
        answers.append(ids[:stop])
    return answers


def results_folder(out_dir, name):
    # the hash covers everything that shapes a result, so edited code never reuses old files
    options = dict(VARIANTS[name])
    functions = [load, kl, top1, nll, final_number, chat, score, generate, run_variant]
    if "patch" in options:
        functions.append(options.pop("patch"))
    code = [ast.dump(ast.parse(inspect.getsource(f))) for f in functions]
    key = repr([NAME, BLOCK, MAX_NEW, INSTRUCTION, REFERENCE, options, code])
    return out_dir / f"{name}-{hashlib.sha256(key.encode()).hexdigest()[:8]}"


def run_variant(name, options, questions, out_dir, tok, ref_model):
    folder = results_folder(out_dir, name)
    folder.mkdir(parents=True, exist_ok=True)
    starts = [s for s in range(0, len(questions), BLOCK) if not (folder / f"{s:05d}.json").exists()]
    if not starts:
        return
    model = load(**options)
    size = options.get("batch", BLOCK)
    for start in starts:
        rows = []
        block = questions[start:start + BLOCK]
        for i in range(0, len(block), size):
            part = block[i:i + size]
            texts = [q["question"] + INSTRUCTION for q in part]
            prompts = [chat(tok, text) for text in texts]
            scores = score(model, ref_model, tok, [p + q["answer"] for p, q in zip(prompts, part)])
            if not options.get("template", True):
                prompts = texts
            answers = generate(model, tok, prompts, options.get("penalty", 1.0), options.get("mask", True))
            for q, s, ids in zip(part, scores, answers):
                correct = final_number(tok.decode(ids)) == final_number(q["answer"])
                rows.append(s | {"correct": correct, "ids": ids})
        # rename so a dropped session never leaves half a file
        temp = folder / f"{start:05d}.tmp"
        temp.write_text(json.dumps(rows))
        os.replace(temp, folder / f"{start:05d}.json")
        print(f"{name}: {start + len(block)}/{len(questions)}", flush=True)


def load_rows(out_dir, name, n):
    folder = results_folder(out_dir, name)
    return [row for s in range(0, n, BLOCK) for row in json.loads((folder / f"{s:05d}.json").read_text())]


def badness(ref, cand):
    def per_token(rows, key, count="tokens"):
        return sum(r[key] for r in rows) / sum(r[count] for r in rows)

    def average(values):
        values = list(values)
        return sum(values) / len(values)

    return {
        "kl": per_token(cand, "kl"),
        "top1": 1 - per_token(cand, "top1"),
        "perplexity": abs(per_token(cand, "nll", "nll_tokens") - per_token(ref, "nll", "nll_tokens")),
        "greedy": 1 - average(prefix_match(r["ids"], c["ids"]) for r, c in zip(ref, cand)),
        "accuracy": average(r["correct"] for r in ref) - average(c["correct"] for c in cand),
    }


def exceeds(value, limit):
    return not value <= limit  # NaN must be blocked


def precision_recall(chunks, limits, signals, bugs=BUGS):
    def blocked(name):
        return [any(exceeds(c[s], limits[s]) for s in signals) for c in chunks[name]]

    caught = sum(sum(blocked(name)) for name in bugs)
    false_alarms = sum(sum(blocked(name)) for name in HEALTHY)
    bugged = sum(len(chunks[name]) for name in bugs)
    healthy = sum(len(chunks[name]) for name in HEALTHY)
    precision = caught / (caught + false_alarms) if caught + false_alarms else float("nan")
    return precision, caught / bugged, f"{false_alarms}/{healthy}"


def best_gates(calibration, limits, bugs=BUGS):
    sets = [c for k in range(1, len(SIGNALS) + 1) for c in combinations(SIGNALS, k)]
    rank = {c: (precision_recall(calibration, limits, c, bugs)[1], -len(c)) for c in sets}
    return [c for c in sets if rank[c] == max(rank.values())]


def report(out_dir, n, chunk):
    rows = {name: load_rows(out_dir, name, n) for name in VARIANTS}
    calibration, test = {}, {}
    for name in HEALTHY | BUGS:
        chunks = [badness(rows["reference"][i:i + chunk], rows[name][i:i + chunk])
                  for i in range(0, n - chunk + 1, chunk)]
        calibration[name], test[name] = chunks[::2], chunks[1::2]

    limits = {s: max(c[s] for name in HEALTHY for c in calibration[name]) for s in SIGNALS}

    accuracy = {name: sum(r["correct"] for r in rows[name]) / n for name in VARIANTS}
    print(f"\n{n} questions, chunks of {chunk}, reference accuracy {accuracy['reference']:.1%}")
    print("\nMean badness on the test half (* = over the limit in every test chunk, + = in some)")
    print(f"{'':20}" + "".join(f"{s:>13}" for s in SIGNALS) + f"{'GSM8K':>9}")
    print(f"{'LIMIT':20}" + "".join(f"{limits[s]:13.4f}" for s in SIGNALS))
    for name, chunks in test.items():
        cells = ""
        for s in SIGNALS:
            hits = [exceeds(c[s], limits[s]) for c in chunks]
            mark = "*" if all(hits) else "+" if any(hits) else " "
            cells += f"{sum(c[s] for c in chunks) / len(chunks):12.4f}{mark}"
        print(f"{name:20}{cells}{accuracy[name]:9.1%}" + ("   bug" if name in BUGS else ""))

    print(f"\n{'signal':32}{'precision':>10}{'recall':>8}{'false alarms':>14}")
    for s in SIGNALS:
        p, r, f = precision_recall(test, limits, [s])
        print(f"{s:32}{p:10.2f}{r:8.2f}{f:>14}")

    # chosen on calibration only, so the test half stays unseen
    gate, *ties = best_gates(calibration, limits)
    p, r, f = precision_recall(test, limits, gate)
    print(f"{'GATE: ' + ' or '.join(gate):32}{p:10.2f}{r:8.2f}{f:>14}")
    for tie in ties:
        p, r, f = precision_recall(test, limits, tie)
        print(f"{'tied: ' + ' or '.join(tie):32}{p:10.2f}{r:8.2f}{f:>14}")

    print("\nUnseen bugs: the gate is chosen without the bug, then tested on it")
    recalls = []
    for bug in BUGS:
        unseen = best_gates(calibration, limits, [b for b in BUGS if b != bug])[0]
        recalls.append(precision_recall(test, limits, unseen, [bug])[1])
        print(f"{bug:20}{recalls[-1]:6.2f}   {' or '.join(unseen)}")
    print(f"{'average recall':20}{sum(recalls) / len(recalls):6.2f}")

    print("\nBlock a deployment if " + " or ".join(f"{s} > {limits[s]:.4f}" for s in gate))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=64, help="GSM8K questions (the full test set is 1319)")
    parser.add_argument("--chunk", type=int, default=16, help="questions behind each block/allow decision")
    parser.add_argument("--out", type=Path, default=Path("runs/local"))
    parser.add_argument("--only", nargs="+", choices=VARIANTS, help="run just these, with no report (for parallel runs)")
    args = parser.parse_args()

    questions = load_dataset("openai/gsm8k", "main", split="test").to_list()[:args.n]
    n = len(questions)
    if n % BLOCK and n != 1319:
        parser.error(f"--n must be a multiple of {BLOCK}, so that a longer run can resume a shorter one")
    if n < 2 * args.chunk:
        parser.error("--n must be at least twice --chunk: one chunk to calibrate, one to test")
    tok = AutoTokenizer.from_pretrained(NAME)
    ref_model = load(**REFERENCE["reference"])
    for name in args.only or VARIANTS:
        run_variant(name, VARIANTS[name], questions, args.out, tok, ref_model)
        torch.cuda.empty_cache()
    if not args.only:
        report(args.out, n, args.chunk)


if __name__ == "__main__":
    main()
