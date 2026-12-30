import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
token = AutoTokenizer.from_pretrained(NAME)
TEXTS = [
    # Step 1 sentence: its mean should match step 1 (about 0.0065)
    "Natalia sold 48 clips in April and half as many in May. She sold 72 clips in total.",

    # Plain prose
    "The quick brown fox jumps over the lazy dog near the riverbank.",
    "Distributed systems often trade strong consistency for higher availability during network partitions.",
    
    # Maths / LaTeX
    r"The quadratic formula is $x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}$, and $\int_0^\infty e^{-x^2} dx = \frac{\sqrt{\pi}}{2}$.",
    "If f(x) = 3x^2 + 2x - 5, then f'(x) = 6x + 2 and f'(4) = 26.",
    
    # Code
    "def binary_search(arr, target): return next((i for i, x in enumerate(arr) if x == target), -1)",
    "SELECT user_id, COUNT(*) AS order_count FROM orders WHERE status = 'shipped' GROUP BY user_id HAVING COUNT(*) > 5;",
    
    # Other languages
    "La inteligencia artificial está transformando la manera en que desarrollamos software.",
    "東京の地下鉄は世界で最も効率的な交通システムの一つです。"
]

@torch.no_grad()
# [positions, vocab]
def logits(dtype, attn="sdpa"):
    # load the model
    model = AutoModelForCausalLM.from_pretrained(NAME, dtype=dtype, attn_implementation=attn).cuda().eval()
    output = []
    # loop over sentences and return a list of [pos, voc]
    for sentence in TEXTS:
       output.append(model(token(sentence, return_tensors="pt").input_ids.cuda()).logits[0].float()) 
    return output

@torch.no_grad()
def logits_batched(dtype):
    model = AutoModelForCausalLM.from_pretrained(NAME, dtype=dtype).cuda().eval()
    batch = token(TEXTS, return_tensors="pt", padding=True).to("cuda")
    out = model(**batch).logits  # [sentences, longest, vocab]
    output = []
    for i in range(len(TEXTS)):
        n = batch.attention_mask[i].sum()  # number of real tokens in sentence i
        output.append(out[i, :n].float())  # keep the real rows, drop the pads
    return output

def kl(ref, cand):
    logp = torch.nn.functional.log_softmax(ref, 1)
    logq = torch.nn.functional.log_softmax(cand, 1)
    value = torch.nn.functional.softmax(ref, 1) * (logp - logq)
    total = value.sum(dim=-1)
    return total

# print mean, p99 and max
def summarize(name, values):
    mean = values.mean().item() 
    p99 = torch.quantile(values, 0.99)
    top = values.max().item()
    print(f"{name} mean: {mean:.6f} p99: {p99:.4f} max: {top:.4f}")

fp32 = logits(torch.float32)
bf16 = logits(torch.bfloat16)
fp16 = logits(torch.float16)
eager = logits(torch.bfloat16, "eager")
bf16_batched = logits_batched(torch.bfloat16)

def compare(name, cand):
    # one KL tensor per sentence, kept separate so position 0 is still easy to find
    kls = []
    for r, c in zip(fp32, cand):
        kls.append(kl(r, c))
    
    pooled = torch.cat(kls)  # every token from every sentence, in one long tensor
    print(f"{name} pooled shape:", pooled.shape)

    # only position 0 
    pos_0 = torch.cat([k[:1] for k in kls])
    summarize(f"{name} only position 0", pos_0)
    
    # drop each sentence's first token, then join
    rest = torch.cat([k[1:] for k in kls])
    summarize(f"{name} no position 0", rest)

compare("bf16", bf16)
compare("fp16", fp16)
compare("eager", eager)
compare("bf16 batched", bf16_batched)
