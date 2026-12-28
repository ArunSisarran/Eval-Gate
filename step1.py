import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(NAME)
ids = tok("Natalia sold 48 clips in April and half as many in May. "
          "She sold 72 clips in total.", return_tensors="pt").input_ids.cuda()

@torch.no_grad()
# [positions, vocab]
def logits(dtype):
    m = AutoModelForCausalLM.from_pretrained(NAME, dtype=dtype).cuda().eval()
    return m(ids).logits[0].float()

def kl(ref, cand):
    logp = torch.nn.functional.log_softmax(ref, 1)
    logq = torch.nn.functional.log_softmax(cand, 1)
    value = torch.nn.functional.softmax(ref, 1) * (logp - logq)
    total = value.sum(dim=-1)
    return total

ref = logits(torch.bfloat16)
print("same model:", kl(ref, logits(torch.bfloat16)))
print("fp16:      ", kl(ref, logits(torch.float16)))
