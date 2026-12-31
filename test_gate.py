import torch

from pathlib import Path

import gate
from gate import BUGS, HEALTHY, SIGNALS, best_gates, exceeds, final_number, kl, nll, prefix_match, results_folder, top1

ref = torch.tensor([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0]])
swapped = torch.tensor([[1.0, 2.0, 0.0], [0.0, 3.0, 1.0]])

assert kl(ref, ref).abs().max() < 1e-6
assert kl(ref, swapped)[0] > 0.1 and kl(ref, swapped)[1].abs() < 1e-6
assert top1(ref, swapped).tolist() == [0.0, 1.0]
assert top1(ref, ref / 0.8).tolist() == [1.0, 1.0]
assert torch.allclose(nll(torch.zeros(3, 4), torch.tensor([0, 1, 2])), torch.tensor(4.0).log())
assert prefix_match([1, 2, 3, 4], [1, 2, 9, 4]) == 0.5
assert prefix_match([1, 2], [1, 2, 3, 4]) == 0.5
assert prefix_match([], []) == 0
assert final_number("so 3 * 4 = $1,200.") == 1200
assert final_number("no digits") is None
assert exceeds(float("nan"), 1.0) and not exceeds(1.0, 1.0)
assert final_number(r"pay \boxed{128} dollars for 16 glasses") == 128

healthy = dict.fromkeys(SIGNALS, 0.0)
chunks = {name: [healthy] for name in HEALTHY} | {name: [healthy | {"greedy": 9.0}] for name in BUGS}
chunks["temperature"] = [healthy | {"kl": 9.0, "perplexity": 9.0}]
limits = dict.fromkeys(SIGNALS, 1.0)
assert best_gates(chunks, limits) == [("kl", "greedy"), ("perplexity", "greedy")]
assert best_gates(chunks, limits, [b for b in BUGS if b != "temperature"]) == [("greedy",)]

before = {name: results_folder(Path(), name) for name in gate.VARIANTS}
assert len(set(before.values())) == len(gate.VARIANTS)
gate.BUGS["rope_10k"]["theta"] = 20_000.0
assert [n for n in before if results_folder(Path(), n) != before[n]] == ["rope_10k"]
gate.MAX_NEW = 1
assert all(results_folder(Path(), n) != before[n] for n in before)
print("ok")
