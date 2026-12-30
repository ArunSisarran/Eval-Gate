import torch

from gate import exceeds, final_number, kl, nll, prefix_match, top1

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
print("ok")
