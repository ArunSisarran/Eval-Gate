# Eval-Gate

A correctness gate for LLM inference. It compares a changed deployment with a trusted reference and decides whether to allow it or block it.

Teams that serve language models keep changing how they run them: a smaller number format, a different attention kernel, bigger batches. None of that should affect the answers. When a change does contain a bug, the model usually still loads and writes fluent text, so it can go unnoticed. You can't just block anything that shifts the numbers, because rounding makes harmless changes shift them too.

To find out which signals can tell the difference, I planted eight silent bugs in Qwen2.5-0.5B-Instruct and ran them alongside five healthy setups.

## Result

> Block a deployment if **KL > 0.0140** or **greedy badness > 0.6276**.

On questions that were not used to set the limits, this gate caught 159 of 160 bugged chunks and wrongly blocked 3 of 100 healthy ones.

| signal | precision | recall | false alarms |
|---|---|---|---|
| KL divergence | 1.00 | 0.50 | 0/100 |
| top-1 agreement | 0.94 | 0.41 | 4/100 |
| perplexity | 1.00 | 0.54 | 0/100 |
| greedy match | 0.98 | 0.88 | 3/100 |
| GSM8K accuracy | 0.96 | 0.54 | 4/100 |
| **KL or greedy match** | **0.98** | **0.99** | **3/100** |

These numbers come from all 1,319 GSM8K test questions, run on an L4. A chunk is 32 questions and gets one allow or block decision.

## How it works

Everything is compared with an fp32 run of the same model.

1. **Fixed text.** The reference and the candidate read the same tokens: each question with its worked solution. From this come KL divergence, top-1 agreement and perplexity.
2. **Free generation.** The candidate writes its own answer with greedy decoding. From this come greedy match (how much of the answer matches the reference before the first difference) and GSM8K accuracy.
3. **Limits.** The questions are split into chunks. On half of them, the limit for each signal is the worst value any healthy setup reached.
4. **Test.** Precision, recall and false alarms are measured on the other half.

Every signal is turned into a "badness" where higher is worse. For greedy match that is 1 minus the matching fraction.

The first token of each text is left out of the fixed-text signals. In early tests on nine sentences, that one token made up 69% of the drift between fp16 and bf16 and swamped the rest.

## Healthy setups and bugs

Average badness on the test half. Bold means every test chunk was over the limit.

| | KL | top-1 | perplexity | greedy | GSM8K accuracy |
|---|---|---|---|---|---|
| *limit* | 0.0140 | 0.0362 | 0.0126 | 0.6276 | |
| fp16 | 0.0001 | 0.0057 | 0.0002 | 0.0731 | 48.8% |
| bf16 | 0.0023 | 0.0122 | 0.0077 | 0.4744 | 49.7% |
| bf16, eager attention | 0.0108 | 0.0346 | 0.0077 | 0.5298 | 49.4% |
| bf16, batch size 4 | 0.0020 | 0.0143 | 0.0066 | 0.4873 | 49.5% |
| bf16, batch size 1 | 0.0017 | 0.0116 | 0.0037 | 0.4579 | 49.6% |
| **Bugs** | | | | | |
| RoPE theta 10,000 (should be 1,000,000) | **0.2897** | **0.1803** | **0.1701** | **0.9507** | 17.7% |
| RoPE theta 500,000 | 0.0099 | 0.0354 | 0.0105 | 0.6849 | 49.5% |
| one layer's weights copied over the next | **0.5361** | **0.2406** | **0.3318** | **0.9730** | 3.7% |
| 4-bit weights with one scale per tensor | **17.8576** | **1.0000** | **17.0224** | **1.0000** | 0.1% |
| temperature 0.8 left on the logits | **0.0492** | 0.0124 | **0.2730** | 0.5136 | 49.8% |
| chat template missing | 0.0023 | 0.0122 | 0.0077 | **1.0000** | 49.7% |
| repetition penalty 1.1 left on | 0.0023 | 0.0122 | 0.0077 | **0.9318** | 45.4% |
| padding mask dropped | 0.0023 | 0.0122 | 0.0077 | **0.9386** | 11.0% |

The fp32 reference scored 48.4%. Healthy bf16 runs use a batch size of 16 unless the table says otherwise, and so do the bugs.

## What I learned

### KL checks the model, greedy match checks the code around it

KL feeds both models identical tokens, so it can't see a missing chat template, a leftover repetition penalty or a dropped padding mask. All three score exactly the same KL as healthy bf16. Greedy match catches every one of them, but it nearly always misses the temperature bug, because dividing the logits by a constant doesn't change which token wins. The gate needs both.

### Accuracy misses three of the eight bugs

The smaller RoPE error, the leftover temperature and the missing template score about the same on GSM8K as the healthy setups. They may do little harm on this task, but the deployment still isn't running the model it was meant to run.

### The gate is weaker against bugs it hasn't seen

I also chose the gate with each bug taken off the list, then tested it on that bug. Average recall falls to 0.88. Seven of the bugs stay at 0.95 or higher, but temperature drops to 0.10. With temperature off the list, greedy match looks good enough by itself, so the selection drops KL. I would keep KL in the gate even if no known bug seemed to need it.

### bf16 was a poor reference

I started with bf16 as the reference, then found that most of the drift I was measuring was its own rounding error. Switching to fp32 fixed that.

Eager attention also drifts about five times further from fp32 than the default attention does, in the same number format. In fp32 the two agree almost perfectly, so that gap is rounding as well.

### 64 questions weren't enough

On a 64-question run, the gate blocked 2 of 10 healthy chunks. With all 1,319 it blocked 3 of 100.

## Limitations

- I tested one small model on maths questions, with the final run on one type of GPU. The limits have to be measured again for any other model or setup.
- I planted the bugs myself, so real ones may look different.
- "Perplexity or greedy match" tied with the chosen gate during calibration and did slightly better on the test half (160 of 160). That's a difference of one chunk, so I kept KL because it looks at the probability of every token.
- About 5% of healthy answers are cut off at 512 tokens and may be marked wrong for that reason.

## Running it

You need [pixi](https://pixi.sh) and an NVIDIA GPU. A 12 GB card is enough for the default run.

```
pixi run python test_gate.py                      # quick checks, no GPU
pixi run python gate.py --n 64                    # 64 questions, then the report
pixi run python gate.py --n 64 --only fp16 bf16   # some variants only, no report
./full_run.sh                                     # all 1,319 questions, for a 24 GB GPU
```

Results are saved every 16 questions, so rerunning a command picks up where it stopped. If the settings or the code behind a result change, it goes in a new folder and old results are not reused. Use a separate `--out` folder for each machine.

`full_run.sh` runs three processes at once. On the L4, one of them ran out of memory while eager attention was running. The script's last step fills in whatever is missing.

| file | what it does |
|---|---|
| `gate.py` | the variants, signals, runner and report |
| `test_gate.py` | checks of the signal maths and gate selection |
| `full_run.sh` | the full run |
| `noise_floor.py` | the early per-token experiments behind the design |
| `runs/l4/report.txt` | the full report |
