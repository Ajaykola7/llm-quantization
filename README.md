# llm-quantization

Shrinking a language model from 32-bit numbers to 8, 4, 3 and 2 bits, and measuring what each step costs. Round to
nearest, GPTQ, AWQ and SmoothQuant are written from scratch in PyTorch and applied to a 15.7 million parameter GPT
that is trained in this repository, so every method starts from the same weights and is scored on the same text.

Stored with 8 bits per weight, the model scores the same as at 32. At 4 bits GPTQ costs 0.6% in perplexity for a
file 7 times smaller. GPTQ cut the error of plain rounding by about 40% at every width; AWQ barely helped on this
model. With the activations rounded to 8 bits as well, one scale per tensor did clear damage, SmoothQuant cut it by
three quarters, and a scale for every token removed nearly all of it.

## Results

![Damage against size for each method, activation rounding, and the input outliers behind it](docs/overview.png)

The model has 15.7 million parameters in 8 blocks and was trained for 4,000 steps (65.5 million tokens) in 68 minutes
on the laptop's GPU. Every row is scored on the same 102,400 held-out tokens. *Divergence* is the KL divergence of the
quantized model's next-token predictions from the original's, in nats per token; *same top token* is how often the
two agree on the most likely next token. The original checkpoint, in 32-bit floats, is a 63 MB file.

| Weights | Bits per parameter | File | Perplexity | Divergence | Same top token |
|---|---|---|---|---|---|
| 32-bit floats | 32 | 63 MB | 4.469 | 0 | 100% |
| 16-bit floats (bfloat16) | 16 | n/a | 4.470 | 0.00001 | 99.9% |
| 8-bit, one scale per matrix | 8.01 | 15.8 MB | 4.471 | 0.0004 | 99.0% |
| 8-bit, one scale per row | 8.04 | 15.9 MB | 4.470 | 0.0001 | 99.5% |
| 4-bit, one scale per row | 4.45 | 8.8 MB | 4.520 | 0.0118 | 94.6% |
| 4-bit, groups of 128, round to nearest | 4.55 | 9.0 MB | 4.505 | 0.0087 | 95.2% |
| 4-bit, groups of 128, AWQ | 4.55 | 9.1 MB | 4.503 | 0.0082 | 95.4% |
| 4-bit, groups of 128, GPTQ | 4.55 | 9.0 MB | **4.495** | **0.0053** | **96.3%** |
| 3-bit, groups of 128, round to nearest | 3.64 | 7.3 MB | 4.648 | 0.0410 | 90.1% |
| 3-bit, groups of 128, AWQ | 3.64 | 7.3 MB | 4.645 | 0.0391 | 90.5% |
| 3-bit, groups of 128, GPTQ | 3.64 | 7.3 MB | 4.582 | 0.0252 | 92.3% |
| 3-bit, groups of 128, GPTQ, largest inputs first | 3.64 | 7.3 MB | **4.577** | **0.0242** | **92.4%** |
| 2-bit, groups of 64, round to nearest | 2.86 | 5.8 MB | 5.748 | 0.2514 | 76.8% |
| 2-bit, groups of 64, GPTQ | 2.86 | 5.8 MB | **5.195** | **0.1503** | **82.1%** |

With the inputs of every layer rounded too (weights 8-bit with one scale per row, files of 15.9 MB):

| Activations | Perplexity | Divergence | Same top token |
|---|---|---|---|
| 8-bit, one scale per tensor | 4.635 | 0.0345 | 91.0% |
| 8-bit, SmoothQuant | 4.514 | 0.0093 | 95.2% |
| 8-bit, a scale for every token | **4.472** | **0.0006** | **98.8%** |
| 4-bit, a scale for every token | 4.957 | 0.1048 | 84.5% |

- **8 bits is free, and 4 bits nearly so.** With one scale per row, 8-bit weights make a file 4 times smaller and move
  perplexity by 0.0002. With GPTQ, 4-bit weights make a file 7 times smaller (9.0 MB) for 0.6% more perplexity (4.469
  to 4.495), and pick the same next token 96% of the time.
- **GPTQ is the method that counts.** It cut the divergence of plain rounding by about 40% at every width (39% at 4
  bits, 38% at 3, 40% at 2), and in perplexity the gap grows as the bits fall: 0.01 at 4 bits, 0.07 at 3, 0.55 at 2.
  Taking the columns with the largest inputs first helped a little more at 3 bits (0.0252 to 0.0242).
- **AWQ barely helped here**, about 5% less divergence than plain rounding at 4 and 3 bits. It protects the weights
  that meet unusually large inputs, and in most layers of this model the largest input channel peaks only 2 to 4
  times higher than the typical one (the right panel). Its search for each layer settled on a mild strength, 0.27 to
  0.28 on average on a scale where 0 is plain rounding and 1 is full scaling. That is the likely reason, not tested
  here.
- **Groups beat rows for about the same size.** At 4 bits, groups of 128 cost 0.1 bit more per parameter than one
  scale per row and cut the divergence by a quarter (0.0118 to 0.0087).
- **For activations, one scale per tensor fails where the outliers are.** In the feed-forward output layer the
  largest input channel peaks 8.7 times higher than the typical one (on average over the 8 blocks), so one scale
  spends most of its levels on a few channels. Rounding the activations to 8 bits this way made the divergence 400
  times that of 8-bit weights alone. SmoothQuant moves the spread into the weights and cut that by 73%. A scale for
  every token did better still (0.0006, perplexity 4.472), at the cost of working out a scale for every token as the
  model runs. At 4 bits even that was not enough (perplexity 4.96).

Quantizing and scoring all 18 rows took 10 minutes on the laptop's CPU.

## How it works

A weight matrix is stored as small integers plus a scale that turns them back into numbers. Fewer bits means fewer
levels to round to, so the question is where the rounding error goes and how much it matters.
[`quant/methods.py`](quant/methods.py) has the methods, [`quant/apply.py`](quant/apply.py) applies them to a whole
model.

1. **Grids.** One scale for a whole matrix, one per output row, or one for every group of 128 (or 64) weights in a
   row. Smaller groups fit the weights better and cost more: every scale is 16 bits and every offset as many bits as
   a weight, and the sizes reported count them.
2. **Round to nearest** rounds every weight to its closest level, on its own.
3. **GPTQ** (Frantar et al., 2023) rounds one input column at a time and moves the error it just made onto the
   columns not yet rounded, in the way that changes the layer's output least on a sample of real inputs. It needs
   128 sample texts and no training.
4. **AWQ** (Lin et al., 2024) notices that weights meeting large inputs matter more. It scales those weight columns
   up before rounding and scales their inputs down to match, and picks the strength of that scaling for each layer
   by trying it on the sample inputs.
5. **Activations.** For integer-only arithmetic the inputs of each layer must be rounded too. One scale per tensor
   fails when a few input channels are much larger than the rest. SmoothQuant (Xiao et al., 2023) moves that
   spread from the inputs into the weights, where there is a scale for every row; choosing the scale afresh for
   every token is the other way out.

Blocks are quantized in order, each one calibrated on what the already-quantized blocks before it pass on. The
integer codes are bit-packed, and the file sizes reported are of files that hold everything needed to run the model.

Each quantized model is scored on 102,400 tokens of stories that neither training nor calibration saw, three ways:
perplexity, how far its predictions are from the original model's (KL divergence), and how often its most likely
next token is the same.

## Limits

- **A small model on simple text.** Larger models are usually easier to quantize at a given number of bits, so the
  bit widths at which things break here are not a guide to large models.
- **Sizes, not speed.** The packed weights are unpacked to floating point to run; nothing here measures integer
  arithmetic or a faster kernel.
- **Activation rounding is simulated** in floating point, the usual way to study it.
- **One model, one calibration sample.** Small differences between methods may not survive another seed.

## Run it

Python 3.9 or later.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
```

The tests need no data. To train, download `TinyStoriesV2-GPT4-train.txt` and `TinyStoriesV2-GPT4-valid.txt` from
[TinyStories on Hugging Face](https://huggingface.co/datasets/roneneldan/TinyStories) (about 2.2 GB) into
`../datasets/tinystories/download`.

```bash
python3 train.py                             # the model to be quantized
python3 quantize.py                          # every row of the tables; about 10 minutes on a laptop CPU
python3 scripts/plot.py
```

## Tests

20 tests: grids covering their weights; codes fitting in their bits; values already on the grid surviving; more bits
and smaller groups being closer; the size accounting; bit-packing there and back; GPTQ equal to rounding when inputs
are uncorrelated, and lowering the output error when they are not; AWQ never worse than rounding on its own data;
SmoothQuant leaving the product unchanged and meeting in the middle; activation rounding; layers storing exactly
what the method chose and matching their rounded weights; 8 bits barely changing a model; the scores worked out by
hand; calibration seeing what each layer sees; stored size; saving; and the text windows.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). TinyStories is by Eldan and Li (2023) and is not included. The methods are from Frantar
et al. (GPTQ, 2023), Lin et al. (AWQ, 2024) and Xiao et al. (SmoothQuant, 2023).
