<div align="center">

# multi-input-ocr

**A neural network that reads a damaged line of text, and an honest test of whether telling it about the damage helps.**

[![CI](https://github.com/sahastraWin/multi-input-ocr/actions/workflows/ci.yml/badge.svg)](https://github.com/sahastraWin/multi-input-ocr/actions/workflows/ci.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20is%20enough-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Next.js 16](https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-1d2233)](LICENSE)

[Quick start](#quick-start) · [Results](#results) · [What I learned](#what-i-learned) · [How it works](#how-it-works) · [Limits](#limits-and-next-steps)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/app-read-dark.png">
  <img src="docs/app-read.png" alt="The Read page: a damaged line, the 64 steps the network takes, and the text it read with three mistakes marked" width="900">
</picture>

</div>

## In short

The model gets two inputs: an image of one printed line, and seven numbers that say how the image was
damaged (blur, noise, rotation, brightness and so on). It reads the text, and also judges the quality
of the image and the language. The project compares **four ways to fuse the inputs** and **four ways to
weigh the tasks**, with three trainings for nearly every configuration.

| | |
|---|---|
| **3.85%** wrong characters | with the best fusion (FiLM), on words no model saw in training |
| **0.05 points** | the most it costs to give a model the metadata of a *different* image |
| **10% fewer** mistakes | when beam search also asks a small character language model |
| **626k parameters** | trains in about 8 minutes on a CPU |

**The metadata does not help the reading**, because the damage is already visible in the image. It does
help the two extra tasks, and two combinations of automatic loss weighting break the reading
completely. [The reasons are below](#what-i-learned).

### What you can do in the app

- **Read**: print a line, damage it, and see what the network reads at each of its 64 steps. Tell it
  the truth about the damage, nothing, or the opposite. Or open your own image.
- **Compare**: every model in one table, what the metadata is worth, and the decoders side by side.
- **Train**: draw the data, choose a fusion and a loss weighting, and follow the training live.

## Quick start

You need Python 3.11 or 3.12 and Node 24. There is no API key to set up, and eight trained models are
included (20 MB), so it reads right away.

```bash
git clone https://github.com/sahastraWin/multi-input-ocr.git
cd multi-input-ocr
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt   # PyTorch for CPU, about 200 MB
python main.py serve              # API on http://localhost:8060
```

In a second terminal:

```bash
npm --prefix web ci
npm --prefix web run dev          # app on http://localhost:3060
```

Or with Docker: `docker compose up --build`, then open http://localhost:3060.

<details>
<summary><b>Command line</b></summary>

```bash
python main.py predict --image line.png --decoder beam_lm
python main.py predict --image line.png --metadata '{"blur_sigma": 1.2, "noise_rate": 0.05}'
python main.py compare                        # all saved models, best reader first

python main.py generate-data                  # 11,000 small images, needed for training
python main.py train --config experiments/configs/multi_input.yaml
python main.py train --config experiments/configs/cross_attention.yaml --epochs 20 --width 0.5 --seed 1
python main.py evaluate --checkpoint <run id>
python main.py plots --folder var/plots
python main.py benchmark                      # 23 trainings, about 3.5 hours on 8 CPU threads
```

Every training is saved under its own id in `var/runs`, so nothing is overwritten. `--run` picks a
certain model; otherwise the one with the fewest wrong characters is used. `benchmark` replaces the
included models.

</details>

## Results

1,000 test lines with words that no model saw in training, and 1,000 more in three fonts it never saw.
Mean ± standard deviation of three trainings (GradNorm once), 12 epochs each.

| Fusion | Task weights | Wrong characters | New fonts | Lines without a mistake | Quality right | Language right | Parameters |
|---|---|---|---|---|---|---|---|
| None, image only | Text only | 3.89 ± 0.28% | 4.43 ± 0.31% | 72.6% | - | - | 598k |
| None, image only | Fixed | 4.39 ± 0.51% | 5.46 ± 0.67% | 67.9% | 40.0 ± 14.5% | 37.5 ± 13.2% | 607k |
| Concatenation | Fixed | 4.61 ± 0.45% | 5.56 ± 0.39% | 69.3% | 66.7 ± 1.6% | 53.7 ± 24.1% | 634k |
| **FiLM** | Fixed | **3.85 ± 0.06%** | 4.47 ± 0.22% | **73.4%** | 66.7 ± 1.4% | 44.9 ± 13.5% | 626k |
| Cross-attention | Fixed | 4.87 ± 0.35% | 5.60 ± 0.69% | 67.2% | 70.5 ± 1.2% | 68.7 ± 5.7% | 684k |
| FiLM | Learned uncertainty | 5.18 ± 1.50% | 6.07 ± 1.30% | 66.6% | 73.0 ± 2.3% | 70.4 ± 6.4% | 626k |
| Cross-attention | Learned uncertainty | 73.9 ± 5.6% | 74.0 ± 5.4% | 0% | 77.1 ± 0.4% | 44.2 ± 1.1% | 684k |
| FiLM | GradNorm | 95.9% | 95.6% | 0% | 70.5% | 30.9% | 626k |

Chance is 33% for quality (three classes of about equal size) and 25% for language (four).

<table>
<tr>
<td valign="top">

**Does it matter what the model is told?**

| Fusion | The truth | Nothing | Another image's |
|---|---|---|---|
| Concatenation | 4.61% | 4.63% | 4.67% |
| FiLM | 3.85% | 3.86% | 3.87% |
| Cross-attention | 4.87% | 4.86% | 4.87% |

</td>
<td valign="top">

**Greedy or beam search?** (one FiLM model)

| Decoder | Characters | Words | Per line |
|---|---|---|---|
| Greedy | 3.90% | 16.0% | 0.05 ms |
| Beam 5 | 3.85% | 15.9% | 0.6 ms |
| Beam 25 | 3.84% | 15.9% | 2.1 ms |
| Beam 10 + language model | **3.45%** | **14.5%** | 1.5 ms |

</td>
</tr>
</table>

Measured on an Intel i7-13700 with 8 threads and no GPU. Every number comes from
[benchmarks/results.json](benchmarks/results.json), which `python main.py benchmark` writes again.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/app-compare-dark.png">
  <img src="docs/app-compare.png" alt="The Compare page: three findings above the table of all models">
</picture>

## What I learned

1. **The metadata does not help the reading here.** Lying to a model that has learned to
   read costs at most 0.05 points. FiLM
   is the best fusion, but only by 0.04 points over the image alone, well inside one standard
   deviation. Its three trainings do lie closer together: ± 0.06 against ± 0.28.
2. **It does help the tasks that are about the damage.** Quality is right 40% of the time from the
   image alone and 67 to 71% with metadata. Without it, two seeds in three never learned the quality
   task at all.
3. **Extra tasks cost reading accuracy** at fixed weights: 3.89% → 4.39% without metadata.
4. **Learned uncertainty weighting hurts, and with cross-attention it breaks the reading.** It moves
   each task's weight towards 1 / (2 L), so a task with a large loss counts less. CTC has a slow
   start: its loss stays high while the model still outputs only blanks. So the text gets its smallest
   weight in exactly the phase where it needs the largest. FiLM got out of it; cross-attention ended
   with a text weight of 0.21.
5. **GradNorm fails the other way round.** It makes every task pull with the same gradient length. The
   language loss stays at chance level for most of the training, so GradNorm raises its weight to 2.5
   and lowers the text to 0.06 within the first epoch. The text never recovers.
6. **A character language model is worth more than a wider beam.** Beams wider than 5 change almost
   nothing. A 4-gram model over the training texts removes a tenth of the remaining mistakes for
   0.5 ms more.

### A number that is too good

The quality label is computed from blur, noise and rotation. If the quality head may read the metadata
(`heads_see_metadata: true`), it is right **95.4%** of the time instead of 66.7%. It has not learned to
judge an image: it copies the inputs of the formula, and would be useless for an upload, where the
metadata is unknown. The included models give the quality and language heads the image features from
*before* the fusion. The leaking model is part of the benchmark to show the difference.

## How it works

```mermaid
flowchart LR
    I["Image<br/>1 × 32 × 256"] --> C["7 convolutions<br/>64 columns"] --> L["2 bidirectional LSTMs<br/>64 steps × 128"]
    M["Metadata<br/>7 numbers, or unknown"] --> P["MLP<br/>64 features"]
    L --> F{{"Fusion<br/>none · concat · FiLM · cross-attention"}}
    P --> F
    F --> T["CTC over 145 symbols"] --> D["Greedy · beam · beam + language model"] --> X["Text"]
    L --> A["Mean over the steps"]
    A --> Q["Quality, 3 classes"]
    A --> G["Language, 4 classes"]
```

<details>
<summary><b>CTC: reading without knowing where the characters are</b></summary>

At each of the 64 steps the model gives a probability for every character and for a *blank*. A line is
read by taking the most likely symbol at each step, merging repeats and removing blanks:
`SS-t-rr--a` → `Stra`. A blank between two equal letters keeps both, so `l-l` is "ll".

The loss is the negative log of the summed probability of **every** path of 64 symbols that collapses
to the true text. The forward-backward algorithm adds them up in O(steps × length). This needs at least
one step per character, plus one for each doubled letter. The API warns when a line is too long.

Pooling halves the height four times and the width only twice, so 256 columns become 64 steps. The last
convolution is 2 high with no vertical padding and turns the remaining 2 rows into 1 instead of
throwing one away.

</details>

<details>
<summary><b>Fusion: three ways to bring the metadata in</b></summary>

- **Concatenation** appends the metadata code to the features of every step.
- **FiLM** predicts a scale and a shift per feature, `features × γ + β`. The layer predicts γ − 1 and
  starts at zero, so training begins with the image model unchanged.
- **Cross-attention** uses the metadata as a query over the 64 steps. With one query the result is a
  single vector that is added to every step. The app shows where it attended.

Uploads have no metadata, so during training it is replaced by a learned *unknown* vector a quarter of
the time. That is why the models still read when told nothing.

</details>

<details>
<summary><b>Loss weighting: adding up three tasks</b></summary>

- **Text only** trains the reading alone.
- **Fixed**: text 1, quality 0.3, language 0.2.
- **Uncertainty** (Kendall, Gal and Cipolla, 2018): each task gets a learned σ and the loss
  `L / (2σ²) + log σ`. The parameter is log σ, kept between −4 and 4, without weight decay.
- **GradNorm** (Chen et al., 2018): the weights are moved so that the gradient length of every task at
  the shared features is equal, with a little extra pull for tasks that improve slowly.

</details>

<details>
<summary><b>Design decisions</b></summary>

- **A quarter of the width.** With three seeds for seven configurations, only a small network fits on a
  CPU. `--width 1` trains the full size.
- **Words that are never seen in training.** The word lists hold real words in English, Spanish, French
  and German. Every fifth word is kept for validation and test. A third of the training words are
  spliced from two halves, so the model has to read letters rather than remember words.
- **A test set in new fonts.** Eight font families for training, three others only for testing.
- **Seven metadata inputs, not eight.** The quality score is computed from the others, so feeding it in
  would hand over the answer.
- **Error rates are summed over all lines**, not averaged per line, so short lines do not count more.
- **The language model weight was chosen on 300 validation lines**, never on the test set. It is the
  smallest value tried, so a smaller one might be slightly better.

</details>

## Tests

```bash
pip install -r requirements-dev.txt
pytest                             # 122 tests, 99% coverage
ruff check . && mypy src experiments main.py benchmarks
npm --prefix web run lint && npm --prefix web run typecheck && npm --prefix web test
```

They check CTC against the sum over all paths counted by hand, beam search against exact probabilities,
every fusion and loss weighting, a short training that has to learn, uploads that are huge, transparent
or light on dark, every API route and the command line.

## Layout

```
src/ocr/data/        word lists, the image generator, the dataset
src/ocr/models/      image encoder, metadata encoder, fusion, heads
src/ocr/losses/      CTC and the loss weightings
src/ocr/training/    trainer, evaluator, metrics, mistake analysis
src/ocr/inference/   greedy and beam decoding, language model, reading an image
src/api/             FastAPI
experiments/         configs, running and storing a training, the included models
benchmarks/          the comparison and its results
assets/              fonts (OFL) and word lists
web/                 Next.js app
```

## Limits and next steps

- **The data is synthetic**: one printed line, 32 × 256. Photos of real documents, handwriting and
  several lines are out of reach of this model.
- **12 epochs at a quarter of the width.** The ranking might change with longer training. The comparison
  was kept equal rather than tuned per configuration.
- **Next experiment**: switch uncertainty weighting on only after a few epochs with fixed weights, once
  CTC is past its slow start.
- **A fairer test of fusion** would use metadata that the image does not show, such as the scanner or
  the source of a document.

## License

[MIT](LICENSE). The fonts are under the SIL Open Font License, see
[assets/fonts/licenses](assets/fonts/licenses).
