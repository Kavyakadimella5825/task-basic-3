# plagcheck: Combat Online Plagiarism with AI

`plagcheck` is an NLP pipeline that finds similar or duplicated text. It compares documents
within a folder, or checks a folder of submissions against a separate library of sources. Each
pair gets a **LOW / MEDIUM / HIGH** verdict, with the matching sentences shown as evidence.

It is written in pure Python with the standard library only. The only install is `pytest`, for
the tests.

**Prerequisites:** Python 3.10 or newer, basic probability and basic machine learning.

![Heatmap and summary of the sample report](docs/report-screenshot.png)

## Requirements checklist

| Requirement | Where it is done |
|---|---|
| Text normalization (case, accents, apostrophes, punctuation, spacing) | `plagcheck/text.py` |
| N-gram features (word shingles, containment) | `plagcheck/measures.py` |
| Cosine similarity (TF-IDF vectors) | `plagcheck/measures.py` |
| Fuzzy matching (edit ratio, sentence-level matches) | `plagcheck/measures.py`, `plagcheck/checker.py` |
| Thresholding (LOW / MEDIUM / HIGH, configurable) | `plagcheck/checker.py` (`Cutoffs`) |
| Detection across sources (submissions vs a reference library) | `Checker.compare_across`, `--against` |
| Report generation (CSV, JSON, HTML, SVG heatmap) | `plagcheck/output.py`, `plagcheck/heatmap.py` |
| Error handling (bad paths, empty files, bad settings, bad exit codes) | `cli.py`, `text.py`, `checker.py` |
| Tests (normal cases, edge cases, evaluation) | `tests/test_checker.py` (36 tests) |

The brief lists scikit-learn, nltk/spacy and rapidfuzz as suggested tools. This project implements
the same ideas directly, so nothing beyond the standard library is needed. TF-IDF is calculated
with `math` and `collections`, and fuzzy matching uses `difflib.SequenceMatcher`. The tensorflow,
matplotlib and jupyter packages from the brief are not needed.

## How it works

```
read -> normalize -> tokenize -> compare (cosine, containment, edit ratio)
     -> score -> verdict -> sentence-level evidence -> reports
```

| Measure | What it answers |
|---|---|
| **Cosine** (TF-IDF, unigrams) | Do the two texts use the same important words? |
| **Containment** (word trigrams) | What share of the shorter text appears word-for-word in the other? |
| **Edit ratio** (sequence matching) | Do the words appear in the same order? |

**Score:** `0.5 * cosine + 0.3 * containment + 0.2 * edit`.

**Containment override:** if containment is 90% or more, the score is at least the containment
value. A copied paragraph inside a long essay is therefore not diluted away by the extra text.

**Default cutoffs:** LOW at 0.20, MEDIUM at 0.45, HIGH at 0.70. Change them with `--low`, `--medium`
and `--high`.

## Setup

```bash
git clone https://github.com/Kavyakadimella5825/task-basic-3.git
cd task-basic-3
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                          # 36 tests should pass
```

Python 3.10 or newer is required.

## Usage

```bash
# 1. compare every pair of documents in a folder
python -m plagcheck sample_data

# 2. check one suspect file against the rest of the folder
python -m plagcheck sample_data --target essay_b.txt

# 3. check a submissions folder against a library of sources (across sources)
python -m plagcheck sample_data --against sample_data/library

# 4. ignore common words and use 2-word shingles
python -m plagcheck sample_data --stopwords --n 2

# 5. check source code (any extensions, repeatable)
python -m plagcheck my_project/src --ext .py .js

# 6. fail a CI build if any pair is MEDIUM or above
python -m plagcheck sample_data --fail-on MEDIUM --no-files
```

Reports are written to `reports/` by default (change it with `--out`):

- `summary.csv`: one row per pair
- `details.json`: full results, including the matched sentences
- `report.html`: heatmap, summary table and evidence, for reading in a browser
- `heatmap.svg`: pairwise scores as a grid; darker means more similar (`--no-heatmap` skips it, and
  it is skipped automatically with `--against`, since within-group pairs are not compared)

**Exit codes:** `0` success, `1` a pair reached the `--fail-on` verdict, `2` input or usage error.

### Python API

```python
from plagcheck import Checker, Cutoffs, load_folder
from plagcheck.output import write_html

submissions = load_folder("sample_data")
library = load_folder("sample_data/library")

checker = Checker(n=3, cutoffs=Cutoffs(0.20, 0.45, 0.70))
report = checker.compare_across(
    {f"submitted/{k}": v for k, v in submissions.items()},
    {f"library/{k}": v for k, v in library.items()},
)

for pair in report.at_least("MEDIUM"):
    print(pair.first, pair.second, pair.verdict, pair.score)
    for match in pair.matches:
        print("   ", match.similarity, match.sentence[:60])

write_html(report, "reports/report.html")
```

## Results on the sample data

The sample has four essays in `sample_data/` and two reference texts in `sample_data/library/`.

| Pair | Score | Verdict | What happened |
|---|---|---|---|
| essay_a vs essay_b | 0.52 | **MEDIUM** | Two paragraphs copied word for word |
| essay_b vs library/city_history | 0.59 | **MEDIUM** | Copied paragraph taken from a library source |
| essay_a vs library/city_history | 0.55 | **MEDIUM** | Copied opening paragraph |
| essay_a vs essay_c | 0.09 | NONE | Same ideas, reworded: the known limitation |
| essay_a vs essay_d, and all other pairs | 0.02 to 0.09 | NONE | Unrelated text |

### Evaluation

The tests in `tests/test_checker.py` check the sample against hand-labelled ground truth. The three
pairs that share verbatim copied text are the positives.

| Metric | Result |
|---|---|
| Precision at MEDIUM | 1.00 (no false alarms) |
| Recall at MEDIUM | 1.00 (all 3 copied pairs found) |
| Paraphrase (essay_c) | Missed (known limitation, recorded in a test) |

The sample is small, so these numbers show the pipeline works on known cases. They do not show how
it performs on real coursework.

### Console output

```
First                          Second                          Score    Cos   Cont   Edit  Verdict
---------------------------------------------------------------------------------------------------
sample_data/essay_b            library/city_history.txt         0.59   0.50   0.70   0.65  MEDIUM
sample_data/essay_a            library/city_history.txt         0.55   0.46   0.70   0.56  MEDIUM
...
8 pair(s) compared, 2 at MEDIUM or above.
```

Heatmap of the within-folder comparison:

![Heatmap](docs/heatmap.png)

## Project layout

```
plagcheck/
  text.py       reading files, normalizing text, tokens, sentences
  measures.py   shingles, containment, TF-IDF cosine, edit ratio
  checker.py    scoring, cutoffs, within-folder and across-source comparison, evidence
  output.py     CSV, JSON and HTML writers
  heatmap.py    SVG heatmap, no dependencies
  cli.py        command line interface
tests/          pytest suite (unit, CLI and evaluation tests)
sample_data/    demo documents; library/ holds the reference sources
docs/           screenshots used in this README
```

## Limitations

- The method is **lexical**. Heavy paraphrasing scores low, as `essay_c` shows. Sentence-embedding
  models would be the next step.
- Normalization assumes English-style words. Scripts without spaces between words are not handled.
- Sentence matching compares every pair of sentences, which is fine for classroom-sized files.
- A score is **evidence, not proof**. Review the matched passages. Quoted and properly cited text
  also matches.
- The evaluation uses a tiny hand-labelled sample. Real accuracy needs a larger labelled corpus.

## References

- scikit-learn user guide, feature extraction (TF-IDF): https://scikit-learn.org/stable/modules/feature_extraction.html
- Python `difflib` documentation: https://docs.python.org/3/library/difflib.html
- Python `unicodedata` documentation: https://docs.python.org/3/library/unicodedata.html
- Git and GitHub basics: https://docs.github.com/en/get-started/start-your-journey/hello-world
- Slash Mark internship brief: "Build an NLP pipeline to detect similar/duplicated text and flag potential plagiarism across sources"

## Author

Kavya Kadimella (GitHub: [Kavyakadimella5825](https://github.com/Kavyakadimella5825))