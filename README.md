# PinoyBot — Filipino Code-Switched Language Identifier

Word-level language identification system for Filipino–English code-switched text, developed for **CSINTSY (Major Course Output 2)** at De La Salle University.

Each token in an input sentence is classified into one of three tags:
- **`FIL`**: Filipino/Tagalog words, loanwords with Filipino spelling, and intra-word code-switched forms (e.g., `nag-march`).
- **`ENG`**: English words using English spelling.
- **`OTH`**: Punctuation, symbols, numbers, abbreviations, proper nouns/names, hashtags, and expressions.

## Project Structure

```text
.
├── pinoybot.py              # Main entry point exposing tag_language(tokens)
├── pinoybot_model.pkl       # Trained scikit-learn model file
├── final_dataset.csv        # Raw dataset with 3 group annotations
└── train/
    ├── prepare_data.py      # Majority-vote aggregation & manual fixes -> labeled_dataset.csv
    ├── labeled_dataset.csv  # Consolidated word-level labels (7,515 tokens)
    ├── features.py          # Feature extraction & character n-gram pipeline helpers
    └── train.py             # 70/15/15 sentence-level split, training, evaluation & model export
```

## Setup

Create a virtual environment and install the required dependencies:

```bash
python3 -m venv .venv
.venv/bin/pip install scikit-learn pandas
```

## Usage

### 1. Prepare the dataset
Generate `train/labeled_dataset.csv` from `final_dataset.csv` using majority voting:

```bash
.venv/bin/python3 train/prepare_data.py
```

### 2. Train and evaluate the model
Run the training script from the project root (70% train / 15% validation / 15% test split grouped by `sentence_id`):

```bash
.venv/bin/python3 -m train.train
```

### 3. Run inference
Call `tag_language(tokens)` from `pinoybot.py` (or run the built-in example):

```bash
.venv/bin/python3 pinoybot.py
```

```python
from pinoybot import tag_language

tags = tag_language(["Love", "kita", "."])
# Output: ['ENG', 'FIL', 'OTH']
```