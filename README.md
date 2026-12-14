# Full Morphological Tagging of Quranic Arabic

Comparing an HMM, a CRF, a BiLSTM-CRF and an Arabic BERT on full grammatical tagging of the
Quran (POS + person, gender, number, case, aspect, mood, voice and definiteness), using the
Quranic Arabic Corpus with chapter-based train/dev/test splits.

## Setup
```
conda create -n quran-nlp python=3.11 -y
conda activate quran-nlp
pip install -r requirements.txt
python -m ipykernel install --user --name quran-nlp --display-name "Python (quran-nlp)"
nbstripout --install
```

## Data
Download `quranic-corpus-morphology-0.4.txt` from https://corpus.quran.com/download
(accept the license) and put it in `data/raw/`. The corpus is **not** included in this repo.

Build the splits and statistics:
```
python -m src.data
```
or run `notebooks/01_data_exploration.ipynb`.

## Layout
- `src/` – reusable code (data loading, models, evaluation)
- `notebooks/` – exploration and experiments, which import from `src/`
- `results/tables/`, `results/figures/` – numbers and plots for the paper
- `data/` – raw and processed data (git-ignored)

## Team
- Devanshi Sood
- Faris Hamdi
- Helen Stepens
