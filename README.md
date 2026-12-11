# AI-Based Phishing Email Detection System

A Critical Thinking course project comparing three local email text classifiers. The Streamlit interface includes a measured research overview, a bilingual email analyzer, interactive Plotly charts, and an About the Project page. Use the collapsible sidebar to switch pages and the app menu to choose a light or dark theme.

## Install and run

Use Python 3.13. The experiments used Python 3.13.2. From the repository root in PowerShell, create a virtual environment, install the pinned dependencies, and start Streamlit.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [the local dashboard](http://127.0.0.1:8501). The checkout includes the research dashboards, archived predictions and metrics, and reviewed Spanish subject metadata. Live classification and body previews use locally prepared email data. If you already have a project virtual environment, use its Python executable.

## Prepare local data and train models

Run the preparation commands from the project root to build the normalized corpora from the official, checksum-verified releases. Run grouped training to enable live email classification, then restart Streamlit.

```powershell
.\.venv\Scripts\python.exe -m src.prepare_dataset
.\.venv\Scripts\python.exe -m src.prepare_english
.\.venv\Scripts\python.exe -m src.train_grouped
```

For offline preparation, pass `--source <file>` for SpaPhish or `--source-dir <folder>` for the two Zenodo CSVs. To train one language, pass `--language es` or `--language en`. Local training creates a new run and a local pointer. The app uses that run when present. The published pointers and the paper refer to fixed archived runs.

Keep source email files, the normalized training CSVs, and serialized model bundles local. Normalized bodies can still contain phishing requests and identifying text fragments. Fitted TF-IDF vocabularies retain terms from those messages. Use model bundles produced by your own local training run.

## Run tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests that require local email text or model files skip when those inputs are absent. To refresh the Research overview's local test card, run `.\.venv\Scripts\python.exe -m src.verify_tests`.

## Data sources

| Language | Corpus | Study input | After cleaning |
| --- | --- | ---: | --- |
| Spanish | SpaPhish v5, anonymized historical email | 1,395 | 663 legitimate, 670 phishing |
| English | Phishing Validation Emails v3, publisher-generated simulations | 1,900 | 923 legitimate, 977 phishing |

Both releases use CC BY 4.0. The English release contains 2,000 records. The study uses the 1,900 generated examples with known template IDs and excludes 100 older records with uncertain message origin. Real-world English inbox accuracy remains unmeasured. [SpaPhish v5](https://data.mendeley.com/datasets/hz2d6gz7pc/5) · [English release](https://zenodo.org/records/23954793) · [Attribution, sizes, and checksums](dataset/README.md)

## Measured comparison

Five-fold stratified group cross-validation fits an independent TF-IDF vocabulary within each training fold. The grouping rule joins messages at a word-trigram Jaccard similarity of at least 0.75 and keeps English source templates together. Every detected group appeared in one test fold, with zero shared groups between training and testing in every fold.

| Model | Original Spanish F1 | Grouped Spanish mean F1 | Grouped English mean F1 |
| --- | ---: | ---: | ---: |
| Multinomial Naive Bayes | 89.41% | 91.29% ± 1.98 pp | **85.07% ± 16.70 pp** |
| Logistic Regression | 87.80% | 91.36% ± 2.04 pp | 84.50% ± 15.42 pp |
| LinearSVC | **91.34%** | **95.20% ± 1.61 pp** | 83.62% ± 17.11 pp |

The grouped columns show mean ± sample standard deviation. The original Spanish split used 267 test emails, and the new protocols assign different test memberships. The English values measure generalization to held-out templates within a simulation. [Research paper](research/paper.md) · [Original Spanish metrics](results/20261129T160501Z-9ff9db7b/metrics.csv) · [Spanish CV](results/grouped/es/20261129T165529Z-a77fb62f/cv_summary.csv) · [English CV](results/grouped/en/20261129T165535Z-a48a52f8/cv_summary.csv)

The grouped archive contains fold scores, out-of-fold predictions, group assignments, coverage checks, reference-fold timings, confusion matrices, and charts. The analyzers use the classifiers from predeclared fold 1 for each language. The dashboard offers the five-fold summary and the separate reference-fold measurements.

## Use the app

Choose **Spanish** or **English**, paste a redacted email, and either select a classifier or enable **Analyze with all three models**. The local server processes submitted text in memory. Either prediction can be wrong, including when all three models agree. Verify unexpected requests through a known channel.

**Research overview** shows the combined cleaned dataset and reference split counts. Its performance cards and chart use the selected language's saved evaluation. **Model performance** provides grouped reference-fold and cross-validation views, plus the original baseline for Spanish. **Dataset** shows source counts, cleanup details, and interactive class distributions for both languages. **About the Project** explains the study and its limitations. The app respects the browser's reduced-motion preference.

**Model Disagreement Analysis** reads the grouped runs' saved `cv_predictions.csv` files and compares unanimity, pairwise agreement, error counts, and a two-of-three majority vote. Its accuracy, precision, recall, and F1 pool the held-out rows within each language. The model performance page also reports the separate, equally weighted fold means. The language comparison describes historical Spanish email and simulated English email with held-out templates.

The **Email explorer** shows up to ten examples per language and agreement category in pages of five. Filter by actual class, number of correct classifiers, individual model outcome, or the exact one-based record ID. IDs match the preserved sanitized dataset rows. For English they refer to the generated subset. Seed 42 starts each category. **Refresh Samples** advances its seed by one, and the same study, filters, seed, and available local inputs reproduce the selection. Samples prioritize prediction patterns, both classes, and available redacted previews. **Expand All** and **Collapse All** apply to the visible page. Legitimate previews quote selected original words from the normalized archive. Ellipses mark omissions. Phishing previews use local topic and wording rules to generate non-actionable summaries. The expandable **Email characteristics** area explains the observed cues and text counts. Word, character, and unique-word counts use the same normalized archived text before display redaction.

The Spanish subject file contains short redacted subjects matched to archived records. The English release provides body text. The explorer calculates body previews and characteristics locally when the matching corpus is available. [SpaPhish v5](https://data.mendeley.com/datasets/hz2d6gz7pc/5) · [English release](https://zenodo.org/records/23954793)

To rebuild the Spanish display subjects, run `.\.venv\Scripts\python.exe -m src.prepare_preview_subjects`. A copy of the verified publisher CSV can also be passed with `--source <file>`.

## Project layout

| Path | Contents |
| --- | --- |
| `dataset/` | Public attribution and subject metadata, plus local corpus files after preparation |
| `src/` | Preparation, matching, training, evaluation, inference, and dashboard code |
| `ui/` | Shared dashboard styles |
| `models/grouped/<language>/<run>/` | Locally generated reference-fold vectorizer and classifiers |
| `results/grouped/<language>/<run>/` | Fold scores, summary, predictions, checks, and charts |
| `results/grouped/<language>/latest.json` | Published reference run for the language |
| `results/grouped/<language>/latest.local.json` | Latest locally trained run for the language |
| `models/20261129T160501Z-9ff9db7b/` and `results/20261129T160501Z-9ff9db7b/` | Local Spanish baseline model and public archived measurements |
| `tests/` | Original and extended automated tests |
| `research/paper.md` | Results, methodology, critical analysis, and IEEE references |

To repeat the original random Spanish holdout, use `.\.venv\Scripts\python.exe -m src.train`. The paper links to the archived baseline and the specific grouped runs behind its tables. [Spanish fold audit](results/grouped/es/20261129T165529Z-a77fb62f/folds.csv) · [English fold audit](results/grouped/en/20261129T165535Z-a48a52f8/folds.csv) · [Baseline comparison](results/grouped/es/20261129T165529Z-a77fb62f/baseline_comparison.csv)
