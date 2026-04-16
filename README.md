# BC5CDR Chemical–Disease Relation Extraction with Supervised and PU Learning

This project builds a **document-level chemical–disease pair classification pipeline** on **BC5CDR** and studies whether **positive–unlabeled (PU) learning** can improve relation extraction beyond a strong supervised baseline. The workflow covers:

1. parsing BC5CDR PubTator files,
2. constructing chemical–disease pair candidates,
3. inserting entity markers for target-pair encoding,
4. training a PubMedBERT-based classifier,
5. extending the baseline with multiple PU-style objectives,
6. evaluating with threshold tuning and a richer metric suite,
7. analysing truncation, sentence-distance effects, and model errors.

The core task is formulated as **binary classification over document-level candidate pairs**:
- **positive (P)**: the pair is annotated as a gold CID relation;
- **unlabeled (U)**: the pair is not annotated as a gold CID relation.

Although unlabeled pairs are not guaranteed negatives, they provide the natural setting for PU-learning experiments.

---

## 1. Project scope and contributions

Compared with a minimal baseline pipeline, the final version adds four substantial improvements:

- **Structured pair construction** from raw BC5CDR PubTator annotations, including handling of composite concept ids and optional filtering of unlinked mentions.
- **Entity-aware transformer input** using explicit markers (`[CHEM] ... [/CHEM]`, `[DIS] ... [/DIS]`) applied to all mentions of the target chemical and disease.
- **Multiple training regimes** within one framework:
  - supervised baseline,
  - nnPU,
  - MIL-RNM,
  - SSR-PU,
  - P3M-style metric PU learning.
- **Stronger evaluation** with dev-set threshold selection and metrics beyond F1, including specificity, balanced accuracy, MCC, AUROC, AUPR, Brier score, ECE, and prior-aware top-k precision/recall.

The notebook also contains **controlled experiments**, **sentence-distance filtering**, **truncation analysis**, and **error comparison** between supervised and PU runs.

---

## 2. Repository structure

```text
bc5cdr_code/
├── README.md
├── scripts/
│   └── run_pubmedbert_baseline.sh
└── src/
    ├── data/
    │   ├── read_bc5cdr.py
    │   ├── sentence_split.py
    │   ├── build_pair_dataset.py
    │   ├── entity_marker.py
    │   └── pair_dataset.py
    ├── models/
    │   └── pubmedbert_pair_classifier.py
    ├── training/
    │   ├── train_baseline.py
    │   └── losses.py
    └── eval/
        ├── metrics.py
        └── patch_common_metrics_from_predictions.py
```

### Main file roles

- `read_bc5cdr.py` parses PubTator files into document objects.
- `sentence_split.py` performs sentence splitting with character offsets, using spaCy when available and a regex fallback otherwise.
- `build_pair_dataset.py` builds document-level chemical–disease pair datasets and computes sentence distance features.
- `entity_marker.py` inserts pair-specific entity markers into document text.
- `pair_dataset.py` provides the PyTorch dataset and collator, with both **gold labels** and **PU labels**.
- `pubmedbert_pair_classifier.py` defines the encoder, classifier head, and prototype-based outputs used by metric-style PU losses.
- `losses.py` implements `NNPULoss`, `MILReliableNegativeMiningLoss`, `SSRPULoss`, and `P3MLoss`.
- `metrics.py` implements threshold search and the common evaluation metrics.
- `train_baseline.py` is the unified training entry point for supervised and PU-style runs.
- `patch_common_metrics_from_predictions.py` recomputes a consistent metric set from saved prediction files.

---

## 3. Data format

The code expects the official BC5CDR PubTator split files under one directory:

- `CDR_TrainingSet.PubTator.txt`
- `CDR_DevelopmentSet.PubTator.txt`
- `CDR_TestSet.PubTator.txt`

Example:

```bash
<corpus_root>/CDR_TrainingSet.PubTator.txt
<corpus_root>/CDR_DevelopmentSet.PubTator.txt
<corpus_root>/CDR_TestSet.PubTator.txt
```

### Pair-level JSONL schema

Each exported pair record contains the information required for both training and analysis, including:

- document identifiers and raw text,
- target chemical / disease ids and names,
- all mentions of the target pair,
- sentence distance between the pair,
- `is_gold_cid` for gold supervision,
- `label_semantics` (`P` or `U`) for PU-learning.

Important preprocessing behaviour:

- composite concept ids such as `D014786|D006311` are **exploded** into separate concepts;
- mentions with concept id `-1` are dropped by default;
- sentence distance is derived from sentence spans with character-offset alignment;
- optional sentence filtering can restrict candidate pairs to local contexts.

---

## 4. Environment setup

Recommended Python version: **3.10+**

Install the main dependencies:

```bash
pip install torch transformers scikit-learn numpy pandas
```

Optional dependency for sentence splitting:

```bash
pip install spacy
```

If spaCy is unavailable, the code falls back to a regex-based sentence splitter, so this dependency is helpful but not mandatory.

---

## 5. Data preparation

### 5.1 Export document JSONL

```bash
python src/data/read_bc5cdr.py \
  --corpus-root <corpus_root> \
  --output-dir outputs/documents
```

### 5.2 Build all document-level pair candidates

```bash
python src/data/build_pair_dataset.py \
  --corpus-root <corpus_root> \
  --output-dir outputs/all_pairs
```

### 5.3 Build a sentence-distance filtered variant

This version keeps only pairs whose minimum sentence distance is at most 3.

```bash
python src/data/build_pair_dataset.py \
  --corpus-root <corpus_root> \
  --output-dir outputs/sent_le_3 \
  --sentence-limit 3
```

This filtered dataset is useful because long document contexts create heavy input truncation for transformer models.

---

## 6. Model input design

Each candidate pair is encoded as:

- a short prompt naming the pair,
- the full document text with target mentions marked.

Example prompt:

```text
chemical: aspirin disease: gastric ulcer
```

Example marked text pattern:

```text
... [CHEM] aspirin [/CHEM] ... [DIS] gastric ulcer [/DIS] ...
```

This design gives the encoder both:
- an explicit symbolic query about the pair, and
- a document context where all target mentions are highlighted.

---

## 7. Training modes

`train_baseline.py` supports the following modes through `--label-mode`:

| Mode | Description |
|---|---|
| `supervised` | Standard binary classification using `is_gold_cid` as the label. |
| `nnpu` | Non-negative PU risk minimisation using positives and unlabeled pairs. |
| `milrnm` | PU loss with bag-level aggregation and reliable negative mining. |
| `ssrpu` | Squared-hinge style PU objective with shifted negative risk. |
| `p3m` | Prototype / metric-learning-style PU objective with augmentation and mixup. |

### Label handling

- In **supervised** mode, training uses gold labels directly.
- In **PU-style** modes, the training split uses:
  - `gold_label`: the true benchmark label for evaluation only,
  - `pu_label`: `1` for `P`, `0` for `U`.
- Development and test evaluation always use **gold labels**.

---

## 8. Example training commands

### 8.1 Supervised baseline

```bash
python src/training/train_baseline.py \
  --train-path outputs/all_pairs/train_pairs.jsonl \
  --dev-path outputs/all_pairs/dev_pairs.jsonl \
  --test-path outputs/all_pairs/test_pairs.jsonl \
  --output-dir runs/pubmedbert_supervised \
  --model-name microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext \
  --epochs 5 \
  --train-batch-size 8 \
  --eval-batch-size 8 \
  --learning-rate 2e-5 \
  --max-length 256 \
  --patience 2 \
  --label-mode supervised
```

### 8.2 nnPU

```bash
python src/training/train_baseline.py \
  --train-path outputs/all_pairs/train_pairs.jsonl \
  --dev-path outputs/all_pairs/dev_pairs.jsonl \
  --test-path outputs/all_pairs/test_pairs.jsonl \
  --output-dir runs/pubmedbert_nnpu \
  --model-name microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext \
  --epochs 5 \
  --train-batch-size 8 \
  --eval-batch-size 8 \
  --learning-rate 2e-5 \
  --max-length 256 \
  --patience 2 \
  --label-mode nnpu \
  --nnpu-beta 0.0
```

### 8.3 MIL-RNM

```bash
python src/training/train_baseline.py \
  --train-path outputs/all_pairs/train_pairs.jsonl \
  --dev-path outputs/all_pairs/dev_pairs.jsonl \
  --test-path outputs/all_pairs/test_pairs.jsonl \
  --output-dir runs/pubmedbert_milrnm \
  --model-name microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext \
  --epochs 5 \
  --train-batch-size 8 \
  --eval-batch-size 8 \
  --learning-rate 2e-5 \
  --max-length 256 \
  --patience 2 \
  --label-mode milrnm \
  --nnpu-beta 0.0 \
  --mil-pseudo-negative-ratio 0.25 \
  --mil-pseudo-negative-weight 1.0 \
  --mil-pu-weight 1.0
```

### 8.4 SSR-PU

```bash
python src/training/train_baseline.py \
  --train-path outputs/all_pairs/train_pairs.jsonl \
  --dev-path outputs/all_pairs/dev_pairs.jsonl \
  --test-path outputs/all_pairs/test_pairs.jsonl \
  --output-dir runs/pubmedbert_ssrpu \
  --model-name microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext \
  --epochs 5 \
  --train-batch-size 8 \
  --eval-batch-size 8 \
  --learning-rate 2e-5 \
  --max-length 256 \
  --patience 2 \
  --label-mode ssrpu \
  --nnpu-beta 0.0 \
  --ssr-margin 0.2 \
  --ssr-shift-lambda 0.3
```

### 8.5 P3M

```bash
python src/training/train_baseline.py \
  --train-path outputs/all_pairs/train_pairs.jsonl \
  --dev-path outputs/all_pairs/dev_pairs.jsonl \
  --test-path outputs/all_pairs/test_pairs.jsonl \
  --output-dir runs/pubmedbert_p3m \
  --model-name microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext \
  --epochs 5 \
  --train-batch-size 8 \
  --eval-batch-size 8 \
  --learning-rate 2e-5 \
  --max-length 256 \
  --patience 2 \
  --label-mode p3m \
  --nnpu-beta 0.0 \
  --p3m-margin 0.2 \
  --p3m-augmentation-dropout 0.2 \
  --p3m-mixup-alpha 0.4 \
  --p3m-augmentation-weight 0.5 \
  --p3m-mixup-weight 0.5 \
  --metric-scale 20.0
```

---

## 9. Evaluation protocol

The trainer saves a best checkpoint according to **development-set F1** and then re-evaluates the best model on dev and test.

Threshold selection is done on the dev set. In the final version, threshold search uses:

1. highest F1,
2. then highest MCC,
3. then closeness of predicted positive rate to the expected class prior,
4. then closeness of threshold to 0.5.

This is stricter and more stable than using a fixed threshold alone.

### Reported metrics

- precision
- recall
- F1
- specificity
- accuracy
- balanced accuracy
- MCC
- AUROC
- average precision / AUPR
- Brier score
- ECE
- predicted positive rate
- precision@true-k / recall@true-k
- precision@prior-k / recall@prior-k

---

## 10. Saved outputs

Each run directory contains the main artefacts needed for reproducibility:

- `train_config.json`
- `best_model.pt`
- `best_dev_selection.json`
- `metrics_summary.json`
- `dev_predictions.json`
- `test_predictions.json`
- `dev_predictions_best.json`
- `tokenizer/`

`patch_common_metrics_from_predictions.py` can be used to recompute a common metric set from saved prediction files when comparing historical runs.

---

## 11. Main experimental findings

### 11.1 Baseline result on all document-level pairs

Using the original all-pairs dataset with the earlier baseline setting, the supervised PubMedBERT model achieved:

| Dataset | Dev F1 | Test F1 | Dev AUPR | Test AUPR |
|---|---:|---:|---:|---:|
| `all_pairs` | 0.623 | 0.621 | 0.665 | 0.634 |

### 11.2 Sentence-distance filtering helps

Restricting candidates to **sentence distance ≤ 3** improved performance over the unrestricted version:

| Dataset | Dev F1 | Test F1 | Dev AUPR | Test AUPR |
|---|---:|---:|---:|---:|
| `sent_le_3` | 0.680 | 0.659 | 0.730 | 0.689 |

This supports the intuition that many useful CID cues are local, while long contexts introduce noise and truncation.

### 11.3 Controlled PU strategy comparison (`all_pairs`, `max_length=256`, batch size 8)

| Method | Dev F1 | Test F1 |
|---|---:|---:|
| Supervised | **0.698** | **0.676** |
| nnPU | 0.696 | 0.667 |
| SSR-PU | 0.605 | 0.573 |
| MIL-RNM | 0.586 | 0.568 |
| P3M | 0.568 | 0.556 |

### 11.4 Interpretation

The final experiments suggest three key conclusions:

- A **strong supervised baseline remains very competitive** on BC5CDR pair classification.
- Among the implemented PU variants, **nnPU is the strongest and closest to the supervised baseline**.
- More complex PU objectives in the current implementation do **not** outperform the supervised model, which indicates that optimisation difficulty and noisy unlabeled assumptions remain substantial challenges.

---

## 12. Analysis findings from the notebook

### 12.1 Truncation is a serious issue

For the `all_pairs` dataset with `max_length=256`, the notebook reports:

- **overall truncation rate:** 72.9%
- truncation for distance `>=4`: **85.8%**

This strongly motivates the sentence-distance filtered dataset and explains why shorter-context settings are often easier to model.

### 12.2 PU can recover some missed positives, but at a cost

In the supervised-vs-PU error comparison on test predictions:

- **supervised wrong, PU right:** 114 cases
- **PU wrong, supervised right:** 191 cases

Among the 114 cases corrected by PU, the positive rate is relatively high and the average sentence distance is shorter, showing that PU sometimes helps recover local positives that the supervised model underestimates. However, the larger number of new PU errors explains why overall F1 still drops relative to the supervised baseline.

---

## 13. Reproducibility notes

- Random seed is fixed in training (`seed=42` by default).
- The code automatically adds marker tokens to the tokenizer vocabulary.
- Dev and test are always evaluated with **gold labels**, even when the training objective is PU-style.
- `class_prior` defaults to the observed positive fraction in the training split unless explicitly overridden.
- Early stopping is controlled by dev-set F1 with configurable patience.

---

## 14. Limitations

This project is intentionally focused and does not yet include:

- cross-validation or multiple random-seed averaging,
- a fully packaged VPU implementation inside `src/`,
- document chunking / long-context encoders to reduce truncation,
- explicit hard-negative mining beyond the current PU variants,
- joint mention-level and document-level modelling.

These are natural directions for future improvement.

---

## 15. Summary

This repository delivers a complete and reproducible **BC5CDR relation extraction pipeline** from raw PubTator files to pair-level training and evaluation. The final version goes beyond a simple baseline by integrating **PU-learning objectives**, **richer metrics**, and **analysis tools**. Empirically, the results show that:

- context filtering is highly beneficial,
- nnPU is the most promising implemented PU variant,
- but a carefully tuned supervised PubMedBERT baseline is still the strongest overall model in the current study.

