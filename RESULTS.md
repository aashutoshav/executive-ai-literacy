# AI Literacy Coding — Results

## 1. Best Pipeline (`n=80` held-out TEST, re-annotated `data/coding_n480_reannotated.csv`)

**Gemma 4 12B-it LoRA** (`prompt v7`, `outputs/preds_lora_12b_v7_ft80.csv`) for Critical, Applied, and Governance, paired with the **5-fold CV `12B` LoRA ordinal classifier** (`prompt v8`, `outputs/preds_cls_conc_12b_v8_p85_5f.csv`) for Conceptual (`257 train+val / 80 held-out test` from `data/split_n337_ft80.csv`). Compared side by side with the Human vs Human benchmark (`n=42` overlapping cases):

| Dimension | Model linear κ | Human linear κ | Model quad κ | Human quad κ | Model α | Human α | Model exact | Human exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Conceptual *(v8 5-fold)* | .540 | .817 | .568 | .824 | .592 | .848 | 77.5% (62/80) | 90.5% (38/42) |
| Critical *(12B LoRA)* | **.699** | .700 | **.741** | .674 | **.775** | .711 | 82.5% (66/80) | 83.3% (35/42) |
| Applied *(12B LoRA)* | **.767** | .824 | **.810** | .806 | **.791** | .830 | 85.0% (68/80) | 90.5% (38/42) |
| Governance *(12B LoRA)* | .616 | .705 | .637 | .784 | .666 | .751 | **81.2% (65/80)** | 81.0% (34/42) |
| Overall four-dimension average | **.706** | .738 | **.881** | .846 | **.881** | .858 | 42.5% (34/80) | 61.9% (26/42) |

Overall average (`n=80` TEST): ICC(A,1) = **.882** (Human benchmark: `.849`). Mean absolute difference = **0.138** points on the 0–2 scale (Human benchmark: `0.143`). *(Standalone `12B` LoRA without 5-fold Conceptual: Conceptual α = `.452` / `72.5%` exact, Overall α = `.875`, ICC = `.879`, Joint = `38.8%`, MAD = `0.138`.)*

---

## 2. Unified 5-Fold Cross-Validation (`n=337` out-of-sample) — `12B` LoRA (`prompt v9`)

Single unified model config evaluated out-of-sample across all `337` re-annotated calls (`data/coding_n337_reannotated.csv`, `data/split_n337_cv5.csv`; `outputs/preds_lora_12b_v9_cv5_f0..4.csv`, `~270` train+val / `~67` held-out test per fold):

| Dimension | Linear κ | Quad κ | Pooled α *(n=337)* | Fold α (Mean ± Std) | Exact agreement |
|---|---:|---:|---:|---:|---:|
| Conceptual | .402 | .496 | .497 | `.485 ± .071` | 63.8% (215/337) |
| Critical | .579 | .667 | .659 | `.657 ± .050` | 72.4% (244/337) |
| Applied | **.699** | **.758** | **.768** | `.764 ± .032` | 80.1% (270/337) |
| Governance | .613 | .674 | **.695** | `.699 ± .077` | 78.3% (264/337) |
| Overall four-dimension average | .622 | .821 | **.832** | `.825 ± .048` | 31.2% (105/337) |

Overall average (`n=337` 5-fold OOF): ICC(A,1) = **.822**. Mean absolute difference = **0.202** points on the 0–2 scale.

---

## 3. Best Non-LoRA (Prompting-Only) Baselines

| Dimension | `31B v5` zero-shot (`n=200` TEST, `n=100`) Lin κ / α | `31B v6` zero-shot (`n=337` TEST, `n=168`) Lin κ / α |
|---|---:|---:|
| Conceptual | **.476 / .612** | .334 / .452 |
| Critical | .444 / .491 | **.551 / .624** |
| Applied | **.563 / .665** | .552 / .621 |
| Governance | .470 / .497 | **.589 / .644** |
| Overall avg (α / ICC) | .771 / .759 | **.780 / .776** |

*(On the older `n=143` file `data/coding.csv`, Gemma 4 12B-it `prompt v4` zero-shot reached `.711` overall α on all 143 and `.663` on TEST `n=73`.)*

---

## 4. Human Benchmark (`n=42` overlapping cases)

| Dimension | Linear κ | Quad κ | Ordinal α | Exact agreement |
|---|---:|---:|---:|---:|
| Conceptual | .817 | .824 | .848 | 90.5% (38/42) |
| Critical | .700 | .674 | .711 | 83.3% (35/42) |
| Applied | .824 | .806 | .830 | 90.5% (38/42) |
| Governance | .705 | .784 | .751 | 81.0% (34/42) |
| Overall four-dimension average | .738 | .846 | .858 | 61.9% (26/42) |

Overall average: ICC(A,1) = **.849** (95% bootstrap CI `.695–.942`). Mean absolute difference = `0.143`.

---

## Methods & Metrics Key

- **Models:** Google Gemma 4 instruction-tuned models (`12B-it` and `31B-it`), evaluated with zero-shot/few-shot prompting (`v3`–`v9`), BF16 LoRA (`train_lora.py`, `r=16, alpha=32`), and class-weighted 5-fold LoRA ordinal classification (`train_lora_cls.py`).
- **Metrics:**
  - **Linear / Quadratic weighted κ:** chance-corrected agreement (off by 1 counts half / quarter as bad as off by 2).
  - **Ordinal Krippendorff's α:** chance-corrected reliability for ordered scores.
  - **Exact agreement:** share of identical scores (`k/n`; on overall, all four dimensions must match).
  - **ICC(A,1):** absolute agreement on the four-dimension mean, single rater.

All older runs, splits, ensembles, and reproduction commands: [EXHAUSTIVE.md](EXHAUSTIVE.md).
