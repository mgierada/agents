# 🧹 Gallery cleanup

> Audit a logo-identification gallery with cheap rules + a VLM judge + your labels,
> then write a **refined gallery** and **clean detector labels**. Source files are never touched.

<p align="center">
  <img src="img/ui-crops.jpg" alt="Gallery Audit UI: crop grid with before / judge / after per crop" width="900">
</p>

**Full run on the real gallery:** 1,015,913 crops, every one judged, **≈ $46** of VLM spend
(Claude Haiku 5.5 on Bedrock). Result: 551k kept · 61k relabelled · 284k dropped from the
gallery · 96k unrecognisable · 24k not a logo.

---

## How it works

```mermaid
flowchart LR
    G[(logo-audit gallery<br/>analysis.parquet · crops/ · labels)] --> I

    subgraph run ["agent_audit/RUN/"]
        I["<b>init</b><br/>subset · flags · priority"] --> R["<b>review</b><br/>VLM judges montages"]
        R --> S["<b>resolve</b><br/>one decision per crop"]
        U["<b>ui</b><br/>your labels · overrides"] --> S
    end

    S --> F["<b>refine</b><br/>new gallery dir"]
    S --> C["<b>clean-labels</b><br/>detector labels"]
    F --> H["hf-models<br/>logo-audit-analyze"]
```

| Step | What happens | Writes |
|---|---|---|
| **init** | Picks crops (all, subset or calibration sample), computes deterministic flags, ranks brands | `crops.parquet` `flags.parquet` `priority.csv` |
| **review** | Groups crops per (brand, embedding cluster), sends montages to the judge. Resumable, budget-cappable | `judgements.jsonl` `montages/` `review_log.jsonl` |
| **resolve** | `your label > hard flag > judge verdict > pending` | `decisions.parquet` `brand_changes.csv` `new_class_candidates.csv` |
| **refine** | Keeps `keep` + `relabel` crops under their new brand, slices embeddings, symlinks `crops/` | `<new_gallery>/` next to the source |
| **clean-labels** | Label files minus `not_a_logo` / `duplicate` boxes (configurable) | `<name>/labels_with_pseudo/` |

### 1 · Flags — cheap, deterministic

**Hard** flags remove a crop before any VLM call: `small`, `low_blur`, `empty`, `unreadable`,
`duplicate`, `out_of_bounds`. **Soft** flags only inform review: `conflicting_label`,
`extreme_aspect`, `low_blur_rel`, `low_contrast`, `too_dark`, `too_bright`, `missing_label`.

### 2 · Review — one image, sixteen verdicts

<img align="right" src="img/montage.jpg" alt="Montage: 4 reference crops above 16 numbered crops to judge" width="300">

Each judge call is one montage: up to **4 reference crops** of the brand (not judged) above up
to **16 numbered crops** to review. The judge returns per crop:

- `brand_match` · `different_brand` · `unrecognisable` · `not_a_logo`
- visible text, the brand actually shown, confidence

The target list lives in the prompt-cached system prompt, so Claude calls cost ~$0.0003 on a
cache hit. Small clusters are pooled per brand (64k calls instead of 134k on the full gallery).
`review` runs 16 calls in parallel, skips crops already judged, and stops cleanly on Ctrl-C.

<br clear="right">

### 3 · Resolve — decisions you can trust

A `different_brand` verdict takes a crop **out** of its brand, but one judge alone does not get
to name the new one (right brand only ~60% of the time in calibration). Those crops become
`suggested_relabel` and turn into `relabel` when you confirm them in the UI, a second judge
agrees, or you pass `--trust-judge-relabels`. Brands not on the target list are never invented:
they land in `new_class_candidates.csv`.

<p align="center">
  <img src="img/ui-relabels.jpg" alt="Relabel view: before brand, judge verdict, after brand" width="900">
</p>

### 4 · Brand stats — where the labels are wrong

<p align="center">
  <img src="img/ui-brand-stats.jpg" alt="Brand stats: VLM agreement overall and per brand" width="900">
</p>

---

## Quick start

```bash
make install
make help                       # every target
```

The Makefile defaults `GALLERY`, `TARGETS`, `RUN` and `JUDGE`; override any of them inline.

### Calibrate first (300 hand-labelled crops)

```bash
make gallery-calib RUN=calib                                       # stratified sample
make gallery-ui RUN=calib                                          # label with keys 1-4
make gallery-review RUN=calib JUDGE=bedrock-converse:global.anthropic.claude-haiku-5-5
make gallery-calibrate RUN=calib                                   # judge + flag precision
make gallery-plot RUN=calib                                        # PNG charts in calib/plots/
```

### Pilot → full run

```bash
make gallery-pilot-run RUN=pilot                    # top 20 brands
make gallery-review RUN=pilot ARGS="--max-units 200"

make gallery-full                                   # RUN=full: whole gallery
make gallery-review                                 # re-run to resume
make gallery-resolve ARGS="--min-confidence medium"
make gallery-ui                                     # http://127.0.0.1:8765
```

### Ship the result

```bash
make gallery-refine NAME=clean-submodel1-crops                       # refined gallery
make gallery-clean-labels NAME=clean-labels ARGS="--drop-flags duplicate,small"
```

Then recompute kNN outputs in hf-models:

```bash
uv run hf_models/data_processing/fiftyone/main.py logo-audit-analyze <path>/clean-submodel1-crops
```

### Without make

```bash
G="--gallery-dir ../hf-models/pre_processed/<audit dir>"
T="--target-list ../hf-models/hf_models/data_processing/target_lists/target_logos_2024-11-25.txt"

uv run cleanup gallery init    --run top20 $G $T --top-brands 20
uv run cleanup gallery review  --run top20 $G $T --judge claude:claude-haiku-5-5 --max-units 50
uv run cleanup gallery resolve --run top20 $G $T
uv run cleanup gallery ui      --run top20 $G $T
```

---

## Judges

| Spec | Backend |
|---|---|
| `claude:<model>` | Anthropic API (`ANTHROPIC_API_KEY`) |
| `bedrock:<model>` | Claude on Bedrock (Anthropic-compatible endpoint) |
| `bedrock-converse:<model>` | Any Bedrock vision model, e.g. `global.anthropic.claude-haiku-5-5`, `qwen.qwen3-vl-235b-a22b` |
| `openai:<model>` | OpenAI or compatible server (`OPENAI_BASE_URL`) |
| `ollama:<model>` | Local Ollama, free (lower `--workers`) |

## UI cheatsheet

| Key | Action | Key | Action |
|---|---|---|---|
| `1` | brand match | `a` | accept suggested relabel |
| `2` | different brand | `r` | second opinion from another VLM |
| `3` | unrecognisable | `h` | crop history |
| `4` | not a logo | `0` | clear your label |

Header buttons **Resolve** and **Refine gallery** run in the background; the **Cost** tab shows
estimated spend per run from `review_log.jsonl`.

> Full option reference (subsets, flag thresholds, Bedrock auth, stopping/resuming, pricing):
> see the [main README](../../README.md#gallery-audit-cleanup-gallery).
