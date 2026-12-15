DATA ?= data/raw
OUT  ?= data/clean
# VLM  ?= qwen2.5vl:7b
VLM  ?= qwen3-vl:4b
SCOPE ?= borderline
# gallery audit
GALLERY ?= ../highfive-models/pre_processed/logo_audit_batches_1-10_17-31_with_pseudolabels__2024-11-22__distill-8baece-c0.7
TARGETS ?= ../highfive-models/highfive_models/data_processing/target_lists/target_logos_2024-11-25.txt
# RUN ?= calib
# RUN ?= pilot
RUN ?= full
# JUDGE ?= bedrock-converse:qwen.qwen3-vl-235b-a22b
JUDGE ?= bedrock-converse:global.anthropic.claude-haiku-5-5
# JUDGE ?= ollama:qwen2.5vl:7b
# JUDGE ?= openai:gpt-6-astra
# JUDGE ?= ollama:qwen3-vl:4b
# JUDGE ?= bedrock:claude-haiku-5-5
# JUDGE ?= claude:claude-haiku-5-5
# JUDGE ?= claude:claude-opus-5-5
# NAME is required by targets writing a new dir next to the gallery.
require-name = $(if $(NAME),,$(error NAME is required, e.g. make $@ NAME=<new dir name>))
GARGS = --gallery-dir $(GALLERY) --target-list $(TARGETS)
# detection eval: IMAGE (path or URL), PREDS="hi=a.json lo=b.json"
DRUN ?= det
DJUDGE ?= claude:claude-haiku-5-5
THRESHOLD ?= 0.25
# regression: SUITE, PRESET (regress_presets.toml), URI, TAG; REF / TGT entry aliases
SUITE ?= submodel_1
RJUDGE ?= claude:claude-haiku-5-5
DPREDS = $(foreach p,$(PREDS),--pred $(p))

.DEFAULT_GOAL := help
.PHONY: help install run dry-run run-vlm ollama-serve ollama-pull graph stats lint format typecheck test check clean clean-output \
	deteval-init deteval-review deteval-sweep deteval-report deteval-run ui \
	regress-predict regress-review regress-report \
	gallery-calib gallery-review gallery-resolve gallery-calibrate gallery-plot gallery-refine gallery-clean-labels

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

install: ## Create venv and install deps (incl. dev)
	uv sync

run: ## Run cleanup: DATA -> OUT
	uv run cleanup run --data-dir $(DATA) --output-dir $(OUT)

dry-run: ## Assess DATA and write report only
	uv run cleanup run --data-dir $(DATA) --output-dir $(OUT) --dry-run

run-vlm: ## Run cleanup with a VLM judge (VLM=claude:claude-opus-5-5|ollama:qwen2.5vl:7b, SCOPE=...)
	uv run cleanup run --data-dir $(DATA) --output-dir $(OUT) --judge-model $(VLM) --judge-scope $(SCOPE)

gallery-full: ## Create gallery for the full dataset
	uv run cleanup gallery init --run $(RUN) $(GARGS)

gallery-pilot-run: ## Pilot run to smoke test all is fine
	uv run cleanup gallery init --run $(RUN) $(GARGS) --top-brands 20

gallery-calib: ## Gallery: new run RUN with a 300-crop calibration sample
	uv run cleanup gallery init --run $(RUN) $(GARGS) --calibration-sample 300

gallery-review: ## Gallery: VLM review of RUN (JUDGE=..., ARGS="--max-units 20")
	uv run cleanup gallery review --run $(RUN) $(GARGS) --judge $(JUDGE) $(ARGS)

gallery-resolve: ## Gallery: decisions + before/after for RUN
	uv run cleanup gallery resolve --run $(RUN) $(GARGS) $(ARGS)

gallery-calibrate: ## Gallery: judge/flag precision vs your labels in RUN
	uv run cleanup gallery calibrate --run $(RUN) $(GARGS)

gallery-refine: ## Gallery: new gallery dir NAME from RUN's resolved decisions
	$(require-name)
	uv run cleanup gallery refine --run $(RUN) --name $(NAME) $(GARGS)

gallery-clean-labels: ## Gallery: detector labels dir NAME from RUN (ARGS="--drop-flags duplicate")
	$(require-name)
	uv run cleanup gallery clean-labels --run $(RUN) --name $(NAME) $(GARGS) $(ARGS)

gallery-plot: ## Gallery: calibration charts (PNG) into RUN/plots/
	uv run cleanup gallery plot --run $(RUN) $(GARGS)

deteval-init: ## Det eval: new run DRUN from IMAGE and PREDS="a=x.json b=y.json"
	uv run cleanup deteval init --run $(DRUN) --image $(IMAGE) $(DPREDS)

deteval-review: ## Det eval: VLM verdict per object (DJUDGE=..., ARGS="--sweep --rejudge")
	uv run cleanup deteval review --run $(DRUN) --judge $(DJUDGE) $(ARGS)

deteval-sweep: ## Det eval: whole-image pass for logos outside every box (DJUDGE=...)
	uv run cleanup deteval sweep --run $(DRUN) --judge $(DJUDGE)

deteval-report: ## Det eval: TP/FP/FN/TN report at THRESHOLD (ARGS="--fail-under-precision 0.8")
	uv run cleanup deteval report --run $(DRUN) --threshold $(THRESHOLD) $(ARGS)

deteval-run: ## Det eval for CI: init + review + report (IMAGE, PREDS, ARGS for gates)
	uv run cleanup deteval run --run $(DRUN) --image $(IMAGE) $(DPREDS) --judge $(DJUDGE) \
		--threshold $(THRESHOLD) $(ARGS)

regress-predict: ## Regression: run URI with PRESET over SUITE as a new entry (TAG=...)
	uv run cleanup regress predict --suite $(SUITE) --preset $(PRESET) --mlflow-model-uri $(URI) \
		$(if $(TAG),--tag $(TAG),) $(ARGS)

regress-review: ## Regression: VLM verdicts on every image of SUITE (RJUDGE=..., ARGS="--sweep")
	uv run cleanup regress review --suite $(SUITE) --judge $(RJUDGE) $(ARGS)

regress-report: ## Regression: report of SUITE, TGT vs REF (RTHR="yolov8=0.3 rfdetr=0.1")
	uv run cleanup regress report --suite $(SUITE) $(if $(RTHR),$(foreach t,$(RTHR),--threshold $(t)),) \
		$(if $(REF),--reference $(REF),) $(if $(TGT),--target $(TGT),)

ui: ## UI on http://127.0.0.1:8765: gallery cleanup (GALLERY, RUN), detection eval or regression
	uv run cleanup ui --run $(RUN) $(GARGS)

ollama-serve: ## Start local Ollama server
	ollama serve

ollama-pull: ## Download the VLM model
	ollama pull $(VLM)

graph: ## Write pipeline graph as Mermaid to graph.mmd
	uv run cleanup graph > graph.mmd
	@echo "wrote graph.mmd"

stats: ## Count images/labels in DATA and OUT
	@for d in $(DATA) $(OUT); do \
		echo "$$d: images=$$(find $$d/images -type f 2>/dev/null | wc -l | tr -d ' ')" \
			"labels=$$(find $$d/labels -name '*.txt' 2>/dev/null | wc -l | tr -d ' ')"; \
	done

lint: ## Ruff lint
	uv run ruff check .

format: ## Ruff format + autofix
	uv run ruff format .
	uv run ruff check . --fix

lint-fix: ##@ attempt to fix all fixable linting issues
	uv run ruff check --fix

typecheck: ## ty type check
	uv run ty check

test: ## Run pytest
	uv run pytest

check: lint typecheck test ## Lint, typecheck, test

clean: ## Remove caches
	find . -type d \( -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache \) -prune -exec rm -rf {} +

clean-output: ## Delete OUT directory
	rm -rf $(OUT)

#TODO: Add plots filtering out flags
