# TrustLens — common tasks.
#
# On Windows without `make`, every target is a one-line command you can paste
# into PowerShell; the recipe body is the command.

PYTHON ?= python
PIP    ?= $(PYTHON) -m pip
NPM    ?= npm

.DEFAULT_GOAL := help
.PHONY: help setup setup-full doctor datasets check instrument audit \
        contamination ablation cross-dataset annotate reports reproduce \
        serve frontend frontend-build test test-live ci-check cov lint clean clean-data

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

# --- setup -----------------------------------------------------------------

setup: ## Install core Python dependencies
	$(PIP) install -r requirements.txt

setup-full: setup ## Also download the spaCy English model
	$(PYTHON) -m spacy download en_core_web_sm

doctor: ## Report config, optional dependencies, instrument and catalogue
	$(PYTHON) -m src.cli doctor

# --- datasets ---------------------------------------------------------------

datasets: ## List the catalogue and what each corpus supports
	$(PYTHON) -m src.cli datasets list

check: ## Verify one corpus against its capability declaration: make check DATASET=amazon_fine_food
	$(PYTHON) -m src.cli datasets check $(DATASET)

# --- the instrument ----------------------------------------------------------

instrument: ## Train every model once (reference corpus, injection, both branches, calibration)
	$(PYTHON) -m src.cli instrument build

# --- audits -----------------------------------------------------------------

audit: ## Audit one corpus: make audit DATASET=amazon_fine_food SAMPLE=10000
	$(PYTHON) -m src.cli audit $(DATASET) --sample $(or $(SAMPLE),10000)

# --- experiments -------------------------------------------------------------

contamination: ## §8.1 — inject at known rates and check Δ recovers them
	$(PYTHON) -m src.cli contamination

ablation: ## §8.2 — retrain with each family removed in turn
	$(PYTHON) -m src.cli ablation

cross-dataset: ## SPEC_v3 §5 — audit every corpus and compare them
	$(PYTHON) -m src.cli cross-dataset

annotate: ## §8.3 — draw the manual annotation sample and guideline
	$(PYTHON) -m src.cli annotation-sample

reports: ## Rebuild reports/RESULTS.md from whatever has been run
	$(PYTHON) -m src.cli results

reproduce: ## Everything in reports/, in order (hours: it retrains and re-audits)
	$(PYTHON) -m src.cli reproduce

# --- services ---------------------------------------------------------------

serve: ## Run the API on http://127.0.0.1:8000
	$(PYTHON) -m src.cli serve --reload

frontend: ## Run the dashboard on http://localhost:5173
	cd frontend && $(NPM) run dev

frontend-build: ## Production build of the dashboard
	cd frontend && $(NPM) install && $(NPM) run build

# --- quality ----------------------------------------------------------------

test: ## Run the offline test suite
	$(PYTHON) -m pytest -q

test-live: ## Run only the tests that hit the network
	$(PYTHON) -m pytest -q -m live

ci-check: ## Run CI's checks on a clean copy with core deps only (do this before pushing)
	$(PYTHON) -m scripts.ci_check

cov: ## Coverage on src/features and src/aggregation (§2 requires >= 70%)
	$(PYTHON) -m pytest --cov=src/features --cov=src/aggregation --cov-report=term-missing --cov-report=html

lint: ## Static checks
	$(PYTHON) -m pyflakes src tests scripts

# --- housekeeping -----------------------------------------------------------

clean: ## Remove caches and build artefacts
	$(PYTHON) -c "import shutil,pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
	$(PYTHON) -c "import shutil; shutil.rmtree('.pytest_cache', ignore_errors=True); shutil.rmtree('htmlcov', ignore_errors=True)"

clean-data: ## Remove everything generated. Downloads and models are rebuilt from scratch.
	$(PYTHON) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['data/cache','data/processed','data/runs','data/external','models']]"
