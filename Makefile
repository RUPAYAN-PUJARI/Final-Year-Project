# TrustLens — common tasks.
#
# On Windows without `make`, every target is a one-line command you can paste
# into PowerShell; the recipe body is the command.

PYTHON ?= python
PIP    ?= $(PYTHON) -m pip
NPM    ?= npm

.DEFAULT_GOAL := help
.PHONY: help setup setup-full data split sentiment features credibility score \
        pipeline contamination ablation calibration annotate serve frontend \
        frontend-build test cov lint doctor clean clean-data reports

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

# --- setup -----------------------------------------------------------------

setup: ## Install core Python dependencies
	$(PIP) install -r requirements.txt

setup-full: setup ## Also download the spaCy English model
	$(PYTHON) -m spacy download en_core_web_sm

doctor: ## Report config and which optional dependencies are present
	$(PYTHON) -m src.cli doctor

# --- pipeline --------------------------------------------------------------

data: ## Phase 1 — build/load the corpus and write the ingestion report
	$(PYTHON) -m src.cli ingest

split: ## Phase 2 — reviewer-disjoint three-way split
	$(PYTHON) -m src.cli split

sentiment: ## Phase 3 — train sentiment, score the corpus, compare baselines
	$(PYTHON) -m src.cli train-sentiment
	$(PYTHON) -m src.cli score-sentiment
	$(PYTHON) -m src.cli eval-sentiment

features: ## Phases 4-5 — build the feature matrix
	$(PYTHON) -m src.cli build-features

credibility: ## Phase 6 — both branches, fusion, isotonic calibration
	$(PYTHON) -m src.cli train-credibility

score: ## Phase 7 — attach s and w to every review
	$(PYTHON) -m src.cli score

pipeline: ## Run every phase in order
	$(PYTHON) -m src.cli pipeline

# --- experiments -----------------------------------------------------------

contamination: ## Phase 8 — the central experiment
	$(PYTHON) -m src.cli contamination

ablation: ## Phase 9 — retrain with each family removed
	$(PYTHON) -m src.cli ablation

calibration: ## Regenerate ECE and the reliability diagram
	$(PYTHON) -m src.cli calibration-report

annotate: ## Draw the manual annotation sample (§8.3)
	$(PYTHON) -m src.cli annotation-sample

reports: contamination ablation calibration ## Regenerate every experiment output

# --- services --------------------------------------------------------------

serve: ## Run the API on http://127.0.0.1:8000
	$(PYTHON) -m src.cli serve --reload

frontend: ## Run the dashboard on http://localhost:5173
	cd frontend && $(NPM) run dev

frontend-build: ## Production build of the dashboard
	cd frontend && $(NPM) install && $(NPM) run build

# --- quality ---------------------------------------------------------------

test: ## Run the test suite
	$(PYTHON) -m pytest -q

cov: ## Coverage on src/features and src/aggregation (§2 requires >= 70%)
	$(PYTHON) -m pytest --cov=src/features --cov=src/aggregation --cov-report=term-missing --cov-report=html

# --- housekeeping ----------------------------------------------------------

clean: ## Remove caches and build artefacts
	$(PYTHON) -c "import shutil,pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
	$(PYTHON) -c "import shutil; shutil.rmtree('.pytest_cache', ignore_errors=True); shutil.rmtree('htmlcov', ignore_errors=True)"

clean-data: ## Remove generated data and models — everything is reproducible
	$(PYTHON) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['data/interim','data/processed','data/external','models']]"
