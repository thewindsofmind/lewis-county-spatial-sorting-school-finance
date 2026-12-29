PYTHON ?= .venv/Scripts/python.exe

.PHONY: all ingest rake benchmarks demographic seek commuting audit hindcast equilibrium figures manuscript test clean

all: ingest rake benchmarks demographic seek commuting audit hindcast equilibrium figures manuscript test

ingest:
	$(PYTHON) -m src.data_ingest

rake:
	$(PYTHON) -m src.ipf_raking

benchmarks:
	$(PYTHON) -m src.frontier_benchmarks

demographic:
	$(PYTHON) -m src.demographic_sorting_engine

seek:
	$(PYTHON) -m src.seek_fiscal_loop

commuting:
	$(PYTHON) -m src.commuting_shed_spatial

audit:
	$(PYTHON) -m src.historical_outer_ring_audit

hindcast:
	$(PYTHON) -m src.historical_hindcast

equilibrium:
	$(PYTHON) -m src.equilibrium_and_policy_control

figures:
	$(PYTHON) -m src.generate_figures

manuscript:
	$(PYTHON) -m src.build_manuscript

test:
	$(PYTHON) -m pytest tests/test_invariants.py

clean:
	rm -rf outputs/*.json outputs/*.csv figures/*.png paper/*.aux paper/*.log
