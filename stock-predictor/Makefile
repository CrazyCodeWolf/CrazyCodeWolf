 POETRY=poetry
 RUN=$(POETRY) run

 install:
 	$(POETRY) install

 lint:
 	$(RUN) ruff check src tests
 	$(RUN) black --check src tests
 	$(RUN) isort --check src tests

 fmt:
 	$(RUN) black src tests
 	$(RUN) isort src tests

 test:
 	$(RUN) pytest

 ingest:
 	$(RUN) python -m src.cli ingest --symbols-file symbols.txt --end $$(date +%Y-%m-%d)

 featurize:
 	$(RUN) python -m src.cli featurize --symbols-file symbols.txt --config configs/data.yaml

 train-batch:
 	$(RUN) python -m src.cli train-batch --batch-index 1

 refine-batch:
 	$(RUN) python -m src.cli refine-batch --batch-index 2 --warm-start-from v1

 evaluate:
 	$(RUN) python -m src.cli evaluate --on nasdaq --start 2025-01-01 --end 2025-03-31

 predict:
 	$(RUN) python -m src.cli predict --symbol QQQ --horizon 1d
