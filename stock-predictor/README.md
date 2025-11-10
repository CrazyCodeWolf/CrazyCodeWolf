 # Stock Predictor

Ett komplett tvåstegsaktiesystem som prioriterar NASDAQ-indexet. Projektet använder DuckDB för datalagring, Hydra-konfigurationer och MLflow för experimentloggning. Pipeline:

1. Historik hämtas och lagras tidsrent.
2. Features byggs per ticker med säsongsdekomposition, tekniska indikatorer och kalenderegenskaper.
3. **Modell A** (riktning) tränas först.
4. **Modell B** (pris) distillerar Modell A och producerar kvantilprognoser.
5. Båda modellerna tränas i batcher om 300 tickers och kan finjusteras inkrementellt.

## Kom igång

### Setup

```bash
cd stock-predictor
poetry install
poetry shell
```

Initiera MLflow och DuckDB-kataloger:

```bash
mkdir -p data/raw data/features data/artifacts db
```

### Konfiguration

Standardkonfigurationer finns i `configs/`. Anpassa YAML-filerna eller använd Hydra-override, t.ex.:

```bash
poetry run python -m src.cli train-batch --config-name default train.batch_size=256
```

## Datainhämtning

1. Lista tickers i en fil (`symbols.txt`).
2. Kör CLI:

```bash
poetry run python -m src.cli ingest --symbols-file symbols.txt --end 2024-12-31
```

Detta skriver till DuckDB (`db/market.duckdb`) och uppdaterar `meta`-tabellen.

## Feature-byggning

```bash
poetry run python -m src.cli featurize --symbols-file symbols.txt --config configs/data.yaml
```

Funktioner lagras i DuckDB och Parquet under `data/features`. Ett manifest (`feature_manifest.json`) sparas i `data/artifacts`.

## Träning & finjustering

### Första batchen (tickers 1–300)

```bash
poetry run python -m src.cli train-batch --batch-index 1 --config-name default
```

Ger `v1`-artefakter (`model_a_v1.*`, `model_b_v1.*`, scalers, manifest) i `data/artifacts` och loggar resultat i MLflow.

### Andra batchen (tickers 301–600)

```bash
poetry run python -m src.cli refine-batch --batch-index 2 --warm-start-from v1
```

Finjusterar modellerna med replay-buffert från batch 1 och sparar `v2`.

## Utvärdering

Holdout-evaluering över NASDAQ-index och övriga tickers:

```bash
poetry run python -m src.cli evaluate --on nasdaq --start 2025-01-01 --end 2025-03-31
```

Ingen ny data laddas. Rapport med AUC/Brier/F1 (Modell A), MAE/RMSE/quantiles (Modell B), samt Sharpe/Hit/MaxDD. NASDAQ-rapporten finns som separat sektion/logg i MLflow.

## Prediktion (senaste data först)

```bash
poetry run python -m src.cli predict --symbol QQQ --horizon 1d
```

Kommandot hämtar senast osedda priser, uppdaterar en temporär holdout-tabell, transformerar med sparade scalers och producerar riktning + kvantilprognoser. Data skrivs inte tillbaka till träningssetet förrän eval är klar.

## Tester

```bash
poetry run pytest
```

Tester inkluderar:

- `test_leakage.py`: säkerställer att scalers endast fit:as på train.
- `test_splits.py`: validerar tidsren split + embargo.
- `test_features.py`: kontrollerar att rullande fönster inte läcker framtid.
- `test_end_to_end.py`: minipipeline på 3 tickers med syntetisk data.

## MLflow

MLflow startas automatiskt (lokal filbackend under `data/artifacts/mlruns`). Se resultat via:

```bash
poetry run mlflow ui --backend-store-uri file:./data/artifacts/mlruns
```

## NASDAQ-fokus

- `configs/data.yaml` innehåller `index_symbol` (`^IXIC`).
- `evaluate` genererar en särskild rapport och grafer för indexsymbolen.
- `predict` prioriterar indexet när `--symbol` matchar `index_symbol`.

## Vidare arbete

- Lägg till fler tickers genom ny `symbols.txt` och kör `ingest` + `featurize`.
- Anpassa modeller via `configs/model_a.yaml` och `configs/model_b.yaml`.
- Schema-ändringar hanteras i `src/data/schema.py` med migreringssteg.
