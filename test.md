
**Pełny bieg SIWY 3.2 (`configs/full.yaml`, 200 tekstów) na lokalnej karcie NVIDIA**

**Wymagania**
- Karta NVIDIA z co najmniej 8 GB VRAM (sprawdzony był T4 z 16 GB) i aktualny sterownik. W `nvidia-smi`, w prawym górnym rogu, powinno być "CUDA Version" co najmniej 13.0.
- `git` oraz [uv](https://docs.astral.sh/uv/getting-started/installation/). Pythona 3.11 uv pobierze sam.
- Około 15 GB miejsca na dysku: środowisko z torch CUDA i modele z Hugging Face (około 4 GB).
- Konto W&B.

**1. Klon i instalacja**
```bash
git clone -b feature/week-6 https://github.com/matiuszaa/SIWY-XAI-Text-Invariance.git
cd SIWY-XAI-Text-Invariance
uv sync
```

**2. Sprawdzenie, czy torch widzi GPU**
```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Musi wypisać `True` i nazwę karty. Jeśli wypisze `False`, trzeba zaktualizować sterownik i nie uruchamiać biegu, bo config wymaga `cuda`.

**3. Logowanie do W&B**
```bash
uv run wandb login
```
Bieg trafi do projektu `siwy-xai-text-invariance` na koncie zalogowanej osoby. Jeśli mamy wspólny zespół w W&B, przed biegiem trzeba ustawić `WANDB_ENTITY=<nazwa_zespołu>`.

**4. Bieg** (około 3 godzin, głównie wyjaśnienia LIME i SHAP)

Linux, najlepiej w `tmux` albo `screen`:
```bash
uv run xai-inv run --config configs/full.yaml 2>&1 | tee full_run.log
```
Windows (PowerShell):
```powershell
uv run xai-inv run --config configs/full.yaml 2>&1 | Tee-Object full_run.log
```

Pierwsze uruchomienie pobiera HC3 i modele. Jeśli pobieranie z Hugging Face zawiśnie na 0 bajtach, trzeba przerwać i ustawić `HF_HUB_DISABLE_XET=1` (Linux: `export HF_HUB_DISABLE_XET=1`, PowerShell: `$env:HF_HUB_DISABLE_XET="1"`).

**5. Gdy bieg się przerwie**

Wystarczy uruchomić tę samą komendę jeszcze raz. Transformacje i wyjaśnienia są zapisywane co 20 wyników i liczą się tylko brakujące.

**6. Po biegu**
```bash
git rev-parse HEAD
uv run xai-inv review --config configs/full.yaml
```

**7. Co odesłać**
- Spakowany cały katalog `data/interim/full/`. Najważniejsze pliki to `report.md`, `results.parquet`, `metrics.parquet`, `filtered_pairs.parquet`, `explanations.parquet`, `texts.parquet` i `review.csv`.
- `full_run.log`.
- Link do biegu w W&B.
- Hash commita z kroku 6 i model karty graficznej, bo czasy wyjaśnień w raporcie zależą od GPU.

---

Ustawienia z Colaba (`MPLBACKEND`, `HF_HOME`, symlink na Drive) przy biegu lokalnym nie są potrzebne. Gdy dostaniesz pliki, przygotujemy z nich notatkę z wynikami w `docs/progress`.
