# Bezpieczeństwo systemów rekomendacyjnych – ocena kompromisu prywatność–użyteczność

Projekt badawczy zrealizowany na potrzeby rozdziału 4 pracy magisterskiej z zakresu bezpieczeństwa i ochrony prywatności w neuronowych systemach rekomendacyjnych. Repozytorium zawiera kompletny, deterministyczny (`seed=42`) potok eksperymentalny w języku Python (PyTorch + Opacus), badający skuteczność minimalizacji danych, prywatności różnicowej (*Differential Privacy*, DP-SGD) oraz podejścia hybrydowego wobec ataków wnioskowania o przynależności (*Membership Inference Attack*, MIA) na zbiorze MovieLens 100K.

## Zakres eksperymentu

Porównano sześć wariantów treningu dwuwieżowego modelu rekomendacyjnego (*Two-Tower Neural Recommender*) bez tabeli osadzeń `user_id` (eliminującej sztuczny efekt *cold-start* w MIA):

1. `baseline` – pełny zestaw cech (19-wymiarowy profil gatunkowy, kod pocztowy, zawód, płeć, standaryzowany wiek), brak ochrony prywatności.
2. `minimization` – usunięcie kodu pocztowego i płci oraz uogólnienie wieku do 5 przedziałów, brak DP-SGD.
3. `dp_eps_8` – pełny zestaw cech + DP-SGD (Opacus, docelowe $\varepsilon \approx 8$, $\delta = 10^{-6}$).
4. `dp_eps_3` – pełny zestaw cech + DP-SGD (Opacus, docelowe $\varepsilon \approx 3$, $\delta = 10^{-6}$).
5. `dp_eps_1` – pełny zestaw cech + DP-SGD (Opacus, docelowe $\varepsilon \approx 1$, $\delta = 10^{-6}$).
6. `hybrid_min_dp3` – obrona warstwowa łącząca minimalizację danych z DP-SGD (docelowe $\varepsilon \approx 3$, $\delta = 10^{-6}$).

## Struktura repozytorium

```text
.
├── AGENTS.md                   # Zasady metodologiczne i stylistyczne projektu
├── main.py                     # Główny skrypt uruchamiający 6 eksperymentów i wykresy
├── requirements.txt            # Zależności Python (PyTorch, Opacus, scikit-learn, Matplotlib)
├── src/
│   ├── __init__.py
│   ├── data.py                 # Pobieranie MovieLens 100K i bezprzeciekowy podział danych
│   ├── model.py                # Architektura Two-Tower zgodna z Opacus
│   ├── train.py                # Deterministyczna pętla treningu (Adam oraz DP-SGD / Ghost Clipping)
│   ├── evaluate.py             # Ewaluacja rankingowa LOO (NDCG@10, HR@10)
│   ├── attack_mia.py           # Ataki MIA: loss-based threshold oraz shadow classifier
│   └── plots.py                # Generowanie wykresów akademickich 300 DPI (PNG + PDF)
├── results/
│   ├── metrics.json            # Wszystkie rzeczywiste metryki i krzywe ROC
│   └── figures/                # Wykresy do rozdziału 4 (PNG 300 DPI i PDF)
└── docs/
    └── RESULTS_REPORT.md       # Akademicki raport z analizą i interpretacją wyników
```

## Wymagania

- Python 3.10+ (zweryfikowano na Python 3.13.1, Windows)
- Dostęp do internetu przy pierwszym uruchomieniu (automatyczne pobranie zbioru MovieLens 100K do `data/raw/ml-100k/`, który jest ignorowany przez Git)

## Instrukcja odtworzenia eksperymentu

### 1. Utworzenie i aktywacja środowiska wirtualnego

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Uruchomienie pełnego potoku badawczego

```powershell
.\.venv\Scripts\python.exe main.py
```

Skrypt automatycznie:
- pobierze zbiór MovieLens 100K do `data/raw/ml-100k/` (jeśli nie istnieje lokalnie),
- przygotuje deterministyczny (`seed=42`) podział rozłączny użytkowników 50/50 (*Target*: 235/235, *Shadow*: 236/237) oraz chronologiczny podział historii (*profile* / *core* / *LOO*),
- wytrenuje modele docelowe i modele cieni dla wszystkich 6 wariantów na CPU (dla pełnego determinizmu),
- obliczy metryki jakości (`NDCG@10`, `HR@10`) oraz podatności na oba ataki MIA (`ROC-AUC`, `Advantage`),
- zapisze wyniki w `results/metrics.json` i wygeneruje wykresy 300 DPI w `results/figures/`.

### 3. Ponowne wygenerowanie wyłącznie wykresów

Aby odświeżyć wykresy w `results/figures/` na podstawie istniejącego pliku `results/metrics.json` bez ponownego trenowania modeli:

```powershell
.\.venv\Scripts\python.exe main.py --plots-only
```

## Raport z wynikami

Pełna tabela porównawcza oraz akademicka interpretacja wyników (gotowa do wykorzystania w rozdziale 4 pracy magisterskiej) znajdują się w pliku [docs/RESULTS_REPORT.md](docs/RESULTS_REPORT.md).
