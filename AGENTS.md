# Zasady projektu badawczego (Praca magisterska)

## Język i styl dokumentacji
- Wszystkie raporty w `docs/`, README.md oraz opisy na wykresach pisz w języku polskim.
- Raport z wynikami (`docs/RESULTS_REPORT.md`) musi być napisany w stylu akademickim (forma bezosobowa, bez łącznika "-" jako myślnika, kursywa dla terminów angielskich).
- Kod, nazwy zmiennych, docstringi i komunikaty commitów pisz po angielsku (standard PEP 8).

## Architektura i powtarzalność eksperymentu
- Używaj Pythona 3.10+ wewnątrz lokalnego środowiska wirtualnego `.venv`.
- Każdy eksperyment musi mieć ustawione deterministyczne ziarno losowości (`seed=42`).
- Kod podziel modularnie: `src/data.py`, `src/model.py`, `src/attack_mia.py`, `src/train.py`, `src/evaluate.py`, `src/plots.py`, `main.py`.
- Zabrania się wpisywania jakichkolwiek wyników eksperymentów „z ręki” lub symulowania metryk. Wszystkie liczby w raportach i wykresach muszą pochodzić wyłącznie z rzeczywistego uruchomienia skryptów i być zapisane w `results/metrics.json`.

## Styl wykresów do pracy magisterskiej
- Zapisuj wykresy w folderze `results/figures/` w rozdzielczości 300 DPI (PNG oraz PDF/SVG).
- Używaj czystego, minimalistycznego stylu akademickiego: białe tło, czcionka szeryfowa (np. DejaVu Serif), ciemnoszara/czarna paleta z maksymalnie 2 stonowanymi kolorami akcentującymi, wyraźne polskie podpisy osi i siatka pomocnicza.

## Git
- Zainicjalizuj repozytorium Git z poprawnym `.gitignore` (ignoruj `.venv/`, `__pycache__/`, surowe pobrane zbiory danych w `data/raw/`).
- Rób małe, logiczne commity po każdym działającym etapie.