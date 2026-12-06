# Pełny trening DQN i PPO (200k kroków) oraz ewaluacja ilościowa (2026-12-06)

**Cel:** Przeprowadzenie pełnego, nieprzerwanego treningu algorytmów **DQN** oraz **PPO** (po 200 000 kroków), weryfikacja postępu względem krótkiego eksperymentu `inflow50k` (split `val`) oraz rzetelne porównanie obu modeli z polityką bazową `scripted` na dużym zbiorze testowym (`test`, 100 epizodów) w warunkach ciągłego (`full`) i statycznego (`full_static`) ruchu.

**Oznaczenia:** `[zmierzone]` – wynik bezpośrednio z logów treningowych lub plików CSV z ewaluacji, `[wniosek]` – interpretacja wyników.

---

## 1. Przebieg treningu `[zmierzone]`

- **Konfiguracja:** `src/train.py --algo <dqn|ppo> --scenario full --obs O2 --steps 200000 --seed 0 --tag run200k` (reward `shaped`, `ruleset soft`, 8 równoległych środowisk `SubprocVecEnv`, ewaluacja co 20k kroków).
- **Weryfikacja środowiska:** `check_scenarios.py` → `PASS`.

| Algorytm | Kroki treningu | Czas trwania | Najlepszy checkpoint (`best_model.zip`) | Skuteczność w ewaluacji treningowej (`best`) | Średnia nagroda (`best`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DQN** | 200 000 (ukończony) | 4523 s (~75 min) | 100 000 kroków | 95.00% | 5.56 ± 2.24 |
| **PPO** | 200 000 (ukończony) | 4800 s (~80 min) | 200 000 kroków | **100.00%** | **6.70 ± 0.17** |

`[wniosek]` Oba treningi przebiegły stabilnie bez przerwania. **PPO** systematycznie poprawiało wyniki aż do samego końca treningu, osiągając 100% skuteczności i bardzo niską wariancję nagrody (`± 0.17`). **DQN** osiągnął szczyt w połowie treningu (100k kroków), po czym wykazywał typowe wahania (spadek do 55% przy 140k i powrót do 85–90%), dlatego do testów użyto zapisanego stanu `best_model.zip`.

---

## 2. Porównanie z `inflow50k` na zbiorze walidacyjnym (`val`) `[zmierzone]`

Ewaluacja wykonana na dokładnie tych samych 20 epizodach (`split val`, seedy `20000–20019`, scenariusz `full`, `ruleset soft`), aby bezpośrednio ocenić wpływ wydłużenia treningu względem poprzedniego etapu.

- **Pliki źródłowe:** `results/inflow50k_dqn_val.csv`, `results/inflow50k_ppo_val.csv`, `results/run200k_dqn_val.csv`, `results/run200k_ppo_val.csv`

| Etap / Model | Epizody | Success | Crash | Miss | Timeout | Śr. prędkość [m/s] | Śr. nagroda (`return`) | Śr. `min_headway` [s] | Naruszenia (`v_gap` / `v_speed` / `v_pass`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DQN** (`inflow50k`, 50k) | 20 | 14 (70%) | 6 | 0 | 0 | 26.70 | 10.48 | 0.78 | 3.40 / 21.65 / 2.60 |
| **DQN** (`run200k`, best) | 20 | **19 (95%)** | 1 | 0 | 0 | 25.16 | **12.84** | 1.15 | 2.65 / 22.75 / 2.75 |
| **PPO** (`inflow50k`, ~20k, przerwany) | 20 | 9 (45%) | 10 | 0 | 1 | 15.42 | 3.59 | 1.44 | 1.40 / 2.60 / 1.75 |
| **PPO** (`run200k`, best) | 20 | **20 (100%)** | 0 | 0 | 0 | 20.66 | **11.45** | **1.98** | **1.15 / 0.15 / 1.00** |

`[wniosek]` Wydłużenie treningu do 200k kroków przyniosło skokową poprawę obu algorytmów:
1. **Rozwiązanie problemu zachowawczej jazdy PPO:** W `inflow50k` niedouczone PPO zwalniało do minimum (15.42 m/s), notując 10 kolizji i 1 timeout. W `run200k` agent porusza się płynnie z prędkością zbliżoną do przepisowej (20.66 m/s), zredukował przekroczenia prędkości niemal do zera (`v_speed`: 2.60 → 0.15), zwiększył bezpieczny odstęp (`min_headway`: 1.44 s → 1.98 s) i kończy **100% epizodów bez ani jednej kolizji**.
2. **Spadek kolizyjności DQN:** Liczba wypadków spadła z 6/20 (30%) do 1/20 (5%) dzięki poprawie utrzymywania dystansu (`v_gap`: 3.40 → 2.65, `min_headway`: 0.78 s → 1.15 s), choć model nadal utrzymuje wysoką prędkość jazdy (25.16 m/s) i częste przekroczenia limitu (`v_speed` ~22).

---

## 3. Główny test porównawczy (`test`, 100 epizodów) `[zmierzone]`

Docelowa ocena ilościowa przeprowadzona na 100 nieznanych wcześniej epizodach (`split test`, seedy `30000–30099`, `ruleset soft`) porównująca oba wytrenowane modele z bazowym botem regułowym (`scripted`) w ruchu ciągłym (`full`) oraz statycznym (`full_static`).

- **Plik źródłowy:** `results/run200k_test.csv`

| Scenariusz | Polityka / Model | Epizody | Success | Crash | Miss | Timeout | Śr. prędkość [m/s] | Śr. nagroda (`return`) | Śr. `min_headway` [s] | Naruszenia (`v_gap` / `v_speed` / `v_pass`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`full`** (ruch ciągły) | `scripted` | 100 | 89 (89%) | 11 | 0 | 0 | 19.94 | 7.70 | 1.74 | 3.99 / 0.00 / 0.00 |
| **`full`** (ruch ciągły) | **DQN** (`best`) | 100 | 86 (86%) | 14 | 0 | 0 | **25.02** | **11.58** | 1.05 | 3.33 / 20.11 / 2.47 |
| **`full`** (ruch ciągły) | **PPO** (`best`) | 100 | **93 (93%)** | **7** | 0 | 0 | 20.34 | 10.22 | **1.73** | **2.84** / 0.07 / 0.73 |
| **`full_static`** (ruch statyczny) | `scripted` | 100 | 89 (89%) | 11 | 0 | 0 | 19.94 | 7.73 | 2.10 | 3.37 / 0.00 / 0.00 |
| **`full_static`** (ruch statyczny) | **DQN** (`best`) | 100 | 92 (92%) | 8 | 0 | 0 | **23.71** | **11.42** | 1.34 | 2.72 / 14.86 / 2.39 |
| **`full_static`** (ruch statyczny) | **PPO** (`best`) | 100 | **96 (96%)** | **3** | 0 | 1 | 17.44 | 7.90 | **2.46** | **1.19** / 0.07 / 0.84 |

---

## 4. Kluczowe wnioski końcowe `[wniosek]`

- **PPO — najbardziej niezawodny i przepisowy agent:**
  - **Skuteczność:** Wygrywa w obu scenariuszach (**93%** w `full`, **96%** w `full_static`), wyraźnie pokonując punkt odniesienia `scripted` (89%).
  - **Bezpieczeństwo:** Redukuje liczbę kolizji niemal o połowę w ruchu ciągłym (7 vs 11) i ponad trzykrotnie w ruchu statycznym (3 vs 11), utrzymując znacznie większy minimalny odstęp czasowy od innych pojazdów (`min_headway` 1.73 s w `full` oraz 2.46 s w `full_static`) niż DQN.
  - **Przepisy:** Utrzymuje niemal zerową liczbę przekroczeń prędkości (`v_speed` = 0.07) i najrzadziej narusza bezpieczny odstęp (`v_gap`).
  - **Zachowanie poza dystrybucją treningową (`full_static`):** W pustoszejącym ruchu statycznym PPO jedzie zauważalnie wolniej (`17.44 m/s` wobec `20.34 m/s` w `full`), co wydłuża średni czas epizodu do `54.45 s`, obniża średni `return` (`7.90` vs `10.22`) i skutkuje pojedynczym przekroczeniem czasu (1 timeout). Wynika to z faktu, że model był trenowany wyłącznie w warunkach ciągłego napływu (`--scenario full`).

- **DQN — szybka, agresywna jazda kosztem bezpieczeństwa:**
  - **Nagroda i tempo:** Zdobywa najwyższą średnią nagrodę (`return` ~11.5) dzięki wysokiej prędkości przelotowej (~25 m/s w `full`).
  - **Przepisy i kolizje:** Szybka jazda i mniejszy margines bezpieczeństwa (`min_headway` = 1.05 s) skutkują częstymi przekroczeniami prędkości (`v_speed` = 20.11) oraz wyższą liczbą kolizji — w ruchu ciągłym osiąga **86%** (minimalnie gorzej niż `scripted`), choć w ruchu statycznym radzi sobie bardzo dobrze (**92%**).

- **Wpływ ciągłego napływu ruchu (`full` vs `full_static`):** W ruchu statycznym `full_static` oba modele RL radzą sobie wyraźnie lepiej niż przy ciągłym napływie pojazdów `full`:
  - **PPO:** 93% skuteczności w ruchu ciągłym vs 96% w statycznym.
  - **DQN:** 86% skuteczności w ruchu ciągłym vs 92% w statycznym.
  - Polityka bazowa `scripted` notuje identyczny bilans (89 success, 11 crash, 19.94 m/s) w obu wariantach, ponieważ jej kolizje występują głównie podczas samego manewru włączania się do ruchu na początku epizodu (zanim ujawni się różnica między ruchem statycznym a ciągłym napływem). Na próbie 100 epizodów widać wyraźnie, że ciągły napływ aut `full` realnie utrudnia agentom RL zmianę pasów i utrzymanie bezpiecznej trajektorii przez cały czas trwania epizodu.