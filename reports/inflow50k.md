# Ciągły napływ ruchu: krótki trening i GIF-y (2026-12-05)

Cel: materiał wizualny pokazujący, że ciągły napływ ruchu (`inflow_rate`, `despawn_behind`) działa.
Agenci są celowo słabo wytrenowani.

Oznaczenia: **[zmierzone]** to wynik z logu lub skryptu, **[obejrzane]** to opis klatek GIF-a,
**[wniosek]** to interpretacja.

## Przebieg

- `check_scenarios.py`: PASS.
- Trening: `src/train.py --algo X --scenario full --obs O2 --steps 50000 --seed 0 --tag inflow50k`
  (reward `shaped`, ruleset `soft`, 8 workerów `SubprocVecEnv`). Uruchamiane po kolei, najpierw DQN, potem PPO.
- Pamięć mierzona co 15 s. Próg zatrzymania: zajęcie limitu pamięci (RAM + plik wymiany, licznik
  „% Committed Bytes In Use”) powyżej 98% lub wolny RAM poniżej 250 MB. Komputer ma 7,5 GB RAM.

| run | czas treningu | stan | max zajęcie limitu | min wolny RAM | max RAM procesów python | max pamięć zarezerwowana przez python |
|---|---|---|---|---|---|---|
| DQN | 682 s (705 s z uruchomieniem) | ukończony, 50k kroków | 84% | 1481 MB | 2333 MB | 6865 MB |
| PPO | zatrzymany po 579 s | **przerwany**, model z ewaluacji przy 20k kroków | 98,3% | 623 MB | 2475 MB | 6843 MB |

**[zmierzone]** Przy PPO pamięć zarezerwowana przez python była stała (6,80–6,84 GB). Zajęcie limitu wzrosło
z ok. 83% do 98% od ok. 450 s. W tym samym momencie (16:34:16) uruchomiono procesy Firefoksa.
**[wniosek]** Pamięć zajęła inna aplikacja, nie trening. PPO trzeba powtórzyć.
Wcześniejsza próba PPO (przed zamknięciem aplikacji) została zatrzymana po 18 s przy progu 92%.

PPO w tym raporcie to `runs/ppo_full_O2_shaped_soft_s0_inflow50k/best/best_model.zip`,
czyli **model po ok. 20k z 50k kroków** (jedyna ewaluacja w trakcie treningu: success 0.45).
DQN: `runs/dqn_full_O2_shaped_soft_s0_inflow50k/best/best_model.zip` (najlepszy z ewaluacji przy 20k i 40k kroków).

## Ewaluacja: split val, scenariusz full, 20 epizodów (seedy 20000–20019), ruleset soft [zmierzone]

| model | epizody | success | crash | miss | timeout | średnia prędkość [m/s] |
|---|---|---|---|---|---|---|
| DQN (best, 50k) | 20 | 14 | 6 | 0 | 0 | 26.70 |
| PPO (best, ~20k, przerwany) | 20 | 9 | 10 | 0 | 1 | 15.42 |

Pliki: `results/inflow50k_dqn_val.csv`, `results/inflow50k_ppo_val.csv`.

## GIF-y: `outputs/inflow50k/`, seedy 20000–20004

Nazwa pliku: `<polityka>_<scenariusz>_seed<seed>.gif`. Na każdej klatce jest seed, a na końcu wynik epizodu.
Wyniki z GIF-ów na `full` zgadzają się z ewaluacją dla tych samych seedów.

Jak oglądałem: z każdego GIF-a obejrzałem 10 równo rozłożonych klatek (z ostatnią włącznie), a nie całe animacje.
Metryki pochodzą z osobnego przebiegu tej samej polityki na tym samym seedzie: `near50` to średnia liczba aut
w promieniu 50 m od ego, `auta koniec` to liczba aut w symulacji na koniec epizodu.

### Scripted (na każdym seedzie na obu scenariuszach SUCCESS, 50 s, stała prędkość 20 m/s)

| plik | near50 śr./max | auta koniec | obejrzane |
|---|---|---|---|
| scripted_full_static_seed2000{0,2,3,4}.gif | 0.0 / 0 | 11 | Po wjeździe autostrada wokół ego jest pusta aż do zjazdu. |
| scripted_full_static_seed20001.gif | 0.9 / 2 | 11 | Jedno auto jedzie za ego. W drugiej połowie poza tym pusto. |
| scripted_full_seed20000.gif | 1.2 / 2 | 4 | W drugiej połowie auta wyprzedzają ego z tyłu lewymi pasami. |
| scripted_full_seed20001.gif | 1.4 / 3 | 3 | Jak wyżej, auta pojawiają się obok ego aż do zjazdu. |
| scripted_full_seed20002.gif | 0.5 / 1 | 4 | W static pusto, tu od połowy pojawiają się auta z tyłu. |
| scripted_full_seed20003.gif | 0.6 / 1 | 3 | Jak wyżej. |
| scripted_full_seed20004.gif | 0.9 / 1 | 6 | Jak wyżej. |

**[wniosek]** To najczystsze porównanie: ta sama trajektoria ego, a różni się tylko ruch.
W `full_static` po wjeździe ego jedzie samo, a w `full` cały czas napływają nowe auta.

### PPO (model po ~20k kroków)

| plik | wynik | prędkość śr./min [m/s] | x koniec [m] | near50 śr. | obejrzane |
|---|---|---|---|---|---|
| ppo_full_static_seed20000.gif | SUCCESS | 18.4 / 10 | 959 | 0.0 | Wjazd, potem pusta autostrada i zjazd. |
| ppo_full_static_seed20001.gif | SUCCESS | 24.3 / 20 | 1009 | 0.8 | Auta obok przy wjeździe i przed zjazdem, zjazd. |
| ppo_full_static_seed20002.gif | SUCCESS | 19.5 / 10 | 993 | 0.0 | Dłuższa jazda pasem rozbiegowym, potem pusta autostrada i zjazd. |
| ppo_full_static_seed20003.gif | SUCCESS | 19.3 / 10 | 1008 | 0.0 | Pusta autostrada po wjeździe, zjazd. |
| ppo_full_static_seed20004.gif | SUCCESS | 19.4 / 10 | 990 | 0.0 | Jak wyżej. |
| ppo_full_seed20000.gif | SUCCESS | 16.2 / 10 | 978 | 0.9 | Wjazd między auta, potem kilka aut wokół, zjazd. |
| ppo_full_seed20001.gif | SUCCESS | 17.6 / 10 | 980 | 1.5 | Auta wokół przez większość drogi, zjazd. |
| ppo_full_seed20002.gif | CRASHED | 10.7 / 5.3 | 293 | 2.3 | Ego długo jedzie wolno pasem rozbiegowym, a auta mijają go z lewej. Zderzenie tuż po wjeździe. |
| ppo_full_seed20003.gif | CRASHED | 19.5 / 10 | 772 | 1.5 | Zmiany pasa między autami, zderzenie na autostradzie przed zjazdem. |
| ppo_full_seed20004.gif | TIMEOUT | 12.2 / 10 | 757 | 1.7 | Wjazd między auta. W końcówce ego jedzie samo pustą autostradą i nie dojeżdża do zjazdu w 60 s. |

### DQN (50k kroków)

| plik | wynik | prędkość śr. [m/s] | x koniec [m] | near50 śr. | obejrzane |
|---|---|---|---|---|---|
| dqn_full_static_seed20000.gif | CRASHED | 25.9 | 629 | 1.6 | Wjazd, jazda lewymi pasami obok aut, zderzenie na autostradzie. |
| dqn_full_static_seed20001.gif | CRASHED | 23.9 | 297 | 1.8 | Zderzenie z autem na prawym pasie tuż po wjeździe. Wygląda tak samo jak na `full`. |
| dqn_full_static_seed20002.gif | SUCCESS | 26.1 | 1010 | 0.1 | Pusta autostrada po wjeździe, zjazd. |
| dqn_full_static_seed20003.gif | CRASHED | 26.0 | 759 | 0.6 | Zderzenie na autostradzie po zmianie pasa obok auta. |
| dqn_full_static_seed20004.gif | SUCCESS | 28.0 | 1009 | 0.6 | Kilka aut obok po wjeździe, zjazd. |
| dqn_full_seed20000.gif | SUCCESS | 27.2 | 1010 | 1.3 | Wjazd między auta, kilka zmian pasa, zjazd. |
| dqn_full_seed20001.gif | CRASHED | 23.9 | 297 | 1.8 | Jak w static: zderzenie tuż po wjeździe (11 s). |
| dqn_full_seed20002.gif | SUCCESS | 26.9 | 996 | 0.2 | Prawie pusto wokół, jedno auto przy wjeździe, zjazd. |
| dqn_full_seed20003.gif | CRASHED | 26.7 | 671 | 0.6 | Zderzenie z autem z przodu na autostradzie. |
| dqn_full_seed20004.gif | SUCCESS | 29.3 | 1010 | 0.9 | Auta obok na autostradzie, zjazd. |

## Wnioski [wniosek]

- Napływ działa. W `full` auta pojawiają się wokół ego także w drugiej połowie trasy, a w `full_static`
  po wjeździe ego zwykle jedzie samo. Najlepiej pokazuje to para GIF-ów scripted.
- DQN jeździ szybko (średnio 26.7 m/s) i często się rozbija. PPO po ~20k krokach jedzie wolno
  (minimum 10 m/s w każdym epizodzie na `full`), raz przekroczył limit czasu, a na seedzie 20002 długo czekał
  na pasie rozbiegowym. Bez pełnego treningu PPO (50k) nie da się ocenić, czy zachowanie
  „zwalniam do minimum” zniknęło.
- 5 seedów to za mało na porównania ilościowe między scenariuszami.

## Do zrobienia

- Powtórzyć PPO 50k bez innych aplikacji w tle. Najpierw usunąć `runs/ppo_full_O2_shaped_soft_s0_inflow50k`,
  bo `train.py` nie startuje, gdy katalog istnieje.
