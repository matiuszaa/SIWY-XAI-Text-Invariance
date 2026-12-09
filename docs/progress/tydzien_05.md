# Tydzień 5 (plan: 23.11 - 29.11, realizacja: 28.11 - 30.11)

## Co zostało zrobione

- Trzecia metryka: podobieństwo kosinusowe wyrównanych wektorów atrybucji (`cosine`).
- Punkt odniesienia z losową atrybucją (dolna granica): wyjaśnienie transformacji jest losowo permutowane
  (`metrics.n_random` razy) i porównywane z oryginałem. Permutacja zachowuje rozkład wartości, więc baseline ma tę samą
  skalę co metryka. Kolumny `*_random` w `metrics.parquet`.
- Punkt odniesienia z ponownego biegu (górna granica): dla LIME porównanie głównego biegu na oryginale z biegiem
  z `rerun_seed`, na tych samych wyrównanych słowach co metryka. IG i SHAP są deterministyczne, więc ich górna
  granica wynosi 1. Kolumny `*_rerun`.
- `results.parquet`: średnie per (transformacja, metoda XAI, metryka) z przedziałami ufności z bootstrapu
  (1000 losowań, 95 %). Pary są losowane razem z oboma baseline'ami, więc przedział jest liczony także dla
  wyniku znormalizowanego: (metryka - losowa) / (ponowny bieg - losowa).
- Raport: ranking metod XAI (średnia ranga Spearmana po transformacjach) i pełna tabela z baseline'ami.
- Testy przypadków brzegowych: identyczne teksty dają 1 we wszystkich metrykach (także przez cały
  `compute_metrics`), skalowanie nie zmienia wyników, odwrócenie znaku daje -1 dla Spearmana i cosinusa, para
  bez wyrównanych słów daje NaN. Testy simalign na prawdziwym mBERT są oznaczone jako `slow`
  (`make test-slow`) i nie uruchamiają się w `make test`.
- `configs/pilot.yaml`: 30 tekstów (15 ludzkich, 15 ChatGPT). Sprawdziliśmy, że to podzbiór próbki `small`
  (to samo ziarno), więc wyniki pilotażu będą porównywalne z pełnym biegiem.

## Poprawione błędy

- Spearman dla stałego wektora (np. same zera w LIME) zwracał ostrzeżenie scipy `ConstantInputWarning`,
  w baseline losowym nawet 100 razy na parę. Teraz zwraca NaN bez ostrzeżenia.
- `prepare` używał zapisanej próbki, jeśli plik był nieuszkodzony, bez sprawdzania konfiguracji. Zmiana
  `n_texts`, ziarna, rewizji HC3 albo zakresu długości zwracała po cichu starą próbkę. Teraz manifest
  `texts.json` zawiera te ustawienia i próbka jest losowana od nowa, gdy się różnią. Istniejące manifesty
  nie mają pól `min_words` i `max_words`, więc pierwszy `prepare` po aktualizacji wylosuje próbkę ponownie
  (z tym samym wynikiem).

## Odchylenie od harmonogramu

Bieg pilotażowy na 30 tekstach nie został jeszcze wykonany: wymaga GPU, a lokalnie mamy tylko CPU. Konfiguracja
jest gotowa i bieg przenosimy na Colab razem z ręczną oceną par i decyzją o progu SBERT z tygodnia 3.

## Obserwacje (`smoke`, losowy mini-detektor, wyniki tylko poglądowe)

- Kolejność w rankingu: SHAP > IG > LIME. Dla IG i SHAP stabilność spada od synonimów przez back-translation do
  parafrazy, zgodnie z oczekiwaniami z design proposal.
- **Cosinus wymaga baseline'u.** Dla SHAP losowa permutacja daje cosinus około 0.65 (dla IG około 0.2), bo atrybucje
  SHAP mają w większości ten sam znak. Sam cosinus jest więc mało informatywny i porównujemy go tylko z baseline'em.
- **Wynik znormalizowany nie działa dla LIME.** Ponowny bieg LIME jest prawie tak samo słaby jak losowa atrybucja
  (Spearman około 0), więc mianownik jest bliski zeru, a przedział ufności rozjeżdża się (np. od -1.5 do 53).
  W raporcie wynik znormalizowany pokazujemy tylko wtedy, gdy ponowny bieg jest co najmniej
  `metrics.min_baseline_gap` (0.1) powyżej losowego. Jeśli na prawdziwym detektorze będzie podobnie, wniosek o LIME
  brzmi: jego wyjaśnienia nie są powtarzalne nawet bez transformacji, więc niezmienniczości nie da się ocenić.

## Do zrobienia (tydzień 6)

- Colab: `xai-inv run --config configs/pilot.yaml`, ręczna ocena par (`review`, `review-summary`), próg SBERT,
  tabela czasów i decyzja o liczbie tekstów.
- Pełny bieg `small.yaml` (100 tekstów, 3 transformacje, 3 metody XAI).
- Do omówienia z prowadzącym: szum LIME (czy liczyć na logitach), balans etykiet po filtrze decyzji detektora.
