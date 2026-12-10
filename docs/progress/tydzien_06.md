# Tydzień 6 (plan: 30.11 - 06.12, realizacja: 10.12, czyli w tygodniu 7)

Zamiast pełnego biegu poprawiliśmy problemy wykryte w [pilotażu](pilot.md). Bez tych poprawek pełny bieg
mierzyłby stabilność wyjaśnień na parach, które w większości zmieniają znaczenie, a LIME wypadałby lepiej,
niż jest w rzeczywistości.

## Co zostało zrobione

- **Niezależne ziarno dla każdego tekstu (LIME, SHAP).** Ziarno jest liczone z ziarna z konfiguracji i skrótu
  tekstu (`text_seed`), więc oryginał i transformacja nie dostają już tych samych masek. Wyniki LIME z pilotażu
  (wynik znormalizowany powyżej 1 dla synonimów) były liczone przed tą poprawką.
- **Synonimy WordNet według części mowy** (`transforms.synonyms.pos_aware: true`). Tekst jest tagowany
  `nltk.pos_tag`, kandydaci pochodzą tylko z najczęstszego znaczenia słowa w tej samej części mowy, a spośród nich
  wybierany jest lemat najczęstszy w WordNet. Pomijamy nazwy własne, formy odmienione (np. "planes") oraz
  czasowniki posiłkowe be, have i do. Nowy parametr zmienia `transform_hash`, więc zapisane pary z synonimami są
  liczone od nowa. Na 12 tekstach z pilotażu stara wersja dawała m.in. "can" -> "commode", "even" -> "eventide",
  "will" -> "volition", a nowa "plane" -> "airplane", "damage" -> "harm", "often" -> "frequently". Podmian jest
  mniej (zwykle 1-2 na tekst), bo mniej słów ma bezpiecznego kandydata. Nadal zdarzają się wątpliwe zamiany
  (np. "home" -> "place").
- **Filtr NLI z dwustronnym wynikaniem** (`filter.nli_model`, `filter.min_entailment`), model
  `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`. Każde zdanie oryginału musi wynikać z całej transformacji
  i każde zdanie transformacji z całego oryginału. Wynik pary (`nli_entailment`) to najmniejsze prawdopodobieństwo
  wynikania po wszystkich zdaniach, a para poniżej progu dostaje powód `low_nli_entailment`. Filtr NLI działa obok
  SBERT. Wynik NLI jest też w `review-summary` (tabela progów i kolumna w liście par, które zmieniły znaczenie).
  `smoke.yaml` używa małego modelu `cross-encoder/nli-deberta-v3-xsmall`.
- **Metryki z podziałem na etykiety.** `results.parquet` ma kolumnę `label` (`all`, `human`, `chatgpt`) z osobnym
  bootstrapem dla każdej grupy. Raport ma sekcję "Results by label", a W&B dostaje skalary `invariance_human/...`
  i `invariance_chatgpt/...` oraz tabelę `results` z przedziałami ufności.

## Dobór progu NLI na ocenie z pilotażu

Do porównania użyliśmy 30 ręcznie ocenionych par z pilotażu (`pilot_review.csv`), z których tylko 4 zachowują
znaczenie. Pełne tabele są w [podsumowaniu oceny](pilot_review_summary.md).

- **NLI na całych tekstach nie działa lepiej niż SBERT.** Precyzja wynosi 0.16 - 0.21 dla progów 0.5 - 0.95.
  Parafrazy, które zmieniają jeden fakt w tekście ze 100 słów, dostają wynikanie około 0.99.
- **NLI na poziomie zdań rozróżnia lepiej.** Sprawdziliśmy cztery sposoby łączenia wyników zdań (minimum
  wynikania, średnia wynikania, minimum z 1 - P(sprzeczność), wynikanie względem sprzeczności). Najlepiej wypada
  minimum wynikania:

  | Próg | Zostaje par | Dobrych | Precyzja | Czułość |
  |---:|---:|---:|---:|---:|
  | 0.5 | 10 | 2 | 0.200 | 0.500 |
  | 0.8 | 7 | 2 | 0.286 | 0.500 |
  | 0.9 | 5 | 2 | 0.400 | 0.500 |

  SBERT nie przekroczył precyzji 0.17. NLI odrzuca błędne synonimy, których SBERT nie widzi: "ice" ->
  "methamphetamine" ma podobieństwo SBERT 0.980 i wynikanie 0.000.
- **Ustawiliśmy próg 0.5.** Przy każdym progu odpadają te same 2 dobre pary z back-translation, bo model uznaje
  "clocks" -> "watches" i "lands" -> "ends" za sprzeczność. Wyższy próg poprawia precyzję tylko na 4 dobrych
  parach, co mieści się w szumie, a przy 0.9 zostaje około 17 % par (w pełnym biegu około 100 z 600 przed
  filtrem decyzji detektora). Przy tak małej liczbie par podział na etykiety byłby bezużyteczny. Ocena synonimów
  dotyczy starej metody, więc po zmianie odsetek odrzuconych synonimów może być niższy.
- Na CPU NLI dla 30 par trwało około 11 minut (DeBERTa-v3-base, każde zdanie osobno). Na T4 nie mierzyliśmy
  jeszcze czasu, ale to ułamek czasu `explain`.

## Odchylenie od harmonogramu

Według harmonogramu w tygodniu 6 miał być pełny bieg na 100 tekstach, a w tygodniu 7 analiza wyników i bufor.
Pilotaż (plan: tydzień 5) wykonaliśmy dopiero 09.12 - 10.12, a poprawki z tej notatki 10.12, więc oba etapy
przypadły na tydzień 7. Pełnego biegu jeszcze nie ma. Opóźnienie wynosi około tygodnia i zużyło cały bufor
z tygodnia 7. Pełny bieg (`full.yaml`, 200 tekstów, około 3 godziny na T4) robimy pod koniec tygodnia 7, a analiza
wyników i wykresy przechodzą na tydzień 8, równolegle ze szkicem artykułu. Na drugi detektor (opcjonalny
w tygodniu 8) prawdopodobnie nie starczy czasu. Kolejne opóźnienie przesunęłoby pracę na przerwę świąteczną,
dlatego przed pełnym biegiem nie planujemy już zmian w metodzie.

## Ryzyka i otwarte kwestie

- Filtr NLI nadal przepuszcza złe pary (precyzja 0.2 na ocenie z pilotażu), szczególnie parafrazy. Parafraza
  pozostaje najsłabszą transformacją i tak to opiszemy w artykule.
- Próg NLI jest dobrany na 4 dobrych parach. Po pełnym biegu planujemy ocenić ręcznie nową próbkę (`review`),
  m.in. po to, żeby sprawdzić synonimy według części mowy.
- Brak balansu etykiet po filtrze decyzji detektora (w pilotażu 3 z 15 par ludzkich dla parafrazy) zostaje.
  Podział na etykiety w wynikach pokaże, czy wnioski różnią się dla tekstów ludzkich i ChatGPT, ale dla małych
  grup przedziały ufności będą szerokie.
- Pobieranie wag `cross-encoder/nli-deberta-v3-xsmall` z Hugging Face zawieszało się lokalnie (transfer Xet).
  Pomogło ustawienie `HF_HUB_DISABLE_XET=1`.

## Do zrobienia (tydzień 7)

- Pełny bieg `full.yaml` w Colabie (T4) i notatka z wynikami w `docs/progress`.
- Ręczna ocena próbki par z pełnego biegu i porównanie z progami SBERT i NLI.
- Wykresy: ranking metod, stabilność według transformacji i etykiety, zależność od zmiany pewności detektora.
