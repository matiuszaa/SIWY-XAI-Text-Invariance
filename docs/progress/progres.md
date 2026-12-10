# Stan pracy

| Etap        | Co robi                                                                       | Stan                                          |
|-------------|-------------------------------------------------------------------------------|-----------------------------------------------|
| `prepare`   | Pobranie HC3, filtr 50–150 słów, losowanie i sumy kontrolne                   | Gotowy                                        |
| `transform` | Synonimy WordNet według części mowy, back-translation EN-DE-EN, parafraza T5  | Gotowy, z wznawianiem                         |
| `filter`    | Stosunek długości, SBERT, dwustronne wynikanie NLI, ta sama decyzja detektora | Gotowy; próg NLI 0.5 dobrany na pilotażu      |
| `review`    | Próbka par do ręcznej oceny i podsumowanie progów SBERT i NLI                 | Gotowy; ocena pilotażu zrobiona (30 par)      |
| `explain`   | Atrybucje IG, LIME i SHAP (ferret), czas wyjaśnień                            | Gotowy, z wznawianiem i ziarnem per tekst     |
| `metrics`   | Wyrównanie słów, Spearman, Top-k Jaccard, cosinus i baseline'y                | Gotowy, z bootstrapem i podziałem na etykiety |
| `report`    | Tabele, wykresy i ranking metod XAI                                           | Tabele, ranking, W&B; wykresy w tyg. 8        |

## Notatki tygodniowe

- [Tydzień 3](tydzien_03.md) - back-translation, parafraza, filtry jakości, ręczna ocena par
- [Tydzień 4](tydzien_04.md) - simalign, LIME i SHAP, pomiar czasu, W&B
- [Tydzień 5](tydzien_05.md) - cosinus, baseline'y, bootstrap, ranking, konfiguracja pilotażu
- [Pilotaż](pilot.md) - 30 tekstów na T4: wyniki, czasy i problemy do rozwiązania przed pełnym biegiem
- [Tydzień 6](tydzien_06.md) - poprawki po pilotażu: ziarno per tekst, synonimy według części mowy, filtr NLI,
  wyniki z podziałem na etykiety; opóźnienie względem harmonogramu
