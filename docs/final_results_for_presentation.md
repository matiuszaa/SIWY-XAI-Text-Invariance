# Wynik końcowy projektu — wersja do prezentacji

## Jednozdaniowa teza

Po kontroli zachowania znaczenia **IG i SHAP są wyraźnie bardziej stabilne od LIME**, a stabilność wyjaśnień spada wraz z siłą transformacji: **synonimy → back-translation → parafraza**. IG daje najlepszy łączny kompromis stabilności i kosztu obliczeniowego.

## Co jest wynikiem końcowym

Nie łączymy surowych danych v2 i v3.1 w jeden nowy run. Używamy ich jako **zestawu dowodów końcowych**:

| Transformacja | Użyty run | Powód wyboru |
|---|---|---|
| Synonimy | v2 | Jest to finalny, audytowany run dla wszystkich trzech transformacji. |
| Back-translation | v2 | Jest to finalny, audytowany run dla wszystkich trzech transformacji. |
| Parafraza | v3.1 | Ma pięciu kandydatów, mocniejszy NLI, kontrolę relacji negowanych i osobny pełny audyt jakości. |

V1 pozostaje wyłącznie baseline'em wstępnym. Nie używamy go do głównej tezy, ponieważ nie obejmował ochrony liczb, nazw własnych i negacji.

## Finalna tabela wyników

Metryka główna: średnia korelacja rang Spearmana między atrybucjami wyrównanych słów. Nawiasy oznaczają bootstrapowe 95% CI.

| Transformacja | IG | SHAP | LIME | Zwycięzca |
|---|---:|---:|---:|---|
| Synonimy — v2 (n=158) | 0.931 [0.898, 0.954] | **0.937 [0.924, 0.951]** | 0.218 [0.189, 0.250] | SHAP, praktycznie remis z IG |
| Back-translation — v2 (n=63) | **0.561 [0.491, 0.627]** | 0.467 [0.375, 0.552] | 0.081 [0.048, 0.113] | IG |
| Parafraza — v3.1 (n=43) | **0.437 [0.377, 0.490]** | 0.276 [0.180, 0.355] | 0.073 [0.036, 0.108] | IG |

Ranking według Spearmana: **IG: średnia ranga 1.33**, **SHAP: 1.67**, **LIME: 3.00**.

![Wynik końcowy — Spearman](../data/interim/final-summary/figures/final_recommended_spearman.png)

## Odpowiedzi na pytania badawcze

### Czy wyjaśnienia są niezmiennicze względem transformacji zachowujących znaczenie?

Nie w pełni. Dla synonimów IG i SHAP są niemal niezmiennicze (około 0.93 Spearmana), dla back-translation stabilność jest umiarkowana (0.47–0.56), a dla parafrazy tylko niska do umiarkowanej (0.28–0.44).

### Która metoda XAI jest najbardziej odporna?

IG. Wygrywa w dwóch z trzech transformacji i jest na drugim miejscu, bardzo blisko SHAP, dla synonimów. SHAP jest mocną alternatywą, natomiast LIME pozostaje najsłabszy w bezwzględnych metrykach dla każdej transformacji.

### Czy hipoteza o rosnącej trudności transformacji się potwierdziła?

Tak. Dla IG, SHAP i LIME obserwujemy tę samą kolejność: synonimy są najłatwiejsze, back-translation trudniejsze, a parafraza najtrudniejsza.

### Czy wysoki wynik znormalizowany LIME oznacza, że LIME jest stabilny?

Nie. Normalizacja wykorzystuje rerun LIME jako górny punkt odniesienia, a sam rerun LIME jest losowy i niestabilny. Dlatego do odpowiedzi na pytanie o stabilność porównujemy przede wszystkim wartości bezwzględne Spearmana i Top-k Jaccarda.

## Jakość par użytych do parafrazy

W v3.1 zaakceptowano 43 z 200 par parafraz. Ślepy audyt AI-assisted sprawdził 15 zaakceptowanych par: **15/15 zachowało znaczenie**. To uzasadnia użycie v3.1 jako końcowego wyniku dla parafrazy, ale nie zastępuje przyszłej oceny przez niezależnych ludzi.

## Co jeszcze brakuje

Wynik obliczeniowy jest zamknięty. Do pełnego oddania projektu brakuje tylko elementów prezentacyjno-walidacyjnych, jeśli są wymagane w kursie:

1. **Ręczny, niezależny audyt semantyczny** — najlepiej 2 osoby oceniające w ciemno te same pary oraz zgodność między oceniającymi. Obecny audyt jest AI-assisted.
2. **Drugi detektor** — potrzebny tylko, jeśli chcemy twierdzić, że wynik generalizuje poza `chatgpt-detector-roberta`.
3. **Finalna prezentacja / artykuł** — można już przygotować z tej tabeli, wykresu i ograniczeń; nie wymaga kolejnego runa.

Nie należy teraz zmieniać filtrów ani ponownie uruchamiać v2/v3.1, bo zmieniłoby to już zweryfikowany zestaw wyników.
