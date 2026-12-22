# Sprawozdanie końcowe: niezmienniczość wyjaśnień XAI dla detektora tekstów LLM

## Streszczenie

Badaliśmy, czy wyjaśnienia klasyfikatora `Hello-SimpleAI/chatgpt-detector-roberta` pozostają stabilne po angielskich transformacjach tekstu zachowujących znaczenie. Użyliśmy 200 tekstów HC3 (po 100 ludzkich i ChatGPT), trzech transformacji — synonimów, tłumaczenia EN→DE→EN i parafrazy — oraz trzech metod XAI: Integrated Gradients (IG), LIME i Partition SHAP.

Głównym wynikiem jest to, że stabilność nie jest pełna i silnie zależy od skali transformacji. W finalnym protokole v2 IG i SHAP są bardzo stabilne przy zamianie synonimów, umiarkowanie stabilne po back-translation, a najsłabsze po parafrazie. LIME jest zdecydowanie najmniej stabilny według bezwzględnych metryk. Końcowy run v3.1 potwierdza ten porządek dla rygorystyczniej wybranych parafraz: IG (Spearman 0.437) > SHAP (0.276) > LIME (0.073).

## Pytanie badawcze i odpowiedź

**Pytanie:** Czy mapy atrybucji dla detektora tekstów tworzonych przez LLM pozostają stabilne, gdy tekst jest przekształcony z zachowaniem znaczenia; a jeśli nie, która metoda XAI jest najbardziej odporna?

**Odpowiedź:** Nie, niezmienniczość nie jest pełna. Dla małych zmian leksykalnych jest bardzo wysoka dla IG i SHAP, lecz spada dla silniejszych transformacji. W badanym protokole najbardziej odporna jest **IG**, przy czym dla synonimów SHAP osiąga wynik praktycznie równy lub nieznacznie wyższy. **LIME** jest najsłabszy dla każdej transformacji w bezwzględnej korelacji rang i zgodności Top-k.

Wynik należy rozumieć jako ocenę stabilności na parach, które jednocześnie przeszły kontrolę sensu i nie zmieniły decyzji detektora. Nie jest to dowód, że metoda XAI jest globalnie lepsza dla każdego detektora i każdego typu tekstu.

## Dane i metoda

- **Dane:** HC3; teksty angielskie długości 50–150 słów, 200 oryginałów (100 Human, 100 ChatGPT).
- **Detektor:** `Hello-SimpleAI/chatgpt-detector-roberta`.
- **Transformacje:** WordNet synonyms, MarianMT back-translation EN→DE→EN, T5 paraphrase zdanie po zdaniu.
- **XAI:** IG (50 kroków), LIME (1000 próbek; dodatkowy rerun z innym seedem), Partition SHAP.
- **Wyrównanie:** dokładna mapa pozycji dla synonimów; SimAlign dla back-translation i parafrazy.
- **Metryki:** Spearman atrybucji wyrównanych słów, Top-k Jaccard (k = 10% słów), cosine similarity; bootstrapowe 95% CI; baseline losowy i rerun metody.
- **Warunek eksperymentu:** para trafia do XAI tylko, gdy transformacja jest poprawna, mieści się w granicach długości, zachowuje decyzję detektora oraz przechodzi wymagane filtry semantyczne.

## Ewolucja protokołu i rozwiązane problemy

| Wersja | Rola | Co wykryto | Co zmieniono / jak interpretować |
|---|---|---|---|
| v1 | pierwszy pełny baseline | Brak ochrony faktów pozwalał przejść parom ze zmienionymi liczbami, nazwami własnymi i negacjami. | Status **preliminary**; służy wyłącznie jako analiza wrażliwości. |
| v2 | finalny protokół dla 3 transformacji | Parafrazer tworzył część semantycznie wadliwych wyników. | Dodano kontrolę liczb, nazw własnych i negacji; wykonano ślepy audyt AI-assisted. To główny wynik dla porównania transformacji. |
| v3 | pilot parafrazy | Jeden kandydat za często był słaby; większa akceptacja nie gwarantowała jakości. | Generowanie 5 kandydatów i selekcja po filtrach; pilot podniósł liczbę zaakceptowanych par, ale część zaakceptowanych nadal była wadliwa. |
| v3.1 | końcowy protokół parafrazy | Trzeba było ograniczyć fałszywie poprawne parafrazy. | Podniesiono obustronne NLI z 0.5 do 0.7 i dodano opt-in kontrolę relacji po negacji; wykonano pełny run i audyt. |

### Kontrola jakości transformacji

V2 wprowadził ochronę faktów, a v3.1 dodatkowo wybór spośród pięciu kandydatów i kontrolę predykatu po negacji. Dzięki temu do końcowego XAI nie trafiały oczywiste błędy typu zmieniony numer, nazwa własna, negacja lub część relacji negowanej.

Kontrola jest jednak konserwatywna. W pełnym audycie v3.1 oceniono 45 par w ciemno (AI-assisted):

| Stratum audytu v3.1 | Zachowany sens | Zmieniony sens | Wniosek |
|---|---:|---:|---|
| Zaakceptowane | 15/15 | 0/15 | Próbka zaakceptowanych par jest czysta semantycznie. |
| Odrzucone: fact preservation | 8/15 | 7/15 | Reguła wykrywa błędy, ale odrzuca też poprawne parafrazy. |
| Odrzucone: negated relation | 8/15 | 7/15 | Także jest bezpieczna, lecz zbyt restrykcyjna. |

To nie jest ręczna walidacja niezależnych ekspertów. Jest to audyt wspomagany przez AI i należy go tak nazywać w prezentacji lub artykule.

## Liczba zaakceptowanych par

| Wersja | Synonimy | Back-translation | Parafraza | Razem / zakres |
|---|---:|---:|---:|---|
| v1 — wstępna | 147/200 | 99/200 | 62/200 | 308/600 |
| v2 — finalny protokół | 158/200 | 63/200 | 35/200 | 256/600 |
| v3.1 — tylko parafraza | — | — | 43/200 | 43/200 |

V2 jest bardziej selektywny niż v1, co było zamierzone. V3.1 nie jest trzecią pełną replikacją v2: dotyczy tylko parafrazy, z nowym generowaniem pięciu kandydatów i silniejszym filtrowaniem. Jego wyniki należy zestawiać z kolumną „parafraza”, a nie agregować z v2 do jednego rankingu transformacji.

## Główne wyniki XAI — v2

Poniższa tabela przedstawia średnią korelację rang Spearmana dla wszystkich zaakceptowanych par; nawiasy to bootstrapowe 95% CI.

| Transformacja | IG | SHAP | LIME | Interpretacja |
|---|---:|---:|---:|---|
| Synonimy (n=158) | 0.931 [0.898, 0.954] | **0.937 [0.924, 0.951]** | 0.218 [0.189, 0.250] | IG i SHAP są niemal niezmiennicze; LIME nie. |
| Back-translation (n=63) | **0.561 [0.491, 0.627]** | 0.467 [0.375, 0.552] | 0.081 [0.048, 0.113] | Umiarkowana stabilność IG/SHAP; LIME blisko zera. |
| Parafraza (n=35) | **0.405 [0.322, 0.472]** | 0.329 [0.233, 0.424] | 0.108 [0.074, 0.144] | Najtrudniejsza transformacja dla wszystkich metod. |

Top-k Jaccard potwierdza ten obraz: dla synonimów wynosi 0.815 (IG) i 0.811 (SHAP), dla back-translation 0.342 i 0.297, a dla parafrazy 0.223 i 0.219. LIME ma odpowiednio 0.191, 0.122 i 0.111.

Pokrycie wyrównania słów wynosiło 1.000 dla synonimów, 0.980 dla back-translation oraz 0.851 dla parafrazy. Część spadku przy parafrazie wynika więc zarówno ze zmiany atrybucji, jak i z mniejszej liczby bezpośrednio porównywalnych słów.

## Wynik końcowy dla parafrazy — v3.1

V3.1 używa wyłącznie par, które przeszły bardziej wymagającą kontrolę. Z 200 tekstów zaakceptowano 43 pary: 6 Human i 37 ChatGPT.

| Metoda | Spearman [95% CI] | Top-k Jaccard [95% CI] | Cosine [95% CI] |
|---|---:|---:|---:|
| IG | **0.437 [0.377, 0.490]** | **0.247 [0.210, 0.288]** | **0.638 [0.540, 0.729]** |
| SHAP | 0.276 [0.180, 0.355] | 0.208 [0.166, 0.251] | 0.520 [0.451, 0.581] |
| LIME | 0.073 [0.036, 0.108] | 0.106 [0.081, 0.136] | 0.345 [0.289, 0.397] |

Wersja v3.1 potwierdza ranking z v2, ale nie jest testem „poprawy XAI”: zmienił się zbiór zaakceptowanych par i generator selekcji. Porównanie IG dla parafrazy v2 (0.405) i v3.1 (0.437) jest opisowe, nie przyczynowe.

## Odpowiedzi na szczegółowe pytania

### 1. Czy wyjaśnienia pozostają stabilne?

Tylko dla łagodnych transformacji. Synonimy zachowują wysoką zgodność IG i SHAP (Spearman około 0.93), back-translation daje zgodność umiarkowaną (0.47–0.56), a parafraza niską do umiarkowanej (0.28–0.44). Zatem zachowanie znaczenia nie gwarantuje zachowania mapy atrybucji.

### 2. Która metoda XAI jest najbardziej odporna?

IG ma pierwszy średni ranking w v2: wygrywa dla back-translation i parafrazy. SHAP jest bardzo blisko IG, a dla synonimów ma wynik minimalnie wyższy. LIME jest ostatni we wszystkich trzech transformacjach.

### 3. Czy siła transformacji ma znaczenie?

Tak. Kolejność stabilności jest zgodna z hipotezą: **synonimy > back-translation > parafraza**. Dotyczy to zarówno Spearmana, jak i Top-k Jaccarda.

### 4. Czy wyniki znormalizowane LIME zmieniają wniosek?

Nie. Wysokie wartości normalizowane LIME są skutkiem niskiego wyniku jego własnego rerunu (LIME ma szum losowy), a nie wysokiej zgodności wyjaśnień po transformacji. Do porównania metod należy używać przede wszystkim wartości bezwzględnych oraz rerunu jako kontroli szumu.

### 5. Czy można wnioskować o różnicy Human vs ChatGPT?

Nie w sposób rozstrzygający dla parafrazy i back-translation, ponieważ po filtrach liczby Human są małe: w v2 odpowiednio 2 i 19, a w v3.1 dla parafrazy 6. Wyniki per etykieta są wyłącznie opisowe. Dla synonimów liczebności są większe (76 Human, 82 ChatGPT), ale nadal nie były główną hipotezą projektu.

## Koszt obliczeniowy

W v2 LIME był najwolniejszy: około 1,990 s na wyjaśnienie i 1 189,6 s łącznie. SHAP potrzebował około 1,273 s na wyjaśnienie (543,5 s łącznie), a IG około 0,235 s (100,3 s łącznie). IG jest więc zarazem najlepszy lub współnajlepszy jakościowo i najtańszy obliczeniowo w tej konfiguracji.

## Ograniczenia

- Jeden detektor trenowany na HC3; brak testu na drugim detektorze i poza rozkładem danych.
- Audyty semantyczne były AI-assisted, nie niezależną oceną kilku ludzi.
- Filtry faktów i relacji mają zauważalne fałszywe odrzucenia; v3.1 maksymalizuje precyzję zaakceptowanych par kosztem recallu.
- Filtr decyzji detektora ogranicza analizę do par, dla których etykieta modelu nie zmieniła się; nie mierzymy stabilności wyjaśnień po label flipie.
- Parafraza i back-translation wymagają automatycznego wyrównania słów; niższe coverage częściowo ogranicza porównywalność.
- V1 nie może być traktowany jako finalny wynik, bo nie chronił faktów. V3.1 nie zastępuje v2 w rankingu trzech transformacji, gdyż obejmuje wyłącznie parafrazę.

## Wykresy końcowe

![Odsetek zaakceptowanych par w wersjach protokołu](../data/interim/final-summary/figures/accepted_pair_rates_by_version.png)

![Spearman w wersjach protokołu](../data/interim/final-summary/figures/spearman_across_versions.png)

![Powody akceptacji i odrzucenia w v3.1](../data/interim/final-summary/figures/v3_1_filter_outcomes.png)

## Artefakty końcowe

- `data/interim/full-xai-invariance/RUN_STATUS.md` — status v1: preliminary.
- `data/interim/full-xai-invariance-v2/report.md` — pełny raport v2.
- `docs/full_v2_analysis.md` — wcześniejsza analiza v2.
- `data/interim/full-xai-invariance-v3.1/report.md` — pełny raport końcowego runa parafrazy.
- `data/interim/full-xai-invariance-v3.1/filter_audit_analysis.md` — audyt AI-assisted v3.1.
- `data/interim/full-xai-invariance-v2/figures/` oraz `data/interim/full-xai-invariance-v3.1/figures/` — wykresy per run.
- `data/interim/final-summary/figures/` — wykresy porównawcze między wersjami.

## Rekomendacja końcowa

Do głównego wyniku projektu należy użyć **v2** dla porównania synonimów, back-translation i parafrazy oraz **v3.1** jako końcowego, lepiej zweryfikowanego wyniku dla parafrazy. Najbezpieczniejsza teza do prezentacji brzmi:

> Po kontroli zachowania znaczenia IG i SHAP są wyraźnie bardziej stabilne niż LIME. Stabilność wyjaśnień spada wraz z inwazyjnością transformacji: jest bardzo wysoka dla synonimów, umiarkowana dla back-translation i niska do umiarkowanej dla parafrazy. IG oferuje najlepszy kompromis między stabilnością a kosztem obliczeniowym.
