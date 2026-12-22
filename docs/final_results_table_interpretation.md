# Interpretacja finalnej tabeli wyników

## Co przedstawia tabela?

Tabela porównuje stabilność wyjaśnień trzech metod XAI — Integrated Gradients (IG), Partition SHAP i LIME — po zmianie tekstu, która ma zachować jego znaczenie. Wynik w każdej komórce to średnia **korelacja rang Spearmana** między atrybucjami wyrównanych słów w tekście oryginalnym i po transformacji.

Spearman przyjmuje wartości od `-1` do `1`:

- `1` oznacza identyczne uporządkowanie ważności słów;
- `0` oznacza brak wyraźnej zgodności między wyjaśnieniami;
- wartość ujemna oznacza odwrócone uporządkowanie ważności.

Im wynik jest bliższy `1`, tym bardziej metoda XAI wskazuje te same słowa jako ważne przed i po transformacji. Wartości w nawiasach kwadratowych w pełnej tabeli są 95% przedziałami ufności wyliczonymi bootstrapem.

## Finalna tabela

| Transformacja | IG | SHAP | LIME |
|---|---:|---:|---:|
| Synonimy — v2 (n=158) | 0.931 | 0.937 | 0.218 |
| Back-translation — v2 (n=63) | 0.561 | 0.467 | 0.081 |
| Parafraza — v3.1 (n=43) | 0.437 | 0.276 | 0.073 |

## Jak czytać wyniki dla każdej transformacji?

### Synonimy

IG (`0.931`) i SHAP (`0.937`) są niemal niezmiennicze względem podmiany synonimów. Oznacza to, że gdy niewielka część słów zostaje zastąpiona bliskimi znaczeniowo odpowiednikami, obie metody wskazują praktycznie te same fragmenty tekstu jako ważne dla decyzji detektora.

LIME osiąga tylko `0.218`. Nawet minimalna zmiana leksykalna prowadzi więc do wyraźnie innej kolejności ważności słów. To nie jest efekt zmiany znaczenia, ponieważ para została zaakceptowana przez filtry jakości; wskazuje to na mniejszą stabilność samego wyjaśnienia LIME.

### Back-translation

Po tłumaczeniu EN→DE→EN stabilność spada: IG osiąga `0.561`, SHAP `0.467`, a LIME `0.081`. Tekst pozostaje na tyle podobny, aby przejść kontrolę semantyczną i zachować decyzję klasyfikatora, jednak zmiana sformułowań, szyku lub wyboru słów powoduje zmianę map atrybucji.

IG zachowuje umiarkowaną zgodność, SHAP jest trochę mniej stabilny, a LIME pozostaje blisko braku zgodności. Pokazuje to, że stabilność XAI jest wrażliwa nie tylko na sens tekstu, lecz także na sposób jego zapisania.

### Parafraza

Parafraza jest najtrudniejszą transformacją. W końcowym, bardziej rygorystycznym runie v3.1 IG osiąga `0.437`, SHAP `0.276`, a LIME `0.073`. Oznacza to, że nawet parafrazy zachowujące sens i zaakceptowane przez filtry jakości prowadzą do istotnych zmian w wyjaśnieniach.

Nie należy interpretować tego wyłącznie jako błędu metod XAI. Detektor rozróżnia tekst ludzki i ChatGPT częściowo na podstawie stylu, konstrukcji zdań oraz doboru słów. Parafraza celowo zmienia właśnie te elementy, dlatego zmiana atrybucji może odzwierciedlać rzeczywistą zmianę sygnałów używanych przez detektor. Mimo tego IG zachowuje najwyższą zgodność również w tym najtrudniejszym wariancie.

## Co to oznacza dla projektu?

### 1. Główna hipoteza została potwierdzona

Stabilność maleje wraz z inwazyjnością transformacji:

```text
synonimy  >  back-translation  >  parafraza
```

Ta sama kolejność pojawia się dla IG, SHAP i LIME. Zatem podobieństwo znaczeniowe tekstów nie wystarcza do zagwarantowania stabilności wyjaśnień.

### 2. IG jest najlepszą metodą w tym eksperymencie

IG wygrywa dla back-translation i parafrazy, a dla synonimów przegrywa z SHAP minimalnie (`0.931` wobec `0.937`). Średnia ranga IG między trzema transformacjami wynosi `1.33`, SHAP `1.67`, a LIME `3.00`.

W praktyce IG daje najlepszy kompromis między stabilnością a kosztem. W v2 jedno wyjaśnienie IG trwało średnio około `0.235 s`, SHAP około `1.273 s`, a LIME około `1.989 s`. IG jest więc jednocześnie najszybszy i najlepszy albo prawie najlepszy jakościowo.

### 3. SHAP jest mocną alternatywą, szczególnie dla małych zmian

SHAP osiągnął najwyższy wynik dla synonimów i był drugi dla pozostałych transformacji. Jeżeli badanie dotyczy przede wszystkim niewielkich zmian leksykalnych, SHAP i IG można traktować jako równie wiarygodne. Przy silniejszej zmianie tekstu przewaga przechodzi na stronę IG.

### 4. LIME wymaga ostrożnej interpretacji

LIME jest ostatni w każdym wierszu tabeli. Wyniki `0.218`, `0.081` i `0.073` oznaczają, że jego mapy atrybucji często zmieniają się bardzo mocno mimo zachowania znaczenia oraz decyzji detektora.

Wysokie wartości LIME po normalizacji do własnego rerunu nie obalają tego wniosku. Rerun LIME również jest losowy i niestabilny, więc normalizacja może dawać pozornie dobry wynik. Do porównania metod należy używać przede wszystkim bezwzględnego Spearmana i Top-k Jaccarda.

### 5. Wyniki dotyczą wiarygodnych, ale selektywnie wybranych par

Do obliczeń weszły tylko pary, które nie zmieniły decyzji detektora i przeszły filtry długości, SBERT, NLI oraz ochrony faktów. Dla parafrazy v3.1 użyto pięciu kandydatów i wybrano najlepszego; ślepy audyt AI-assisted sprawdził 15 zaakceptowanych par i ocenił wszystkie jako zachowujące znaczenie.

To wzmacnia wiarygodność głównego wniosku, ale oznacza też, że nie mierzymy stabilności wyjaśnień w sytuacji, w której transformacja zmienia decyzję detektora. Jest to świadome ograniczenie eksperymentu: badamy niezmienniczość wyjaśnień przy tej samej decyzji modelu.

## Ważne zastrzeżenie dotyczące wersji eksperymentu

Synonimy i back-translation pochodzą z v2, czyli głównego finalnego runa z trzema transformacjami. Parafraza pochodzi z v3.1, ponieważ ta wersja wprowadziła lepszą kontrolę jakości: pięciu kandydatów, silniejszy próg obustronnego NLI oraz kontrolę relacji negowanych.

Nie jest to jeden wspólny run wszystkich trzech transformacji. Jest to świadomie wybrany **końcowy zestaw dowodów**: dla każdej transformacji używamy najlepiej zweryfikowanego dostępnego wyniku. Dlatego nie należy interpretować niewielkiej różnicy między parafrazą v2 a v3.1 jako przyczynowego wzrostu lub spadku stabilności XAI — zmienił się również zbiór zaakceptowanych par.

## Zdanie do wykorzystania w prezentacji

> W badanym detektorze zachowanie znaczenia tekstu nie gwarantuje zachowania wyjaśnienia. Integrated Gradients i SHAP pozostają stabilne przy małych zmianach leksykalnych, lecz ich stabilność spada po back-translation i parafrazie. LIME jest najmniej stabilny we wszystkich wariantach, a IG daje najlepszy kompromis między stabilnością i kosztem obliczeniowym.
