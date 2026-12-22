# Analiza pełnego biegu v2

## Status i jakość danych

Pełny bieg v2 objął 200 tekstów, czyli 600 prób transformacji. Po filtrach
zaakceptowano 256 par (42.7%). W porównaniu z wstępnym biegiem v1 (308 par)
v2 jest bardziej selektywny, ponieważ dodatkowo chroni liczby, nazwy własne
i negacje. Jest to zamierzony kompromis: liczba par jest niższa, ale pary
mają lepiej zachowywać znaczenie.

| Transformacja | Zaakceptowane | Human | ChatGPT | Główny powód odrzucenia |
|---|---:|---:|---:|---|
| Synonimy | 158 / 200 | 76 | 82 | NLI: 36 |
| Back-translation | 63 / 200 | 19 | 44 | Zachowanie faktów: 90 |
| Parafraza | 35 / 200 | 2 | 33 | Zachowanie faktów: 101 |

Ślepy audyt wspomagany przez AI objął 50 par. Z 20 par odrzuconych przez
filtr zachowania faktów 16 rzeczywiście zmieniało znaczenie (80%). Z 30
automatycznie zaakceptowanych par 27 zachowywało znaczenie (90%). Nie jest
to niezależna ocena człowieka, ale potwierdza użyteczność filtra.

## Główny wynik: stabilność wyjaśnień

Ranking metod według średniego Spearmana jest taki sam dla v1 i v2:

1. IG
2. SHAP
3. LIME

| Transformacja | IG Spearman [95% CI] | SHAP Spearman [95% CI] | LIME Spearman [95% CI] |
|---|---:|---:|---:|
| Synonimy | 0.931 [0.898, 0.954] | 0.937 [0.924, 0.951] | 0.218 [0.189, 0.250] |
| Back-translation | 0.561 [0.491, 0.627] | 0.467 [0.375, 0.552] | 0.081 [0.048, 0.113] |
| Parafraza | 0.405 [0.322, 0.472] | 0.329 [0.233, 0.424] | 0.108 [0.074, 0.144] |

IG i SHAP są bardzo stabilne dla konserwatywnych zamian synonimów, ale ich
stabilność spada wraz z siłą transformacji. Back-translation zachowuje więcej
wspólnych pozycji słów (pokrycie wyrównania 0.980) niż parafraza (0.851), co
częściowo wyjaśnia wyższe wartości metryk dla back-translation.

LIME ma najniższe wyniki bezwzględne we wszystkich transformacjach. Wyniki
znormalizowane względem własnego rerunu bywają wysokie, ponieważ rerun LIME
jest także niestabilny. Nie należy interpretować tego jako wysokiej
stabilności LIME względem zmiany tekstu.

## Porównanie z v1

Wersja v2 zachowuje główny wniosek z v1 mimo ostrzejszego protokołu:

- back-translation: IG 0.501 -> 0.561, SHAP 0.404 -> 0.467;
- parafraza: IG 0.418 -> 0.405, SHAP 0.342 -> 0.329;
- synonimy: IG 0.914 -> 0.931, SHAP 0.916 -> 0.937.

Przedziały ufności między wersjami częściowo się pokrywają, dlatego nie należy
opisywać tych zmian jako dowodu poprawy konkretnej metody XAI. Istotna jest
odporność rankingu na zmianę protokołu filtrowania.

## Etykiety Human i ChatGPT

Wyniki według etykiety są opisowe, nie rozstrzygające. Back-translation ma
tylko 19 zaakceptowanych par ludzkich, a parafraza zaledwie 2. Nie należy więc
formułować wniosków o różnicy Human--ChatGPT dla parafrazy. Podział dla
synonimów (76 i 82) jest wystarczająco liczny, ale nadal dodatkowy.

## Wniosek do artykułu

Po kontroli jakości transformacji IG i SHAP zachowują większą zgodność
atrybucji niż LIME. Zgodność jest niemal pełna dla synonimów, umiarkowana dla
back-translation i najniższa dla parafrazy. Wniosek o słabej stabilności LIME
jest silny dla metryk bezwzględnych; wyniki znormalizowane trzeba interpretować
z uwzględnieniem dużej zmienności rerunu LIME.

## Jak zwiększyć akceptację parafraz

Nie należy obniżać progów NLI ani wyłączać filtra faktów: audyt pokazuje, że
odrzuca on głównie rzeczywiste zmiany znaczenia. Lepsze są następujące opcje:

1. **Strojenie obecnego generatora w osobnym pilocie.** `repetition_penalty: 10.0`
   jest bardzo wysoki i sprzyja nienaturalnym substytucjom. Porównaj 1.2, 1.5
   i brak tej kary na tych samych 50 tekstach, bez zmiany filtrów.
2. **Generowanie kilku kandydatów na zdanie.** Wygeneruj 3--5 parafraz,
   odrzuć kandydatów naruszających fakty, a następnie wybierz najwyższy wynik
   NLI. Selekcja nie może wykorzystywać wyniku XAI ani predykcji detektora.
3. **Model instrukcyjny nastawiony na wierność.** Użyj modelu, który potrafi
   wykonać instrukcję: preserve all entities, numbers, negations, and
   agent--action relations; do not add or remove facts. Wymaga to nowego pilota.
4. **Jeśli brak czasu:** pozostaw parafrazę jako trudną analizę dodatkową,
   a synonimy i back-translation traktuj jako główne transformacje.

Najmniejsza bezpieczna następna zmiana to pilot z niższym `repetition_penalty`.
