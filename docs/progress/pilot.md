# Bieg pilotażowy (`configs/pilot.yaml`, 30 tekstów, Colab T4, 09.12 - 10.12)

Pliki: [raport](pilot_report.md), [ocena par](pilot_review.csv), [podsumowanie oceny](pilot_review_summary.md).

## Odchylenie od harmonogramu

Pilotaż był zaplanowany na tydzień 5 (23.11 - 29.11), a wykonaliśmy go 09.12 - 10.12, czyli w tygodniu 7.
Opóźnienie wynosi około tygodnia i zjada bufor z tygodnia 7. Przy uruchomieniu w Colabie trzeba było
ustawić `MPLBACKEND=Agg` (Colab ustawia backend matplotlib, którego nie ma w naszym środowisku) i trzymać
cache modeli na dysku lokalnym. Plik wag detektora czytany z Google Drive był niekompletny.

## Wyniki

- Z 90 par filtr przepuścił 69. Wszystkie 14 zmian decyzji detektora dotyczą back-translation i parafrazy.
  Z 15 tekstów ludzkich zostaje 7 par dla back-translation i 3 dla parafrazy, przy 15 i 15 dla ChatGPT.
  Brak balansu etykiet, który widzieliśmy na `smoke`, potwierdził się.
- Ranking metod według Spearmana: IG > SHAP > LIME, ta sama kolejność dla wszystkich trzech transformacji.
  Stabilność spada od synonimów (IG 0.84) przez back-translation (0.55) do parafrazy (0.46).
- Czas na T4: IG 0.60 s, SHAP 3.7 s, LIME 6.9 s na wyjaśnienie. Cały `explain` dla 99 tekstów (plus 30
  ponownych biegów LIME) trwał około 22 minut. 100 tekstów to około 1.5 godziny, a 200 tekstów około 3 godzin,
  więc oba warianty mieszczą się w darmowym Colabie.

## Problemy wykryte w pilotażu

1. **Filtr SBERT nie odróżnia dobrych par od złych.** W ocenie 30 par tylko 4 zachowały znaczenie, a żaden próg
   nie daje sensownej precyzji (0.09 - 0.17 dla progów 0.85 - 0.98, tabela w podsumowaniu oceny). Podmiany
   synonimów, które zmieniają sens ("ice" -> "methamphetamine", "capacity" -> "content"), mają podobieństwo
   0.96 - 0.998, bo zmieniają tylko kilka słów. Podobieństwa w podsumowaniu zostały przeliczone lokalnie tym
   samym modelem SBERT na podstawie tekstów z `pilot_review.csv`.
2. **Synonimy WordNet są niskiej jakości.** 9 z 10 ocenionych podmian zmienia znaczenie. Losowy wybór spośród
   wszystkich znaczeń słowa, bez części mowy, daje słowa spoza kontekstu.
3. **Ten sam seed LIME dla oryginału i transformacji zawyża wyniki LIME.** Dla synonimów LIME ma wyższą zgodność
   między oryginałem a transformacją (Spearman 0.42) niż między dwoma biegami na tym samym oryginale (0.27),
   więc wynik znormalizowany przekracza 1. Przy tej samej liczbie tokenów i tym samym ziarnie LIME losuje te same
   maski, więc szum jest wspólny. Ponowny bieg używa innego ziarna, dlatego wychodzi niżej. Porównanie jest
   uczciwe dopiero przy niezależnych ziarnach dla każdego tekstu.

## Uwaga do oceny par

Ocenę wstępną wykonał model językowy na podstawie kryteriów zapisanych w prompcie: zmiana faktów, liczb,
negacji, relacji przyczynowych lub złe znaczenie słowa oznacza "nie". Kryteria są surowe, bo w benchmarku
transformacja ma zachowywać znaczenie w całości. Wszystkie 30 ocen zweryfikowaliśmy ręcznie i zgadzamy się
z każdą z nich (30 / 30).
