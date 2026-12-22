# Prezentacja końcowa dla prowadzącego

## Cel prezentacji

Pokazać, że zbudowaliśmy kompletny i odtwarzalny pipeline do badania stabilności wyjaśnień XAI dla detektora tekstów generowanych przez LLM oraz odpowiedzieć na pytanie: **czy wyjaśnienia pozostają stabilne po transformacji zachowującej znaczenie i która metoda XAI jest najbardziej odporna?**

## Najważniejsza teza

> Po kontroli zachowania znaczenia IG i SHAP są wyraźnie bardziej stabilne od LIME. Stabilność wyjaśnień spada wraz z inwazyjnością transformacji: synonimy → back-translation → parafraza. IG daje najlepszy łączny kompromis stabilności i kosztu obliczeniowego.

---

## Proponowana struktura prezentacji

### Slajd 1 — Problem i pytanie badawcze

**Problem:** Detektor może zachować tę samą decyzję po zmianie tekstu, ale wyjaśnienie tej decyzji może wskazywać zupełnie inne słowa.

**Pytanie badawcze:**

> Czy mapy atrybucji dla detektora tekstów tworzonych przez LLM pozostają stabilne, gdy tekst zostaje przekształcony z zachowaniem znaczenia? Jeśli nie, która metoda XAI jest najbardziej odporna?

**Hipotezy:**

- stabilność będzie malała wraz z siłą transformacji;
- LIME będzie najmniej stabilny ze względu na losowy charakter metody;
- IG i SHAP będą bardziej odporne.

### Slajd 2 — Dane i pipeline

| Element | Wybór |
|---|---|
| Dane | HC3, angielskie odpowiedzi 50–150 słów |
| Próbka | 200 tekstów: 100 Human, 100 ChatGPT |
| Detektor | `Hello-SimpleAI/chatgpt-detector-roberta` |
| Transformacje | synonimy, EN→DE→EN, parafraza T5 |
| XAI | IG, LIME, Partition SHAP |
| Metryki | Spearman, Top-k Jaccard, cosine similarity |

Pipeline:

```text
HC3 → transformacja → filtr jakości → ta sama decyzja detektora
    → IG / LIME / SHAP → wyrównanie słów → metryki stabilności
```

### Slajd 3 — Dlaczego potrzebowaliśmy kilku wersji eksperymentu?

| Wersja | Status | Znaczenie |
|---|---|---|
| v1 | preliminary | Pierwszy pełny baseline; bez ochrony liczb, nazw własnych i negacji. |
| v2 | finalny dla 3 transformacji | Dodano kontrolę faktów i audyt AI-assisted. |
| v3 / v3.1 | finalny dla parafrazy | Wprowadzono 5 kandydatów, mocniejszy NLI i kontrolę relacji negowanych. |

**Najważniejsza decyzja metodologiczna:** v1 nie jest wynikiem głównym. Dla synonimów i back-translation używamy v2, a dla parafrazy v3.1.

### Slajd 4 — Kontrola jakości transformacji

Para trafiała do obliczeń XAI tylko, gdy:

1. transformacja była technicznie poprawna;
2. długość mieściła się w zakresie 0.7–1.3 oryginału;
3. SBERT i obustronne NLI potwierdzały podobieństwo;
4. chronione fakty — liczby, nazwy własne i negacje — nie zostały zmienione;
5. decyzja detektora nie zmieniła się.

W parafrazie v3.1 generowaliśmy **5 kandydatów** i wybieraliśmy najlepszy po filtrach. Pełny audyt AI-assisted sprawdził 15 zaakceptowanych par: **15/15 zachowało znaczenie**.

**Uczciwe zastrzeżenie:** audyt był AI-assisted, nie był niezależną oceną kilku ludzi.

### Slajd 5 — Ile par przeszło filtry?

Wstaw wykres: [accepted_pair_rates_by_version.png](../data/interim/final-summary/figures/accepted_pair_rates_by_version.png)

| Wersja | Synonimy | Back-translation | Parafraza |
|---|---:|---:|---:|
| v1 — wstępna | 147/200 | 99/200 | 62/200 |
| v2 — finalny protokół | 158/200 | 63/200 | 35/200 |
| v3.1 — tylko parafraza | — | — | 43/200 |

**Komentarz:** v2 jest celowo bardziej restrykcyjny niż v1. V3.1 odzyskuje część poprawnych parafraz dzięki pięciu kandydatom, ale nadal utrzymuje rygor jakości.

### Slajd 6 — Główny wynik

Wstaw wykres: [final_recommended_spearman.png](../data/interim/final-summary/figures/final_recommended_spearman.png)

| Transformacja | IG | SHAP | LIME |
|---|---:|---:|---:|
| Synonimy — v2 (n=158) | 0.931 | 0.937 | 0.218 |
| Back-translation — v2 (n=63) | 0.561 | 0.467 | 0.081 |
| Parafraza — v3.1 (n=43) | 0.437 | 0.276 | 0.073 |

**Jak czytać:** wyższy Spearman oznacza bardziej podobne uporządkowanie ważności słów przed i po transformacji.

### Slajd 7 — Interpretacja

- **Synonimy:** IG i SHAP są prawie niezmiennicze; LIME wyraźnie nie.
- **Back-translation:** IG i SHAP zachowują umiarkowaną stabilność; LIME jest blisko zera.
- **Parafraza:** nawet parafraza zachowująca znaczenie istotnie zmienia wyjaśnienia.

Wniosek: zachowanie znaczenia nie gwarantuje zachowania wyjaśnienia. Detektor może reagować na styl, konstrukcję zdań i wybór słów — właśnie te elementy najsilniej zmienia parafraza.

### Slajd 8 — Ranking metod i koszt

| Metoda | Średnia ranga | Wniosek |
|---|---:|---|
| IG | 1.33 | Pierwsze miejsce dla back-translation i parafrazy; najszybsza metoda. |
| SHAP | 1.67 | Najlepszy wynik dla synonimów; mocna alternatywa dla IG. |
| LIME | 3.00 | Najniższa stabilność dla każdej transformacji. |

| Metoda, v2 | Średni czas jednego wyjaśnienia |
|---|---:|
| IG | 0.235 s |
| SHAP | 1.273 s |
| LIME | 1.989 s |

**Wniosek praktyczny:** IG jest najlepszym kompromisem jakości i kosztu.

### Slajd 9 — Ograniczenia

- Jeden detektor i dane HC3 — nie testujemy generalizacji na innych modelach.
- Audyt jakości jest AI-assisted, a nie niezależny ludzki.
- Po filtrach jest mało par Human dla parafrazy i back-translation; nie wyciągamy silnych wniosków Human vs ChatGPT.
- Badamy tylko pary bez zmiany decyzji detektora.
- V3.1 obejmuje tylko parafrazę; nie jest ponownym pełnym runem trzech transformacji.

### Slajd 10 — Wniosek końcowy

> Wyjaśnienia nie są automatycznie niezmiennicze względem transformacji zachowujących znaczenie. IG i SHAP są stabilniejsze od LIME, lecz stabilność wszystkich metod maleje wraz z siłą zmiany tekstu. W badanym protokole IG jest najbardziej praktycznym wyborem.

---

## Pytania, które może zadać prowadzący

### Dlaczego v2 i v3.1 są połączone w jednej tabeli?

Nie łączymy surowych danych. Tworzymy końcowy zestaw dowodów: v2 jest najlepszym zweryfikowanym wynikiem dla synonimów i back-translation, a v3.1 jest najlepszym zweryfikowanym wynikiem dla parafrazy. W dokumentacji jest to wyraźnie zaznaczone.

### Czy wzrost wyniku IG w parafrazie z v2 do v3.1 jest poprawą metody?

Nie można tego twierdzić przyczynowo. V3.1 ma inny selektor kandydatów i inny zbiór zaakceptowanych par. Używamy go do lepszej jakości danych, nie do deklarowania poprawy IG.

### Dlaczego LIME ma czasem wysokie wyniki znormalizowane?

Normalizacja odnosi wynik do rerunu tej samej metody. LIME jest losowy, więc jego rerun również bywa niestabilny. Wysoka wartość znormalizowana nie oznacza wysokiej stabilności bezwzględnej; Spearman i Top-k Jaccard pokazują, że LIME jest najsłabszy.

### Czy parafraza naprawdę zachowuje sens?

Filtry i audyt AI-assisted nie gwarantują perfekcji, ale v3.1 zwiększa wiarygodność: pięciu kandydatów, NLI, kontrola faktów i relacji negowanych oraz 15/15 poprawnych par w ślepym audycie zaakceptowanej próbki.

### Co zrobilibyśmy dalej?

Niezależny audyt dwóch ludzi, drugi detektor oraz ewentualnie lepszy model parafrazy. Nie są one konieczne, aby obronić obecny wynik, ale zwiększyłyby jego zewnętrzną wiarygodność.

---

## Checklista przed spotkaniem

- [ ] Otworzyć `docs/final_results_for_presentation.md` jako źródło finalnej tabeli.
- [ ] Przygotować slajdy według kolejności powyżej.
- [ ] Wstawić trzy wykresy: akceptacja par, finalny Spearman i powody filtracji v3.1.
- [ ] Wyraźnie oznaczyć v1 jako `preliminary`.
- [ ] Na każdym slajdzie z audytem użyć określenia `AI-assisted audit`, nie `manual validation`.
- [ ] Mieć dostępne konfiguracje `configs/full-v2.yaml` i `configs/full-v3.1.yaml`.
- [ ] Nie uruchamiać ponownie eksperymentu przed prezentacją — finalne artefakty są już gotowe.

## Materiały źródłowe

- [Pełne sprawozdanie](final_project_report.md)
- [Interpretacja tabeli](final_results_table_interpretation.md)
- [Wynik końcowy do prezentacji](final_results_for_presentation.md)
- [Wykresy zbiorcze](../data/interim/final-summary/figures/)
