# Manual review: pilot

Annotated pairs: 30 / 30

| Transformation | Annotated | Meaning preserved |
|---|---:|---:|
| backtranslation | 10 | 3 |
| paraphrase | 10 | 0 |
| synonyms | 10 | 1 |

## SBERT threshold

| Threshold | Kept | Good kept | Bad kept | Good lost | Precision | Recall |
|---:|---:|---:|---:|---:|---:|---:|
| 0.85 | 29 | 4 | 25 | 0 | 0.138 | 1.000 |
| 0.90 | 23 | 4 | 19 | 0 | 0.174 | 1.000 |
| 0.93 | 21 | 3 | 18 | 1 | 0.143 | 0.750 |
| 0.95 | 17 | 2 | 15 | 2 | 0.118 | 0.500 |
| 0.97 | 11 | 1 | 10 | 3 | 0.091 | 0.250 |
| 0.98 | 7 | 1 | 6 | 3 | 0.143 | 0.250 |

## Pairs that changed meaning

| Pair ID | Similarity | Notes |
|---|---:|---|
| hc3-23398-human-0-synonyms | 0.998 | Zmiana znaczenia: "viral infection" zastąpiono przez "viral transmission", a "till then" przez błędne "trough then". |
| hc3-19085-human-0-backtranslation | 0.996 | Zmiana znaczenia: "special kind of formal system" zmieniono na "particular formality", a "proof" na "evidence". |
| hc3-17191-chatgpt-0-synonyms | 0.995 | Zmiana znaczenia: słowo "capacity" zastąpiono przez nieadekwatne "content", a "including" przez "admit". |
| hc3-15657-human-1-synonyms | 0.993 | Zmiana znaczenia: termin baseballowy "easy out" zastąpiono przez "prosperous out". |
| hc3-9376-human-0-synonyms | 0.987 | Zmiana znaczenia: frazę "actual being hit" zniekształcono na niezrozumiałe "existent comprise hit". |
| hc3-10949-chatgpt-0-synonyms | 0.985 | Zmiana znaczenia: "long time" zmieniono na "long clock", a "use the bathroom" na "practice the bathroom". |
| hc3-979-chatgpt-0-synonyms | 0.980 | Zmiana znaczenia: słowo "ice" zastąpiono przez "methamphetamine", a "polar ice caps" przez "polar deoxyephedrine hood". |
| hc3-15657-human-1-backtranslation | 0.972 | Zmiana znaczenia: frazę "before the batter can possibly strike out" zniekształcono na "before the hit may hit". |
| hc3-23398-human-0-backtranslation | 0.971 | Zmiana znaczenia: życzenie "All the best" zmieniono na "Happy birthday", a "gen viral infection" na "gene virus infection". |
| hc3-5639-chatgpt-0-synonyms | 0.970 | Zmiana znaczenia: "keep track" zmieniono na "keep cartroad", "world" na "cosmos", a "objects" na "target". |
| hc3-17191-chatgpt-0-backtranslation | 0.969 | Zmiana znaczenia: usunięto informację o lokalizacji stadionu ("located in Arlington, Texas"). |
| hc3-19085-human-0-synonyms | 0.968 | Zmiana znaczenia: liczne błędne synonimy, m.in. "derived theorems" zastąpiono przez "gain theorems", a "formal proof" przez "stately proof". |
| hc3-17191-chatgpt-0-paraphrase | 0.963 | Zmiana znaczenia: informację o lokalizacji stadionu ("located in Arlington, Texas") przypisano do drużyny, pomijając lokalizację samego stadionu. |
| hc3-15457-human-1-synonyms | 0.961 | Zmiana znaczenia: "a second" zmieniono na "a mo", "coronal discharge" na "coronal outpouring", a "simple" na "mere". |
| hc3-10949-chatgpt-0-backtranslation | 0.960 | Zmiana znaczenia: "use the bathroom" zmieniono na "use the bath", a "are simply more hydrated" na "simply need more hydrated". |
| hc3-15457-human-1-backtranslation | 0.938 | Zmiana znaczenia: "hundreds of times" zmieniono na "a hundred times", "lines" na "pipes", a "slightly" na "easily". |
| hc3-7806-human-2-backtranslation | 0.932 | Zmiana znaczenia: termin "thin - slice" zmieniono na "thin - disk", a warunek "if information" na "when information is considered". |
| hc3-979-chatgpt-0-paraphrase | 0.932 | Zmiana znaczenia: odwrócenie relacji przyczynowo-skutkowej – "salt is left behind in the ocean" zmieniono na "The absence of salt in the ocean results in...". |
| hc3-23398-human-0-paraphrase | 0.925 | Zmiana znaczenia: "be patient till then" zniekształcono na "wait until they arrive" (oczekiwanie na przybycie lekarza zamiast na wyniki badań). |
| hc3-19085-human-0-paraphrase | 0.899 | Zmiana znaczenia: termin "axiomatic system" zastąpiono przez zniekształcone "axel-based system", a "theorems" przez "theoremeries". |
| hc3-15457-human-1-paraphrase | 0.895 | Zmiana znaczenia: "that is what you hear" zmieniono na "usually not audible" (sprzeczność z tekstem oryginalnym). |
| hc3-15657-human-1-paraphrase | 0.889 | Zmiana znaczenia: "possibly strike out" zmieniono na "intentionally strike out", a "third out" na "three runs". |
| hc3-9376-human-0-paraphrase | 0.865 | Zmiana znaczenia: "lands in some unintended location" (upadek w niezamierzonym miejscu) zastąpiono przez "unexpectedly lands" (niespodziewany upadek). |
| hc3-10949-chatgpt-0-paraphrase | 0.853 | Zmiana znaczenia: "bladder" zmieniono na "bowels", "go pee" na "go to bed", a "get rid of extra fluid" na "replenish its fluid reserves". |
| hc3-5639-chatgpt-0-paraphrase | 0.850 | Zmiana znaczenia: odwrócono relację warunkową – "as long as they are set to the same time zone" zastąpiono przez "Even if they are set to the same time zone". |
| hc3-7806-human-2-paraphrase | 0.648 | Zmiana znaczenia: "in an instant" zmieniono na "in one second", a opis percepcji sprowadzono do ogólnego "conventional thinking". |
