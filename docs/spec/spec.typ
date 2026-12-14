#set document(
  title: "Porównanie metod detekcji krawędzi dla różnych rodzajów obrazów – założenia i specyfikacja",
  author: ("Krzysztof Nasuta", "Stanisław Nieradko", "Bartłomiej Krawisz", "Filip Dawidowski"),
)
#set page(paper: "a4", margin: (x: 2.5cm, y: 2.5cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 11pt, lang: "pl")
#set par(justify: true, leading: 0.65em, spacing: 1.1em)
#set heading(numbering: "1.")
#show heading: set block(above: 1.4em, below: 0.8em)
#show heading.where(level: 1): set text(size: 13pt)
#show table.cell.where(y: 0): set text(weight: "bold")
#set table(stroke: (x, y) => if y == 0 { (bottom: 0.6pt) }, inset: (x: 6pt, y: 4pt))
#show figure.where(kind: table): set figure.caption(position: top)
#show table: set par(justify: false)

#align(center)[
  #text(size: 10pt)[Metody klasyfikacji danych geoinformatycznych · projekt, etap I]
  #v(0.4em)
  #text(size: 16pt, weight: "bold")[Porównanie różnych metod detekcji krawędzi \ w obrazach dla różnych rodzajów obrazów]
  #v(0.2em)
  #text(size: 12pt)[Założenia i specyfikacja zadania projektowego]
  #v(0.8em)
  Krzysztof Nasuta (193328, kierownik grupy) · Stanisław Nieradko (193044) \
  Bartłomiej Krawisz (193319) · Filip Dawidowski (193433)
]

= Cel projektu

Detekcja krawędzi to jeden z etapów przetwarzania obrazu przed segmentacją i klasyfikacją. Krawędzie wyznaczają granice obszarów, np. działek rolnych na zdjęciu satelitarnym albo różnych typów dna na obrazie sonarowym. W projekcie porównamy kilka metod detekcji krawędzi na obrazach różnego rodzaju i sprawdzimy, która z nich działa najlepiej w danym przypadku.

Chcemy odpowiedzieć na trzy pytania:
+ Która metoda najlepiej wykrywa krawędzie na danym rodzaju obrazu?
+ Jak bardzo wyniki pogarszają się, gdy obraz jest zaszumiony?
+ Jak wynik zależy od ustawień metody, głównie od siły wygładzania obrazu i od progu?

= Porównywane metody

Wybraliśmy metody klasyczne oraz jedną metodę opartą na sieci neuronowej:
- *operatory gradientowe* (Robertsa, Prewitta, Sobela, Scharra) – liczą zmianę jasności w poziomie i w pionie za pomocą małych masek filtru, a krawędź to miejsce, gdzie ta zmiana jest duża,
- *laplasjan* oraz *LoG* (laplasjan po wygładzeniu filtrem Gaussa) – szukają miejsc, w których druga pochodna jasności zmienia znak,
- *detektor Canny'ego* – po wygładzeniu i obliczeniu gradientu pocienia krawędzie do szerokości jednego piksela i progowo usuwa słabe krawędzie,
- *sieć TEED* – mała sieć konwolucyjna do wykrywania krawędzi. Użyjemy gotowych wag udostępnionych przez autorów, bez trenowania. Sieć była uczona na zwykłych zdjęciach, więc sprawdzimy, jak radzi sobie z obrazami satelitarnymi i sonarowymi.

Żeby porównanie było uczciwe, wszystkie metody klasyczne działają według tego samego schematu: obraz w skali szarości, wygładzenie filtrem Gaussa, zastosowanie operatora, a na końcu progowanie. Wyniki operatorów gradientowych pocieniamy tak samo jak w metodzie Canny'ego.

= Dane

Użyjemy pięciu zbiorów obrazów (@tab-data). Wszystkie są publicznie dostępne. Dla większości z nich są dostępne krawędzie wzorcowe (referencyjne), dzięki czemu wyniki można ocenić liczbowo.

#figure(
  table(
    columns: (auto, 1.4fr, auto, 1fr),
    align: (left, left, center, left),
    [Zbiór], [Opis], [Liczba obrazów], [Krawędzie wzorcowe],
    [Syntetyczny], [Proste figury, gradienty jasności, tekstury; generowane programem], [ok. 20], [dokładne, znane z konstrukcji],
    [BSDS500], [Zwykłe zdjęcia, popularny zbiór testowy do detekcji krawędzi], [50], [zaznaczone ręcznie przez kilka osób],
    [AI4Boundaries – ortofoto], [Ortofotomapy RGB, 1 m na piksel], [30], [granice działek rolnych],
    [AI4Boundaries – Sentinel-2], [Te same miejsca, zobrazowanie satelitarne, 10 m na piksel], [30], [granice działek rolnych],
    [Sonar boczny (NNSSS)], [Obrazy dna morskiego z sonaru bocznego], [ok. 20 wycinków], [granice obszarów: skała / piasek / inne],
  ),
  caption: [Zbiory danych],
) <tab-data>

Zbiór AI4Boundaries zawiera ortofotomapę i zobrazowanie Sentinel-2 dla tych samych miejsc, więc możemy porównać działanie metod na tej samej scenie przy dwóch rozdzielczościach. Trzeba jednak pamiętać, że w tym zbiorze zaznaczono tylko granice działek, a nie drogi czy budynki. Metoda, która poprawnie wykryje drogę, zostanie więc „ukarana” za fałszywą krawędź. Dla obrazów sonarowych krawędzie wzorcowe wyznaczymy z dołączonych map podziału dna na klasy. Są one dość zgrubne, więc wyniki dla sonaru traktujemy orientacyjnie. Dodatkowo, tylko do oceny wizualnej, użyjemy fragmentów mozaik sonarowych dna Adriatyku o wyższej rozdzielczości.

= Eksperymenty

+ *Porównanie podstawowe* – wszystkie metody na wszystkich zbiorach. Dla każdej metody dobieramy najlepszy próg.
+ *Odporność na szum* – do obrazów syntetycznych i zdjęć z BSDS500 dodajemy szum o trzech poziomach natężenia. Sprawdzamy trzy rodzaje szumu: gaussowski, impulsowy („sól i pieprz”) oraz multiplikatywny (_speckle_), który przypomina szum na obrazach sonarowych.
+ *Wpływ wygładzania* – zmieniamy siłę filtru Gaussa (odchylenie $sigma$ od 0 do 3) i sprawdzamy, jak zmienia się wynik dla obrazów czystych i zaszumionych.
+ *Czas działania* – mierzymy średni czas przetworzenia jednego obrazu przez każdą metodę.

= Ocena wyników

Wynik metody porównujemy z krawędziami wzorcowymi piksel po pikselu, z niewielką tolerancją położenia (kilka pikseli), bo nawet poprawnie wykryta krawędź bywa przesunięta o piksel lub dwa. Podobnie jak przy ocenie klasyfikacji za pomocą macierzy niezgodności, liczymy piksele wykryte poprawnie, fałszywe detekcje i krawędzie pominięte. Na tej podstawie wyznaczamy:
- *precyzję* – jaka część wykrytych krawędzi jest prawdziwa,
- *kompletność* – jaka część prawdziwych krawędzi została wykryta,
- *miarę F* – średnią harmoniczną obu powyższych, jako jedną liczbę opisującą jakość.

Miarę F podajemy dla najlepszego progu wspólnego dla całego zbioru oraz dla progu dobranego osobno dla każdego obrazu. Rysujemy też wykresy precyzji w funkcji kompletności. Dla obrazów syntetycznych liczymy dodatkowo miarę Pratta, która uwzględnia, jak daleko wykryte krawędzie leżą od wzorcowych. Oprócz liczb pokażemy zestawienia obrazów wynikowych wszystkich metod obok siebie, bo dopiero na nich widać np. przerwane krawędzie albo rodzaj fałszywych detekcji.

= Oprogramowanie

Program napiszemy w Pythonie z użyciem bibliotek NumPy, OpenCV i scikit-image (metody klasyczne) oraz PyTorch (sieć TEED). Projekt będzie się składał z:
- modułów z metodami detekcji krawędzi, generatorem obrazów testowych i szumu oraz oceną wyników,
- skryptów, które pobierają dane, uruchamiają eksperymenty i zapisują wyniki w postaci tabel i wykresów,
- prostej aplikacji okienkowej (NiceGUI), w której można wczytać obraz, wybrać metody i ich parametry oraz porównać wyniki obok siebie,
- notatnika Jupyter z przykładami i analizą wyników.

Wszystkie wyniki w raporcie będzie można odtworzyć, uruchamiając skrypty z repozytorium.

= Spodziewane rezultaty

W raporcie końcowym przedstawimy tabele z wynikami każdej metody dla każdego zbioru, wykresy zależności jakości od poziomu szumu i od siły wygładzania, porównanie czasów działania oraz przykładowe obrazy wynikowe. Na tej podstawie wskażemy, które metody najlepiej sprawdzają się dla poszczególnych rodzajów obrazów.

= Harmonogram i podział pracy

#figure(
  table(
    columns: (auto, auto, 1fr),
    align: (left, left, left),
    [Etap], [Termin], [Zakres],
    [I], [16.12.2026], [Założenia i specyfikacja (ten dokument)],
    [II], [13.01.2027], [Implementacja metod, przygotowanie danych, ocena wyników, aplikacja, pierwsze wyniki],
    [III], [27.01.2027], [Wszystkie eksperymenty, analiza wyników, raport końcowy],
  ),
  caption: [Harmonogram],
)

Podział pracy:
- *Krzysztof Nasuta* – koordynacja, ocena wyników (miary jakości), redakcja raportu,
- *Stanisław Nieradko* – implementacja metod klasycznych i uruchomienie sieci TEED,
- *Bartłomiej Krawisz* – przygotowanie danych, generator obrazów syntetycznych i szumu,
- *Filip Dawidowski* – aplikacja NiceGUI, notatnik, wykresy i zestawienia obrazów.

Eksperymenty i analizę wyników w etapie III wykonujemy wspólnie.
