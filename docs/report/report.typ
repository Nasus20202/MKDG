#set document(
  title: "Porównanie metod detekcji krawędzi dla różnych rodzajów obrazów – raport końcowy",
  author: ("Krzysztof Nasuta", "Stanisław Nieradko", "Bartłomiej Krawisz", "Filip Dawidowski"),
)
#set page(paper: "a4", margin: (x: 2.5cm, y: 2.5cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 11pt, lang: "pl")
#set par(justify: true, leading: 0.65em, spacing: 1.1em)
#set heading(numbering: "1.1.")
#show heading: set block(above: 1.4em, below: 0.8em)
#show heading.where(level: 1): set text(size: 13pt)
#show heading.where(level: 2): set text(size: 11.5pt)
#show table.cell.where(y: 0): set text(weight: "bold")
#set table(stroke: (x, y) => if y == 0 { (bottom: 0.6pt) }, inset: (x: 5pt, y: 3.5pt))
#show table: set par(justify: false)
#show table: set text(size: 9.5pt)
#show figure.where(kind: table): set figure.caption(position: top)
#set figure(gap: 0.8em)
#show figure: set block(breakable: false)
#set math.equation(numbering: "(1)")
// Short lower-case references that read well inside Polish sentences: "rys. 2", "tab. 1", "rozdz. 6.2".
#show ref: it => {
  let el = it.element
  if el == none { return it }
  let label = if el.func() == heading {
    "rozdz. " + numbering(el.numbering, ..counter(heading).at(el.location())).trim(".", at: end)
  } else if el.func() == figure {
    (if el.kind == table { "tab. " } else { "rys. " }) + numbering(el.numbering, ..el.counter.at(el.location()))
  } else { return it }
  link(it.target, label)
}

// Values from the CSV files produced by `edgebench run` and `edgebench figures`.
#let results = csv("../../results/baseline.csv", row-type: dictionary)
#let noise = csv("../../results/noise.csv", row-type: dictionary)
#let smoothing = csv("../../results/smoothing.csv", row-type: dictionary)
#let timing = csv("../../results/timing.csv", row-type: dictionary)
#let trivial = csv("../../results/trivial.csv", row-type: dictionary)

// Fixed number of decimals, Polish decimal comma.
#let num(x, digits: 3) = {
  let s = str(calc.round(float(x), digits: digits))
  let parts = s.split(".")
  let frac = if parts.len() > 1 { parts.at(1) } else { "" }
  parts.at(0) + "," + frac + "0" * (digits - frac.len())
}
// Numeric columns are compared as numbers ("0.1" matches "0.1000").
#let is-num(s) = s.match(regex("^[0-9]+(\.[0-9]+)?$")) != none
#let same(a, b) = a == b or (is-num(a) and is-num(b) and float(a) == float(b))
#let pick(rows, ..conds) = {
  let c = conds.named()
  let row = rows.find(r => c.keys().all(k => same(r.at(k), c.at(k))))
  assert(row != none, message: "no result row for " + repr(c))
  row
}
#let base(dataset, method, key) = num(
  pick(results, dataset: dataset, method: method).at(key),
  digits: if key == "ods_threshold" { 2 } else { 3 },
)
#let nz(dataset, method, kind, level) = num(
  pick(noise, dataset: dataset, method: method, noise: kind, level: level).at("ods_f"),
)
#let sm(dataset, method, sigma, noise: "none") = num(
  pick(smoothing, dataset: dataset, method: method, sigma: sigma, noise: noise).at("ods_f"),
)
#let ms(method) = num(pick(timing, method: method).at("mean_ms"), digits: 1)
#let triv(dataset) = num(pick(trivial, dataset: dataset).at("f"))

#let methods = (
  ("roberts", "Roberts"), ("prewitt", "Prewitt"), ("sobel", "Sobel"), ("scharr", "Scharr"),
  ("laplacian", "Laplasjan"), ("log", "LoG"), ("canny", "Canny"), ("teed", "TEED"),
)
#let datasets = (
  ("synthetic", "Syntetyczne"), ("bsds", "BSDS500"), ("ortho", "Ortofoto"),
  ("sentinel2", "Sentinel-2"), ("sonar", "Sonar"),
)
// Best value in a column is set in bold.
#let ods-cell(dataset, method) = {
  let col = results.filter(r => r.dataset == dataset).map(r => float(r.ods_f))
  let v = float(pick(results, dataset: dataset, method: method).ods_f)
  let s = num(v)
  if calc.round(v, digits: 3) == calc.round(calc.max(..col), digits: 3) { strong(s) } else { s }
}

#align(center)[
  #text(size: 10pt)[Metody klasyfikacji danych geoinformatycznych · projekt, etap III]
  #v(0.4em)
  #text(size: 16pt, weight: "bold")[Porównanie różnych metod detekcji krawędzi \ w obrazach dla różnych rodzajów obrazów]
  #v(0.2em)
  #text(size: 12pt)[Raport końcowy]
  #v(0.8em)
  Krzysztof Nasuta (193328, kierownik grupy) · Stanisław Nieradko (193044) \
  Bartłomiej Krawisz (193319) · Filip Dawidowski (193433)
  #v(0.3em)
  #text(size: 10pt)[Gdańsk, styczeń 2027]
]

#outline(depth: 2, indent: auto)

= Założenia i zakres projektu

Celem projektu było porównanie metod detekcji krawędzi na obrazach różnego rodzaju: syntetycznych, zwykłych zdjęciach, ortofotomapach, zobrazowaniach satelitarnych Sentinel-2 i obrazach z sonaru bocznego. Zgodnie ze specyfikacją z etapu I szukaliśmy odpowiedzi na trzy pytania: która metoda najlepiej wykrywa krawędzie na danym rodzaju obrazu, jak wyniki pogarszają się, gdy obraz jest zaszumiony, i jak zależą od ustawień metody, przede wszystkim od siły wygładzania.

Zakres prac pokrywa się ze specyfikacją. Zrealizowaliśmy wszystkie cztery eksperymenty (porównanie podstawowe, odporność na szum, wpływ wygładzania, czas działania), aplikację z interfejsem graficznym, notatnik Jupyter i skrypty odtwarzające wszystkie wyniki. Drobne decyzje podjęte w trakcie realizacji, których specyfikacja nie przesądzała, opisujemy w @sec-deviations.

= Metody detekcji krawędzi <sec-methods>

Porównaliśmy osiem metod. Siedem z nich to metody klasyczne, które działają według wspólnego schematu: obraz zamieniamy na skalę szarości, wygładzamy filtrem Gaussa o odchyleniu $sigma$, stosujemy operator, pocieniamy wynik do krawędzi o szerokości jednego piksela i normalizujemy do przedziału $[0, 1]$. Wynikiem każdej metody jest więc _mapa siły krawędzi_. Binarną mapę krawędzi otrzymujemy przez progowanie tej mapy progiem $t$. Dzięki wspólnemu schematowi każdą metodę można ocenić w ten sam sposób dla wielu progów.

*Operatory gradientowe* (Robertsa, Prewitta, Sobela @gonzalez2018 i Scharra @scharr2000) przybliżają pochodne jasności w poziomie $g_x$ i w pionie $g_y$ za pomocą masek $2 times 2$ (Roberts) lub $3 times 3$. Siłą krawędzi jest moduł gradientu $sqrt(g_x^2 + g_y^2)$. Operatory $3 times 3$ różnią się wagami: Prewitt ma wagi $(1, 1, 1)$ w kierunku prostopadłym do różniczkowania, Sobel $(1, 2, 1)$, a Scharr $(3, 10, 3)$. Wynik pocieniamy przez wygaszanie niemaksymalnych odpowiedzi (NMS): piksel zostaje tylko wtedy, gdy moduł gradientu jest w nim nie mniejszy niż u obu sąsiadów leżących w kierunku gradientu (kierunek zaokrąglamy do wielokrotności 45°).

*Laplasjan* i *LoG* (laplasjan gaussianu, metoda Marra–Hildreth @marr1980) korzystają z drugiej pochodnej. Krawędź leży tam, gdzie laplasjan zmienia znak (przejście przez zero). Siłą krawędzi w przejściu jest bezwzględna różnica wartości laplasjanu po obu stronach, a krawędź zaznaczamy na pikselu o mniejszej wartości bezwzględnej, więc jest jednopikselowa. Laplasjan liczymy maską $3 times 3$ dla czterech sąsiadów, bez wygładzania, a LoG jako laplasjan obrazu wygładzonego filtrem Gaussa o $sigma = 2$.

*Detektor Canny'ego* @canny1986 po wygładzeniu liczy gradient operatorem Sobela, stosuje NMS, a na końcu progowanie z histerezą: piksele powyżej progu górnego $t$ są krawędziami, a piksele powyżej progu dolnego ($0{,}4 t$) tylko wtedy, gdy łączą się z silną krawędzią. Ponieważ wynik Canny'ego zależy od progu w sposób nieliniowy, mapę siły wyznaczamy jako największy próg $t$, przy którym dany piksel jest jeszcze krawędzią.

*TEED* (_Tiny and Efficient Edge Detector_) @soria2023teed to mała sieć konwolucyjna (ok. 58 tys. parametrów) do wykrywania krawędzi. Użyliśmy wag udostępnionych przez autorów, wytrenowanych na zbiorze zdjęć BIPED, bez dalszego uczenia. Kod sieci przenieśliśmy z repozytorium autorów (licencja MIT). Wyjście sieci jest rozmyte (krawędzie mają szerokość kilku pikseli), dlatego, podobnie jak w pracach oceniających detektory uczone na zbiorze BSDS @dollar2015, pocieniamy je przez NMS z kierunkiem krawędzi wyznaczonym z drugich pochodnych mapy. Przed pocienieniem wyjście sieci skalujemy do zakresu $[0, 1]$ osobno dla każdego obrazu.

Domyślne parametry metod to $sigma = 1$ dla operatorów gradientowych i Canny'ego, $sigma = 0$ dla laplasjanu i $sigma = 2$ dla LoG. Wartości te dobraliśmy przed eksperymentami jako typowe ustawienia, a ich wpływ sprawdzamy w eksperymencie 3.

= Dane <sec-data>

Użyliśmy pięciu zbiorów z krawędziami wzorcowymi oraz jednego zbioru tylko do oceny wizualnej (@tab-data). Wszystkie zbiory są publiczne i skrypt `edgebench download` pobiera je automatycznie. Obrazy z większych zbiorów wybieraliśmy losowo ze stałym ziarnem, więc wybór jest powtarzalny.

#figure(
  table(
    columns: (auto, 1fr, auto, 1fr),
    align: (left, left, center, left),
    [Zbiór], [Opis], [Obrazy], [Krawędzie wzorcowe],
    [Syntetyczne], [Figury geometryczne i podziały prostymi, $256 times 256$; w części obrazów gradient oświetlenia i drobna tekstura], [20], [granice regionów, dokładne],
    [BSDS500 @martin2001bsds @arbelaez2011], [Zdjęcia $481 times 321$ z części testowej], [50], [ręczne, 5–9 osób na obraz],
    [AI4Boundaries ortofoto @dandrimont2023], [Ortofotomapy RGB, 1 m/piksel, $512 times 512$, 7 krajów UE], [30], [granice działek rolnych],
    [AI4Boundaries Sentinel-2 @dandrimont2023], [Te same miejsca, kanały B4/B3/B2, 10 m/piksel, $256 times 256$], [30], [granice działek rolnych],
    [Sonar NNSSS @burguera2020], [Wycinki $256 times 83$ z pasów sonaru bocznego (Majorka)], [20], [granice klas skała / piasek / inne],
    [Sonar Adriatyk @andreoli2010adriatic], [Fragmenty $512 times 512$ mozaiki sonaru bocznego], [6], [brak, tylko ocena wizualna],
  ),
  caption: [Zbiory danych],
) <tab-data>

Obrazy syntetyczne generujemy programem. Każdy obraz to mapa regionów o stałej jasności, więc położenie krawędzi jest znane dokładnie. Co drugi obraz zawiera figury (koła, prostokąty, trójkąty), a co drugi podział prostymi przypominający mapę działek. W połowie obrazów dodaliśmy łagodny gradient jasności, a w co czwartym drobną teksturę o amplitudzie 0,03, które utrudniają detekcję, ale nie tworzą krawędzi wzorcowych.

W zbiorze AI4Boundaries pominęliśmy kafle z pustą maską (dla części ortofotomap granice nie zostały oznaczone). Zobrazowanie Sentinel-2 zawiera sześć miesięcznych zdjęć. Do eksperymentów użyliśmy mediany z tych zdjęć, liczonej osobno dla każdego piksela, co usuwa chmury i ich cienie. Kanały rozciągnęliśmy liniowo między 2. a 98. percentylem jasności obrazu. Granice działek w maskach mają szerokość 2–3 pikseli, więc przed oceną pocieniliśmy je do jednego piksela. Należy pamiętać, że maska zawiera tylko granice działek: drogi, budynki czy zadrzewienia wewnątrz działek nie są w niej oznaczone, choć tworzą wyraźne krawędzie na obrazie.

Dla sonaru NNSSS krawędzie wzorcowe to granice między klasami w ręcznie oznaczonej mapie podziału dna. Z każdego z 10 pasów wycięliśmy dwa fragmenty o największej liczbie pikseli granic, więc zbiór zawiera fragmenty z gęstszym wzorcem niż przeciętny fragment pasa. Oznaczenia są zgrubne: obejmują duże obszary skał, a nie pojedyncze zmiany jasności, z których składa się obraz sonarowy.

= Ocena wyników <sec-eval>

Binarną mapę krawędzi porównujemy ze wzorcem, czyli zbiorem krawędzi wzorcowych, z tolerancją położenia $d$, bo nawet poprawnie wykryta krawędź bywa przesunięta o piksel lub dwa. Wykryty piksel uznajemy za poprawny, jeśli w odległości nie większej niż $d$ leży krawędź wzorcowa. Piksel wzorca uznajemy za znaleziony, jeśli w odległości $d$ leży wykryty piksel. Przyjęliśmy $d = 2$ piksele dla obrazów syntetycznych i, jak w protokole BSDS @arbelaez2011, $d = 0{,}0075$ przekątnej obrazu dla pozostałych zbiorów (np. 4,3 piksela dla BSDS500). Z liczby pikseli wykrytych poprawnie ($N_"popr"$), wszystkich wykrytych ($N_"wykr"$), znalezionych pikseli wzorca ($N_"znal"$) i wszystkich pikseli wzorca ($N_"wzorz"$) liczymy precyzję $P$, kompletność $R$ i miarę $F$:
$ P = N_"popr" / N_"wykr", quad R = N_"znal" / N_"wzorz", quad F = (2 P R) / (P + R). $
Gdy obraz ma kilka adnotacji (BSDS500), precyzję liczymy względem sumy logicznej wszystkich adnotacji, a kompletność sumujemy po adnotacjach, tak jak w protokole BSDS. W przeciwieństwie do oryginalnego protokołu nie wymuszamy dopasowania jeden do jednego między pikselami, co może nieznacznie zawyżać wyniki, ale w ten sam sposób dla wszystkich metod.

Miarę $F$ podajemy w dwóch wariantach: ODS (_optimal dataset scale_) przy jednym progu, najlepszym dla całego zbioru, oraz OIS (_optimal image scale_) przy progu dobranym osobno dla każdego obrazu. Tak jak w protokole BSDS, w OIS sumujemy liczby pikseli z wszystkich obrazów przy ich najlepszych progach. Przy takim sumowaniu OIS może wyjść niższe niż ODS, gdy obrazy bardzo różnią się liczbą pikseli wzorca; tak dzieje się na ortofotomapach (@tab-full). Progi sprawdzamy od 0,01 do 0,99 co 0,01. Dla obrazów syntetycznych liczymy dodatkowo miarę Pratta (FOM) @abdou1979:
$ "FOM" = 1 / max(N_"wykr", N_"wzorz") sum_(i=1)^(N_"wykr") 1 / (1 + alpha d_i^2), quad alpha = 1/9, $
gdzie $d_i$ to odległość $i$-tego wykrytego piksela od najbliższej krawędzi wzorcowej. FOM nagradza krawędzie leżące dokładnie na wzorcu, a nie tylko w pobliżu.

Do interpretacji wyników przydaje się jeszcze jeden punkt odniesienia: detektor trywialny, który oznacza każdy piksel jako krawędź. Ma on kompletność 1, a jego precyzja jest równa udziałowi pikseli leżących w odległości $d$ od wzorca. Jeśli wzorzec jest gęsty, a tolerancja duża, taki trywialny wynik może być wysoki. Wartości dla wszystkich zbiorów podaje ostatni wiersz w @tab-ods.

= Oprogramowanie

Oprogramowanie napisaliśmy w Pythonie 3.14 jako pakiet `edgebench`. Metody klasyczne korzystają z bibliotek NumPy, SciPy, OpenCV i scikit-image, a sieć TEED z PyTorch. Pakiet składa się z modułów z metodami (`methods.py`, `teed.py`), generatorem obrazów syntetycznych i szumu (`synthetic.py`), pobieraniem i wczytywaniem danych (`data.py`), oceną wyników (`evaluation.py`), eksperymentami (`experiments.py`) i rysunkami (`figures.py`). Całość uruchamia się z wiersza poleceń:

```sh
uv run edgebench download   # pobranie danych i wag sieci
uv run edgebench run        # eksperymenty, wyniki w results/*.csv
uv run edgebench figures    # rysunki i tabele do raportu
uv run edgebench app        # aplikacja w przeglądarce
```

Wszystkie liczby w tym raporcie są wczytywane bezpośrednio z plików CSV w katalogu `results/`, a rysunki generuje skrypt, więc raport można odtworzyć w całości. Poprawność metod i oceny sprawdzają testy jednostkowe (`uv run pytest`), m.in. położenie krawędzi na obrazie ze skokiem jasności, kierunek NMS oraz wartości $P$, $R$, $F$ i FOM dla przypadków, w których znamy wynik.

Aplikacja (@fig-app) pozwala wybrać obraz z dowolnego zbioru lub wczytać własny, zaznaczyć metody, ustawić $sigma$, próg i szum, a następnie porównać wyniki obok siebie. Dla obrazów ze wzorcem wyświetla $P$, $R$ i $F$ dla bieżącego progu i może pokolorować wynik według oceny: trafione krawędzie, fałszywe detekcje i pominięte krawędzie wzorcowe. Druga strona aplikacji zestawia wyniki wszystkich eksperymentów w tabelach i na wykresach. Notatnik `notebooks/walkthrough.ipynb` pokazuje użycie pakietu na pojedynczych obrazach i zestawia wyniki eksperymentów.

#figure(
  image("figures/app_screenshot.png", width: 100%),
  caption: [Aplikacja do porównywania metod: obraz z BSDS500 i ocena pikseli (zielony: trafiona krawędź, czerwony: fałszywa detekcja, niebieski: pominięta krawędź wzorcowa)],
) <fig-app>

= Wyniki

== Porównanie podstawowe

Miarę $F$ (ODS) dla wszystkich metod i zbiorów przy domyślnych parametrach podaje @tab-ods, a krzywe precyzja–kompletność przedstawia @fig-pr. Pełne wyniki (OIS, precyzja, kompletność, próg, FOM) zawiera @tab-full w dodatku.

#figure(
  table(
    columns: (auto,) + (1fr,) * datasets.len(),
    align: (left,) + (center,) * datasets.len(),
    [Metoda], ..datasets.map(d => d.at(1)),
    ..methods.map(((m, label)) => (label, ..datasets.map(((d, _)) => ods-cell(d, m)))).flatten(),
    table.hline(stroke: 0.4pt),
    [_Detektor trywialny_], ..datasets.map(((d, _)) => emph(triv(d))),
  ),
  caption: [Miara $F$ (ODS) przy domyślnych parametrach. Pogrubienie: najlepsza metoda w kolumnie. Ostatni wiersz: detektor trywialny (wszystkie piksele oznaczone jako krawędź)],
) <tab-ods>

#figure(
  image("figures/pr_curves.pdf", width: 100%),
  caption: [Krzywe precyzja–kompletność dla progów od 0,01 do 0,99],
) <fig-pr>

Na *obrazach syntetycznych* operatory gradientowe i laplasjan osiągają $F$ od #base("synthetic", "sobel", "ods_f") do #base("synthetic", "laplacian", "ods_f"), czyli wykrywają prawie wszystkie krawędzie przy prawie zerowej liczbie fałszywych detekcji. Gorzej wypadają LoG (#base("synthetic", "log", "ods_f")), TEED (#base("synthetic", "teed", "ods_f")) i Canny (#base("synthetic", "canny", "ods_f")). LoG ma też wyraźnie niższą miarę Pratta, czyli wykryte krawędzie leżą dalej od wzorca: #base("synthetic", "log", "pratt_fom") wobec #base("synthetic", "sobel", "pratt_fom") dla Sobela. Prawdopodobnie po wygładzeniu z $sigma = 2$ przejścia przez zero przesuwają się w pobliżu narożników i krawędzi leżących blisko siebie. Obrazy syntetyczne bez szumu są łatwe i różnice między metodami są małe; wyraźnie rosną dopiero po dodaniu szumu (@sec-noise).

Na zdjęciach *BSDS500* najlepszy wynik ma TEED (#base("bsds", "teed", "ods_f")), wyraźnie przed operatorami gradientowymi (#base("bsds", "roberts", "ods_f")–#base("bsds", "prewitt", "ods_f")). Sieć była uczona na zdjęciach ze zbioru BIPED, a na przykładzie z @fig-examples widać, że w mniejszym stopniu niż metody klasyczne zaznacza krawędzie wewnątrz tekstur (trawa, sierść, woda), których ludzie nie zaznaczają. Na @fig-pr krzywa TEED leży powyżej pozostałych dla kompletności większej niż ok. 0,4; przy mniejszej kompletności wyższą precyzję mają operatory gradientowe. Canny (#base("bsds", "canny", "ods_f")) wypada nieco gorzej niż sam operator Sobela z NMS, choć oba korzystają z tego samego gradientu. Canny ma przy najlepszym progu zarówno niższą precyzję (#base("bsds", "canny", "precision") wobec #base("bsds", "sobel", "precision")), jak i niższą kompletność (#base("bsds", "canny", "recall") wobec #base("bsds", "sobel", "recall")). Jedyną różnicą między tymi metodami jest histereza, więc to ona pogarsza wynik na tym zbiorze; nie badaliśmy jednak, jakie krawędzie dołącza. Laplasjan bez wygładzania ma najniższy wynik (#base("bsds", "laplacian", "ods_f")) i najniższą precyzję (#base("bsds", "laplacian", "precision")); na @fig-examples zaznacza prawie całą teksturę sierści i trawy.

Na *ortofotomapach* wszystkie wyniki są niskie (#base("ortho", "laplacian", "ods_f")–#base("ortho", "teed", "ods_f")), a wynik oznaczenia wszystkich pikseli to #triv("ortho"). Precyzja przy najlepszym progu wynosi od #base("ortho", "laplacian", "precision") (laplasjan) do #base("ortho", "teed", "precision") (TEED). Prawdopodobną przyczyną jest charakter wzorca: przy rozdzielczości 1 m obraz zawiera wiele krawędzi, których maska nie obejmuje (rzędy upraw, drogi, pojedyncze drzewa), a niektóre granice działek nie mają widocznej krawędzi na obrazie. Mimo to wszystkie metody poza laplasjanem (#base("ortho", "laplacian", "ods_f")) są wyraźnie lepsze od detektora trywialnego. TEED znowu jest najlepszy, a przykład na @fig-examples pokazuje, że metody klasyczne zaznaczają głównie teksturę pól, a TEED w mniejszym stopniu.

Na *Sentinel-2* wyniki są wyższe (#base("sentinel2", "laplacian", "ods_f")–#base("sentinel2", "roberts", "ods_f")), ale wynik trywialny jest tu również wysoki (#triv("sentinel2")), bo przy 10 m na piksel działki są małe i większość obrazu leży blisko jakiejś granicy. Najlepsze są operatory gradientowe (#base("sentinel2", "scharr", "ods_f")–#base("sentinel2", "roberts", "ods_f")); różnice między nimi są rzędu 0,005 i nie są istotne. TEED spada tu poniżej wszystkich metod klasycznych poza laplasjanem (#base("sentinel2", "teed", "ods_f")) i ma najniższą kompletność (#base("sentinel2", "teed", "recall") wobec #base("sentinel2", "sobel", "recall") dla Sobela). Jej najlepszy próg wynosi #base("sentinel2", "teed", "ods_threshold"), czyli jest najniższym sprawdzanym progiem, więc nawet przyjęcie prawie wszystkich pikseli pozostałych po pocienieniu nie daje kompletności porównywalnej z metodami klasycznymi. Sieć po prostu nie daje odpowiedzi na części granic; możliwe, że są one dla niej zbyt słabe lub zbyt wąskie w porównaniu ze zdjęciami, na których ją uczono.

Na *sonarze NNSSS* wszystkie metody klasyczne mają $F$ w przedziale #base("sonar", "canny", "ods_f")–#base("sonar", "laplacian", "ods_f"), co praktycznie pokrywa się z wynikiem oznaczenia wszystkich pikseli (#triv("sonar")). Najlepsze progi są bardzo niskie (#base("sonar", "sobel", "ods_threshold") dla Sobela), a precyzja wynosi ok. #base("sonar", "sobel", "precision"). Detektor trywialny ma niemal tę samą precyzję (#num(pick(trivial, dataset: "sonar").precision)). Oznacza to, że żadna metoda nie odróżnia granic między typami dna od zmian jasności wewnątrz jednego typu. Na @fig-examples widać, że obraz składa się z ziarnistej struktury o dużym kontraście, a granice skała–piasek są widoczne raczej jako zmiana tekstury niż jasności. TEED ma najniższy wynik (#base("sonar", "teed", "ods_f")) przy kompletności #base("sonar", "teed", "recall"). Wynik na tym zbiorze jest też ograniczony przez zgrubność wzorca, o czym pisaliśmy w @sec-data.

#figure(
  image("figures/examples.pdf", width: 100%),
  caption: [Przykładowe wyniki dla każdego zbioru. Każda metoda jest progowana swoim najlepszym progiem dla danego zbioru (ODS)],
) <fig-examples>

== Odporność na szum <sec-noise>

Do obrazów syntetycznych i zdjęć z BSDS500 dodaliśmy trzy rodzaje szumu, każdy na trzech poziomach: szum gaussowski (odchylenie standardowe 0,02, 0,05 i 0,1 przy jasności w zakresie $[0, 1]$), szum sól i pieprz (udział zakłóconych pikseli 0,01, 0,05 i 0,1) oraz szum multiplikatywny typu speckle (wariancja 0,05, 0,1 i 0,2). Wyniki przedstawia @fig-noise, a przykładowe obrazy @fig-noise-examples.

#figure(
  image("figures/noise.pdf", width: 100%),
  caption: [Miara $F$ (ODS) w zależności od rodzaju i poziomu szumu. Punkt 0 to obraz bez szumu],
) <fig-noise>

Na obrazach syntetycznych szum wyraźnie różnicuje metody. Najbardziej odporne są operatory gradientowe $3 times 3$: przy szumie gaussowskim 0,1 Sobel ma $F =$ #nz("synthetic", "sobel", "gaussian", "0.1"), a przy speckle 0,2 #nz("synthetic", "sobel", "speckle", "0.2"). Canny jest niewiele gorszy (#nz("synthetic", "canny", "gaussian", "0.1") i #nz("synthetic", "canny", "speckle", "0.2")). Roberts z mniejszą maską traci więcej przy szumie impulsowym (#nz("synthetic", "roberts", "salt_pepper", "0.1") wobec #nz("synthetic", "prewitt", "salt_pepper", "0.1") dla Prewitta przy udziale 0,1). Laplasjan bez wygładzania praktycznie przestaje działać: już przy najsłabszym szumie gaussowskim spada z #base("synthetic", "laplacian", "ods_f") do #nz("synthetic", "laplacian", "gaussian", "0.02"), a przy speckle 0,05 do #nz("synthetic", "laplacian", "speckle", "0.05"). Jest to zgodne z tym, że druga pochodna wzmacnia szum bardziej niż pierwsza. LoG, który zawiera wygładzanie, radzi sobie znacznie lepiej (#nz("synthetic", "log", "gaussian", "0.1") przy szumie gaussowskim 0,1), choć gorzej niż metody gradientowe.

TEED okazał się wrażliwy na szum. Przy szumie sól i pieprz 0,1 ma #nz("synthetic", "teed", "salt_pepper", "0.1"), a przy speckle 0,2 #nz("synthetic", "teed", "speckle", "0.2"), wobec #nz("synthetic", "sobel", "salt_pepper", "0.1") i #nz("synthetic", "sobel", "speckle", "0.2") dla Sobela. Na BSDS500 przewaga TEED z czystych obrazów znika: przy szumie sól i pieprz 0,05 spada z #base("bsds", "teed", "ods_f") do #nz("bsds", "teed", "salt_pepper", "0.05"), czyli poniżej wszystkich metod klasycznych poza laplasjanem. Spadek wynika głównie z fałszywych detekcji: precyzja maleje z #num(pick(noise, dataset: "bsds", method: "teed", noise: "none", level: "0").precision) do #num(pick(noise, dataset: "bsds", method: "teed", noise: "salt_pepper", level: "0.05").precision), a kompletność zmienia się mniej (z #num(pick(noise, dataset: "bsds", method: "teed", noise: "none", level: "0").recall) do #num(pick(noise, dataset: "bsds", method: "teed", noise: "salt_pepper", level: "0.05").recall)). Na @fig-noise-examples widać, że sieć zaznacza wtedy krótkie fragmenty krawędzi wokół zakłóconych pikseli.

Metody klasyczne są na BSDS500 mało wrażliwe na szum gaussowski: Sobel ma #base("bsds", "sobel", "ods_f") bez szumu i #nz("bsds", "sobel", "gaussian", "0.1") przy odchyleniu standardowym szumu 0,1. Prawdopodobnie wynika to z tego, że szum o tej sile jest słabszy niż drobne tekstury obecne na zdjęciach, których metody i tak nie odróżniają od krawędzi przy najlepszym progu. Dla większości metod najbardziej szkodliwy jest szum sól i pieprz (dla Sobela #nz("bsds", "sobel", "salt_pepper", "0.1") przy udziale 0,1).

#figure(
  image("figures/noise_examples.pdf", width: 92%),
  caption: [Obraz z BSDS500 z najsilniejszym szumem każdego rodzaju i wyniki czterech metod przy progach ODS dla obrazów bez szumu],
) <fig-noise-examples>

== Wpływ wygładzania

Dla metod klasycznych zmienialiśmy odchylenie filtru Gaussa $sigma in {0, 1, 2, 3}$ (dla LoG najmniejszą wartością jest 0,5, bo dla $sigma = 0$ metoda nie jest określona). Wyniki przedstawia @fig-smoothing.

#figure(
  image("figures/smoothing.pdf", width: 100%),
  caption: [Miara $F$ (ODS) w zależności od $sigma$ filtru Gaussa. Dwa ostatnie wykresy: obrazy z szumem gaussowskim o odchyleniu 0,05],
) <fig-smoothing>

Najlepsza wartość $sigma$ zależy od zbioru. Na BSDS500 wygładzanie do $sigma = 2$–3 poprawia wynik wszystkich metod: Sobel ma #sm("bsds", "sobel", "0.0") przy $sigma = 0$ i #sm("bsds", "sobel", "2.0") przy $sigma = 2$, a Canny #sm("bsds", "canny", "0.0") przy $sigma = 0$ i #sm("bsds", "canny", "3.0") przy $sigma = 3$. Prawdopodobnie wygładzanie usuwa krawędzie drobnych tekstur, których wzorzec nie zawiera. Laplasjan zyskuje najwięcej (z #sm("bsds", "laplacian", "0.0") do #sm("bsds", "laplacian", "3.0")), bo z wygładzaniem staje się w praktyce operatorem LoG.

Na Sentinel-2 silne wygładzanie szkodzi: operatory gradientowe i Canny są najlepsze przy $sigma = 0$–1, laplasjan i LoG przy $sigma = 2$, a przy $sigma = 3$ wyniki wszystkich metod spadają (Sobel z #sm("sentinel2", "sobel", "1.0") do #sm("sentinel2", "sobel", "3.0")). Przy 10 m na piksel sąsiednie granice działek leżą blisko siebie i silne wygładzanie może je zlewać. Na ortofotomapach operatory Prewitta, Sobela i Scharra są mało wrażliwe na $sigma$ (Sobel od #sm("ortho", "sobel", "0.0") do #sm("ortho", "sobel", "1.0")), a Canny poprawia się wraz z $sigma$ (z #sm("ortho", "canny", "0.0") do #sm("ortho", "canny", "3.0")). Na sonarze NNSSS zmiany są w granicach 0,02 i nie mają znaczenia praktycznego, co jest zgodne z wnioskiem z porównania podstawowego, że wynik na tym zbiorze nie zależy od samej metody.

Na zaszumionych obrazach syntetycznych wygładzanie jest konieczne: Sobel ma #sm("synthetic", "sobel", "0.0", noise: "gaussian") przy $sigma = 0$ i #sm("synthetic", "sobel", "2.0", noise: "gaussian") przy $sigma = 2$. Na czystych obrazach syntetycznych optimum leży przy $sigma = 0$–2, zależnie od metody, a przy $sigma = 3$ wyniki wszystkich metod są niższe niż w optimum (Sobel #sm("synthetic", "sobel", "3.0") wobec #sm("synthetic", "sobel", "1.0") przy $sigma = 1$).

== Czas działania

Średni czas przetworzenia jednego obrazu z BSDS500 ($481 times 321$ pikseli) na jednym wątku procesora AMD Ryzen 5 3600 podaje @tab-timing. Czas obejmuje całą metodę razem z progowaniem; dla Canny'ego jest to jednorazowe progowanie z histerezą przy progu 0,3.

#figure(
  table(
    columns: (auto,) + (1fr,) * methods.len(),
    align: (left,) + (center,) * methods.len(),
    [], ..methods.map(m => m.at(1)),
    [Czas [ms]], ..methods.map(((m, _)) => ms(m)),
  ),
  caption: [Średni czas przetworzenia obrazu z BSDS500 (50 obrazów, najlepszy z 3 pomiarów dla każdego obrazu)],
) <tab-timing>

Laplasjan (#ms("laplacian") ms) i LoG (#ms("log") ms) są najszybsze. Operatory gradientowe potrzebują ok. #ms("sobel") ms, a Canny (#ms("canny") ms), który korzysta z tego samego gradientu i NMS, dokłada do tego histerezę. TEED potrzebuje #ms("teed") ms, czyli ok. #calc.round(float(pick(timing, method: "teed").mean_ms) / float(pick(timing, method: "canny").mean_ms))–#calc.round(float(pick(timing, method: "teed").mean_ms) / float(pick(timing, method: "sobel").mean_ms)) razy więcej niż Canny i operatory gradientowe, choć ma tylko ok. 58 tys. parametrów. Wszystkie metody klasyczne działałyby w czasie rzeczywistym dla obrazów tej wielkości.

== Mozaika sonarowa z Adriatyku

Na fragmentach mozaiki sonarowej z Adriatyku nie mamy wzorca, więc ograniczamy się do oceny wizualnej (@fig-adriatic). Wszystkie metody są progowane progiem najlepszym dla BSDS500. Progi najlepsze dla sonaru NNSSS są bliskie zera (@tab-full) i dają mapy zaznaczające prawie każdy piksel.

#figure(
  image("figures/adriatic.pdf", width: 100%),
  caption: [Fragmenty mozaiki sonarowej z Adriatyku: metody klasyczne z domyślnym $sigma$ oraz z $sigma = 4$, a także sieć TEED],
) <fig-adriatic>

Przy domyślnym wygładzaniu metody klasyczne zaznaczają ziarnistą strukturę obrazu na całej powierzchni. Ukośne pasy widoczne na mozaice (prawdopodobnie ślady kolejnych przejazdów sonaru) są rozpoznawalne tylko jako gęstsze obszary krawędzi. Dopiero przy $sigma = 4$ wyniki układają się w linie wzdłuż pasów. TEED zaznacza nieliczne, krótkie fragmenty krawędzi, podobnie jak na sonarze NNSSS. W ocenie wizualnej obraz z tej mozaiki wymaga więc znacznie silniejszego wygładzania niż zdjęcia; nie mamy jednak wzorca, żeby to zmierzyć. Wyniki na obu zbiorach sonarowych sugerują, że do wydzielania obszarów różnych typów dna bardziej odpowiednie byłyby cechy teksturowe (np. omawiane na wykładzie macierze GLCM), czego w tym projekcie nie badaliśmy.

= Odstępstwa od specyfikacji i ograniczenia <sec-deviations>

Specyfikacja została zrealizowana w całości. W trakcie pracy podjęliśmy kilka decyzji, których specyfikacja nie przesądzała:
- W zbiorze AI4Boundaries pominęliśmy kafle z pustą maską granic, a dla Sentinel-2 użyliśmy mediany z sześciu zdjęć zamiast jednego zdjęcia, żeby uniknąć chmur.
- Wyjście sieci TEED pocieniamy przez NMS, tak jak przy standardowej ocenie sieci na BSDS. Bez tego szerokie krawędzie sieci byłyby karane w precyzji i porównanie z metodami klasycznymi, które dają krawędzie jednopikselowe, byłoby nieuczciwe. Ponadto wyjście sieci skalujemy do zakresu $[0, 1]$ osobno dla każdego obrazu, bo ostatnia funkcja aktywacji sieci ogranicza wartości od dołu do ok. 0,44.
- Ocena nie używa dopasowania jeden do jednego z oryginalnego protokołu BSDS, tylko prostszego kryterium odległości (@sec-eval). Liczby nie są więc bezpośrednio porównywalne z wynikami publikowanymi w literaturze dla BSDS500.
- Do tabel dodaliśmy detektor trywialny, którego specyfikacja nie przewidywała, bo bez niego wyniki na sonarze i Sentinel-2 łatwo przecenić.
- W eksperymencie z wygładzaniem dla LoG zamiast $sigma = 0$ użyliśmy $sigma = 0{,}5$. Wariant z szumem sprawdziliśmy na obrazach syntetycznych i BSDS500 przy jednym poziomie szumu (gaussowski, odchylenie 0,05).
- Fragmenty sonaru NNSSS wybieraliśmy według liczby pikseli granic (@sec-data). Plik z mozaiką z Adriatyku jest mapą z legendą, siatką współrzędnych i ramkami, więc fragmenty wybieraliśmy losowo spośród tych, które zawierają wyłącznie dane sonarowe; jasność liczymy jako średnią kanałów RGB mapy, a nie z oryginalnych danych sonarowych.
- Aplikacja działa w przeglądarce (NiceGUI uruchamia lokalny serwer), a nie jako osobne okno.

Najważniejsze ograniczenia wyników wynikają ze wzorców. Dla AI4Boundaries wzorzec zawiera tylko granice działek, co zaniża precyzję wszystkich metod. Dla sonaru NNSSS wzorzec jest zgrubny i obejmuje granice klas dna, a nie krawędzie jasności, więc wyniki na tym zbiorze mówią więcej o niedopasowaniu zadania do metody niż o jakości samych metod. Zbiory są niewielkie (20–50 obrazów), więc różnice rzędu 0,01 w mierze $F$ między operatorami Prewitta, Sobela i Scharra nie są istotne.

= Wnioski

*Która metoda jest najlepsza dla danego rodzaju obrazu?* Dla zdjęć (BSDS500) i ortofotomap najlepszy wynik osiągnęła sieć TEED (#base("bsds", "teed", "ods_f") i #base("ortho", "teed", "ods_f")), która w mniejszym stopniu niż metody klasyczne zaznacza krawędzie tekstur. Dla obrazów Sentinel-2 o rozdzielczości 10 m najlepsze były operatory gradientowe (#base("sentinel2", "sobel", "ods_f") dla Sobela), a TEED wypadł gorzej (#base("sentinel2", "teed", "ods_f")). Na obrazach syntetycznych bez szumu wszystkie metody miały $F$ co najmniej #base("synthetic", "log", "ods_f"). Dla obrazów sonarowych żadna z badanych metod nie wyznacza granic między typami dna lepiej niż detektor trywialny. Operatory Prewitta, Sobela i Scharra dawały praktycznie te same wyniki na wszystkich zbiorach, a Canny w naszych pomiarach miał na każdym zbiorze niższe ODS niż sam operator Sobela z pocienianiem.

*Jak szum wpływa na wyniki?* Laplasjan bez wygładzania traci większość jakości już przy najsłabszym badanym szumie (na obrazach syntetycznych spadek z #base("synthetic", "laplacian", "ods_f") do #nz("synthetic", "laplacian", "gaussian", "0.02")). Najbardziej odporne były operatory gradientowe $3 times 3$, a niewiele za nimi Canny. TEED, najlepszy na czystych zdjęciach, przy szumie impulsowym i speckle traci najwięcej spośród wszystkich metod poza laplasjanem; prawdopodobną przyczyną jest brak takiego szumu w danych, na których sieć uczono. Na obrazach syntetycznych już najsłabszy z badanych poziomów szumu speckle obniżał miarę $F$ każdej metody bardziej niż najsilniejszy z badanych poziomów szumu gaussowskiego (dla Sobela #nz("synthetic", "sobel", "speckle", "0.05") wobec #nz("synthetic", "sobel", "gaussian", "0.1")).

*Jak wynik zależy od parametrów?* Wygładzanie jest najważniejszym parametrem metod klasycznych, a jego najlepsza wartość zależy od rodzaju obrazu: dla zdjęć i obrazów zaszumionych $sigma = 2$–3, a dla zobrazowań Sentinel-2 $sigma = 0$–1 dla operatorów gradientowych i $sigma = 2$ dla LoG. Na sonarze NNSSS $sigma$ nie zmieniało wyniku w istotny sposób, a na mozaice z Adriatyku czytelne linie dało dopiero $sigma = 4$ (ocena wizualna). Najlepszy próg różni się między zbiorami nawet sześciokrotnie (dla Sobela od #base("sonar", "sobel", "ods_threshold") na sonarze do #base("ortho", "sobel", "ods_threshold") na ortofotomapach), więc progu nie można dobrać raz dla wszystkich rodzajów obrazów.

#bibliography("../refs.bib", title: "Literatura", style: "ieee")

#pagebreak()
#heading(numbering: none)[Dodatek: pełne wyniki porównania podstawowego]

#let full = csv("tables/baseline.csv", row-type: dictionary)
#figure(
  table(
    columns: 8,
    align: (left, left) + (center,) * 6,
    [Zbiór], [Metoda], [ODS], [OIS], [P], [R], [Próg], [FOM],
    ..full.map(r => (
      r.dataset, r.method, num(r.ods_f), num(r.ois_f), num(r.precision),
      num(r.recall), num(r.ods_threshold, digits: 2), num(r.pratt_fom),
    )).flatten(),
  ),
  caption: [Wyniki przy domyślnych parametrach: miara $F$ (ODS, OIS), precyzja i kompletność przy progu ODS, próg ODS i średnia miara Pratta przy progu ODS],
) <tab-full>
