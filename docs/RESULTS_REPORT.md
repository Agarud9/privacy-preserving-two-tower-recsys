# Raport z badań eksperymentalnych: kompromis między jakością rekomendacji a odpornością na ataki wnioskowania o przynależności

## 1. Cel badania i założenia metodologiczne

Celem przeprowadzonych eksperymentów była empiryczna ocena podatności neuronowego systemu rekomendacyjnego typu *Two-Tower Neural Recommender* na ataki wnioskowania o przynależności (*Membership Inference Attack*, MIA) oraz ilościowe porównanie skuteczności trzech strategii ochrony prywatności: minimalizacji danych (*data minimization*), prywatności różnicowej realizowanej algorytmem DP-SGD (*Differentially Private Stochastic Gradient Descent*) oraz podejścia hybrydowego łączącego obie metody (*defense-in-depth*).

Wszystkie obliczenia wykonano deterministycznie na procesorze CPU z ustalonym ziarnem losowości (`seed = 42`) w środowisku Python 3.13.1 z bibliotekami PyTorch 2.15.0 oraz Opacus 1.6.0. Zastosowanie CPU wyeliminowało niedeterminizm operacji rozproszonej akumulacji gradientów w warstwach osadzeń (*embeddings*) na akceleratorach GPU, zapewniając pełną powtarzalność wyników zapisanych w pliku `results/metrics.json`.

### 1.1. Zbiór danych i bezprzeciekowy podział eksperymentalny

Badania przeprowadzono na publicznym zbiorze danych MovieLens 100K, obejmującym $943$ użytkowników, $1\,682$ filmy oraz $100\,000$ interakcji. Aby wyeliminować przeciek informacji (*data leakage*) pomiędzy modelem docelowym a modelem cienia (*shadow model*) oraz zapewnić identyczną liczebność danych treningowych w obu pulach, zbiór użytkowników podzielono deterministycznie w proporcji 50/50 na cztery parami rozłączne podzbiory:

- pula docelowa (*Target*, $470$ użytkowników): $235$ użytkowników treningowych (*members*) oraz $235$ użytkowników nieuczestniczących w treningu (*non-members*);
- pula cieni (*Shadow*, $473$ użytkowników): $236$ użytkowników treningowych (*shadow members*) oraz $237$ użytkowników spoza zbioru treningowego (*shadow non-members*).

Dla każdego użytkownika jego historię interakcji posortowano chronologicznie według znacznika czasu (`timestamp`) i rozdzielono na trzy całkowicie rozłączne segmenty:

1. **Część profilowa** (najstarsze $40\%$ historii przed ostatnią oceną, minimum $5$ interakcji) – wykorzystana wyłącznie do wyznaczenia znormalizowanego (norma $L_1$) 19-wymiarowego wektora preferencji gatunkowych użytkownika. Wektor ten wyliczano jednakowo dla członków i nie-członków.
2. **Część treningowo-ewaluacyjna MIA** (pozostałe ok. $60\%$ historii aż do przedostatniej oceny) – dla użytkowników treningowych stanowiła pozytywne przykłady uczące (uzupełnione o $2$ deterministycznie losowane negatywne filmy nieobejrzane przez użytkownika, co dało $N_{\text{train}} = 45\,144$ próbek dla modelu docelowego oraz $N_{\text{shadow}} = 44\,916$ próbek dla modelu cienia). Na tym samym segmencie konstruowano zbalansowane zapytania ewaluacyjne MIA (do $20$ par pozytywnych i $20$ negatywnych na użytkownika), przy czym próbki negatywne do zapytań MIA losowano z osobnego, niezależnego strumienia generatora liczb losowych.
3. **Element testowy *Leave-One-Out* (LOO)** (ostatnia chronologicznie interakcja użytkownika) – służył wyłącznie do ewaluacji jakości rekomendacji w protokole rankingowym (1 film pozytywny wobec $99$ losowo dobranych filmów nieobejrzanych przez użytkownika, oceniany metrykami `NDCG@10` i `HR@10`).

Parametry standaryzacji ciągłej cechy wieku (średnia i odchylenie standardowe) obliczono wyłącznie na użytkownikach treningowych odpowiedniej puli (dla puli docelowej: $34{,}08 \pm 12{,}19$; dla puli cieni: $33{,}30 \pm 11{,}86$).

### 1.2. Architektura modelu i konfiguracja optymalizacji

W projektowanej architekturze *Two-Tower* świadomie zrezygnowano z tabeli osadzeń identyfikatorów użytkowników (`nn.Embedding(num_users)`). Obecność takiej warstwy prowadziłaby do sztucznego efektu *cold-start* dla użytkowników spoza zbioru treningowego (ich wiersze w tabeli osadzeń pozostawałyby losowo zainicjowane), co czyniłoby atak MIA trywialnym i zniekształcałoby ocenę skuteczności minimalizacji danych.

W wieży użytkownika (*User Tower*) każdy użytkownik był reprezentowany przez projekcję 19-wymiarowego wektora preferencji gatunkowych oraz cechy demograficzne w jednym z dwóch trybów:

- tryb pełny (`full`, $64\,088$ parametrów modelu) – kod pocztowy (`zip_code`, $795$ unikalnych kategorii rzutowanych na 16-wymiarowe osadzenie, tj. $12\,720$ parametrów działających jako silny *quasi-identifier*), zawód ($21$ kategorii), płeć oraz standaryzowany dokładny wiek;
- tryb zminimalizowany (`minimized`, $50\,092$ parametry modelu, redukcja o $21{,}8\%$) – usunięcie kodu pocztowego i płci oraz uogólnienie wieku do $5$ przedziałów demograficznych (`<18`, `18–24`, `25–34`, `35–49`, `50+`) przy zachowaniu zawodu oraz profilu gatunkowego.

Wieża treści (*Item Tower*) łączyła 24-wymiarowe osadzenia identyfikatorów filmów (publicznego katalogu) z liniową projekcją $19$ binarnych wskaźników gatunkowych. W obu wieżach zastosowano normalizację warstwową (*Layer Normalization*) zamiast normalizacji wsadowej (*Batch Normalization*), zapewniając ścisłą zgodność z walidatorem `ModuleValidator` biblioteki Opacus.

#### Dobór optymalizacji w wariantach DP-SGD

Warianty bez prywatności różnicowej (`baseline`, `minimization`) trenowano optymalizatorem *Adam* ($15$ epok, rozmiar wsadu $B = 512$, współczynnik uczenia $\eta = 0{,}003$, `weight_decay = 1e-4`). W przypadku wariantów DP-SGD (`dp_eps_8`, `dp_eps_3`, `dp_eps_1`, `hybrid_min_dp3`) wstępna diagnostyka wyłącznie na stracie treningowej BCE wykazała dwa charakterystyczne zjawiska prywatnej optymalizacji, wymagające dedykowanej, wspólnej dla wszystkich czterech wariantów DP konfiguracji:

1. **Poprawa stosunku sygnału do szumu przez duży rozmiar wsadu ($B = 4\,096$):** w algorytmie DP-SGD odchylenie standardowe szumu dodawanego do uśrednionego gradientu wsadu skaluje się jak $\sigma C / B$. Ośmiokrotne zwiększenie rozmiaru wsadu (z $512$ do $4\,096$) znacząco obniżyło wariancję zaburzenia na krok optymalizacji, przy jednoczesnym skróceniu liczby epok do $10$ z harmonogramem kosinusowym (*Cosine Annealing*).
2. **Eliminacja asymetrycznego obciążenia przycinania i wzmacniania szumu na rzadkich osadzeniach:** przy niezbalansowanym *negative sampling* (1 pozytyw : 2 negatywy) norma gradientu przykładów pozytywnych przed przycinaniem osiągała medianę $2{,}41$ (90. percentyl $2{,}88$, maksimum $3{,}52$ już na starcie) i rosła w trakcie uczenia. Zbyt mały próg przycinania ($C = 1{,}0$ lub $4{,}0$) silniej obcinał rzadsze przykłady pozytywne niż dwukrotnie liczniejsze negatywy, spychając logity w stronę wartości ujemnych (zjawisko *asymmetric clipping bias*). Z kolei adaptacyjne skalowanie w optymalizatorze *Adam* wzmacniało izotropowy szum DP na nieaktywnych w danym wsadzie wierszach rzadkich tabel `nn.Embedding`. Zastosowanie `SGD` z pędem ($\eta = 0{,}25$, `momentum = 0,9`, `weight_decay = 1e-4`), progiem przycinania $C = 8{,}0$ w trybie *Ghost Clipping* oraz harmonogramem *Cosine Annealing* zapewniło stabilną, monotoniczną zbieżność straty treningowej BCE poniżej $0{,}605$ we wszystkich czterech wariantach DP-SGD (wobec entropii stałego rozkładu klas równej $0{,}6365$).

W wariantach DP-SGD przyjęto parametr $\delta = 10^{-6}$, który z ponad 22-krotnym zapasem spełnia teoretyczny warunek $\delta \ll 1/N_{\text{train}}$ ($1/N_{\text{train}} \approx 2{,}22 \times 10^{-5}$). Należy podkreślić rozróżnienie poziomów ochrony: mechanizm DP-SGD w bibliotece Opacus gwarantuje formalną $(\varepsilon, \delta)$-prywatność różnicową na poziomie pojedynczej próbki interakcji (*example-level DP*), natomiast w badaniu weryfikowano empirycznie jego skuteczność wobec ataku prowadzonego na poziomie całego użytkownika (*user-level MIA*).

### 1.3. Metodologia ataków MIA

Zaimplementowano dwa komplementarne ataki wnioskujące o przynależności użytkownika do zbioru treningowego:

- **Atak progowy oparty na funkcji straty (*loss-based threshold attack*)** – przypisujący każdemu użytkownikowi wynik przynależności równy ujemnej średniej binarnej entropii krzyżowej (BCE) na jego zapytaniach ewaluacyjnych;
- **Atak klasyfikatorem modeli cieni (*shadow classifier attack*)** – wykorzystujący standaryzowaną regresję logistyczną uczoną na 9-wymiarowym wektorze statystyk użytkownika (średnia, odchylenie standardowe, minimum, maksimum i mediana straty BCE, średnie prawdopodobieństwo dla przykładów pozytywnych i negatywnych, margines pewności oraz średnia entropia predykcji) wyekstrahowanym z rozłącznego modelu cienia trenowanego przy identycznej konfiguracji obrony (zgodnie z zasadą Kerckhoffsa).

Skuteczność ataków mierzono polem pod krzywą ROC (`ROC-AUC`) oraz przewagą atakującego zdefiniowaną jako $\text{Advantage} = \max_{\tau} |\text{TPR}(\tau) - \text{FPR}(\tau)| \in [0, 1]$. Weryfikacja kontrolna na niewytrenowanym modelu dała `ROC-AUC` równe $0{,}5138$ (*loss-based*) oraz $0{,}5006$ (*shadow*), potwierdzając brak przecieków metodologicznych.

---

## 2. Zestawienie rzeczywistych wyników eksperymentalnych

W tabeli 1 przedstawiono kompletne, rzeczywiste rezultaty wszystkich sześciu wariantów eksperymentu zapisane w pliku `results/metrics.json`.

**Tabela 1.** Porównanie jakości rekomendacji, zbieżności treningu, podatności na ataki MIA, osiągniętego budżetu prywatności oraz czasu treningu dla sześciu badanych wariantów (`seed = 42`).

| Wariant | Tryb cech | Parametry | Strata końcowa BCE | NDCG@10 | HR@10 | MIA AUC (*loss*) | Advantage (*loss*) | MIA AUC (*shadow*) | Advantage (*shadow*) | Osiągnięte $\varepsilon$ | $\delta$ | Mnożnik szumu $\sigma$ | Czas treningu [s] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | `full` | 64 088 | 0,3192 | **0,2034** | **0,3957** | 0,9329 | 0,7191 | 0,9487 | 0,7830 | – | – | – | 49,69 |
| `minimization` | `minimized` | 50 092 | 0,3740 | 0,1274 | 0,2894 | 0,7901 | 0,4468 | 0,8103 | 0,5021 | – | – | – | 36,32 |
| `dp_eps_8` | `full` | 64 088 | 0,5733 | 0,0992 | 0,1957 | 0,5730 | 0,1234 | **0,5339** | **0,0894** | 7,9946 | $10^{-6}$ | 1,0059 | 35,38 |
| `dp_eps_3` | `full` | 64 088 | 0,5776 | 0,0970 | 0,1915 | 0,5725 | 0,1277 | 0,5537 | 0,1362 | 2,9972 | $10^{-6}$ | 1,8164 | 32,31 |
| `dp_eps_1` | `full` | 64 088 | 0,6009 | 0,0853 | 0,1787 | 0,5804 | 0,1277 | 0,5808 | 0,1660 | 0,9903 | $10^{-6}$ | 4,4141 | 33,07 |
| `hybrid_min_dp3` | `minimized` | 50 092 | 0,5783 | 0,0932 | 0,2043 | **0,5547** | **0,1106** | 0,5609 | 0,1106 | 2,9972 | $10^{-6}$ | 1,8164 | 27,41 |

Analiza rozkładu średniej straty BCE na zapytaniach ewaluacyjnych MIA wyraźnie obrazuje redukcję luki generalizacyjnej ($\Delta \ell = \bar{\ell}_{\text{non-members}} - \bar{\ell}_{\text{members}}$):

- w wariancie `baseline` średnia strata wyniosła $0{,}3103$ dla użytkowników treningowych wobec $0{,}7017$ dla nie-członków ($\Delta \ell = 0{,}3914$);
- po minimalizacji danych (`minimization`) luka zmalała niemal o połowę: $0{,}4080$ wobec $0{,}6048$ ($\Delta \ell = 0{,}1968$);
- w zbieżnych wariantach DP-SGD luka generalizacyjna uległa przeszło 15-krotnej redukcji względem `baseline`, osiągając $0{,}0263$ dla `dp_eps_8` ($0{,}6729$ vs $0{,}6992$), $0{,}0246$ dla `dp_eps_3` ($0{,}6730$ vs $0{,}6976$), $0{,}0249$ dla `dp_eps_1` ($0{,}6958$ vs $0{,}7207$) oraz najniższą wartość $\Delta \ell = 0{,}0212$ dla wariantu hybrydowego `hybrid_min_dp3` ($0{,}6779$ vs $0{,}6991$).

---

## 3. Wizualizacja kompromisu prywatność–użyteczność i krzywych ROC

Graficzną ilustrację zależności między jakością rankingu (`NDCG@10`) a podatnością na atak z użyciem modeli cieni (`MIA_AUC`) przedstawiono na rysunku 1, natomiast szczegółowe porównanie krzywych ROC dla obu zaimplementowanych ataków zamieszczono na rysunku 2.

![Kompromis prywatność–użyteczność: NDCG@10 względem MIA ROC-AUC](../results/figures/tradeoff_ndcg_vs_mia.png)
*Rysunek 1. Kompromis pomiędzy jakością rekomendacji (`NDCG@10`) a podatnością na atak MIA (`ROC-AUC`, klasyfikator modeli cieni) dla wszystkich sześciu analizowanych wariantów.*

![Porównanie krzywych ROC ataków MIA](../results/figures/mia_roc_curves.png)
*Rysunek 2. Porównanie krzywych ROC dla (a) ataku opartego na funkcji straty oraz (b) ataku klasyfikatorem modeli cieni w sześciu konfiguracjach ochrony prywatności.*

---

## 4. Analiza i interpretacja wyników

### 4.1. Wysoka podatność modelu bazowego pomimo braku osadzeń identyfikatora użytkownika

Wyniki wariantu `baseline` dowodzą, że nawet w architekturze pozbawionej bezpośredniej tabeli osadzeń `user_id` neuronowy system rekomendacyjny silnie zapamiętuje użytkowników treningowych. Uzyskano najwyższą jakość rekomendacji (`NDCG@10 = 0,2034`, `HR@10 = 0,3957`), ale jednocześnie skrajną podatność na atak wnioskowania o przynależności: `ROC-AUC = 0,9487` i `Advantage = 0,7830` dla klasyfikatora modeli cieni (`0,9329` i `0,7191` dla ataku progowego na stracie). Źródłem tego wycieku są wysoko-kardynalne *quasi-identifiers* – w szczególności kod pocztowy ($795$ unikalnych wartości dla $943$ użytkowników) w połączeniu z dokładnym wiekiem, płcią i zawodem – które funkcjonują jako ukryty identyfikator pojedynczych osób i umożliwiają sieci *overfitting* do ich preferencji.

### 4.2. Skuteczność i fundamentalne ograniczenia minimalizacji danych

Usunięcie kodu pocztowego i płci oraz uogólnienie wieku do pięciu przedziałów w wariancie `minimization` przyniosło wyraźną, lecz niewystarczającą poprawę bezpieczeństwa. Podatność na atak klasyfikatorem modeli cieni spadła o $13{,}84$ punktu procentowego (z $0{,}9487$ do $0{,}8103$), a przewaga atakującego zmalała o $0{,}2809$ (z $0{,}7830$ do $0{,}5021$), kosztem spadku `NDCG@10` o $37{,}3\%$ (do $0{,}1274$) i `HR@10` o $26{,}9\%$ (do $0{,}2894$). Jednocześnie utrzymanie `ROC-AUC > 0,81` wykazuje empirycznie, że sama minimalizacja cech demograficznych nie chroni w pełni przed atakami MIA: bogaty wektor preferencji behawioralnych w połączeniu z zawodem i przedziałem wieku nadal pozwala sieci na istotne zapamiętywanie użytkowników ze zbioru uczącego. Stanowi to bezpośrednie uzasadnienie dla wprowadzenia formalnych mechanizmów prywatności różnicowej.

### 4.3. Monotoniczna gradacja użyteczności w zbieżnym DP-SGD i stłumienie ataków MIA

Po wyeliminowaniu asymetrycznego obciążenia przycinania i zastąpieniu *Adam* przez `SGD` z dużym wsadem ($B = 4\,096$) wszystkie warianty DP-SGD osiągnęły stabilną zbieżność treningu (strata BCE wyraźnie poniżej $0{,}605$) i ujawniły czystą, monotoniczną zależność między budżetem prywatności $\varepsilon$ a jakością rekomendacji:

- przy $\varepsilon = 7{,}9946$ (`dp_eps_8`, $\sigma = 1{,}0059$) uzyskano najniższą końcową stratę treningową spośród wariantów prywatnych ($0{,}5733$) oraz najwyższe `NDCG@10 = 0,0992` (`HR@10 = 0,1957`), przy radykalnym spadku podatności na atak klasyfikatorem modeli cieni z $0{,}9487$ do $0{,}5339$ (`Advantage = 0,0894`);
- przy $\varepsilon = 2{,}9972$ (`dp_eps_3`, $\sigma = 1{,}8164$) wzrost mnożnika szumu o $80{,}6\%$ obniżył jakość rankingu do `NDCG@10 = 0,0970` (`HR@10 = 0,1915`, strata końcowa $0{,}5776$), utrzymując podatność MIA na silnie stłumionym poziomie (`0,5725` dla ataku *loss-based* oraz `0,5537` dla *shadow*);
- przy najostrzejszym budżecie $\varepsilon = 0{,}9903$ (`dp_eps_1`, $\sigma = 4{,}4141$) przeszło czterokrotnie większy szum niż w `dp_eps_8` spowodował najgłębszy spadek użyteczności (`NDCG@10 = 0,0853`, `HR@10 = 0,1787`, strata końcowa $0{,}6009$).

Wszystkie warianty DP-SGD zredukowały skuteczność ataków MIA do wąskiego pasma bliskiego poziomowi losowemu (`ROC-AUC` w przedziale $0{,}5339$–$0{,}5808$). Niewielkie wahania kolejności między poszczególnymi budżetami $\varepsilon$ w ramach tego pasma (np. `0,5339` dla `dp_eps_8` wobec `0,5808` dla `dp_eps_1` w ataku *shadow*) mieszczą się w granicach błędu standardowego estymacji pola pod krzywą ROC dla próby skończonej $n = 235$ użytkowników na klasę ($\text{SE}(\text{AUC}) \approx \sqrt{0{,}25 / 235} \approx 0{,}033$, tj. 95-procentowy przedział ufności $\pm 0{,}064$). Oznacza to, że przy $\delta = 10^{-6}$ już budżet $\varepsilon \approx 8$ niemal całkowicie neutralizuje badane ataki MIA, podczas gdy dalsze zacieśnianie $\varepsilon$ wzmacnia przede wszystkim gwarancję formalną (teoretyczną) kosztem monotonicznej utraty jakości rankingu.

Dodatkową korzyścią zastosowania dużego rozmiaru wsadu ($B = 4\,096$) wraz z trybem *Ghost Clipping* była wysoka efektywność obliczeniowa: czas treningu wariantów DP-SGD wyniósł $27{,}41$–$35{,}38\text{ s}$, czyli okazał się krótszy niż $15$ epok treningu wariantu `baseline` ($49{,}69\text{ s}$).

### 4.4. Charakterystyka wariantu hybrydowego (`hybrid_min_dp3`)

Porównanie wariantu hybrydowego `hybrid_min_dp3` z odpowiadającym mu budżetowo wariantem `dp_eps_3` (identyczne osiągnięte $\varepsilon = 2{,}9972$, $\delta = 10^{-6}$, $\sigma = 1{,}8164$) ukazuje uzupełniające zalety obrony warstwowej (*defense-in-depth*):

- **najniższa podatność na atak oparty na funkcji straty oraz najmniejsza luka generalizacyjna w całym eksperymencie:** `MIA_AUC (loss) = 0,5547`, `Advantage (loss) = 0,1106` oraz $\Delta \ell = 0{,}0212$ (wobec `0,5725`, `0,1277` i $0{,}0246$ w `dp_eps_3`), przy niższej przewadze także w ataku *shadow* (`0,1106` vs `0,1362`);
- **najwyższy współczynnik trafień `HR@10` spośród wszystkich wariantów DP-SGD ($0{,}2043$ vs $0{,}1915$ w `dp_eps_3` i $0{,}1957$ w `dp_eps_8`)** przy zbliżonym `NDCG@10` ($0{,}0932$ vs $0{,}0970$);
- **najkrótszy czas treningu w całym zestawieniu ($27{,}41\text{ s}$)** wynikający z redukcji liczby parametrów modelu o $21{,}8\%$ (z $64\,088$ do $50\,092$) po usunięciu rzadkiej tablicy kodów pocztowych.

Połączenie minimalizacji danych z prywatnością różnicową ogranicza jednocześnie ryzyko wycieku atrybutów wrażliwych z samego zbioru danych (zasada minimalizacji RODO) oraz formalnie chroni przed wnioskowaniem o przynależności, zmniejszając przy tym złożoność obliczeniową prywatnego treningu.

---

## 5. Podsumowanie wniosków dla rozdziału 4

1. Brak tabeli osadzeń `user_id` nie zabezpiecza modelu *Two-Tower* przed atakami MIA, jeżeli wieża użytkownika wykorzystuje wysoko-kardynalne *quasi-identifiers* (`baseline`: `MIA_AUC = 0,9487`, `Advantage = 0,7830`).
2. Sama minimalizacja danych (`minimization`) redukuje podatność na atak o blisko $14$ punktów procentowych (`MIA_AUC = 0,8103`), ale pozostawia silny wyciek rezydualny wynikający z profilu behawioralnego.
3. Prawidłowo zbieżny trening DP-SGD (wymagający dużego rozmiaru wsadu $B = 4\,096$, optymalizatora `SGD + momentum` i progu przycinania dopasowanego do rozkładu norm gradientów) zmniejsza lukę generalizacyjną ponad 15-krotnie i sprowadza podatność na ataki MIA w okolice poziomu losowego (`0,534`–$0{,}581$), ujawniając jednocześnie monotoniczną zależność jakości rankingu `NDCG@10` od budżetu prywatności (`0,0992 → 0,0970 → 0,0853` dla $\varepsilon \approx 8, 3, 1$ przy $\delta = 10^{-6}$).
4. Obrona warstwowa (`hybrid_min_dp3`) zapewnia najniższą lukę generalizacyjną ($\Delta \ell = 0{,}0212$), najniższą podatność na atak oparty na stracie (`0,5547`), najwyższe `HR@10` wśród modeli DP (`0,2043`) oraz najkrótszy czas treningu ($27{,}41\text{ s}$), stanowiąc atrakcyjny praktyczny punkt pracy dla systemów rekomendacyjnych podlegających wymogom ochrony prywatności.
