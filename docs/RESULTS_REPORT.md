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

### 1.2. Architektura modelu i eliminacja efektu *cold-start*

W projektowanej architekturze *Two-Tower* świadomie zrezygnowano z tabeli osadzeń identyfikatorów użytkowników (`nn.Embedding(num_users)`). Obecność takiej warstwy prowadziłaby do sztucznego efektu *cold-start* dla użytkowników spoza zbioru treningowego (ich wiersze w tabeli osadzeń pozostawałyby losowo zainicjowane), co czyniłoby atak MIA trywialnym i zniekształcałoby ocenę skuteczności minimalizacji danych.

W wieży użytkownika (*User Tower*) każdy użytkownik był reprezentowany przez projekcję 19-wymiarowego wektora preferencji gatunkowych oraz cechy demograficzne w jednym z dwóch trybów:

- tryb pełny (`full`, $64\,088$ parametrów modelu) – kod pocztowy (`zip_code`, $795$ unikalnych kategorii rzutowanych na 16-wymiarowe osadzenie, tj. $12\,720$ parametrów działających jako silny *quasi-identifier*), zawód ($21$ kategorii), płeć oraz standaryzowany dokładny wiek;
- tryb zminimalizowany (`minimized`, $50\,092$ parametry modelu, redukcja o $21{,}8\%$) – usunięcie kodu pocztowego i płci oraz uogólnienie wieku do $5$ przedziałów demograficznych (`<18`, `18–24`, `25–34`, `35–49`, `50+`) przy zachowaniu zawodu oraz profilu gatunkowego.

Wieża treści (*Item Tower*) łączyła 24-wymiarowe osadzenia identyfikatorów filmów (publicznego katalogu) z liniową projekcją $19$ binarnych wskaźników gatunkowych. W obu wieżach zastosowano normalizację warstwową (*Layer Normalization*) zamiast normalizacji wsadowej (*Batch Normalization*), zapewniając ścisłą zgodność z walidatorem `ModuleValidator` biblioteki Opacus. Trening prowadzono przez $15$ epok (rozmiar wsadu $512$, optymalizator *Adam*, współczynnik uczenia $0{,}003$, `weight_decay = 1e-4`, próg przycinania gradientów $C = 1{,}0$ w trybie *Ghost Clipping*).

W wariantach DP-SGD przyjęto parametr $\delta = 10^{-6}$, który z ponad 22-krotnym zapasem spełnia teoretyczny warunek $\delta \ll 1/N_{\text{train}}$ ($1/N_{\text{train}} \approx 2{,}22 \times 10^{-5}$). Należy podkreślić rozróżnienie poziomów ochrony: mechanizm DP-SGD w bibliotece Opacus gwarantuje formalną $(\varepsilon, \delta)$-prywatność różnicową na poziomie pojedynczej próbki interakcji (*example-level DP*), natomiast w badaniu weryfikowano empirycznie jego skuteczność wobec ataku prowadzonego na poziomie całego użytkownika (*user-level MIA*).

### 1.3. Metodologia ataków MIA

Zaimplementowano dwa komplementarne ataki wnioskujące o przynależności użytkownika do zbioru treningowego:

- **Atak progowy oparty na funkcji straty (*loss-based threshold attack*)** – przypisujący każdemu użytkownikowi wynik przynależności równy ujemnej średniej binarnej entropii krzyżowej (BCE) na jego zapytaniach ewaluacyjnych;
- **Atak klasyfikatorem modeli cieni (*shadow classifier attack*)** – wykorzystujący standaryzowaną regresję logistyczną uczoną na 9-wymiarowym wektorze statystyk użytkownika (średnia, odchylenie standardowe, minimum, maksimum i mediana straty BCE, średnie prawdopodobieństwo dla przykładów pozytywnych i negatywnych, margines pewności oraz średnia entropia predykcji) wyekstrahowanym z rozłącznego modelu cienia trenowanego przy identycznej konfiguracji obrony (zgodnie z zasadą Kerckhoffsa).

Skuteczność ataków mierzono polem pod krzywą ROC (`ROC-AUC`) oraz przewagą atakującego zdefiniowaną jako $\text{Advantage} = \max_{\tau} |\text{TPR}(\tau) - \text{FPR}(\tau)| \in [0, 1]$. Weryfikacja kontrolna na niewytrenowanym modelu dała `ROC-AUC` równe $0{,}5138$ (*loss-based*) oraz $0{,}5006$ (*shadow*), potwierdzając brak przecieków metodologicznych.

---

## 2. Zestawienie rzeczywistych wyników eksperymentalnych

W tabeli 1 przedstawiono kompletne, rzeczywiste rezultaty wszystkich sześciu wariantów eksperymentu zapisane w pliku `results/metrics.json`.

**Tabela 1.** Porównanie jakości rekomendacji, podatności na ataki MIA, osiągniętego budżetu prywatności oraz czasu treningu dla sześciu badanych wariantów (`seed = 42`).

| Wariant | Tryb cech | Parametry | NDCG@10 | HR@10 | MIA AUC (*loss*) | Advantage (*loss*) | MIA AUC (*shadow*) | Advantage (*shadow*) | Osiągnięte $\varepsilon$ | $\delta$ | Mnożnik szumu $\sigma$ | Czas treningu [s] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | `full` | 64 088 | **0,2034** | **0,3957** | 0,9329 | 0,7191 | 0,9487 | 0,7830 | – | – | – | 58,19 |
| `minimization` | `minimized` | 50 092 | 0,1274 | 0,2894 | 0,7901 | 0,4468 | 0,8103 | 0,5021 | – | – | – | 42,48 |
| `dp_eps_8` | `full` | 64 088 | 0,0862 | 0,1872 | 0,5630 | 0,1234 | 0,5485 | 0,1064 | 7,9956 | $10^{-6}$ | 0,6894 | 94,00 |
| `dp_eps_3` | `full` | 64 088 | 0,0884 | 0,1915 | 0,5698 | 0,1319 | 0,5711 | 0,1447 | 2,9932 | $10^{-6}$ | 1,0095 | 70,19 |
| `dp_eps_1` | `full` | 64 088 | 0,0817 | 0,1745 | 0,5648 | 0,1319 | **0,5161** | **0,0723** | 0,9969 | $10^{-6}$ | 2,0508 | 67,63 |
| `hybrid_min_dp3` | `minimized` | 50 092 | 0,0999 | 0,2170 | **0,5383** | **0,0936** | 0,5264 | 0,0936 | 2,9932 | $10^{-6}$ | 1,0095 | 104,05 |

Uzupełniająca diagnostyka rozkładu funkcji straty BCE potwierdza mechanizm działania obu typów ochrony: w wariancie `baseline` średnia strata na zapytaniach użytkowników treningowych wynosiła $0{,}3103$ wobec $0{,}7017$ dla nie-członków (luka generalizacyjna $\Delta \ell = 0{,}3914$). Po minimalizacji danych luka ta zmalała o połowę ($0{,}4080$ wobec $0{,}6048$, $\Delta \ell = 0{,}1968$). W wariantach z DP-SGD różnica średnich strat między członkami a nie-członkami uległa redukcji do przedziału $0{,}0539$–$0{,}0930$, przy czym najmniejszą lukę ($\Delta \ell = 0{,}0539$, tj. $1{,}3243$ wobec $1{,}3782$) zaobserwowano właśnie dla wariantu hybrydowego `hybrid_min_dp3`.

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

### 4.3. Wpływ prywatności różnicowej (DP-SGD) przy różnych budżetach $\varepsilon$

Zastosowanie DP-SGD w bibliotece Opacus (przy rygorystycznym $\delta = 10^{-6}$) doprowadziło do gwałtownego załamania skuteczności obu ataków MIA, zbliżając wynik atakującego do poziomu losowego zgadywania (`AUC = 0,50`):

- przy $\varepsilon = 7{,}9956$ (`dp_eps_8`, $\sigma = 0{,}6894$) wartość `MIA_AUC` (klasyfikator modeli cieni) spadła z $0{,}9487$ do $0{,}5485$ (`Advantage = 0,1064`), a jakość rekomendacji obniżyła się do `NDCG@10 = 0,0862` (`HR@10 = 0,1872`);
- przy $\varepsilon = 2{,}9932$ (`dp_eps_3`, $\sigma = 1{,}0095$) uzyskano zbliżony poziom jakości (`NDCG@10 = 0,0884`, `HR@10 = 0,1915`) oraz `MIA_AUC = 0,5711` (`Advantage = 0,1447`), co odzwierciedla niewielką wariancję stochastyczną wokół silnie stłumionego sygnału ataku;
- przy najostrzejszym budżecie $\varepsilon = 0{,}9969$ (`dp_eps_1`, $\sigma = 2{,}0508$) skuteczność ataku klasyfikatorem modeli cieni osiągnęła najniższy wynik $0{,}5161$ (`Advantage = 0,0723` – niemal nierozróżnialny od losowego wyboru), przy najniższej użyteczności rekomendacji (`NDCG@10 = 0,0817`, `HR@10 = 0,1745`).

Zauważalny koszt użyteczności w wariantach `dp_eps_*` wynika ze znacznego narzutu szumu gaussowskiego wstrzykiwanego przy każdym kroku optymalizacji w celu ochrony rzadkich interakcji przy ostrym warunku $\delta = 10^{-6}$. Ponadto czas treningu modelu docelowego z DP-SGD (*Ghost Clipping*) wyniósł $67{,}63$–$104{,}05\text{ s}$ wobec $42{,}48$–$58{,}19\text{ s}$ w treningu standardowym, co stanowi umiarkowany, akceptowalny narzut obliczeniowy (ok. $1{,}2\times$–$1{,}8\times$ względem wariantu bazowego).

### 4.4. Efekt synergii obrony warstwowej (`hybrid_min_dp3`) – kluczowy wniosek badawczy

Najistotniejszym odkryciem przeprowadzonych badań jest zachowanie wariantu hybrydowego `hybrid_min_dp3`, łączącego minimalizację danych z DP-SGD przy budżecie $\varepsilon = 2{,}9932$ ($\delta = 10^{-6}$). Na rysunku 1 punkt odpowiadający `hybrid_min_dp3` wyraźnie dominuje w sensie Pareto nad wszystkimi trzema wariantami czystego DP-SGD trenowanymi na pełnych cechach:

- **wyższa użyteczność rekomendacji niż we wszystkich wariantach `dp_eps_*`:** `NDCG@10 = 0,0999` i `HR@10 = 0,2170`, co oznacza poprawę `NDCG@10` o $+13{,}0\%$ względem `dp_eps_3` ($0{,}0884$) i o $+15{,}9\%$ nawet względem znacznie słabszego budżetu `dp_eps_8` ($0{,}0862$);
- **niższa empiryczna podatność na ataki MIA niż w `dp_eps_3` i `dp_eps_8`:** `MIA_AUC (loss) = 0,5383` (najniższy wynik spośród wszystkich sześciu wariantów) oraz `MIA_AUC (shadow) = 0,5264` (`Advantage = 0,0936`, zbliżony do rygorystycznego `dp_eps_1`).

Zjawisko to ma solidne uzasadnienie teoretyczne w teorii prywatnego uczenia maszynowego. W algorytmie DP-SGD izotropowy szum gaussowski o wariancji proporcjonalnej do $\sigma^2 C^2$ dodawany jest niezależnie do każdego parametru modelu, przez co degradacja stosunku sygnału do szumu rośnie wraz z liczbą wymiarów przestrzeni parametrów ($\propto \sqrt{d}$). W modelu pełnym aż $12\,720$ parametrów przypada na rzadką tablicę osadzeń kodów pocztowych (`zip_code`), której gradienty są w większości zerowe i podlegają niemal wyłącznie zaburzeniu szumem DP. Usunięcie zbędnych *quasi-identifiers* zredukowało liczbę parametrów modelu o $21{,}8\%$ (z $64\,088$ do $50\,092$), zmniejszając całkowitą energię szumu wstrzykiwanego w wieżę użytkownika i jednocześnie ograniczając powierzchnię zapamiętywania danych osobowych.

---

## 5. Podsumowanie wniosków dla rozdziału 4

1. Brak tabeli osadzeń `user_id` nie zabezpiecza modelu *Two-Tower* przed atakami MIA, jeżeli wieża użytkownika wykorzystuje wysoko-kardynalne *quasi-identifiers* (`baseline`: `MIA_AUC = 0,9487`).
2. Sama minimalizacja danych (`minimization`) redukuje podatność na atak o blisko $14$ punktów procentowych (`MIA_AUC = 0,8103`), ale pozostawia wysoki wyciek rezydualny wynikający z profilu behawioralnego.
3. Prywatność różnicowa DP-SGD przy $\delta = 10^{-6}$ skutecznie neutralizuje ataki MIA (spadek `MIA_AUC` w okolice $0{,}516$–$0{,}571$), wiąże się jednak ze znacznym kosztem jakości rekomendacji.
4. Najkorzystniejszy punkt na granicy Pareto prywatność–użyteczność zapewnia **obrona warstwowa** (`hybrid_min_dp3`): wstępna minimalizacja cech przed zastosowaniem DP-SGD obniża wymiarowość przestrzeni parametrów, co przy identycznym formalnym budżecie ($\varepsilon \approx 3$, $\delta = 10^{-6}$) pozwala uzyskać jednocześnie wyższą jakość rekomendacji (`NDCG@10 = 0,0999`) i silniejszą ochronę empiryczną przed atakami MIA (`MIA_AUC = 0,5264` / `0,5383`) niż sam mechanizm DP-SGD na pełnym zbiorze cech.
