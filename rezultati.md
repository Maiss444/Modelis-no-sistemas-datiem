# Rezultāti: datoru aparatūras veiktspējas klasifikācija

## Dati un izcelsme

Izmantota UCI Machine Learning Repository datu kopa **Computer Hardware** (Jacob Feldmesser, 1987). Tajā ir datoru/CPU modeļu aparatūras parametri: ražotājs, cikla laiks, minimālā un maksimālā atmiņa, kešatmiņa un kanālu skaits. Mērķa mainīgais `PRP` ir publicētā relatīvā veiktspēja. Datu kopā ir 209 ieraksti un 10 kolonnas. Avots: https://archive.ics.uci.edu/dataset/29/computer+hardware. Licence: CC BY 4.0.

## Datu kvalitātes problēma un tīrīšana

Oriģinālais `machine.data` ir komatu atdalīts fails bez kolonnu virsrakstu rindas. Ja to nolasītu ar parasto `pandas.read_csv()` iestatījumu, pirmais dators tiktu kļūdaini uztverts kā kolonnu nosaukumi. `tirisana.py` izmanto `header=None` un piešķir UCI dokumentācijā norādītos nosaukumus. Papildus tiek noņemtas teksta atstarpes, skaitliskie lauki pārveidoti skaitļos, izņemtas nederīgas/trūkstošas rindas un identiski dublikāti. UCI avots norāda, ka sākotnējā datu kopā trūkstošu vērtību nav.

Sākotnējās rindas: **209** (pēc tīrīšanas `tirs.csv` saglabātas 209 rindas).

## Ko modelis prognozē

Modelis prognozē, vai datora/CPU publicētā relatīvā veiktspēja `PRP` ir zem vai virs datu kopas mediānas (**PRP mediāna = 50**). Klase 0 nozīmē zemāku, klase 1 — augstāku veiktspēju. Apmācībā izmantoti `VendorName`, `MYCT`, `MMIN`, `MMAX`, `CACH`, `CHMIN` un `CHMAX`. `ModelName` netiek izmantots, jo tas ir konkrēta modeļa identifikators, kas varētu veicināt pārmācīšanos. `ERP` netiek izmantots, jo tā ir vēl viena vēsturiskā veiktspējas aplēse un varētu nopludināt informāciju par mērķi.

## Modeļa rezultāts un bāzes līnija

| Rādītājs | Precizitāte |
|---|---:|
| Random Forest | **88.7%** |
| Bāzes līnija (vienmēr biežākā klase) | **49.1%** |

**Secinājums:** Modelis pārspēja bāzes līniju.

Apmācības ieraksti: 156; testa ieraksti: 53. Sākotnējās klases: zemāka veiktspēja — 104, augstāka veiktspēja — 105.

### Kļūdu matrica

Rindas ir faktiskās klases, kolonnas — modeļa prognozes; secība: zemāka, augstāka.

| Faktiski \ Prognoze | Zemāka | Augstāka |
|---|---:|---:|
| Zemāka | 22 | 4 |
| Augstāka | 2 | 25 |

### Papildu metriku pārskats

```text
                     precision    recall  f1-score   support

  Zemāka veiktspēja       0.92      0.85      0.88        26
Augstāka veiktspēja       0.86      0.93      0.89        27

           accuracy                           0.89        53
          macro avg       0.89      0.89      0.89        53
       weighted avg       0.89      0.89      0.89        53
```

## Kā izmantotu prognozi praksē

Datortehniķis varētu izmantot rezultātu kā sākotnēju orientieri, kad klients izvērtē vecāka datora vai procesora piemērotību vienkāršam vai prasīgākam darbam. Ja modelis prognozē zemāku veiktspēju, tehniķis pārbauda reālos etalonuzdevumu (benchmark) rezultātus un lietotāja vajadzības, pirms iesaka komponentes nomaiņu. Prognoze pati par sevi nav pamats detaļas nomaiņai.

## Kas notiek, ja modelis kļūdās?

- **Nepamatota trauksme:** modelis prognozē zemāku veiktspēju, lai gan faktiskā PRP ir virs mediānas (testā 2 gadījumi). Tehniķis var ieteikt nevajadzīgu jaunināšanu vai noraidīt vēl izmantojamu datoru, radot liekas izmaksas.
- **Nepamanīta problēma:** modelis prognozē augstāku veiktspēju, lai gan faktiskā PRP ir zem mediānas (testā 4 gadījumi). Klients var iegādāties vai paturēt datoru, kas netiek galā ar paredzēto darba slodzi.

Šajā lietojumā nepamanīta problēma parasti ir sliktāka, ja dators paredzēts profesionālam, resursietilpīgam darbam, jo kļūdaini augsta prognoze var novest pie nepiemērota aprīkojuma izvēles un darba aizkavēšanās. Savukārt nepamatota trauksme galvenokārt rada nevajadzīgus izdevumus. Seku smagums ir atkarīgs no konkrētā uzdevuma.

## Ko ar šo modeli NEDRĪKST darīt

Nedrīkst izmantot modeli, lai salīdzinātu mūsdienu procesorus vai automātiski ieteiktu konkrēta 2026. gada datora iegādi. Dati ir no 1987. gada, to veiktspējas rādītājs ir vēsturisks, izlase ir maza (209 ieraksti), un tajā nav mūsdienu arhitektūru, kodolu skaita, frekvenču, instrukciju kopu un aktuālo etalonuzdevumu. Modelis demonstrē datu apstrādes un klasifikācijas principu, nevis mūsdienīgu CPU salīdzināšanas rīku.

## Pašvērtējums

Man izdevās apstrādāt UCI datu failu bez virsrakstiem un izveidot modeli, kas salīdzina aparatūras specifikācijas ar vēsturisko veiktspējas klasi. Ierobežojums ir nelielais un ļoti vecais datu kopas apjoms, tāpēc rezultātu nevar droši attiecināt uz mūsdienu datoriem. Nākamreiz izvēlētos lielāku un jaunāku aparatūras benchmark datu kopu ar precīzi dokumentētiem mērījumiem.
