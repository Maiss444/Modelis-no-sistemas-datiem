# Datoru aparatūras veiktspējas klasifikācija

Šis projekts izmanto UCI Machine Learning Repository datu kopu **Computer Hardware** (209 ieraksti), lai pēc datora/CPU aparatūras specifikācijām prognozētu, vai publicētā relatīvā veiktspēja (`PRP`) ir zem vai virs datu kopas mediānas.

## Mapju struktūra

```text
computer_hardware_uci/
├── dati/
│   ├── machine.data
│   └── AVOTS.txt
├── tirisana.py
├── modelis.py
├── tirs.csv              # izveido tirisana.py
├── rezultati.md          # izveido modelis.py
└── README.md
```

## Nepieciešamās bibliotēkas

- Python 3.10 vai jaunāks
- pandas
- scikit-learn

Instalēšana:

```bash
python -m pip install pandas scikit-learn
```

## Palaišana

No projekta mapes izpildi:

```bash
python tirisana.py
python modelis.py
```

Pirmais skripts nolasa `dati/machine.data`, piešķir kolonnu nosaukumus, sakārto datu tipus, pārbauda trūkstošās vērtības un dublikātus un izveido `tirs.csv`. Oriģinālais `machine.data` netiek mainīts.

Otrais skripts sadala datus 75% apmācībai un 25% testēšanai, apmāca Random Forest klasifikatoru, aprēķina testa precizitāti un salīdzina to ar `DummyClassifier` vairākuma klases bāzes līniju. Rezultāti, kļūdu matrica un interpretācija tiek saglabāti `rezultati.md`.

Ja `dati/machine.data` fails nav atrodams, `tirisana.py` mēģina to lejupielādēt no oficiālā UCI avota. Ja automātiskā lejupielāde neizdodas, iegūsti failu UCI datu kopas lapā un ievieto mapē `dati/`.

## Svarīgi ierobežojumi

Datu kopa ir publicēta 1987. gadā un satur tikai 209 vēsturisku datoru modeļu ierakstus. Tā nav piemērota mūsdienu CPU salīdzināšanai vai automātiskai pirkuma rekomendēšanai. `PRP` ir vēsturiska relatīvās veiktspējas metrika, nevis mūsdienu benchmark rezultāts.

## Avots un licence

Feldmesser, J. (1987). *Computer Hardware*. UCI Machine Learning Repository. https://doi.org/10.24432/C5830D. Licence: CC BY 4.0. Skatīt `dati/AVOTS.txt`.
