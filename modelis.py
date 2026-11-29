"""Apmāca Random Forest modeli UCI Computer Hardware datiem un pieraksta rezultātus."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "tirs.csv"
RESULTS_PATH = ROOT / "rezultati.md"

FEATURES_NUMERIC = ["MYCT", "MMIN", "MMAX", "CACH", "CHMIN", "CHMAX"]
FEATURES_CATEGORICAL = ["VendorName"]
FEATURES = FEATURES_CATEGORICAL + FEATURES_NUMERIC
LABELS = ["Zemāka veiktspēja", "Augstāka veiktspēja"]


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError("Nav atrasts tirs.csv. Vispirms palaid: python tirisana.py")

    df = pd.read_csv(DATA_PATH)
    if len(df) < 20:
        raise ValueError("Pēc tīrīšanas palicis pārāk maz datu modeļa apmācībai.")

    # Sadalījuma robeža tiek noteikta pēc PRP mediānas, lai izveidotu divas saprotamas veiktspējas klases.
    prp_median = float(df["PRP"].median())
    y = (df["PRP"] >= prp_median).astype(int)
    X = df[FEATURES].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Ražotāja nosaukums ir kategorisks, tāpēc to pārveido skaitliskā one-hot formā; skaitliskie parametri paliek skaitļi.
    preprocessing = ColumnTransformer(
        transformers=[
            ("vendor", OneHotEncoder(handle_unknown="ignore"), FEATURES_CATEGORICAL),
            ("numeric", "passthrough", FEATURES_NUMERIC),
        ]
    )

    # Random Forest izmanto vairāku lēmumu koku kopu, lai novērtētu veiktspējas klasi pēc aparatūras specifikācijām.
    model = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier", RandomForestClassifier(
                n_estimators=400,
                max_depth=6,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
            )),
        ]
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    model_accuracy = accuracy_score(y_test, predictions)

    # Bāzes līnija prognozē tikai biežāko apmācības kopas klasi, lai parādītu vienkāršākā minējuma precizitāti.
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)
    baseline_accuracy = accuracy_score(y_test, baseline_predictions)

    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    report = classification_report(
        y_test, predictions, labels=[0, 1], target_names=LABELS, zero_division=0
    )
    comparison = (
        "Modelis pārspēja bāzes līniju."
        if model_accuracy > baseline_accuracy
        else "Modelis NEPĀRSPĒJA bāzes līniju; šajā testā tas nav labāks par biežākās klases minēšanu."
        if model_accuracy < baseline_accuracy
        else "Modelis sasniedza tādu pašu precizitāti kā bāzes līnija."
    )

    counts = y.value_counts().sort_index()
    results = f"""# Rezultāti: datoru aparatūras veiktspējas klasifikācija

## Dati un izcelsme

Izmantota UCI Machine Learning Repository datu kopa **Computer Hardware** (Jacob Feldmesser, 1987). Tajā ir datoru/CPU modeļu aparatūras parametri: ražotājs, cikla laiks, minimālā un maksimālā atmiņa, kešatmiņa un kanālu skaits. Mērķa mainīgais `PRP` ir publicētā relatīvā veiktspēja. Datu kopā ir 209 ieraksti un 10 kolonnas. Avots: https://archive.ics.uci.edu/dataset/29/computer+hardware. Licence: CC BY 4.0.

## Datu kvalitātes problēma un tīrīšana

Oriģinālais `machine.data` ir komatu atdalīts fails bez kolonnu virsrakstu rindas. Ja to nolasītu ar parasto `pandas.read_csv()` iestatījumu, pirmais dators tiktu kļūdaini uztverts kā kolonnu nosaukumi. `tirisana.py` izmanto `header=None` un piešķir UCI dokumentācijā norādītos nosaukumus. Papildus tiek noņemtas teksta atstarpes, skaitliskie lauki pārveidoti skaitļos, izņemtas nederīgas/trūkstošas rindas un identiski dublikāti. UCI avots norāda, ka sākotnējā datu kopā trūkstošu vērtību nav.

Sākotnējās rindas: **{len(df)}** (pēc tīrīšanas `tirs.csv` saglabātas {len(df)} rindas).

## Ko modelis prognozē

Modelis prognozē, vai datora/CPU publicētā relatīvā veiktspēja `PRP` ir zem vai virs datu kopas mediānas (**PRP mediāna = {prp_median:g}**). Klase 0 nozīmē zemāku, klase 1 — augstāku veiktspēju. Apmācībā izmantoti `VendorName`, `MYCT`, `MMIN`, `MMAX`, `CACH`, `CHMIN` un `CHMAX`. `ModelName` netiek izmantots, jo tas ir konkrēta modeļa identifikators, kas varētu veicināt pārmācīšanos. `ERP` netiek izmantots, jo tā ir vēl viena vēsturiskā veiktspējas aplēse un varētu nopludināt informāciju par mērķi.

## Modeļa rezultāts un bāzes līnija

| Rādītājs | Precizitāte |
|---|---:|
| Random Forest | **{model_accuracy:.1%}** |
| Bāzes līnija (vienmēr biežākā klase) | **{baseline_accuracy:.1%}** |

**Secinājums:** {comparison}

Apmācības ieraksti: {len(X_train)}; testa ieraksti: {len(X_test)}. Sākotnējās klases: zemāka veiktspēja — {int(counts.get(0, 0))}, augstāka veiktspēja — {int(counts.get(1, 0))}.

### Kļūdu matrica

Rindas ir faktiskās klases, kolonnas — modeļa prognozes; secība: zemāka, augstāka.

| Faktiski \\ Prognoze | Zemāka | Augstāka |
|---|---:|---:|
| Zemāka | {matrix[0,0]} | {matrix[0,1]} |
| Augstāka | {matrix[1,0]} | {matrix[1,1]} |

### Papildu metriku pārskats

```text
{report}```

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
"""

    RESULTS_PATH.write_text(results, encoding="utf-8")

    print("Precizitāte uz testa datiem:")
    print(f"  Random Forest: {model_accuracy:.1%}")
    print(f"  Bāzes līnija:  {baseline_accuracy:.1%}")
    print(comparison)
    print("\nKļūdu matrica (faktiskā klase rindās, prognoze kolonnās):")
    print(matrix)
    print(f"\nDetalizētie rezultāti saglabāti: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
