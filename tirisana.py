"""Nolasa UCI Computer Hardware izejas failu, sakarto datus un saglaba tirs.csv."""
from pathlib import Path
import urllib.request
import zipfile
import io

import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "dati" / "machine.data"
CLEAN_PATH = ROOT / "tirs.csv"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/29/computer+hardware.zip"
LEGACY_DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/cpu-performance/machine.data"

COLUMNS = [
    "VendorName", "ModelName", "MYCT", "MMIN", "MMAX",
    "CACH", "CHMIN", "CHMAX", "PRP", "ERP",
]
NUMERIC_COLUMNS = ["MYCT", "MMIN", "MMAX", "CACH", "CHMIN", "CHMAX", "PRP", "ERP"]


def ensure_raw_file() -> None:
    """Ja izejas fails trūkst, mēģina to iegūt no oficiālās UCI datu kopas."""
    if RAW_PATH.exists():
        return

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    try:
        with urllib.request.urlopen(UCI_ZIP_URL, timeout=30) as response:
            archive_bytes = response.read()
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            member = next((name for name in archive.namelist() if name.lower().endswith("machine.data")), None)
            if member is None:
                raise FileNotFoundError("UCI arhīvā nav atrasts machine.data")
            RAW_PATH.write_bytes(archive.read(member))
        return
    except Exception as exc:  # fallback uz UCI tiešo CSV adresi
        errors.append(f"UCI ZIP lejupielāde: {exc}")

    try:
        urllib.request.urlretrieve(LEGACY_DATA_URL, RAW_PATH)
        return
    except Exception as exc:
        errors.append(f"UCI tiešā faila lejupielāde: {exc}")

    raise RuntimeError(
        "Neizdevās lejupielādēt machine.data no UCI. "
        "Lejupielādē to manuāli no https://archive.ics.uci.edu/dataset/29/computer+hardware "
        f"un saglabā mapē dati/. Detalizēti: {'; '.join(errors)}"
    )


def main() -> None:
    ensure_raw_file()

    # UCI machine.data nav kolonnu virsrakstu rindas, tāpēc kolonnas jānosauc pēc UCI shēmas.
    df = pd.read_csv(RAW_PATH, header=None, names=COLUMNS, skipinitialspace=True)
    sākuma_rindas = len(df)
    print(f"Rindu skaits sākumā: {sākuma_rindas}")

    # Teksta laukiem noņem sākuma un beigu atstarpes, lai vienam ražotājam neveidotos vairākas kategorijas.
    for column in ["VendorName", "ModelName"]:
        df[column] = df[column].astype("string").str.strip()

    # Skaitliskos parametrus pārveido skaitļos, jo tie nepieciešami matemātiskai analīzei un modeļa apmācībai.
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Izņem rindas ar trūkstošiem obligātajiem laukiem, jo bez aparatūras parametriem vai PRP mērķa tās nevar izmantot modelī.
    df = df.dropna(subset=COLUMNS)

    # Noņem pilnīgi identiskus ierakstus, lai viena un tā pati aparatūras konfigurācija netiktu skaitīta vairākkārt nejauši.
    df = df.drop_duplicates()

    # Pārvērš mērījumu kolonnas veselajos skaitļos, jo UCI aprakstā visi šie parametri ir veseli skaitļi.
    df[NUMERIC_COLUMNS] = df[NUMERIC_COLUMNS].astype("int64")

    df.to_csv(CLEAN_PATH, index=False, encoding="utf-8")
    print(f"Rindu skaits pēc tīrīšanas: {len(df)}")
    print(f"Noņemtās rindas: {sākuma_rindas - len(df)}")
    print(f"Sakārtotie dati saglabāti: {CLEAN_PATH}")


if __name__ == "__main__":
    main()
