"""Télécharge les 40 batchs du dossier Drive partagé par coEnergy (≈ 4 Go).

Usage :
    uv run python scripts/download_data.py --out data/raw/RT2012ITElourd_2Z_m03d02_h08_dur8h_dt2min

Les fichiers déjà complets sont ignorés (relance possible après coupure réseau).
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

#: (numéro de batch, identifiant Drive) — dossier « RT2012ITElourd_2Z_m03d02_h08_dur8h_dt2min »
DRIVE_IDS: dict[int, str] = {
    1: "1ZCW4LhgiVBboYoWoDaMTxMYctGpUPZQ6",
    2: "1MfB4jrEi0SUb9PgEnT6x-vBOD3GrpnQ1",
    3: "1gg8N0fIARvVv8FsqgW-Uep0wtf94_0vV",
    4: "1wVeU5GPew4hWHi_w_PX_whDloCKIFeVe",
    5: "14Gln3xu7rvXrElCJOwRXhaTwYfKKHsxx",
    6: "1aTT2AfHAKum5swvrfv9eHz0E6MT9feOq",
    7: "1QnFd_dwjR83ZPlQ4upm9B7TL-SFGNnhR",
    8: "1wXzqyZrqJDubCsRFr0CnHRRIfIXw1yPh",
    9: "1oHK9EfgXaXibiU_uRes6EiwvTNeKsn3J",
    10: "1O0H09xgYokjr55FGFt-7DEtd3-qvPucy",
    11: "1jdPLNbb2Lv9C4Lbu0k9uQOL6YvNFeyg0",
    12: "12hblZWjH9CgrAyIhK6e2kZHXPnCw3P11",
    13: "1xDXVrafGyiFhF1yed1kpJnMr-ZBTqi3W",
    14: "138tFuykEFHH3ErrnzPuNonUSEsEub7vO",
    15: "1BVQ0Tgig2lQSYqvY8no-jMHcWkzB2MaT",
    16: "1bt4-zR737N_u4fLIWXSnJUyZ74iE93Vi",
    17: "1Of8mUN5FGjjLcysTy3Hj8feuIOD21kiM",
    18: "1AM7Tlbqc838ZmdjlimfjxoSA1D3rE0dV",
    19: "1z6OIfYh0iAzS2me6Kx4Te899CeAWDG4r",
    20: "1sMHMbgKgGLVK8iM42vCTvraxfDmGpalx",
    21: "1RKqP4Iy4BCfwYyqQlMTI_3tGutNVAVwa",
    22: "1i7aIxzjULtmCzsSM2cg_v2jaR66hWEXl",
    23: "1sBtEQjafS1X8W7QiRVGnDr-FhI4UjDiu",
    24: "1cuEef_4MtJV_LZ6oZoV1vQJ1B_zlTAjv",
    25: "166zUAx71MnQfb5P_a83jMwGmJiAySb_y",
    26: "1JfK-b58zWunL2RewYPAphj3fJDw0Ymhd",
    27: "1pmMN-E3muQG2Iws9Mop21bhIsQ6pNAcZ",
    28: "1VrOQOrp8GbA4wHenZX_d3kWncDv2bObC",
    29: "1Zfr4o7wRk6kXL1Baj7q686X4cL4JQ5kq",
    30: "18XX02ip8Q3zR25PY-Ucw0Eo4362w9oI_",
    31: "1Zef-1Wt20_4fmKQMsdxWRlBX-1RzscCY",
    32: "14KKis6ZF8132QqcAg2Nvm5kAjHkIu5Zs",
    33: "1gfLKqIb7e70hGZ1cL-YSAf4DIAgIfmyr",
    34: "1rQHi7elJxFQhXfb3WWTOI0RBvPrCMfDC",
    35: "1ZhZ8fUR_ZmiALrodIDVZUF_AN3B_IMAb",
    36: "1FMTSJFKrUrmU9NewnDjeGJZbo0IvQi6R",
    37: "1Lsk-GRl-8JPaHrEBWE_LrDdGa0itSEE6",
    38: "1z624FqSnMpTzIdtwSRSMDv_b3K9fi61Q",
    39: "1g6K_hCqHpTc9QBkNbBDIN2yRQYnFQYUi",
    40: "1sQ16XEhpbfuoMdYZjqBUOGXa_VaTSZ33",
}
MIN_BYTES = 99_000_000  # un batch complet fait ≈ 99,6 Mo
URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("data/raw/RT2012ITElourd_2Z_m03d02_h08_dur8h_dt2min")
    )
    parser.add_argument("--batches", type=int, nargs="*", default=sorted(DRIVE_IDS))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for n in args.batches:
        dest = args.out / f"batch_{n}.pt"
        if dest.exists() and dest.stat().st_size >= MIN_BYTES:
            continue
        print(f"téléchargement batch_{n}.pt …", flush=True)
        tmp = dest.with_suffix(".part")
        with (
            urllib.request.urlopen(URL.format(DRIVE_IDS[n]), timeout=120) as r,
            open(tmp, "wb") as f,
        ):
            shutil.copyfileobj(r, f, length=1 << 20)
        tmp.replace(dest)
    print("ok")


if __name__ == "__main__":
    main()
