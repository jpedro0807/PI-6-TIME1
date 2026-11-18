"""Baixa a base Corporación Favorita do Kaggle para dados_favorita/ (usa a CLI `kaggle`).

Antes de rodar, uma vez só:
1. Crie uma conta em kaggle.com e, em Settings > API, gere um token.
2. Salve o token em ~/.kaggle/access_token (ou o kaggle.json em ~/.kaggle/kaggle.json).
   Eu não peço nem guardo o seu token: ele fica só no seu computador.

Baixa a cópia idêntica da competição (dataset ruiyuanfan/corporacin-favorita-grocery-sales-forecasting,
~890 MB em zip, ~5 GB depois de extraído), que não exige aceitar as regras da competição.

Uso:
    python3 baixar_favorita.py
    python3 baixar_favorita.py --manter-zip     # não apaga o zip depois de extrair
"""
import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

DATASET = "ruiyuanfan/corporacin-favorita-grocery-sales-forecasting"
ESPERADOS = ["train.csv", "items.csv", "stores.csv", "holidays_events.csv", "oil.csv", "transactions.csv"]
ESPACO_MINIMO_GB = 7      # zip (~1 GB) + CSVs extraídos (~5 GB) + folga


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--destino", type=Path, default=Path("dados_favorita"))
    ap.add_argument("--manter-zip", action="store_true")
    args = ap.parse_args()
    destino = args.destino
    destino.mkdir(parents=True, exist_ok=True)

    if all((destino / f).exists() for f in ESPERADOS):
        print("os arquivos já estão em", destino.resolve())
        return
    if shutil.which("kaggle") is None:
        sys.exit("CLI do kaggle não encontrada. Instale com: pip install kaggle")
    livre = shutil.disk_usage(destino).free / 1e9
    if livre < ESPACO_MINIMO_GB:
        sys.exit(f"pouco espaço em disco: {livre:.1f} GB livres, preciso de ~{ESPACO_MINIMO_GB} GB")

    print(f"baixando {DATASET} (~890 MB)...")
    r = subprocess.run(["kaggle", "datasets", "download", "-d", DATASET, "-p", str(destino)])
    if r.returncode != 0:
        sys.exit("o download falhou. Confira se o token do Kaggle está em ~/.kaggle/ (veja o topo deste arquivo).")

    for zip_path in destino.glob("*.zip"):
        print("extraindo", zip_path.name)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(destino)
        if not args.manter_zip:
            zip_path.unlink()

    # algumas cópias trazem os CSVs dentro de .7z; avisa em vez de adivinhar
    faltam = [f for f in ESPERADOS if not (destino / f).exists()]
    if faltam:
        print("atenção: ainda faltam", faltam, "| conteúdo:", sorted(p.name for p in destino.iterdir()))
        print("se aparecerem .7z, extraia com: 7z x <arquivo>.7z")
    else:
        print("pronto:", ", ".join(ESPERADOS))


if __name__ == "__main__":
    main()
