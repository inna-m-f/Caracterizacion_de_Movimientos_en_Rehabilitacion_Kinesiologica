"""CLI compatible para comparar dos sesiones procesadas usando `kinepose.pipeline.runner`.

Uso:
    python comparar.py --ref salida/sesion1 --act salida/sesion2 --salida comparacion/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from kinepose.pipeline.runner import comparar_sesiones  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Comparador KinePose entre dos sesiones o repeticiones.")
    ap.add_argument("--ref", required=True, help="Prefijo de sesión de referencia")
    ap.add_argument("--act", required=True, help="Prefijo de sesión actual")
    ap.add_argument("--rep-ref", type=int, default=None)
    ap.add_argument("--rep-act", type=int, default=None)
    ap.add_argument("--etq-ref", default=None)
    ap.add_argument("--etq-act", default=None)
    ap.add_argument("--umbral", type=float, default=10.0)
    ap.add_argument("--dif-min", type=float, default=5.0)
    ap.add_argument("--salida", default="comparacion")
    a = ap.parse_args()

    res = comparar_sesiones(
        a.ref,
        a.act,
        a.salida,
        rep_ref=a.rep_ref,
        rep_act=a.rep_act,
        etq_ref=a.etq_ref,
        etq_act=a.etq_act,
        umbral_pct=a.umbral,
        dif_min_grados=a.dif_min,
    )
    out_json = Path(a.salida) / f"comparacion_{Path(a.ref).name}_vs_{Path(a.act).name}.json"
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(res["summary"])


if __name__ == "__main__":
    main()
