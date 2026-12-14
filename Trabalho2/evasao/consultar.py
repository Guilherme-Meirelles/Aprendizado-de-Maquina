"""Consulta interativa/por linha de comando, com evidências informadas pelo usuário.

Exemplos:
  python -m evasao.consultar --consultar situacao_final --evidencia idade=a_partir_30 --evidencia mensalidade_em_dia=nao
  python -m evasao.consultar --listar
"""
from __future__ import annotations

import argparse
import sys

from . import definicao as d
from .inferencia import MotorInferencia
from .validacao import ErroModelo


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Consulta probabilística à rede bayesiana de evasão.")
    ap.add_argument("--consultar", "-c", nargs="+", default=["situacao_final"], help="variável(is) consultada(s)")
    ap.add_argument("--evidencia", "-e", action="append", default=[], metavar="VAR=ESTADO", help="evidência (repetível)")
    ap.add_argument("--intervir", "-i", action="append", default=[], metavar="VAR=ESTADO", help="intervenção do(VAR=ESTADO) (repetível)")
    ap.add_argument("--listar", action="store_true", help="lista variáveis e estados válidos")
    a = ap.parse_args(argv)
    if a.listar:
        for v in d.ORDEM_VARIAVEIS:
            print(f"{v:20s} {d.estados(v)}")
        return 0
    try:
        ev = dict(x.split("=", 1) for x in a.evidencia)
        itv = dict(x.split("=", 1) for x in a.intervir)
        motor = MotorInferencia()
        if itv:
            motor = motor.intervir(itv)
        res = motor.consultar(a.consultar, ev)
    except (ErroModelo, ValueError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 2
    print("Evidências:", ev or "(nenhuma)", "| Intervenções:", itv or "(nenhuma)")
    for v, dist in res.items():
        print(f"P({v} | evidências):")
        for s, p in dist.items():
            print(f"   {s:22s} {p:7.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
