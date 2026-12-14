"""Executa todos os cenários, imprime os resultados e confere as condições esperadas.

Uso: python -m evasao.executar_cenarios [--json saida.json]
"""
from __future__ import annotations

import json
import sys

from . import definicao as d
from .cenarios import CENARIOS, avaliar_esperados, executar_cenario
from .inferencia import MotorInferencia


def executar_todos():
    motor = MotorInferencia()
    todos = {}
    for c in CENARIOS:
        res = executar_cenario(c, motor)
        todos[c["id"]] = {"resultados": res, "avaliacoes": avaliar_esperados(c, res)}
    return todos


def main() -> int:
    todos = executar_todos()
    falhas = 0
    for c in CENARIOS:
        r = todos[c["id"]]
        print(f"\n=== {c['id']} — {c['titulo']} [{c['modalidade']}] ===")
        print("Pergunta:", c["pergunta"])
        for cid, item in r["resultados"].items():
            print(f"  [{cid}] {item['rotulo']}")
            if item["evidencias"]:
                print("      evidências  :", item["evidencias"])
            if item["intervencoes"]:
                print("      intervenções:", item["intervencoes"])
            for var, dist in item["resultados"].items():
                print(f"      P({var}): " + ", ".join(f"{s}={p:.1%}" for s, p in dist.items()))
            if "utilidade_esperada" in item:
                print(f"      utilidade esperada = {item['utilidade_esperada']:.3f}")
        for av in r["avaliacoes"]:
            falhas += 0 if av["ok"] else 1
            print("   ", "OK   " if av["ok"] else "FALHA", av["descricao"])
        print("Interpretação:", c["interpretacao"])
    print(f"\nCondições esperadas não satisfeitas: {falhas}")
    if "--json" in sys.argv:
        with open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8") as f:
            json.dump(todos, f, ensure_ascii=False, indent=2)
    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
