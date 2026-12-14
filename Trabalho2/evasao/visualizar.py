"""Desenho do DAG da rede (matplotlib + networkx, sem dependências externas de sistema).

Uso:  python -m evasao.visualizar [caminho_png]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

from . import definicao as d  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
CORES = {"pessoal": "#cfe3f7", "socioeconomico": "#fde2c4", "financeiro": "#d6efd3", "academico": "#e6d9f3", "alvo": "#f6c4c4"}
ROTULOS_GRUPO = {"pessoal": "Pessoal", "socioeconomico": "Socioeconômico", "financeiro": "Financeiro", "academico": "Acadêmico", "alvo": "Desfecho"}
ABREV = {
    "idade": "Idade", "genero": "Gênero", "escolaridade_pais": "Escolaridade\ndos pais", "deslocado": "Deslocado",
    "area_curso": "Área do curso", "ordem_opcao": "Ordem de\nopção", "turno": "Turno", "bolsista": "Bolsista",
    "devedor": "Devedor", "mensalidade_em_dia": "Propinas\nem dia", "desempenho_1s": "Desempenho\n1º semestre",
    "desempenho_2s": "Desempenho\n2º semestre", "situacao_final": "Situação final",
}
# ordem vertical dentro de cada camada (de cima para baixo) — escolhida para reduzir cruzamentos
ORDEM_Y = ["ordem_opcao", "genero", "area_curso", "idade", "turno", "deslocado", "escolaridade_pais", "bolsista",
           "devedor", "desempenho_1s", "mensalidade_em_dia", "desempenho_2s", "situacao_final"]


def posicoes():
    g = nx.DiGraph(d.ARESTAS)
    camadas = {}
    for i, grupo in enumerate(nx.topological_generations(g)):
        for n in grupo:
            camadas[n] = i
    por_camada = {}
    for n in ORDEM_Y:
        por_camada.setdefault(camadas[n], []).append(n)
    pos = {}
    for c, nos in por_camada.items():
        n = len(nos)
        for k, v in enumerate(nos):
            pos[v] = (c * 3.1, -(k - (n - 1) / 2) * 1.55)
    return pos


def desenhar_graphviz(caminho: Path) -> bool:
    """Desenho com Graphviz (layout sem arestas sob caixas). Devolve False se `dot` não existir."""
    import shutil
    import subprocess
    if shutil.which("dot") is None:
        return False
    linhas = ['digraph G {', 'rankdir=LR; splines=true; nodesep=0.35; ranksep=1.1; bgcolor="white";',
              'labelloc=t; fontsize=22; fontname="DejaVu Sans"; label="Rede bayesiana — evasão no ensino superior (13 variáveis, 22 arestas)";',
              'node [shape=box, style="rounded,filled", fontname="DejaVu Sans", fontsize=15, penwidth=1.5, margin="0.18,0.10"];',
              'edge [color="#555555", arrowsize=0.8, penwidth=1.3];']
    for v in d.ORDEM_VARIAVEIS:
        rot = ABREV[v].replace("\n", " ")
        linhas.append(f'{v} [label="{rot}\\n({len(d.estados(v))} estados)", fillcolor="{CORES[d.VARIAVEIS[v]["grupo"]]}"];')
    for p_, f_ in d.ARESTAS:
        extra = ' [color="#b5413a"]' if f_ == "situacao_final" else ""
        linhas.append(f"{p_} -> {f_}{extra};")
    linhas.append("}")
    subprocess.run(["dot", "-Tpng", "-Gdpi=150", "-o", str(caminho)], input="\n".join(linhas), text=True, check=True)
    return True


def desenhar(caminho: Path | str | None = None) -> Path:
    caminho = Path(caminho) if caminho else RAIZ / "figuras" / "rede.png"
    if desenhar_graphviz(caminho):
        return caminho
    pos = posicoes()
    fig, ax = plt.subplots(figsize=(17, 8.2))
    ax.set_axis_off()
    w, h = 2.15, 0.95
    for p, f in d.ARESTAS:
        (x1, y1), (x2, y2) = pos[p], pos[f]
        cor = "#b5413a" if f == "situacao_final" else "#555555"
        seta = FancyArrowPatch((x1 + w / 2, y1), (x2 - w / 2, y2), arrowstyle="-|>", mutation_scale=13,
                               connectionstyle="arc3,rad=0.06", color=cor, lw=1.2, alpha=0.8, zorder=1)
        ax.add_patch(seta)
    for v, (x, y) in pos.items():
        cor = CORES[d.VARIAVEIS[v]["grupo"]]
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc=cor, ec="#333333", lw=1.4, zorder=3))
        ax.text(x, y + 0.12, ABREV[v], ha="center", va="center", fontsize=11, fontweight="bold", zorder=4)
        ax.text(x, y - 0.33, f"{len(d.estados(v))} estados", ha="center", va="center", fontsize=8.5, color="#444444", zorder=4)
    ax.legend(handles=[Patch(fc=CORES[k], ec="#333333", label=ROTULOS_GRUPO[k]) for k in CORES], loc="lower left",
              ncol=5, frameon=False, fontsize=11, bbox_to_anchor=(0.0, -0.04))
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 1.4, max(xs) + 1.4)
    ax.set_ylim(min(ys) - 1.0, max(ys) + 1.0)
    ax.set_title("Rede bayesiana — evasão no ensino superior (13 variáveis, 22 arestas)", fontsize=15, pad=8)
    fig.tight_layout()
    fig.savefig(caminho, dpi=170, facecolor="white")
    plt.close(fig)
    return caminho


if __name__ == "__main__":
    print("figura escrita em", desenhar(sys.argv[1] if len(sys.argv) > 1 else None))
