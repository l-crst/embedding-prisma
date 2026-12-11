import os
from pathlib import Path
import json

import pandas as pd
import networkx as nx

import matplotlib.pyplot as plt
from collections import deque

data_dir = Path(os.getenv("ESG_DATA_DIR"))
m = json.load(open(f"{data_dir}/manifest.json"))
#node_inputs = [c for c, r in m["column_roles"]["esg_nodes"].items() if r == "input"]



def load_gene_esg(gene_id: str, data_dir: Path | str | None = None) -> nx.DiGraph:
    """Charge l'Exon Splicing Graph (ESG) d'un gène sous forme de nx.DiGraph."""
    if data_dir is None:
        env_dir = os.getenv("ESG_DATA_DIR")
        if not env_dir:
            raise ValueError("La variable ESG_DATA_DIR n'est pas définie dans .env")
        data_dir = Path(env_dir)
    else:
        data_dir = Path(data_dir)


    gene_filter = [("gene_id", "==", gene_id)]
    genes_df = pd.read_parquet(data_dir / "genes.parquet", filters=gene_filter)
    nodes_df = pd.read_parquet(data_dir / "esg_nodes.parquet", filters=gene_filter)
    edges_df = pd.read_parquet(data_dir / "esg_edges.parquet", filters=gene_filter)
    pfs_df = pd.read_parquet(data_dir / "proteoforms.parquet", filters=gene_filter)

    if genes_df.empty:
        raise ValueError(f"Gène introuvable dans genes.parquet : {gene_id}")

    G = nx.DiGraph()
    G.add_nodes_from((r.node_id, r._asdict()) for r in nodes_df.itertuples(index = False))
    G.add_edges_from((r.src, r.dst, r._asdict()) for r in edges_df.itertuples(index = False))

    path = pfs_df.path.iloc[0]
    assert all(G.has_edge(u, v) for u, v in zip(path, path[1:]))

    return G



G = load_gene_esg("ENSG00000000419")

# 1. Labels courts (partie après '/')
labels = {node: str(node).split("/")[-1] for node in G.nodes()}

# 2. Disposition en colonnes selon la profondeur depuis "start" (si présent)
start_node = next((n for n in G.nodes() if str(n).endswith("/start")), None)

if start_node is not None:
    layers = {}
    visited = {start_node}
    q = deque([(start_node, 0)])
    while q:
        curr, d = q.popleft()
        layers.setdefault(d, []).append(curr)
        for nxt in G.successors(curr):
            if nxt not in visited:
                visited.add(nxt)
                q.append((nxt, d + 1))

    # Ajouter les éventuels nœuds non atteints depuis start
    remaining = [n for n in G.nodes() if n not in visited]
    if remaining:
        layers[max(layers.keys(), default=-1) + 1] = remaining

    pos = {}
    for x, nodes_in_layer in layers.items():
        count = len(nodes_in_layer)
        for idx, node in enumerate(nodes_in_layer):
            y = (idx - (count - 1) / 2) * 1.6
            pos[node] = (x * 3.0, y)
else:
    pos = nx.spring_layout(G, k=1.8, seed=42)

# 3. Dessin aéré + labels décalés sous chaque nœud
label_pos = {node: (x, y - 0.35) for node, (x, y) in pos.items()}

plt.figure(figsize=(18, 10))
nx.draw_networkx_nodes(G, pos, node_color="#7cc4fa", node_size=550, edgecolors="#1d4ed8", linewidths=1)
nx.draw_networkx_edges(
    G,
    pos,
    edge_color="#64748b",
    arrows=True,
    arrowstyle="-|>",
    arrowsize=12,
    alpha=0.75,
    connectionstyle="arc3,rad=0.08",
)
nx.draw_networkx_labels(G, label_pos, labels=labels, font_size=8, font_weight="bold")

plt.title("ESG - ENSG00000000419 (labels courts et layout par couches)", fontsize=13)
plt.axis("off")
plt.tight_layout()
plt.savefig("esg_graph_clean.png", dpi=250)
plt.show()