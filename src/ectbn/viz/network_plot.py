"""
Directed graph of the component network (NetworkX + Matplotlib).

Black on white, so the figure stays readable when printed in black and white.
Edges are labelled with theta values.
"""
import matplotlib.pyplot as plt

try:
    import networkx as nx
except ImportError as err:
    raise ImportError("networkx is required for plot_network. Install with: pip install networkx") from err

from pathlib import Path

from ectbn.model.network import Network


def plot_network(
    network: Network,
    save_path: Path | None = None,
    figsize: tuple = (10, 7),
) -> None:
    """
    Draw the dependency graph.

    Nodes are labelled with component IDs; each edge is labelled with its
    coupling for the child's 0 -> 1 transition, read at the parent's first
    trigger state (exact for couplings given as 2-D matrices; one
    representative slice of a general 5-D tensor).

    Parameters
    ----------
    network : ectbn.Network
        The network to draw.
    save_path : pathlib.Path, optional
        Save the figure here and close it; otherwise show it.
    figsize : tuple, optional
        Figure size in inches.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    G = nx.DiGraph()
    for cid in network.components:
        G.add_node(cid)
    for (src, tgt), theta in network.edges.items():
        # theta is always stored 5D (src_prev, src_curr, tgt_at_last_parent_event,
        # k, l) - see Network.add_dependency. A representative scalar for the
        # edge label is the [0,1] target transition evaluated at the source's
        # first trigger state; for the common 2D-broadcast case this is exact
        # (uniform across the other three axes), for a genuinely non-uniform
        # 5D tensor it is one representative slice.
        src_comp = network.components[src]
        j_trigger = next(iter(src_comp.trigger_states))
        theta_01 = float(theta[0, j_trigger, 0, 0, 1])
        G.add_edge(src, tgt, weight=theta_01,
                   label=f'θ={theta_01:+.2f}')

    fig, ax = plt.subplots(figsize=figsize)
    pos = nx.spring_layout(G, seed=42)

    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=1500,
                           node_color='white', edgecolors='black', linewidths=1.5)
    nx.draw_networkx_labels(G, pos, ax=ax,
                            font_color='black', font_weight='bold', font_size=11)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='black',
                           arrows=True, arrowsize=25, arrowstyle='-|>', node_size=1500,
                           connectionstyle='arc3,rad=0.1', width=2)
    edge_labels = nx.get_edge_attributes(G, 'label')
    nx.draw_networkx_edge_labels(G, pos, edge_labels, ax=ax, font_size=9)

    ax.set_title('Dependency graph\n'
                 'Node labels: component ID | Edge labels: θ for the 0 → 1 transition',
                 fontsize=12)
    ax.axis('off')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
