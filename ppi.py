"""PPI data, objective-specific scores, and biological evaluation for FBA."""

import gzip
import math
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch


ROOT = Path(__file__).resolve().parent
SPECIES = {"AT": "AThaliana", "CE": "CElegans", "DM": "DMelanogaster",
           "MM": "MMusculus", "RN": "RNorvegicus", "SP": "SPombe",
           "SC": "SCerevisiae", "HS": "HSapiens"}
NOISE_BASE = "0Krogan_2007_high"
NOISE_DIR = ROOT / "networks/networks/synthetic_nets_known_node_mapping"
FIXED_MU = {"EC": 0., "ICS": .30, "S3": .05}
SEQUENCE_TOP_K = 10
CAP_QUANTILE = .99


def input_paths(pair, noise_level=None):
    if noise_level is not None:
        return (NOISE_DIR / f"{NOISE_BASE}.gw",
                NOISE_DIR / "low_confidence" / f"{NOISE_BASE}+{noise_level}e.gw", None)
    src, tgt = (SPECIES[abbr] for abbr in pair.split("-"))
    return (ROOT / "datas/ppi_net" / f"{src}.gw", ROOT / "datas/ppi_net" / f"{tgt}.gw",
            ROOT / "datas/Sequence_scores" / f"{src}-{tgt}.logval")


def read_network(path, reverse=False):
    graph = nx.read_leda(path)
    nodes = list(graph)
    if reverse:
        nodes.reverse()
    return graph, nodes, nx.to_numpy_array(graph, nodelist=nodes, dtype=np.float32)


def read_sequence_scores(path, source_nodes, target_nodes):
    source = {str(node): i for i, node in enumerate(source_nodes)}
    target = {str(node): j for j, node in enumerate(target_nodes)}
    scores = np.zeros((len(source), len(target)), dtype=np.float32)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) < 3:
                continue
            i, j = source.get(fields[0]), target.get(fields[1])
            score = float(fields[2])
            if i is not None and j is not None and score > scores[i, j]:
                scores[i, j] = score
    return scores


def normalize_sequence(scores, device="cuda"):
    """Clip positive entries at the linear 99th percentile, retain row top-10, scale globally."""
    matrix = torch.tensor(scores, dtype=torch.float32, device=device)
    positive = matrix[matrix > 0]
    if positive.numel():
        ordered = positive.sort().values
        rank = (ordered.numel() - 1) * CAP_QUANTILE
        index = math.floor(rank)
        lo = ordered[index].double()
        hi = ordered[min(index + 1, ordered.numel() - 1)].double()
        fraction = rank - index
        cap = hi - (hi - lo) * (1. - fraction) if fraction >= .5 else lo + (hi - lo) * fraction
        matrix.clamp_(max=cap.float())
        del ordered
    del positive
    if matrix.shape[1] > SEQUENCE_TOP_K:
        values, columns = matrix.topk(SEQUENCE_TOP_K, dim=1, sorted=False)
        matrix.zero_().scatter_(1, columns, values)
    if matrix.numel():
        maximum = matrix.max()
        matrix.div_(torch.where(maximum > 1e-12, maximum, torch.ones_like(maximum)))
    return matrix


def source_matrix(adjacency, objective):
    mu = FIXED_MU[objective]
    if objective == "EC":
        return adjacency
    weighted = (1. + mu) * adjacency if objective == "S3" else adjacency
    transformed = weighted - mu
    np.fill_diagonal(transformed, np.diag(weighted))
    return transformed


def _upper_edges(csr):
    rows, cols = csr.nonzero()
    upper = rows < cols
    return list(zip(rows[upper].tolist(), cols[upper].tolist()))


def _simple(csr):
    return (not np.any(csr.diagonal()) and (csr != csr.T).nnz == 0
            and np.all(csr.data == 1) and csr.nnz <= 2**24)


@dataclass
class Problem:
    A1: np.ndarray
    A2: np.ndarray
    K: np.ndarray
    source_csr: sp.csr_matrix = field(init=False, repr=False)
    target_csr: sp.csr_matrix = field(init=False, repr=False)
    edges: list = field(init=False, repr=False)
    target_edges: list = field(init=False, repr=False)
    source_edge_sum: float = field(init=False)
    simple: bool = field(init=False)

    def __post_init__(self):
        n, m = self.K.shape
        if not 0 < n <= m or self.A1.shape != (n, n) or self.A2.shape != (m, m):
            raise ValueError("Expected square adjacencies and a nonempty n_source × n_target K, n_source <= n_target")
        self.source_csr, self.target_csr = sp.csr_matrix(self.A1), sp.csr_matrix(self.A2)
        self.edges = _upper_edges(self.source_csr)
        self.target_edges = _upper_edges(self.target_csr)
        self.source_edge_sum = self.source_csr.sum() / 2.
        self.simple = _simple(self.source_csr) and _simple(self.target_csr)


def _mapped_graph(problem, labels):
    rows = np.flatnonzero(labels >= 0)
    cols = labels[rows]
    permutation = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=problem.K.shape)
    aligned = permutation @ problem.target_csr @ permutation.T
    common = problem.source_csr.multiply(aligned).tocsr()
    induced = problem.target_csr[cols, :][:, cols].sum() / 2. if cols.size else 0.
    return common, induced


def surrogate_score(problem, labels, objective, sequence_weight, mu):
    rows = np.flatnonzero(labels >= 0)
    cols = labels[rows]
    if problem.simple:
        common, induced = _mapped_graph(problem, labels)
        conserved = problem.A1.dtype.type(common.sum()) * .5
    else:
        # Preserve the original dense reduction and diagonal convention on general graphs.
        target = problem.A2[np.ix_(cols, cols)]
        conserved = .5 * np.sum(problem.A1[np.ix_(rows, rows)] * target)
        induced = .5 * (np.sum(target) - np.trace(target))
    topology = conserved
    if objective == "ICS":
        topology = conserved - mu * induced
    elif objective == "S3":
        topology = (1. + mu) * conserved - mu * induced
    return topology + sequence_weight * np.sum(problem.K[rows, cols])


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else 0.


def acceptance_score(problem, labels, objective, sequence_weight):
    if objective == "EC":
        return surrogate_score(problem, labels, objective, sequence_weight, 0.)
    common, induced = _mapped_graph(problem, labels)
    conserved = int(common.sum() / 2.)
    denominator = induced if objective == "ICS" else problem.source_edge_sum + induced - conserved
    return _ratio(conserved, denominator)


def metrics(problem, labels, truth=None):
    common, induced = _mapped_graph(problem, labels)
    conserved = int(common.sum() / 2.)
    e1, e2 = problem.source_edge_sum, problem.target_csr.sum() / 2.
    lccs = 0.
    if common.nnz and e1 and e2:
        _, components = sp.csgraph.connected_components(common, directed=False)
        nodes = np.flatnonzero(components == np.argmax(np.bincount(components)))
        mapped = labels[nodes]
        mapped = mapped[mapped >= 0]
        source_fraction = (problem.source_csr[nodes, :][:, nodes].sum() / 2.) / e1
        target_fraction = (problem.target_csr[mapped, :][:, mapped].sum() / 2.) / e2
        lccs = math.sqrt(len(nodes) / len(labels) * min(source_fraction, target_fraction))
    scores = {"EC": _ratio(conserved, e1), "ICS": _ratio(conserved, induced),
              "S3": _ratio(conserved, e1 + induced - conserved), "LCCS": lccs}
    if truth is not None:
        scores["NC"] = np.count_nonzero((truth >= 0) & (truth == labels)) / len(labels)
    return scores


BIO_TAX_IDS = {
    'RNorvegicus': 10116, 'SPombe': 4896, 'CElegans': 6239,
    'MMusculus': 10090, 'AThaliana': 3702, 'DMelanogaster': 7227,
    'SCerevisiae': 559292, 'HSapiens': 9606,
}
BIO_CATEGORIES = ('BP', 'MF', 'CC')
BIO_NAMESPACES = {
    'biological_process': 'BP', 'molecular_function': 'MF',
    'cellular_component': 'CC',
}
BIO_EVIDENCE = {'EXP', 'IDA', 'IMP', 'IGI', 'IEP', 'HTP',
                'HDA', 'HMP', 'HGI', 'HEP'}
BIO_ROOTS = {'GO:0008150', 'GO:0003674', 'GO:0005575'}


def load_bio_ontology(path):
    """Read active OBO terms; only is_a and part_of form ancestor edges."""
    terms = {}
    term = None
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line.startswith('['):
                if term is not None and 'id' in term:
                    terms[term['id']] = term
                term = ({'parents': set(), 'alt_ids': set(), 'obsolete': False}
                        if line == '[Term]' else None)
                continue
            if term is None or ': ' not in line:
                continue
            key, value = line.split(': ', 1)
            if key in ('id', 'namespace'):
                term[key] = value.split()[0]
            elif key == 'alt_id':
                term['alt_ids'].add(value.split()[0])
            elif key == 'is_obsolete':
                term['obsolete'] = value.split()[0] == 'true'
            elif key == 'is_a':
                term['parents'].add(value.split()[0])
            elif key == 'relationship':
                relation, parent, *_ = value.split()
                if relation == 'part_of':
                    term['parents'].add(parent)
    if term is not None and 'id' in term:
        terms[term['id']] = term

    active = {go: t for go, t in terms.items()
              if not t['obsolete'] and t.get('namespace') in BIO_NAMESPACES}
    canonical = {alias: go for go, t in active.items()
                 for alias in (go, *t['alt_ids'])}
    categories = {go: BIO_NAMESPACES[t['namespace']] for go, t in active.items()}
    parents = {go: {canonical[p] for p in t['parents']
                    if p in canonical and categories[canonical[p]] == categories[go]}
               for go, t in active.items()}
    ancestors = {}

    def visit(go):
        if go not in ancestors:
            reached = {go}
            for parent in parents[go]:
                reached.update(visit(parent))
            ancestors[go] = frozenset(reached)
        return ancestors[go]

    for go in active:
        visit(go)
    return canonical, categories, ancestors


def load_bio_annotations(path, needed, canonical, categories):
    """Stream gene2go, retaining direct terms only for (tax_id, GeneID) keys."""
    annotations = {c: {} for c in BIO_CATEGORIES}
    wanted = {str(tax): {str(gene) for gene in genes}
              for tax, genes in needed.items()}
    opener = gzip.open if Path(path).suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as handle:
        for line in handle:
            if line.startswith('#'):
                continue
            # Reject other species/nodes before splitting the remaining columns.
            tax, gene, rest = line.rstrip('\n').split('\t', 2)
            if tax not in wanted or gene not in wanted[tax]:
                continue
            go, evidence, qualifier, *_ = rest.split('\t')
            if evidence not in BIO_EVIDENCE or 'NOT' in qualifier.split('|'):
                continue
            go = canonical.get(go)
            if go is None or go in BIO_ROOTS:
                continue
            key = (int(tax), gene)
            annotations[categories[go]].setdefault(key, set()).add(go)
    return annotations


def build_bio_ic(annotations, ancestors):
    """One background gene contributes at most once to each ancestor count."""
    ic = {}
    for category in BIO_CATEGORIES:
        counts = Counter()
        background_size = 0
        for direct in annotations[category].values():
            if direct:
                background_size += 1
                propagated = set()
                for go in direct:
                    propagated.update(ancestors[go])
                counts.update(propagated)
        ic[category] = {go: -math.log(count / background_size)
                        for go, count in counts.items()}
    return ic


def bio_resnik_bma(direct1, direct2, ancestors, ic):
    if not direct1 or not direct2:
        return 0.0
    best1 = {go: 0.0 for go in direct1}
    best2 = {go: 0.0 for go in direct2}
    for a in direct1:
        for b in direct2:
            score = max((ic[t] for t in ancestors[a] & ancestors[b]), default=0.0)
            best1[a] = max(best1[a], score)
            best2[b] = max(best2[b], score)
    return 0.5 * (sum(best1.values()) / len(direct1)
                  + sum(best2.values()) / len(direct2))


@lru_cache(maxsize=1)
def _go_background():
    # All eight original PPI networks define the IC population, even for a single pair.
    needed = {tax: set(nx.read_leda(ROOT / "datas/ppi_net" / f"{name}.gw"))
              for name, tax in BIO_TAX_IDS.items()}
    canonical, categories, ancestors = load_bio_ontology(ROOT / "datas/go-basic.obo")
    annotations = load_bio_annotations(ROOT / "datas/gene2go.gz", needed, canonical, categories)
    return annotations, ancestors, build_bio_ic(annotations, ancestors)


def go_metrics(pair, graphs, nodes, labels):
    annotations, ancestors, ic = _go_background()
    source, target = graphs
    source_nodes, target_nodes = nodes
    source_tax, target_tax = (BIO_TAX_IDS[SPECIES[abbr]] for abbr in pair.split("-"))
    mapping = {node: target_nodes[j] for node, j in zip(source_nodes, labels) if j >= 0}
    common_edges = [(u, v) for u, v in source.edges() if u in mapping and v in mapping
                    and target.has_edge(mapping[u], mapping[v])]
    values = {}
    for category, terms in annotations.items():
        src = {u: terms.get((source_tax, str(u)), set()) for u in source_nodes}
        tgt = {v: terms.get((target_tax, str(v)), set()) for v in target_nodes}
        scores = {u: bio_resnik_bma(src[u], tgt[v], ancestors, ic[category]) for u, v in mapping.items()}
        annotated_nodes = min(sum(map(bool, src.values())), sum(map(bool, tgt.values())))
        annotated_edges = min(sum(bool(src[u]) and bool(src[v]) for u, v in source.edges()),
                              sum(bool(tgt[u]) and bool(tgt[v]) for u, v in target.edges()))
        values[f"AFS_{category}"] = sum(scores.values()) / annotated_nodes if annotated_nodes else math.nan
        values[f"FC_{category}"] = sum(bool(src[u] & tgt[v]) for u, v in mapping.items()) / len(src)
        bes_sum = sum((scores[u] + scores[v]) / 2. for u, v in common_edges)
        values[f"BES_{category}"] = bes_sum / annotated_edges if annotated_edges else math.nan
    return values
