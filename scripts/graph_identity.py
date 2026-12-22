"""Compare the attributed graphs used by ACANET in the six fixed test sets."""
import csv
import gzip
import operator
from collections import Counter, defaultdict
from pathlib import Path
import json

import networkx as nx
from rdkit import Chem, rdBase

BASE = Path(__file__).resolve().parents[1]
ELEMENTS = 'B C N O F Si P S Cl As Se Br Te I At'.split()
HYBRID = 'SP SP2 SP3 SP3D SP3D2'.split()


def one_hot(value, choices, fallback=False):
    return tuple(int(value == item) for item in choices) + (
        (int(value not in choices),) if fallback else ())


def features(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('A retained input cannot be parsed')
    g = nx.Graph()
    for a in mol.GetAtoms():
        v = (one_hot(a.GetSymbol(), ELEMENTS, True)
             + one_hot(min(a.GetDegree(), 5), range(6))
             + (a.GetFormalCharge(), a.GetNumRadicalElectrons())
             + one_hot(str(a.GetHybridization()), HYBRID, True)
             + (int(a.GetIsAromatic()),)
             + one_hot(a.GetTotalNumHs(), range(5))
             + (int(a.HasProp('_ChiralityPossible')),)
             + one_hot(a.GetProp('_CIPCode') if a.HasProp('_CIPCode') else '', ['R', 'S']))
        assert len(v) == 39
        g.add_node(a.GetIdx(), x=v)
    for b in mol.GetBonds():
        v = (one_hot(str(b.GetBondType()), ['SINGLE', 'DOUBLE', 'TRIPLE', 'AROMATIC'])
             + (int(b.GetIsConjugated()), int(b.IsInRing()))
             + one_hot(str(b.GetStereo()), ['STEREONONE', 'STEREOANY', 'STEREOZ', 'STEREOE']))
        assert len(v) == 10
        g.add_edge(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), e=v)
    return g


def classify(rows, validate=None):
    seen = []
    for k, s in sorted(rows):
        g = features(s)
        if validate:
            validate(s, g)
        counts = (Counter(nx.get_node_attributes(g, 'x').values()),
                  Counter(nx.get_edge_attributes(g, 'e').values()))
        for representative, h, other in seen:
            if counts == other and nx.is_isomorphic(
                    g, h, node_match=operator.eq, edge_match=operator.eq):
                break
        else:
            seen.append((k, g, counts))
            representative = k
        yield k, representative


def main(validate=None):
    if rdBase.rdkitVersion != '2026.03.5':
        raise RuntimeError('Use RDKit 2026.03.5 for this check')
    runs = json.loads((BASE/'data/runs.json').read_text())
    inputs = sorted({(r['dataset'], r['inference_input_path']) for r in runs
                     if r['family'] == 'equal_budget' and r['method'] in ['repeat', 'resonance']})
    assert len(inputs) == len(set(t for t, _ in inputs)) == 6
    out = BASE/'recomputed/additional'
    out.mkdir(exist_ok=True, parents=True)
    with (out/'graph_classes.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'row_index', 'form_index', 'representative'])
        for t, path in inputs:
            by_row = defaultdict(list)
            with gzip.open(BASE/path, 'rt') as src:
                for row in csv.DictReader(src):
                    by_row[int(row['row_index'])].append((int(row['form_index']), row['SMILES']))
            for i, rows in sorted(by_row.items()):
                for k, first in classify(rows, validate):
                    w.writerow([t, i, k, first])
            print(t, len(by_row), sum(map(len, by_row.values())), flush=True)


if __name__ == '__main__':
    main()
