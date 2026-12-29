"""Trained digenic pair model and its bundled annotation data.

The model is a gradient-boosted tree classifier (250 shallow trees, 33 features) trained on
known digenic combinations from OLIDA against variant pairs from healthy 1000 Genomes
individuals. The trees are stored in data/model.json and evaluated here with numpy, so no
machine-learning library is needed at run time.

Annotation bundled in data/: UniProt (sequence, functional sites, domains, transmembrane
segments, families, curated interaction partners), AlphaMissense (mean pathogenicity per
residue), Gene Ontology, Reactome, Pfam and the Human Phenotype Ontology.

A missing annotation is kept as missing (NaN). It is never replaced by a made-up value.
"""
import json
import math
import os
from functools import lru_cache

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
NAN = float("nan")

AA = "ARNDCQEGHILKMFPSTWYV"
B62 = [
    [4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0],
    [-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3],
    [-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3],
    [-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3],
    [0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],
    [-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2],
    [-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2],
    [0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3],
    [-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3],
    [-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3],
    [-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1],
    [-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2],
    [-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1],
    [-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1],
    [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2],
    [1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2],
    [0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0],
    [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3],
    [-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1],
    [0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4],
]
# Kyte-Doolittle hydropathy
KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4,
      "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8,
      "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}
# Grantham (1974): composition, polarity, volume
GR = {"S": (1.42, 9.2, 32), "R": (0.65, 10.5, 124), "L": (0, 4.9, 111), "P": (0.39, 8.0, 32.5),
      "T": (0.71, 8.6, 61), "A": (0, 8.1, 31), "V": (0, 5.9, 84), "G": (0.74, 9.0, 3),
      "I": (0, 5.2, 111), "F": (0, 5.2, 132), "Y": (0.20, 6.2, 136), "C": (2.75, 5.5, 55),
      "H": (0.58, 10.4, 96), "Q": (0.89, 10.5, 85), "N": (1.33, 11.6, 56), "K": (0.33, 11.3, 119),
      "D": (1.38, 13.0, 54), "E": (0.92, 12.3, 83), "M": (0, 5.7, 105), "W": (0.13, 5.4, 170)}
CH = {"K": 1, "R": 1, "D": -1, "E": -1}
AMCH = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
VFEATS = ["blosum", "grantham", "dhyd", "dvol", "dcharge", "relpos", "am", "dsite", "indom",
          "intm", "biallelic"]

FEATURE_LABELS = {
    "blosum": "BLOSUM62 substitution score", "grantham": "Grantham distance",
    "dhyd": "hydropathy change", "dvol": "side-chain volume change", "dcharge": "charge change",
    "relpos": "position in the protein", "am": "AlphaMissense residue sensitivity",
    "dsite": "distance to a functional site", "indom": "inside an annotated domain",
    "intm": "inside a transmembrane segment", "biallelic": "both gene copies affected",
    "go_bp_j": "shared GO biological processes", "go_mf_j": "shared GO molecular functions",
    "go_cc_j": "shared GO cellular components", "react_j": "shared Reactome pathways",
    "react_n": "number of shared Reactome pathways", "pfam_shared": "shared Pfam domain family",
    "same_family": "same protein family", "direct_ppi": "curated direct protein interaction",
    "partners_j": "shared interaction partners", "hpo_sim": "phenotype similarity (HPO)",
    "hpo_n": "number of shared phenotypes (HPO)",
}


def _load(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=1)
def _index():
    idx = _load("genes.json")
    look = {s: i for i, s in enumerate(idx["symbols"])}
    return idx, look


@lru_cache(maxsize=64)
def _shard(n):
    return _load("s%d.json" % n)


@lru_cache(maxsize=1)
def _hpo():
    return _load("hpo.json")


def get_gene(symbol):
    """Annotation record for a gene symbol (or a known synonym), or None."""
    idx, look = _index()
    sym = str(symbol).strip()
    i = look.get(sym)
    if i is None:
        i = look.get(sym.upper())
    if i is None:
        i = idx["syn"].get(sym, idx["syn"].get(sym.upper()))
    if i is None:
        return None
    return _shard(idx["shard"][i]).get(idx["symbols"][i])


def blosum(a, b):
    return B62[AA.index(a)][AA.index(b)]


def grantham(a, b):
    x, y = GR[a], GR[b]
    return int(math.floor(50.723 * math.sqrt(1.833 * (x[0] - y[0]) ** 2 + 0.1018 * (x[1] - y[1]) ** 2
                                             + 0.000399 * (x[2] - y[2]) ** 2) + 0.5))


def matches_uniprot(g, ref, pos):
    """True when the UniProt canonical sequence has `ref` at `pos`."""
    return 1 <= pos <= int(g["len"]) and g["seq"][pos - 1] == ref


def variant_features(g, ref, pos, alt, biallelic=False, position_ok=True):
    """The 11 single-variant features. `g` may be None (gene not in the bundle).

    Position-dependent annotations are used only when the residue matches the UniProt
    canonical sequence (`position_ok`); otherwise they stay missing.
    """
    out = {
        "blosum": blosum(ref, alt), "grantham": grantham(ref, alt),
        "dhyd": round(KD[alt] - KD[ref], 2), "dvol": GR[alt][2] - GR[ref][2],
        "dcharge": abs(CH.get(alt, 0) - CH.get(ref, 0)),
        "relpos": NAN, "am": NAN, "dsite": NAN, "indom": NAN, "intm": NAN,
        "biallelic": 1 if biallelic else 0,
    }
    if g is None or not position_ok:
        return out
    out["relpos"] = pos / int(g["len"])
    am = g.get("am") or ""
    if am and pos <= len(am):
        i = AMCH.find(am[pos - 1])
        out["am"] = i / 61 if i >= 0 else NAN
    sites = g.get("sites") or []
    if sites:
        out["dsite"] = min(200, min(abs(pos - s) for s in sites))
    out["indom"] = 1 if any(a <= pos <= b for a, b in (g.get("doms") or [])) else 0
    out["intm"] = 1 if any(a <= pos <= b for a, b in (g.get("tms") or [])) else 0
    return out


def _jac(a, b):
    if not a or not b:
        return NAN
    sa, sb = set(a), set(b)
    inter = len(sa & sb)
    return inter / (len(sa) + len(sb) - inter)


_ANC = {}


def _anc(t, parents):
    if t in _ANC:
        return _ANC[t]
    s = {t}
    for p in parents.get(str(t), []):
        s |= _anc(p, parents)
    _ANC[t] = s
    return s


def hpo_features(g1, g2):
    """Phenotype similarity of two genes. A disease annotated to BOTH genes is ignored, so a
    known shared disease cannot feed the score directly."""
    hpo = _hpo()
    d1, d2 = g1.get("hp") or [], g2.get("hp") or []
    ids1, ids2 = {x[0] for x in d1}, {x[0] for x in d2}
    t1 = {t for dz, ts in d1 if dz not in ids2 for t in ts}
    t2 = {t for dz, ts in d2 if dz not in ids1 for t in ts}
    if not t1 or not t2:
        return NAN, NAN, []
    par = hpo["parents"]
    p1 = set().union(*[_anc(t, par) for t in t1]) - {118}
    p2 = set().union(*[_anc(t, par) for t in t2]) - {118}
    inter = len(p1 & p2)
    shared = sorted(t1 & t2)
    names = [hpo["names"].get(str(t), "HP:%07d" % t) for t in shared]
    return inter / (len(p1) + len(p2) - inter), len(shared), names


def pair_features(g1, g2):
    """The 11 gene-pair features plus the names of shared phenotypes."""
    keys = ["go_bp_j", "go_mf_j", "go_cc_j", "react_j", "react_n", "pfam_shared", "same_family",
            "direct_ppi", "partners_j", "hpo_sim", "hpo_n"]
    if g1 is None or g2 is None:
        return {k: NAN for k in keys}, []
    sim, n, names = hpo_features(g1, g2)
    re1, re2 = set(g1.get("re") or []), set(g2.get("re") or [])
    pf1, pf2 = set(g1.get("pf") or []), set(g2.get("pf") or [])
    pa1, pa2 = g1.get("pa") or [], g2.get("pa") or []
    return {
        "go_bp_j": _jac(g1.get("gp"), g2.get("gp")), "go_mf_j": _jac(g1.get("gf"), g2.get("gf")),
        "go_cc_j": _jac(g1.get("gc"), g2.get("gc")), "react_j": _jac(g1.get("re"), g2.get("re")),
        "react_n": len(re1 & re2), "pfam_shared": 1 if pf1 & pf2 else 0,
        "same_family": 1 if g1.get("fam") and g1.get("fam") == g2.get("fam") else 0,
        "direct_ppi": 1 if (g2["acc"] in pa1 or g1["acc"] in pa2) else 0,
        "partners_j": _jac(pa1, pa2), "hpo_sim": sim, "hpo_n": n,
    }, names


class Model:
    def __init__(self):
        m = _load("model.json")
        self.features = m["features"]
        self.baseline = float(m["baseline"])
        self.meta = m["meta"]
        self.trees = []
        for t in m["trees"]:
            a = np.array(t, dtype=float)
            self.trees.append((a[:, 0].astype(int), a[:, 1], a[:, 2].astype(int),
                               a[:, 3].astype(int), a[:, 4].astype(bool), a[:, 5]))
        self.ref_neg = np.sort(np.array(self.meta["ref_neg"], dtype=float))
        self.vcols = {f: (self.features.index(f + "_max"), self.features.index(f + "_min"))
                      for f in VFEATS}

    def matrix(self, va, vb, pf):
        """Feature matrix for pairs. va, vb: (n, 11) arrays of single-variant features in VFEATS
        order; pf: (n, 11) array of pair features in model order (columns 22 onward)."""
        n = va.shape[0]
        X = np.full((n, len(self.features)), np.nan)
        both = np.stack([va, vb])
        allnan = np.isnan(both).all(axis=0)
        with np.errstate(all="ignore"):
            mx = np.where(allnan, np.nan, np.nanmax(np.where(allnan, 0, both), axis=0))
            mn = np.where(allnan, np.nan, np.nanmin(np.where(allnan, 0, both), axis=0))
        for j, f in enumerate(VFEATS):
            X[:, self.vcols[f][0]] = mx[:, j]
            X[:, self.vcols[f][1]] = mn[:, j]
        X[:, 22:] = pf
        return X

    def predict(self, X, contributions=False):
        """Model score in 0..1 for each row; optionally the additive contribution of every
        feature to the raw (log-odds) score, measured along the decision path of each tree."""
        if contributions and X.shape[0] > 20000:  # keep memory and time bounded
            parts = [self.predict(X[i:i + 20000], True) for i in range(0, X.shape[0], 20000)]
            return np.concatenate([p[0] for p in parts]), np.vstack([p[1] for p in parts])
        n = X.shape[0]
        raw = np.full(n, self.baseline)
        contrib = np.zeros(X.shape) if contributions else None
        rows = np.arange(n)
        for feat, thr, left, right, miss_left, val in self.trees:
            node = np.zeros(n, dtype=int)
            while True:
                f = feat[node]
                active = f >= 0
                if not active.any():
                    break
                x = X[rows, np.where(active, f, 0)]
                go_left = np.where(np.isnan(x), miss_left[node], x <= thr[node])
                nxt = np.where(active, np.where(go_left, left[node], right[node]), node)
                if contributions:
                    flat = rows[active] * X.shape[1] + f[active]
                    contrib += np.bincount(flat, weights=val[nxt[active]] - val[node[active]],
                                           minlength=contrib.size).reshape(contrib.shape)
                node = nxt
            raw += val[node]
        score = 1.0 / (1.0 + np.exp(-raw))
        return (score, contrib) if contributions else score

    def population_percentile(self, scores):
        """Share of presumed-neutral population pairs (cross-validated scores from training)
        that score at or below each value."""
        return np.searchsorted(self.ref_neg, scores, side="right") / len(self.ref_neg)


@lru_cache(maxsize=1)
def load_model():
    return Model()


def pf_vector(pf):
    m = load_model()
    return [pf[k] for k in m.features[22:]]


def vf_vector(vf):
    return [vf[k] for k in VFEATS]


def evidence_texts(contrib, top=3):
    """For each row, the names of the features that raised the score the most (the max and min
    columns of the same single-variant feature are added together)."""
    m = load_model()
    bases = []
    for name in m.features:
        b = name[:-4] if name.endswith(("_max", "_min")) else name
        if b not in bases:
            bases.append(b)
    A = np.zeros((len(m.features), len(bases)))
    for j, name in enumerate(m.features):
        A[j, bases.index(name[:-4] if name.endswith(("_max", "_min")) else name)] = 1.0
    agg = contrib @ A
    order = np.argsort(-agg, axis=1)[:, :top]
    labels = [FEATURE_LABELS.get(b, b) for b in bases]
    out = []
    for r in range(agg.shape[0]):
        names = [labels[k] for k in order[r] if agg[r, k] > 0]
        out.append("; ".join(names) if names else "no feature raised the score")
    return out
