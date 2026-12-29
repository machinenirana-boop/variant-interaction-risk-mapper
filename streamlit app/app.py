import streamlit as st
import requests
import pandas as pd
import numpy as np
import networkx as nx
import plotly.graph_objects as go
from itertools import combinations
import json
import os
import re
import time

import digenic_model as dm

# ==============================================================================
# 1. PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="Variant Interaction Risk Mapper",
    page_icon="🧬",
    layout="wide"
)

# ==============================================================================
# 2. COMPLETE BLOSUM62 MATRIX & REFERENCE DICTIONARIES
# ==============================================================================
AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
BLOSUM62_MATRIX = [
    [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0],
    [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3],
    [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3],
    [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3],
    [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1],
    [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2],
    [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2],
    [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3],
    [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3],
    [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3],
    [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1],
    [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2],
    [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1],
    [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1],
    [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2],
    [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2],
    [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0],
    [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3],
    [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1],
    [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4],
]

def get_blosum62(ref_aa: str, alt_aa: str) -> int:
    ref_aa, alt_aa = ref_aa.upper(), alt_aa.upper()
    if ref_aa in AA_ORDER and alt_aa in AA_ORDER:
        i, j = AA_ORDER.index(ref_aa), AA_ORDER.index(alt_aa)
        return BLOSUM62_MATRIX[i][j]
    return -1

THREE_TO_ONE = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E",
                "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F",
                "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V"}
ONE_TO_THREE = {v: k for k, v in THREE_TO_ONE.items()}
HGVS_P_RE = re.compile(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})")

CURATED_ROLE_OVERRIDES = {
    "PROC": "suppresses",
    "F2": "promotes",
    "SERPINC1": "suppresses",
    "PROS1": "suppresses",
    "F10": "unclear",
    "F5": "promotes",
    "F11": "promotes",
    "FGG": "promotes",
    "FGA": "promotes",
    "VWF": "promotes",
    "PROCR": "suppresses",
    "CFTR": "suppresses",
    "APP": "promotes",
    "PSEN1": "promotes",
    "PSEN2": "promotes",
    "APOE": "promotes",
    "INS": "suppresses",
    "INSR": "suppresses"
}

# ==============================================================================
# 3. STEP 1 & 2: PREDEFINED DISORDER LIST AND CURATED GENE PANELS
# ==============================================================================
@st.cache_data(show_spinner=False)
def load_disorders():
    """Disorders with enough data to analyse: at least two curated disease genes (Orphanet and
    OMIM, through the Human Phenotype Ontology annotations), at least one published digenic
    combination between two of those genes (OLIDA), and ClinVar variants of uncertain
    significance in at least two of the genes."""
    with open(os.path.join(dm.HERE, "disorders.json"), encoding="utf-8") as fh:
        data = json.load(fh)
    return data["meta"], {d["label"]: d for d in data["disorders"]}


def build_gene_panel(disorder: dict, top_n: int = 15):
    rows = []
    for g in disorder["genes"][:top_n]:
        rec = dm.get_gene(g["gene"])
        rows.append({
            "gene": g["gene"],
            "uniprot_id": rec["acc"] if rec else None,
            "protein_length": int(rec["len"]) if rec else None,
            "clingen_validity": g["clingen"] or "not curated",
            "clinvar_vus_count": g["clinvar_vus"],
            "in_known_digenic_pair": g["in_known_pair"],
        })
    return pd.DataFrame(rows)

# ==============================================================================
# 4. STAGE 2 & 4: UNIPROT FUNCTIONAL SITES & GO AUTO-ROLE SUGGESTION
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_uniprot_metadata(gene_symbol: str):
    url = f"https://rest.uniprot.org/uniprotkb/search?query=gene_exact:{gene_symbol}+AND+organism_id:9606+AND+reviewed:true&format=json"
    sites = []
    auto_role = "unclear"

    try:
        resp = requests.get(url, timeout=12)
        if resp.status_code != 200:
            return sites, auto_role
        results = resp.json().get("results", [])
        if not results:
            return sites, auto_role

        entry = results[0]
        critical_types = {"Active site", "Binding site", "Site", "Disulfide bond", "Metal binding"}
        for feat in entry.get("features", []):
            if feat.get("type") in critical_types:
                start_val = feat.get("location", {}).get("start", {}).get("value")
                if start_val is not None:
                    sites.append(int(start_val))

        go_terms = []
        for xref in entry.get("uniProtKBCrossReferences", []):
            if xref.get("database") == "GO":
                for prop in xref.get("properties", []):
                    if prop.get("key") == "GoTerm" and str(prop.get("value", "")).startswith("P:"):
                        go_terms.append(prop["value"].lower())

        go_blob = " ".join(go_terms)
        has_pos = "positive regulation" in go_blob
        has_neg = "negative regulation" in go_blob
        if has_neg and not has_pos:
            auto_role = "suppresses"
        elif has_pos and not has_neg:
            auto_role = "promotes"
        else:
            auto_role = "unclear"
    except Exception:
        pass

    return sorted(list(set(sites))), auto_role

# ==============================================================================
# 5. STAGE 3 & 4: CLINVAR VUS RETRIEVAL, GNOMAD FILTERING & STRUCTURAL SCORING
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_and_score_variants(gene_list, max_af: float = 0.01):
    url = "https://myvariant.info/v1/query"
    records = []
    role_auto_cache = {}

    for gene in gene_list:
        sites, auto_role = fetch_uniprot_metadata(gene)
        role_auto_cache[gene] = auto_role

        query = f'clinvar.gene.symbol:{gene} AND clinvar.rcv.clinical_significance:"Uncertain significance"'
        params = {
            "q": query,
            "fields": "clinvar.variant_id,clinvar.hgvs.protein,gnomad_exome.af.af,gnomad_genome.af.af,dbnsfp.aa",
            "size": 30
        }
        try:
            resp = requests.get(url, params=params, timeout=12)
            if resp.status_code != 200:
                continue
            hits = resp.json().get("hits", [])

            gene_rec = dm.get_gene(gene)
            for hit in hits:
                af = None
                if isinstance(hit.get("gnomad_exome"), dict):
                    af = (hit["gnomad_exome"].get("af") or {}).get("af")
                if af is None and isinstance(hit.get("gnomad_genome"), dict):
                    af = (hit["gnomad_genome"].get("af") or {}).get("af")

                if isinstance(af, list):
                    af = af[0] if af else None

                if af is not None:
                    try:
                        af_val = float(af)
                        if af_val > max_af:
                            continue
                    except (ValueError, TypeError):
                        af_val = None
                else:
                    af_val = None

                dbnsfp = hit.get("dbnsfp", {})
                if isinstance(dbnsfp, list):
                    dbnsfp = dbnsfp[0] if dbnsfp else {}
                aa_block = dbnsfp.get("aa", {}) if isinstance(dbnsfp, dict) else {}
                aa_entries = aa_block if isinstance(aa_block, list) else [aa_block]
                aa_entries = [x for x in aa_entries if isinstance(x, dict)]
                if not aa_entries:
                    continue

                clinvar = hit.get("clinvar", {})
                if isinstance(clinvar, list):
                    clinvar = clinvar[0] if clinvar else {}
                if not isinstance(clinvar, dict):
                    clinvar = {}
                hgvs_block = clinvar.get("hgvs", {})
                hgvs_list = hgvs_block.get("protein") if isinstance(hgvs_block, dict) else None
                if hgvs_list is None:
                    hgvs_list = []
                elif not isinstance(hgvs_list, list):
                    hgvs_list = [hgvs_list]
                # Protein changes ClinVar reports for this variant, e.g. p.Arg394Gln -> (R, 394, Q)
                clinvar_changes = []
                for h_ in hgvs_list:
                    m_ = HGVS_P_RE.search(str(h_))
                    if m_ and m_.group(1) in THREE_TO_ONE and m_.group(3) in THREE_TO_ONE:
                        clinvar_changes.append((THREE_TO_ONE[m_.group(1)], int(m_.group(2)), THREE_TO_ONE[m_.group(3)]))

                # dbNSFP can list several amino-acid changes and one position per transcript.
                # Choose, in order: the change and position ClinVar reports that also match the
                # UniProt canonical sequence; any listed position that matches UniProt; otherwise
                # the first listed position (then position-based annotations stay missing).
                candidates = []
                for entry in aa_entries:
                    ref, alt, pos = entry.get("ref"), entry.get("alt"), entry.get("pos")
                    if isinstance(ref, list): ref = ref[0] if ref else None
                    if isinstance(alt, list): alt = alt[0] if alt else None
                    ref_s, alt_s = str(ref or "").upper(), str(alt or "").upper()
                    if not (len(ref_s) == 1 and len(alt_s) == 1 and ref_s in AA_ORDER
                            and alt_s in AA_ORDER and ref_s != alt_s):
                        continue
                    pos_list = pos if isinstance(pos, list) else [pos]
                    plist = []
                    for p_ in pos_list:
                        try:
                            if p_ is not None and int(p_) > 0 and int(p_) not in plist:
                                plist.append(int(p_))
                        except (ValueError, TypeError):
                            pass
                    if plist:
                        candidates.append((ref_s, alt_s, plist))

                chosen = None
                if gene_rec is not None:
                    for ref_s, alt_s, plist in candidates:
                        for c_ref, c_pos, c_alt in clinvar_changes:
                            if (c_ref, c_alt) == (ref_s, alt_s) and c_pos in plist and dm.matches_uniprot(gene_rec, ref_s, c_pos):
                                chosen = (ref_s, alt_s, c_pos, True)
                                break
                        if chosen:
                            break
                    if not chosen:
                        for ref_s, alt_s, plist in candidates:
                            hit_pos = [p_ for p_ in plist if dm.matches_uniprot(gene_rec, ref_s, p_)]
                            if hit_pos:
                                chosen = (ref_s, alt_s, hit_pos[0], True)
                                break
                if not chosen and candidates:
                    chosen = (candidates[0][0], candidates[0][1], candidates[0][2][0], False)

                if chosen:
                    ref_str, alt_str, pos_int, uniprot_match = chosen

                    b_score = get_blosum62(ref_str, alt_str)
                    s_blosum = max(0.0, 4.0 - b_score) / 8.0

                    if sites:
                        nearest_site = min(sites, key=lambda s: abs(pos_int - s))
                        min_dist = abs(pos_int - nearest_site)
                    else:
                        nearest_site = None
                        min_dist = 15

                    s_prox = 1.0 / (1.0 + (min_dist / 10.0))
                    s_struct = round(0.318 * s_blosum * s_prox, 4)

                    cv_id = clinvar.get("variant_id", hit.get("_id"))
                    hgvs_p = f"{gene}:p.{ONE_TO_THREE[ref_str]}{pos_int}{ONE_TO_THREE[alt_str]}"

                    # Features for the trained model (missing annotations stay missing)
                    vf = dm.variant_features(gene_rec, ref_str, pos_int, alt_str,
                                             biallelic=False, position_ok=uniprot_match)

                    records.append({
                        "gene": gene,
                        "variant_id": str(cv_id),
                        "hgvs_p": str(hgvs_p),
                        "protein_pos": pos_int,
                        "ref_aa": ref_str,
                        "alt_aa": alt_str,
                        "nearest_func_site": nearest_site,
                        "site_distance": min_dist,
                        "gnomad_af": round(af_val, 7) if af_val is not None else None,
                        "structural_score": s_struct,
                        "alphamissense": None if np.isnan(vf["am"]) else round(vf["am"], 3),
                        "grantham": vf["grantham"],
                        "in_domain": None if np.isnan(vf["indom"]) else bool(vf["indom"]),
                        "uniprot_match": uniprot_match,
                    })
            time.sleep(0.05)
        except Exception:
            continue

    if not records:
        return pd.DataFrame(), role_auto_cache

    df = pd.DataFrame(records).drop_duplicates(subset=["variant_id"])
    df = df.sort_values(by="structural_score", ascending=False).reset_index(drop=True)
    return df, role_auto_cache

# ==============================================================================
# 6. STAGE 5: STRING NETWORK CENTRALITY
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def compute_string_centrality(gene_list):
    url = "https://string-db.org/api/json/network"
    params = {"identifiers": "%0d".join(gene_list), "species": 9606, "required_score": 400}
    G = nx.Graph()
    G.add_nodes_from(gene_list)

    try:
        resp = requests.get(url, params=params, timeout=15)
        if resp.status_code == 200:
            edges = resp.json()
            if isinstance(edges, list):
                for edge in edges:
                    g1, g2 = edge.get("preferredName_A"), edge.get("preferredName_B")
                    if g1 in gene_list and g2 in gene_list:
                        G.add_edge(g1, g2, weight=float(edge.get("score", 0.4)))
    except Exception:
        pass

    if G.number_of_edges() > 0:
        cent = nx.degree_centrality(G)
        max_c = max(cent.values()) or 1.0
        norm_cent = {k: round(v / max_c, 4) for k, v in cent.items()}
    else:
        norm_cent = {g: 1.0 for g in gene_list}

    return norm_cent, G

# ==============================================================================
# 7. STAGE 6: PAIRWISE INTERACTION SCORING & MECHANISTIC EXPLANATIONS
# ==============================================================================
def score_pairwise_combinations(variants_df, role_map, centrality_map, pair_fraction: float = 0.50, known_pairs=None):
    if variants_df.empty:
        return pd.DataFrame()

    top_pool = []
    for gene, grp in variants_df.groupby("gene"):
        k = max(1, int(np.ceil(len(grp) * pair_fraction)))
        top_pool.append(grp.head(k))
    pool_df = pd.concat(top_pool, ignore_index=True)

    # All cross-gene pairs of the pooled variants
    genes = pool_df["gene"].to_numpy()
    ia, ib = np.triu_indices(len(pool_df), k=1)
    keep = genes[ia] != genes[ib]
    ia, ib = ia[keep], ib[keep]
    if len(ia) == 0:
        return pd.DataFrame()

    # ---- Rule-based score (unchanged): structure x network centrality x role synergy
    roles = np.array([role_map.get(g, "unclear") for g in genes], dtype=object)
    cents = np.array([centrality_map.get(g, 1.0) for g in genes], dtype=float)
    struct = pool_df["structural_score"].to_numpy(dtype=float)
    r1, r2 = roles[ia], roles[ib]
    complementary = ((r1 == "suppresses") & (r2 == "promotes")) | ((r1 == "promotes") & (r2 == "suppresses"))
    synergy = np.where(complementary, 1.5, 1.0)
    base_risk = (struct[ia] * cents[ia] + struct[ib] * cents[ib]) * 1.52
    combined = np.round(base_risk * synergy, 4)

    # ---- Trained model score
    model = dm.load_model()
    vmat = np.array([
        dm.vf_vector(dm.variant_features(
            dm.get_gene(row.gene), row.ref_aa, int(row.protein_pos), row.alt_aa,
            biallelic=False, position_ok=bool(row.uniprot_match)))
        for row in pool_df.itertuples()
    ], dtype=float)
    unique_genes = sorted(set(genes))
    gene_index = {g: i for i, g in enumerate(unique_genes)}
    n_genes = len(unique_genes)
    pf_table = np.full((n_genes, n_genes, 11), np.nan)
    shared_hpo = {}
    for g1, g2 in combinations(unique_genes, 2):
        pf, names = dm.pair_features(dm.get_gene(g1), dm.get_gene(g2))
        vec = dm.pf_vector(pf)
        pf_table[gene_index[g1], gene_index[g2]] = vec
        pf_table[gene_index[g2], gene_index[g1]] = vec
        shared_hpo[(g1, g2)] = shared_hpo[(g2, g1)] = len(names)
    gi = np.array([gene_index[g] for g in genes])
    X = model.matrix(vmat[ia], vmat[ib], pf_table[gi[ia], gi[ib]])
    ml_score, contrib = model.predict(X, contributions=True)
    pct = model.population_percentile(ml_score)
    tiers = model.meta["tiers"]
    tier = np.where(pct >= tiers["high"], "higher", np.where(pct >= tiers["mid"], "medium", "lower"))

    known = {frozenset(p[:2]) for p in (known_pairs or [])}
    pos = pool_df["protein_pos"].to_numpy()
    dist = pool_df["site_distance"].to_numpy()
    hgvs = pool_df["hgvs_p"].to_numpy()
    mech = [
        (f"Complementary role synergy (1.5x): {genes[i]} ({r1[n]}, pos {pos[i]}, "
         f"dist {dist[i]} aa from functional site) + {genes[j]} ({r2[n]}, pos {pos[j]}).")
        if synergy[n] > 1.0 else
        (f"Additive network load (1.0x): {genes[i]} ({r1[n]}, centrality {cents[i]}) + "
         f"{genes[j]} ({r2[n]}, centrality {cents[j]}).")
        for n, (i, j) in enumerate(zip(ia, ib))
    ]
    pairs_df = pd.DataFrame({
        "gene_a": genes[ia],
        "variant_a": hgvs[ia],
        "role_a": r1,
        "gene_b": genes[ib],
        "variant_b": hgvs[ib],
        "role_b": r2,
        "ml_score": np.round(ml_score, 4),
        "ml_priority": tier,
        "ml_main_evidence": dm.evidence_texts(contrib),
        "shared_phenotypes": [shared_hpo.get((genes[i], genes[j]), 0) for i, j in zip(ia, ib)],
        "known_digenic_pair": [frozenset((genes[i], genes[j])) in known for i, j in zip(ia, ib)],
        "synergy_multiplier": synergy,
        "combined_score": combined,
        "mechanistic_explanation": mech,
    })
    return (pairs_df
            .sort_values(by=["ml_score", "combined_score"], ascending=False)
            .reset_index(drop=True))

# ==============================================================================
# 8. INTERACTIVE GENE INTERACTION NETWORK GRAPH
# ==============================================================================
def build_interactive_network(G, centrality_map, variants_df, pairs_df):
    pos = nx.spring_layout(G, seed=42, k=0.8)
    max_struct = variants_df.groupby("gene")["structural_score"].max().to_dict() if not variants_df.empty else {}

    top_gene_pairs = set()
    if not pairs_df.empty:
        for _, row in pairs_df.head(10).iterrows():
            top_gene_pairs.add(tuple(sorted([row["gene_a"], row["gene_b"]])))

    edge_x, edge_y, hi_x, hi_y = [], [], [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        if tuple(sorted([u, v])) in top_gene_pairs:
            hi_x.extend([x0, x1, None])
            hi_y.extend([y0, y1, None])
        else:
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=edge_x, y=edge_y, mode="lines",
        line=dict(width=1.2, color="#777777"), hoverinfo="none", name="STRING PPI Link"
    ))
    fig.add_trace(go.Scatter(
        x=hi_x, y=hi_y, mode="lines",
        line=dict(width=3.5, color="#FF4B4B"), hoverinfo="none", name="Top Predicted Interacting Pair"
    ))

    node_x, node_y, sizes, colors, hovers = [], [], [], [], []
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        cent = centrality_map.get(node, 0.2)
        s_risk = max_struct.get(node, 0.0)
        sizes.append(22 + cent * 32)
        colors.append(s_risk)
        hovers.append(
            f"<b>Gene: {node}</b><br>"
            f"Network Centrality: {cent:.2f}<br>"
            f"Max Structural Risk: {s_risk:.4f}"
        )

    fig.add_trace(go.Scatter(
        x=node_x, y=node_y, mode="markers+text", text=list(G.nodes()),
        textposition="top center", hovertext=hovers, hoverinfo="text",
        marker=dict(
            size=sizes, color=colors, colorscale="YlOrRd", showscale=True,
            colorbar=dict(title="Structural Risk"), line=dict(width=1.5, color="#FFFFFF")
        ),
        name="Gene Node"
    ))

    fig.update_layout(
        height=520, showlegend=True, hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0.0),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        margin=dict(l=10, r=10, t=30, b=10)
    )
    return fig

# ==============================================================================
# 9. PAGE: FIVE-STEP WORKFLOW
# ==============================================================================
BADGE_COLORS = {1: ("#0f3d24", "#4ade80"), 2: ("#0f2a4a", "#60a5fa"), 3: ("#0f2a4a", "#60a5fa"),
                4: ("#2e1a4d", "#c084fc"), 5: ("#0f3d24", "#4ade80")}


def step_header(number: int, tag: str, title: str, text: str = ""):
    bg, fg = BADGE_COLORS[number]
    if number > 1:
        st.markdown("<div style='text-align:center;font-size:1.3rem;opacity:.7'>&darr;</div>", unsafe_allow_html=True)
    st.markdown(
        f"<span style='background:{bg};color:{fg};padding:3px 10px;border-radius:8px;"
        f"font-size:.8rem;font-weight:600'>Step {number} — {tag}</span>", unsafe_allow_html=True)
    st.markdown(f"#### {title}")
    if text:
        st.markdown(text)


disorder_meta, DISORDERS = load_disorders()

st.title("🧬 Variant Interaction Risk Mapper")
st.markdown(
    "Choose a genetic disorder. The tool finds its known disease genes, retrieves reported variants of "
    "uncertain significance, and ranks which variant **PAIRS** in two different genes are the strongest "
    "candidates for a digenic interaction, using a machine-learning model trained on known digenic "
    "disease combinations."
)
st.caption(
    "Research prioritisation only. A score marks a pair as a candidate for further investigation. "
    "It is not a clinical probability, a diagnosis or proof that the pair causes disease."
)

# ---- Step 1: user input
step_header(1, "User input", "Enter a genetic disorder")
disease_input = st.selectbox(
    "Genetic disorder", options=list(DISORDERS), index=None, placeholder="Search disease name...",
    label_visibility="collapsed",
)
st.caption(
    f"Predefined list of {len(DISORDERS)} disorders with enough data to analyse: at least two curated disease "
    "genes, at least one published digenic combination between two of those genes (OLIDA), and ClinVar "
    "variants of uncertain significance in at least two of the genes."
)
with st.expander("Advanced settings"):
    num_genes = st.slider("Number of genes to include", min_value=5, max_value=25, value=15)
    max_af = st.number_input("Max allele frequency (rarity filter)", min_value=0.0001, max_value=0.0500, value=0.0100, step=0.0010, format="%.4f")
    pair_fraction = st.slider("Fraction of top variants used for pairing", min_value=0.10, max_value=1.00, value=0.50, step=0.05)

if st.button("Run analysis", type="primary", disabled=disease_input is None):
    st.session_state["pipeline_started"] = True

if st.session_state.get("pipeline_started") and disease_input:
    disorder = DISORDERS[disease_input]
    file_stub = re.sub(r"[^A-Za-z0-9]+", "_", disorder["name"]).strip("_")

    # ---- Step 2: disease-gene retrieval
    step_header(2, "Disease-gene retrieval", "Find genes associated with the disorder")
    gene_panel_df = build_gene_panel(disorder, num_genes)
    st.success(
        f"**{disorder['name']}** (`{disorder['id']}`): {len(disorder['genes'])} curated genes, "
        f"{len(gene_panel_df)} included"
    )
    st.caption(
        "Genes come from Orphanet and OMIM gene-disease annotations (Human Phenotype Ontology release "
        f"{disorder_meta['hpo_release']}). `clingen_validity` is the strongest ClinGen gene-disease classification "
        "for the gene in any disease. `clinvar_vus_count` is the number of ClinVar variants of uncertain "
        f"significance in the gene ({disorder_meta['clinvar_date']}). Genes that take part in a known digenic "
        "pair are listed first, then genes with more ClinVar variants. DisGeNET is not used because it needs a licence."
    )
    st.dataframe(gene_panel_df, use_container_width=True)

    # ---- Step 3: variant retrieval
    step_header(3, "Variant retrieval", "Find reported variants in those genes")
    with st.spinner("Fetching ClinVar variants, gnomAD frequencies, UniProt sites and the STRING network..."):
        variants_df, auto_roles = fetch_and_score_variants(gene_panel_df["gene"].tolist(), max_af)
        centrality_map, ppi_graph = compute_string_centrality(gene_panel_df["gene"].tolist())

    if variants_df.empty:
        st.warning("No rare missense variants of uncertain significance met the allele frequency threshold, or the "
                   "variant service could not be reached. Try again, or raise the max allele frequency in Advanced settings.")
    else:
        st.caption(
            f"{len(variants_df)} rare missense variants of uncertain significance from ClinVar (through MyVariant.info), "
            "filtered by gnomAD allele frequency and placed on the UniProt canonical sequence. "
            "`structural_score` is the rule-based single-variant score; `alphamissense` is the AlphaMissense "
            "sensitivity of the residue."
        )
        variants_view = variants_df.drop(columns=["grantham", "in_domain"])
        st.dataframe(variants_view, use_container_width=True)
        st.download_button(
            label="Download Single-Variant Scores (CSV)",
            data=variants_view.to_csv(index=False).encode("utf-8"),
            file_name=f"{file_stub}_single_variants.csv",
            mime="text/csv"
        )

        # ---- Step 4: ML analysis
        step_header(4, "ML analysis", "Evaluate candidate variant combinations",
                    "Every pair of variants in two different genes is scored by the trained model, using "
                    "substitution severity, AlphaMissense, protein domains and sites, and how closely the two "
                    "genes are linked by phenotype, pathway, function and protein interaction.")
        with st.expander("Gene roles used by the rule-based score (editable)"):
            st.caption("Auto-suggestions come from Gene Ontology (GO) terms; edit `final_role` (`promotes`, `suppresses`, or `unclear`) to update the rule-based synergy score.")
            role_rows = []
            for g in gene_panel_df["gene"]:
                auto_r = auto_roles.get(g, "unclear")
                final_r = CURATED_ROLE_OVERRIDES.get(g, auto_r)
                role_rows.append({"gene": g, "auto_suggested_role": auto_r, "final_role": final_r})
            edited_roles_df = st.data_editor(
                pd.DataFrame(role_rows),
                column_config={
                    "final_role": st.column_config.SelectboxColumn(
                        "final_role", options=["promotes", "suppresses", "unclear"], required=True)
                },
                disabled=["gene", "auto_suggested_role"],
                use_container_width=True
            )
        role_map = dict(zip(edited_roles_df["gene"], edited_roles_df["final_role"]))

        with st.spinner("Scoring variant pairs with the trained model..."):
            pairs_df = score_pairwise_combinations(variants_df, role_map, centrality_map, pair_fraction,
                                                   known_pairs=disorder["known_pairs"])
        if pairs_df.empty:
            st.info("Not enough cross-gene variants to form pairs. Increase the number of genes or the pairing fraction in Advanced settings.")
        else:
            gene_pairs_df = (
                pairs_df.assign(gene_pair=pairs_df["gene_a"] + " + " + pairs_df["gene_b"])
                .groupby("gene_pair", sort=False)
                .agg(best_ml_score=("ml_score", "max"), median_ml_score=("ml_score", "median"),
                     variant_pairs=("ml_score", "size"), shared_phenotypes=("shared_phenotypes", "first"),
                     known_digenic_pair=("known_digenic_pair", "first"))
                .reset_index()
                .sort_values("best_ml_score", ascending=False).reset_index(drop=True)
            )
            gene_pairs_df["median_ml_score"] = gene_pairs_df["median_ml_score"].round(4)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Variant pairs scored", f"{len(pairs_df):,}")
            c2.metric("Gene pairs", f"{len(gene_pairs_df):,}")
            c3.metric("Highest model score", f"{pairs_df['ml_score'].max():.3f}")
            c4.metric("Known digenic gene pairs in panel", int(gene_pairs_df["known_digenic_pair"].sum()))

            # ---- Step 5: results
            step_header(5, "Results", "Present prioritised combinations")
            st.markdown("**Candidate variant pairs** (top 50)")
            st.caption(
                "Ranked by `ml_score`, the trained model's score (0 to 1). `ml_priority` compares it with "
                "variant pairs from healthy people: higher = above 99% of them, medium = above 90%. "
                "`known_digenic_pair` marks gene pairs with a published digenic combination in OLIDA; these were "
                "used to train the model, so a high score for them is expected. Zygosity is "
                "not known for ClinVar variants, so each variant is scored as heterozygous."
            )
            pairs_view = pairs_df.drop(columns=["ml_main_evidence", "synergy_multiplier", "combined_score",
                                                "mechanistic_explanation"])
            st.dataframe(pairs_view.head(50), use_container_width=True)
            st.download_button(
                label="Download Ranked Variant Pairs (CSV)",
                data=pairs_view.to_csv(index=False).encode("utf-8"),
                file_name=f"{file_stub}_digenic_pairs.csv",
                mime="text/csv"
            )

            st.markdown("**Gene pairs**")
            st.caption("One row per gene pair, with the best and median model score over its variant pairs.")
            st.dataframe(gene_pairs_df, use_container_width=True)

            st.markdown("**Gene interaction network**")
            st.caption("Node size = STRING network centrality | Node color = max structural score | Red edges = top predicted interacting gene pairs (by trained-model score)")
            net_fig = build_interactive_network(ppi_graph, centrality_map, variants_df, pairs_df)
            st.plotly_chart(net_fig, use_container_width=True)

    _meta = dm.load_model().meta
    with st.expander("About the trained model and data sets"):
        st.markdown(_meta["training_text"])
        st.markdown("**Performance**")
        for _m in _meta["metrics"]:
            st.markdown(f"- **{_m['value']}**: {_m['label']}")
        st.markdown("**Limitations**")
        for _l in [x for x in _meta["limits"] if "page rejects" not in x] + [
            "A variant whose amino acid does not match the UniProt canonical sequence (`uniprot_match` is "
            "false) keeps its position-based annotations missing; they are not filled with made-up values.",
            "The model was trained on known digenic combinations against variants from healthy people. "
            "ClinVar variants of uncertain significance in disease genes are a different population, so "
            "scores here are best used to rank pairs within one run.",
            "Genes that are already linked to similar diseases score higher, because phenotype similarity "
            "is one of the strongest features. Within one disorder most gene pairs therefore score high.",
            "Disorders are on the list because two of their genes form a published digenic combination. "
            "That combination may have been reported for a related condition, not for this exact disorder.",
        ]:
            st.markdown(f"- {_l}")
        st.markdown("**Data sets**")
        st.markdown(
            "- Disorders and genes: Orphanet and OMIM (through Human Phenotype Ontology annotations), ClinGen "
            "gene-disease validity, ClinVar gene summary.\n"
            "- Live variant retrieval: ClinVar and gnomAD through MyVariant.info, UniProt, STRING.\n"
            "- Model training: OLIDA known digenic combinations and 1000 Genomes pairs.\n"
            "- Model features: AlphaMissense, UniProt domains, sites, families and curated interactions, Gene "
            "Ontology, Reactome, Pfam, Human Phenotype Ontology."
        )
        st.caption(_meta["credits"] + " ClinGen data are CC0.")
elif not st.session_state.get("pipeline_started"):
    st.info("Choose a disorder and click **Run analysis** to begin.")
