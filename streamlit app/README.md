# Variant Interaction Risk Mapper
https://variant-interaction-risk-mapper-tjmat6pvmpfgzbdyyyxqhw.streamlit.app/

An interactive Streamlit web application that identifies and ranks candidate digenic (two-gene) combinations of Variants of Uncertain Significance (VUS) for a disease, using a trained machine-learning model alongside a rule-based score.

Research prioritisation only. A score marks a pair as a candidate for further investigation. It is not a clinical probability, a diagnosis or proof of causation.

## How It Works
1. **User input:** choose a disorder from a searchable list of 62 disorders that have enough data to analyse: at least two curated disease genes, at least one published digenic combination between two of those genes (OLIDA), and ClinVar variants of uncertain significance in at least two of the genes.
2. **Disease-gene retrieval:** the disorder's genes come from Orphanet and OMIM gene-disease annotations (through the Human Phenotype Ontology), shown with ClinGen gene-disease validity and ClinVar variant counts. DisGeNET is not used because it needs a licence.
3. **Variant retrieval:** rare ClinVar missense variants of uncertain significance, filtered against gnomAD allele frequencies (through MyVariant.info) and placed on the UniProt canonical sequence.
4. **ML analysis:** every pair of variants in two different genes is scored by a gradient-boosted tree classifier (250 shallow trees, 33 features) trained on 170 known digenic combinations from OLIDA against 3,701 variant pairs from healthy 1000 Genomes individuals and 600 wrong-partner pairs. A rule-based score (BLOSUM62, functional-site proximity, STRING centrality, role synergy) is shown beside it.
5. **Results:** ranked variant pairs with model scores and the evidence behind them, a gene-pair summary, and the gene interaction network.

## Data Sets
| Used for | Data sets |
|---|---|
| Disorders and genes (bundled) | Orphanet and OMIM through HPO annotations, ClinGen gene-disease validity, ClinVar gene summary |
| Live lookups | ClinVar, gnomAD, UniProt, STRING |
| Model training | OLIDA (known digenic combinations), 1000 Genomes (neutral pairs) |
| Model features (bundled in `data/`) | AlphaMissense, UniProt domains, sites, families and curated interactions, Gene Ontology, Reactome, Pfam, Human Phenotype Ontology |

## Model Performance
| Measure | Value |
|---|---|
| ROC-AUC, gene-grouped cross-validation | 0.95 ± 0.02 |
| Precision-recall AUC, cross-validation | 0.74 ± 0.07 (random ranking: 0.044) |
| ROC-AUC, held-out test set | 0.99 (95% interval 0.98 to 1.00) |
| Precision-recall AUC, held-out test set | 0.88 (95% interval 0.76 to 0.98) |

The test set holds only 20 known combinations, so these figures have wide uncertainty.

## Limitations
- Only missense variants in two different genes are scored.
- Genes already linked to similar diseases score higher, because phenotype similarity is one of the strongest features. Within one disease panel most pairs therefore score high; use the score to rank pairs within a run.
- ClinVar zygosity is unknown, so each variant is scored as heterozygous.
- A disorder is listed because two of its genes form a published digenic combination; that combination may have been reported for a related condition. Those known pairs were used to train the model, so a high score for them is expected.
- Missing annotations are kept as missing. They are never replaced by made-up values.

## Files
- `app.py`: the Streamlit app
- `digenic_model.py`: the trained model and feature calculations (needs only numpy)
- `data/`: the model (`model.json`) and bundled gene annotation

## Run Locally
Run these commands in your terminal:
    pip install -r requirements.txt
    streamlit run app.py

OLIDA is licensed CC BY-NC 4.0, so this tool is for non-commercial academic use.
