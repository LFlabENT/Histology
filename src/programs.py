"""Fixed programs defined before expression prediction, within-platform intersected genes are reported."""

PROGRAMS = {
    "Epithelium": "EPCAM KRT5 KRT14 KRT17 KRT19 KRT6A KRT6B KRT8 KRT18 TP63 COL17A1 SERPINB3",
    "CD8_effector": "CD8A CD8B GZMA GZMB PRF1 GNLY NKG7 CCL5",
    "Exhaustion": "PDCD1 LAG3 TIGIT HAVCR2 CTLA4 TOX CXCL13 ENTPD1",
    "myCAF": "ACTA2 TAGLN MYL9 COL1A1 COL1A2 COL3A1 COL5A2 FAP PDGFRB POSTN",
    "iCAF": "CXCL12 CXCL2 CXCL1 CXCL6 IL6 CFD PDGFRA C7 DCN LUM",
    "EMT": "VIM FN1 SNAI2 ZEB1 TGFBI COL1A1 COL5A2 SPARC MMP2 MMP9 INHBA",
    "Hypoxia": "CA9 SLC2A1 LDHA VEGFA PGK1 ENO1 PDK1 BNIP3 NDRG1 ALDOA",
    "IFN": "IFIT1 IFIT2 IFIT3 CXCL9 CXCL10 ISG15 STAT1 IRF1 IDO1 GBP1",
    "Proliferation": "MKI67 PCNA TOP2A CDK1 UBE2C CCNB1 CCNB2 MCM2 TYMS BIRC5",
    "Housekeeping": "ACTB GAPDH RPLP0 RPS18 HPRT1 TBP PPIA RPL13A B2M RPS27A",
    "T_cell": "CD2 CD3D CD3E CD3G TRAC CD247 CD7 CD8A CD8B",
    "Macrophage": "CD68 CD163 C1QA C1QB CSF1R LST1 FCGR3A AIF1 TYROBP",
    "Endothelium": "PECAM1 VWF KDR ENG EMCN RAMP2 ESAM PLVAP",
}
PROGRAMS = {k: v.split() for k, v in PROGRAMS.items()}
CATEGORIES = {
    "Immune": ["CD8_effector", "Exhaustion", "T_cell", "IFN", "Macrophage"],
    "Stromal": ["myCAF", "iCAF", "EMT", "Endothelium"],
    "Proliferation": ["Proliferation"],
    "Housekeeping": ["Housekeeping"],
    "Epithelial": ["Epithelium"],
    "Hypoxia": ["Hypoxia"],
}
GROUPS = {g: c for c, sets in CATEGORIES.items() for k in sets for g in PROGRAMS[k]}


def labels(genes):
    return {n: [g for g in gs if g in genes] for n, gs in PROGRAMS.items()}
