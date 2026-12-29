"""Supplementary Tables S1-S9 built directly from the result tables, plus the Excel workbook."""

import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from paths import T, N, ROOT, SENSITIVITY as RV

OUT = ROOT / "results" / "frontiers"
OUT.mkdir(parents=True, exist_ok=True)
M = "\u2212"


def f(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    s = f"{x:,.{d}f}"
    return s.replace("-", M)


def ci(lo, hi, d=3):
    return f"({f(lo, d)}, {f(hi, d)})"


def n(x):
    return f"{int(x):,}"


LAB = dict(
    Epithelium=("Epithelium", "上皮"),
    CD8_effector=("CD8 effector", "CD8效应"),
    Exhaustion=("Exhaustion", "耗竭"),
    myCAF=("myCAF", "myCAF"),
    iCAF=("iCAF", "iCAF"),
    EMT=("Mesenchymal", "间充质"),
    Hypoxia=("Hypoxia", "缺氧"),
    IFN=("Interferon", "干扰素"),
    Proliferation=("Proliferation", "增殖"),
    Housekeeping=("Housekeeping", "管家基因"),
    T_cell=("T cell", "T细胞"),
    Macrophage=("Macrophage", "巨噬细胞"),
    Endothelium=("Endothelium", "内皮"),
)
TABLES = []


def add(no, te, tz, he, hz, rows_e, rows_z, ne, nz):
    assert all(len(r) == len(he) for r in rows_e) and all(
        len(r) == len(hz) for r in rows_z
    ), no
    TABLES.append(
        dict(
            no=no,
            title_en=te,
            title_zh=tz,
            header_en=he,
            header_zh=hz,
            rows_en=rows_e,
            rows_zh=rows_z,
            note_en=ne,
            note_zh=nz,
        )
    )


# ---- 1 cohorts
r1 = [
    ("GSE181300", "Visium", "2", "8", "12,004", "Spot", "Spatial reference"),
    ("GSE208253", "Visium", "10", "12", "25,846", "Spot", "Spatial reference"),
    (
        "Visium total",
        "Visium",
        "12",
        "20",
        "37,850",
        "Spot",
        "Map and interface agreement",
    ),
    (
        "GSE300147, HNSCC",
        "Xenium",
        "10",
        "17",
        "1,148,244",
        "Cell",
        "Cell-level reference",
    ),
    ("GSE300147, H&E available", "Xenium", "—", "14", "—", "—", "Registration"),
    (
        "GSE300147, registered",
        "Xenium",
        "9",
        "13",
        "13,018",
        "100-µm grid cell",
        "Joint training, agreement",
    ),
    (
        "TCGA-HNSC",
        "H&E",
        "450",
        "472",
        "8,411,953",
        "Sampled site",
        "Bulk RNA, survival",
    ),
    (
        "CPTAC-HNSCC",
        "H&E",
        "110",
        "111",
        "667,862",
        "Sampled site",
        "External survival",
    ),
    ("GSE103322", "scRNA-seq", "—", "—", "—", "Cell", "Deconvolution reference"),
]
z1 = {
    "Spot": "测点",
    "Cell": "细胞",
    "100-µm grid cell": "100 µm网格",
    "Sampled site": "取样中心点",
    "—": "—",
}
u1 = {
    "Spatial reference": "空间参照",
    "Map and interface agreement": "表达图与界面一致性",
    "Cell-level reference": "细胞级参照",
    "Registration": "配准",
    "Joint training, agreement": "联合训练与一致性",
    "Bulk RNA, survival": "整体RNA与生存",
    "External survival": "外部生存验证",
    "Deconvolution reference": "反卷积参照",
}
add(
    1,
    "Cohorts, donors and eligibility",
    "队列、供者与入选情况",
    [
        "Source",
        "Assay",
        "Donors or patients",
        "Sections or slides",
        "Locations",
        "Unit",
        "Use",
    ],
    ["来源", "平台", "供者或患者", "切片", "位置数", "单位", "用途"],
    [list(r) for r in r1],
    [
        [
            r[0]
            .replace("Visium total", "Visium合计")
            .replace("H&E available", "具H&E")
            .replace("registered", "配准合格"),
            r[1],
            r[2],
            r[3],
            r[4],
            z1[r[5]],
            u1[r[6]],
        ]
        for r in r1
    ],
    "Donors were grouped before any split; all sections of a donor were withheld together. Locations are analysable locations after quality filtering; the Xenium cell count precedes lineage typing. Clinical rows count sampled tissue sites before linkage to outcomes.",
    "所有划分前先按供者归组，同一供者的全部切片同时留出。位置数为质控后可分析位置；Xenium细胞数为谱系分型前的计数。临床队列行为关联结局之前的组织取样中心点数。",
)

# ---- 2 spatial correspondence
E = pd.read_csv(T / "expression_summary.csv")
R = pd.read_csv(N / "programme_reliability.csv").set_index("program")
ev = E.query("model=='context' and platform=='V' and test=='donor'").set_index("metric")
G = [
    ("HVG", "1,000 variable genes", "1,000个高变基因"),
    ("Immune", "Immune genes", "免疫基因"),
    ("Stromal", "Stromal genes", "基质基因"),
    ("Epithelial", "Epithelial genes", "上皮基因"),
    ("Proliferation", "Proliferation genes", "增殖基因"),
    ("Housekeeping", "Housekeeping genes", "管家基因"),
    ("Immune_stromal", "Nine-programme panel", "九程序组合"),
]
re_, rz = [], []
for k, a, b in G:
    v = ev.loc[k]
    c = [f(v.median_r), ci(v.lo, v.hi), "—", "—", str(int(v.positive_donors))]
    re_.append(["Visium · gene level", a] + c)
    rz.append(["Visium · 基因层面", b] + c)
for p in R.sort_values("r", ascending=False).index:
    v = ev.loc[p]
    c = [
        f(v.median_r),
        ci(v.lo, v.hi),
        f(R.loc[p, "ceiling_r"]),
        f"{100 * v.median_r / R.loc[p, 'ceiling_r']:.0f}%".replace("-", M),
        str(int(v.positive_donors)),
    ]
    re_.append(["Visium · programme", LAB[p][0]] + c)
    rz.append(["Visium · 程序", LAB[p][1]] + c)
xv = E.query("model=='joint' and platform=='X' and test=='donor'").set_index("metric")
for k, a, b in [
    ("Shared", "399 shared genes", "399个共享基因"),
    ("Epithelium", "Epithelium", "上皮"),
    ("myCAF", "myCAF", "myCAF"),
    ("CD8_effector", "CD8 effector", "CD8效应"),
]:
    v = xv.loc[k]
    c = [f(v.median_r), ci(v.lo, v.hi), "—", "—", str(int(v.positive_donors))]
    re_.append(["Xenium · joint model", a] + c)
    rz.append(["Xenium · 联合模型", b] + c)
add(
    2,
    "Spatial correspondence in held-out donors and the measurement ceiling",
    "留出供者中的空间对应与测量上限",
    [
        "Platform · level",
        "Target",
        "Median r",
        "95% CI",
        "Ceiling",
        "Share of ceiling",
        "Donors with r > 0",
    ],
    ["平台 · 层面", "目标", "r中位数", "95% CI", "上限", "占上限比例", "r > 0的供者数"],
    re_,
    rz,
    "Within-section Pearson correlation between predicted and measured values, averaged over a donor's sections; medians over 12 Visium or 9 Xenium donors with 2,000 donor bootstrap resamples. The ceiling is the square root of the Spearman–Brown-corrected split-half reliability of the measured programme (25 binomial count splits per section).",
    "预测值与实测值的切片内Pearson相关，先在供者内平均切片，再取12名Visium或9名Xenium供者的中位数，按供者自举2,000次。上限为实测程序经Spearman–Brown校正的分半信度的平方根（每张切片25次二项计数拆分）。",
)

# ---- 3 Xenium cell level
D = pd.read_csv(N / "xenium_cell_exclusion.csv")
S = pd.read_csv(N / "xenium_cell_sensitivity.csv")[["section", "cell_alt"]]
D = D.merge(S, on="section").sort_values(["donor", "section"])
r3 = [
    [
        s.section,
        s.donor,
        n(s.cells),
        n(s.cd8),
        f"{100 * s.nest:.1f}",
        f(s.cell_50, 2),
        f(s.cell_100, 2),
        f(s.cell_200, 2),
        f(s.cell_alt, 2),
        f(s.grid, 2),
        f(s.boundary_auc, 2),
        f(s.pred, 2) if np.isfinite(s.pred) else "—",
    ]
    for s in D.itertuples()
]
B = D.groupby("donor").mean(numeric_only=True)
rho = lambda a, b: spearmanr(a, b).statistic
summ = [
    "Spearman ρ with grid IEI, donors (specimens)",
    "",
    "",
    "",
    "",
    f"{f(rho(B.grid, B.cell_50), 2)} ({f(rho(D.grid, D.cell_50), 2)})",
    f"{f(rho(B.grid, B.cell_100), 2)} ({f(rho(D.grid, D.cell_100), 2)})",
    f"{f(rho(B.grid, B.cell_200), 2)} ({f(rho(D.grid, D.cell_200), 2)})",
    f"{f(rho(B.grid, B.cell_alt), 2)} ({f(rho(D.grid, D.cell_alt), 2)})",
    "—",
    "",
    "",
]
r3e = r3 + [summ]
r3z = r3 + [["与网格IEI的Spearman ρ，供者（样本）"] + summ[1:]]
add(
    3,
    "Cell-level exclusion in Xenium specimens",
    "Xenium样本的细胞级排斥",
    [
        "Specimen",
        "Donor",
        "Typed cells",
        "CD8 T cells",
        "Cells in nests (%)",
        "Exclusion, 50 µm",
        "Exclusion, 100 µm",
        "Exclusion, 200 µm",
        "Second rule, 100 µm",
        "Grid IEI",
        "Boundary AUC",
        "Predicted IEI",
    ],
    [
        "样本",
        "供者",
        "分型细胞",
        "CD8 T细胞",
        "位于上皮巢 (%)",
        "排斥，50 µm",
        "排斥，100 µm",
        "排斥，200 µm",
        "第二规则，100 µm",
        "网格IEI",
        "边界AUC",
        "预测IEI",
    ],
    r3e,
    r3z,
    "Cell-level exclusion is log2[(CD8 T-cell fraction among cells within the band outside epithelial nests + 0.001)/(fraction inside nests + 0.001)]. Grid IEI uses measured programme scores on the 100-µm grid, defined exactly as in Visium. Boundary AUC: separation of grid cells overlying nests by the smoothed grid epithelial score. Predicted IEI is from the jointly trained model in registered specimens of held-out donors. Donor ρ is over 10 donors.",
    "细胞级排斥 = log2[(上皮巢外侧带内CD8 T细胞比例 + 0.001)/(巢内比例 + 0.001)]。网格IEI用100 µm网格上的实测程序得分计算，定义与Visium完全相同。边界AUC为平滑后的网格上皮得分区分上皮巢网格的能力。预测IEI来自联合训练模型，仅限留出供者中配准合格的样本。供者ρ基于10名供者。",
)

# ---- 4 geometric measures, settings and model variants
GA = pd.read_csv(T / "geometry_agreement.csv")
g0 = GA.query(
    "platform=='Visium' and model=='context' and q==.5 and width==100"
).set_index("metric")
GM = [
    ("IEI", "IEI", "IEI"),
    ("sharpness", "Sharpness", "梯度陡峭度"),
    ("barrier", "CAF continuity", "CAF连续性"),
    ("dimension", "Box-counting dimension", "盒计数维数"),
    ("perimeter_area", "Perimeter per area", "周长面积比"),
]
r4e, r4z = [], []
for k, a, b in GM:
    v = g0.loc[k]
    c = [
        str(int(v.n)),
        f"{f(v.icc)} {ci(v.lower, v.upper)}",
        f(v.spearman),
        f(v.bias),
        f(v.mae),
    ]
    r4e.append(["Measure", a] + c)
    r4z.append(["几何量", b] + c)
ie = (
    pd.read_csv(T / "interface_error_summary.csv")
    .set_index("variant")
    .loc["null_dimension"]
)
c = ["12", f"{f(ie.icc)} {ci(ie.lo, ie.hi)}", f(ie.rho), "—", f(ie.mae)]
r4e.append(["Null", "Dimension, epithelium shuffled", *c])
r4z.append(["置换对照", "维数，上皮信号置换", *c])
ss = GA.query(
    "platform=='Visium' and model=='context' and metric=='IEI' and width in [100, 200]"
)
for v in ss.sort_values(["q", "width"]).itertuples():
    w = "≤100" if v.width == 100 else "200"
    c = [str(int(v.n)), f(v.icc), f(v.spearman), f(v.bias), f(v.mae)]
    r4e.append(["IEI setting", f"Cut {int(v.q * 100)}th percentile, band {w} µm", *c])
    r4z.append(["IEI设定", f"切点第{int(v.q * 100)}百分位，外带{w} µm", *c])
MV = [
    ("context", "Visium", "Main model", "主模型"),
    ("patch", "Visium", "Single patch", "单图块"),
    ("mse", "Visium", "Squared-error loss only", "仅均方误差损失"),
    ("raw", "Visium", "Unnormalized stain", "未作染色归一化"),
    ("joint", "Visium", "Joint training", "联合训练"),
    ("joint", "Xenium", "Joint training, Xenium donors", "联合训练，Xenium供者"),
]
for m, pl, a, b in MV:
    v = GA.query(
        "model==@m and platform==@pl and metric=='IEI' and q==.5 and width==100"
    ).iloc[0]
    c = [
        str(int(v.n)),
        f"{f(v.icc)} {ci(v.lower, v.upper)}",
        f(v.spearman),
        f(v.bias),
        f(v.mae),
    ]
    r4e.append(["IEI, model variant", a, *c])
    r4z.append(["IEI，模型变体", b, *c])
add(
    4,
    "Agreement of geometric measures, boundary settings and model variants",
    "几何量、边界设定与模型变体的一致性",
    [
        "Group",
        "Measure or setting",
        "Donors",
        "ICC (95% CI)",
        "Spearman ρ",
        "Bias",
        "MAE",
    ],
    [
        "组别",
        "指标或设定",
        "供者数",
        "ICC (95% CI)",
        "Spearman ρ",
        "偏差",
        "平均绝对误差",
    ],
    r4e,
    r4z,
    "Absolute-agreement ICC(A,1) between predicted and measured donor means; intervals from 1,000 donor resamples for the primary setting (50th percentile cut, 100-µm band). Bias is predicted minus measured. On the ~100-µm lattice the 50- and 100-µm bands select the same locations, so the nine prespecified combinations reduce to six distinct settings. Negative ICC values are retained.",
    "预测与实测供者均值之间的绝对一致型ICC(A,1)；主设定（第50百分位切点、100 µm外带）的区间来自1,000次供者自举。偏差为预测减实测。约100 µm格点上50与100 µm外带选中相同位置，因此预设的9种组合实际为6种不同设定。保留负ICC值。",
)

# ---- 5 programme contrasts
r5e, r5z = [], []
for p in R.sort_values("r", ascending=False).index:
    v = R.loc[p]
    lo, hi = (
        (g0.loc["IEI", "lower"], g0.loc["IEI", "upper"])
        if p == "CD8_effector"
        else (v.icc_lo, v.icc_hi)
    )
    c = [
        f(v.r),
        f"{f(v.icc)} {ci(lo, hi)}",
        f"{f(v.split_icc)} ({f(v.split_icc_full)})",
        f(v.sd_truth),
        f(v.sd_pred),
        f(v.icc_true_boundary),
        f(v.icc_true_signal),
    ]
    r5e.append([LAB[p][0], *c])
    r5z.append([LAB[p][1], *c])
add(
    5,
    "Outer-to-epithelial contrast agreement for 13 programmes",
    "13个程序的外带-上皮对比一致性",
    [
        "Programme",
        "Map r",
        "Predicted contrast ICC (95% CI)",
        "Split-half ICC (full depth)",
        "Donor s.d., measured",
        "Donor s.d., predicted",
        "ICC, measured boundary",
        "ICC, measured signal",
    ],
    [
        "程序",
        "表达图r",
        "预测对比ICC (95% CI)",
        "分半ICC（全深度）",
        "供者s.d.，实测",
        "供者s.d.，预测",
        "ICC，实测边界",
        "ICC，实测信号",
    ],
    r5e,
    r5z,
    "Each contrast is log2[(mean in the 100-µm outer band + 0.01)/(mean in the epithelium + 0.01)] for the programme on the expm1 scale, with the boundary from the epithelial programme. Split-half ICC compares contrasts recomputed from two binomial halves of the counts (boundary and signal both remeasured), averaged over 25 splits; full depth applies the Spearman–Brown correction. 'Measured boundary' combines the measured boundary with the predicted programme; 'measured signal' combines the measured programme with the predicted boundary. The CD8 effector interval is from the primary 1,000-draw bootstrap; other intervals from 2,000 draws. Across programmes, ρ between map r and contrast ICC was −0.02.",
    "各对比 = log2[(100 µm外带均值 + 0.01)/(上皮区均值 + 0.01)]，程序在expm1尺度上计算，边界来自上皮程序。分半ICC比较由两份二项拆分计数重算的对比（边界与信号均重新测量），取25次拆分均值；全深度为Spearman–Brown校正值。“实测边界”指实测边界配预测程序，“实测信号”指实测程序配预测边界。CD8效应的区间来自主分析的1,000次自举，其余为2,000次。各程序间表达图r与对比ICC的ρ为−0.02。",
)

# ---- 6 fidelity requirement
F = pd.read_csv(N / "fidelity_requirement.csv")
U = pd.read_csv(N / "requirement_unstructured.csv").set_index("f").icc
Mt = F[F["mode"] == "matched"].pivot(index="r_ep", columns="r_cd", values="icc_mean")
Sh = F[F["mode"] == "shrunken"].pivot(index="r_ep", columns="r_cd", values="icc_mean")
r6 = [
    [
        f(g, 2),
        f(Mt.loc[g, g], 2),
        f(Sh.loc[g, g], 2),
        f(U.loc[g], 2),
        f(Mt.loc[g, 1.0], 2),
        f(Mt.loc[1.0, g], 2),
    ]
    for g in Mt.index
]
need = lambda y, xs: (
    float(np.interp(y, y_ := np.asarray(xs), Mt.index.values)) if False else None
)


def req(vals, t):
    return float(np.interp(t, np.asarray(vals), Mt.index.values))


dg, ds, du = (
    [Mt.loc[g, g] for g in Mt.index],
    [Sh.loc[g, g] for g in Sh.index],
    [U.loc[g] for g in Mt.index],
)
REQ = {
    k: (req(v, 0.5), req(v, 0.75))
    for k, v in [("patchy", dg), ("shrunken", ds), ("scattered", du)]
}
add(
    6,
    "Simulated map fidelity needed for agreement of the exclusion index",
    "排斥指数达到一致所需表达图保真度的模拟",
    [
        "Map correlation r",
        "Both maps, patchy error",
        "Both maps, shrunken",
        "Both maps, scattered error",
        "Perfect CD8, epithelium at r",
        "Perfect boundary, CD8 at r",
    ],
    [
        "表达图相关r",
        "两图同为r，斑块误差",
        "两图同为r，收缩",
        "两图同为r，散在误差",
        "CD8完美，上皮为r",
        "边界完美，CD8为r",
    ],
    r6,
    r6,
    f"Mean donor-level ICC with measured IEI over 12 simulations on the 20 measured Visium sections. Patchy error was white noise smoothed by two passes of lattice-neighbour averaging (Moran's I ≈ 0.60, below the 0.78–0.81 of the model's own errors); scattered error was unsmoothed. 'Shrunken' scales the CD8 surrogate s.d. by r. Correlations needed for ICC 0.50 and 0.75: patchy {REQ['patchy'][0]:.2f} and {REQ['patchy'][1]:.2f}; scattered {REQ['scattered'][0]:.2f} and {REQ['scattered'][1]:.2f}; shrunken {REQ['shrunken'][0]:.2f} and {REQ['shrunken'][1]:.2f}. The present model reached r = 0.34 (epithelium) and 0.01 (CD8). The full grid is in the workbook.",
    f"基于20张实测Visium切片模拟12次，取与实测IEI的供者级ICC均值。斑块误差为白噪声经两次格点邻域平均（Moran's I约0.60，低于模型自身误差的0.78–0.81）；散在误差未平滑。“收缩”指CD8替代图的标准差乘以r。ICC达到0.50和0.75所需相关：斑块误差{REQ['patchy'][0]:.2f}和{REQ['patchy'][1]:.2f}；散在误差{REQ['scattered'][0]:.2f}和{REQ['scattered'][1]:.2f}；收缩{REQ['shrunken'][0]:.2f}和{REQ['shrunken'][1]:.2f}。当前模型上皮r = 0.34，CD8 r = 0.01。完整网格见工作簿。",
)

# ---- 7 TCGA by tertile
t1 = (
    pd.read_csv(T / "table1.csv")
    .set_index("group")
    .loc[["All", "Low", "Middle", "High"]]
)


def pc(k):
    return [
        f"{int(t1.loc[g, k])} ({100 * t1.loc[g, k] / t1.loc[g, 'n']:.0f})"
        for g in t1.index
    ]


rows7 = [
    ("Patients", "患者", [str(int(x)) for x in t1.n]),
    (
        "Age, median (IQR), years",
        "年龄，中位数（IQR），岁",
        [
            f"{t1.loc[g, 'age_median']:.0f} ({t1.loc[g, 'age_q1']:.0f}–{t1.loc[g, 'age_q3']:.0f})"
            for g in t1.index
        ],
    ),
    ("Male, n (%)", "男性，n (%)", pc("male")),
    ("Oral cavity", "口腔", pc("site_Oral")),
    ("Larynx", "喉", pc("site_Larynx")),
    ("Oropharynx", "口咽", pc("site_Oropharynx")),
    ("Other site", "其他部位", pc("site_Other")),
    ("Stage IV", "IV期", pc("stage_4")),
    ("HPV positive", "HPV阳性", pc("hpv_Positive")),
    ("HPV unknown", "HPV未知", pc("hpv_Unknown")),
    ("Radiotherapy recorded", "有放疗记录", pc("radiation_Yes")),
    ("Current smoker", "当前吸烟", pc("smoking_Current")),
    ("Matched bulk RNA", "配对整体RNA", [str(int(x)) for x in t1.bulk_n]),
    ("Deaths", "死亡", [str(int(x)) for x in t1.OS_events]),
    ("PFI events", "PFI事件", [str(int(x)) for x in t1.PFI_events]),
    (
        "IEI, median (IQR)",
        "IEI，中位数（IQR）",
        [
            f"{f(t1.loc[g, 'IEI_median'])} ({f(t1.loc[g, 'IEI_q1'])} to {f(t1.loc[g, 'IEI_q3'])})"
            for g in t1.index
        ],
    ),
]
add(
    7,
    "TCGA patient characteristics by predicted IEI tertile",
    "按预测IEI三分位分组的TCGA患者特征",
    ["Characteristic", "All", "Low", "Middle", "High"],
    ["特征", "全部", "低", "中", "高"],
    [[a, *v] for a, _, v in rows7],
    [[b, *[x.replace(" to ", " 至 ") for x in v]] for _, b, v in rows7],
    "Counts with percentages within tertile unless stated. One age was missing. Event counts precede restriction to patients with bulk RNA. HPV status from the PanCancer Atlas HNSC subtype annotation; HPV-positive tumours had lower IEI than HPV-negative tumours (median −0.013 versus 0.008, Mann–Whitney P < 0.001).",
    "除特别说明外为人数及组内百分比。1例年龄缺失。事件数为限制于有整体RNA的患者之前的计数。HPV状态取PanCancer Atlas HNSC亚型注释；HPV阳性肿瘤的IEI低于HPV阴性肿瘤（中位数−0.013比0.008，Mann–Whitney P < 0.001）。",
)

# ---- 8 survival
C = pd.read_csv(T / "cox.csv").query("term=='IEI'")
CM = [
    ("Unadjusted", "IEI alone", "仅IEI"),
    ("Clinical", "Clinical", "临床"),
    ("Treatment", "Clinical, RT", "临床、放疗"),
    ("Bulk", "Clinical, bulk RNA", "临床、整体RNA"),
    ("Full", "Clinical, RT, bulk RNA", "临床、放疗、整体RNA"),
    ("Stratified", "Stratified baseline", "分层基线"),
    ("HPV Positive", "HPV-positive subgroup", "HPV阳性亚组"),
    ("HPV Negative", "HPV-negative subgroup", "HPV阴性亚组"),
    ("Joint geometry", "All five measures", "五项几何量同时纳入"),
]
r8e, r8z = [], []
for ep, ez in [("OS", "总生存"), ("PFI", "无进展间期")]:
    for m, a, b in CM:
        v = C[(C.cohort == "TCGA") & (C.endpoint == ep) & (C.model == m)].iloc[0]
        c = [str(int(v.n)), str(int(v.events)), f"{f(v.HR)} {ci(v.lo, v.hi)}", f(v.p)]
        r8e.append([f"A · TCGA {ep}", a, *c])
        r8z.append([f"A · TCGA {ez}", b, *c])
v = C[(C.cohort == "CPTAC") & (C.model == "External IEI")].iloc[0]
c = [str(int(v.n)), str(int(v.events)), f"{f(v.HR)} {ci(v.lo, v.hi)}", f(v.p)]
r8e.append(["A · CPTAC OS", "Age, sex, stage", *c])
r8z.append(["A · CPTAC 总生存", "年龄、性别、分期", *c])
P = pd.read_csv(N / "programme_survival.csv").query("endpoint=='OS'")
pf = P[P.model == "Full"].set_index("program")
pw = P[P.model == "Without largest source"].set_index("program")
for p in pf.sort_values("HR").index:
    a, w = pf.loc[p], pw.loc[p]
    c = [
        str(int(a.n)),
        str(int(a.events)),
        f"{f(a.HR)} {ci(a.lo, a.hi)}",
        f"{f(a.p)}; BH {f(a.BH)}",
    ]
    r8e.append(["B · programme contrast, OS", LAB[p][0], *c, f(w.HR)])
    r8z.append(["B · 程序对比，总生存", LAB[p][1], *c, f(w.HR)])
SD = pd.read_csv(RV / "source_deletion.csv")
for ep, ez in [("OS", "总生存"), ("PFI", "无进展间期")]:
    q = SD[SD.endpoint == ep]
    a = q[q.omitted == "All"].iloc[0]
    top = q[q.omitted != "All"].sort_values("removed_events").iloc[-1]
    rest = q[(q.omitted != "All") & (q.omitted != top.omitted)]
    for lab_e, lab_z, s in [
        ("All sources", "全部来源", a),
        (
            f"Without largest source ({top.omitted})",
            f"排除最大来源（{top.omitted}）",
            top,
        ),
    ]:
        c = [str(int(s.n)), str(int(s.events)), f"{f(s.HR)} {ci(s.lo, s.hi)}", "—"]
        r8e.append([f"C · source deletion, {ep}", lab_e, *c])
        r8z.append([f"C · 来源剔除，{ez}", lab_z, *c])
    c = ["—", "—", f"{f(rest.HR.min())} to {f(rest.HR.max())}", "—"]
    r8e.append(
        [f"C · source deletion, {ep}", f"Without any other source ({len(rest)})", *c]
    )
    r8z.append(
        [
            f"C · 来源剔除，{ez}",
            f"排除其余任一来源（{len(rest)}个）",
            c[0],
            c[1],
            c[2].replace(" to ", " 至 "),
            c[3],
        ]
    )
r8e = [r + ["—"] * (7 - len(r)) for r in r8e]
r8z = [r + ["—"] * (7 - len(r)) for r in r8z]
add(
    8,
    "Survival associations: adjustment, programme specificity and tissue source",
    "生存关联：校正、程序特异性与组织来源",
    [
        "Panel · cohort",
        "Model or term",
        "n",
        "Events",
        "HR per s.d. (95% CI)",
        "P",
        "HR without largest source",
    ],
    [
        "部分 · 队列",
        "模型或变量",
        "n",
        "事件",
        "每s.d.风险比 (95% CI)",
        "P",
        "排除最大来源后风险比",
    ],
    r8e,
    r8z,
    "A, Cox models for IEI with successive adjustment. Clinical covariates: age, sex, stage, site, smoking and HPV subtype; RT, recorded radiotherapy; bulk RNA, bulk CD8 signature and deconvolved T-cell coefficient. Stratified models allowed separate baseline hazards by stage and radiotherapy. HPV interaction P = 0.594. B, post hoc: the same full model with each programme's outer-to-epithelial contrast in place of IEI; BH adjustment across 13 programmes. The hazard ratio after omitting the largest source used the acquisition-adjusted model. C, post hoc: acquisition-adjusted models (adding pixel spacing, log tissue count and a multiple-slide indicator) refitted after omitting each of 26 tissue source sites, with full-sample scaling.",
    "A，IEI的逐步校正Cox模型。临床协变量：年龄、性别、分期、部位、吸烟与HPV亚型；RT为放疗记录；整体RNA为整体CD8程序与反卷积T细胞系数。分层模型按分期和放疗设定不同基线风险。HPV交互P = 0.594。B，事后分析：在相同完整模型中以各程序的外带-上皮对比替代IEI，13个程序间作BH校正；排除最大来源后的风险比来自采集校正模型。C，事后分析：采集校正模型（增加像素间距、组织位置数对数与多切片标志）在依次剔除26个组织来源后重新拟合，保持全样本尺度。",
)

# ---- 9 out-of-fold
I = pd.read_csv(T / "increment.csv")
PF = pd.read_csv(T / "survival_performance.csv")
ML = {
    "Clinical": ("Clinical", "临床"),
    "Bulk only": ("Bulk RNA", "整体RNA"),
    "Morphology MIL": ("Image model (MIL)", "图像模型（MIL）"),
    "Slide means": ("Slide means", "切片均值"),
    "Geometry": ("Five measures", "五项几何量"),
    "Clinical + IEI": ("Clinical, IEI", "临床、IEI"),
    "Clinical + bulk": ("Clinical, bulk RNA", "临床、整体RNA"),
    "Clinical + bulk + IEI": ("Clinical, bulk RNA, IEI", "临床、整体RNA、IEI"),
    "Clinical + bulk + geometry": (
        "Clinical, bulk RNA, five measures",
        "临床、整体RNA、五项几何量",
    ),
    "Clinical + MIL": ("Clinical, MIL", "临床、MIL"),
    "Clinical + MIL + geometry": (
        "Clinical, MIL, five measures",
        "临床、MIL、五项几何量",
    ),
    "MIL + geometry": ("MIL, five measures", "MIL、五项几何量"),
    "Clinical + means": ("Clinical, slide means", "临床、切片均值"),
}
MZ = {"Delta C": "ΔC", "IDI": "IDI", "continuous NRI": "连续NRI"}
r9e, r9z = [], []
for v in I.sort_values(["endpoint", "metric"]).itertuples():
    c = [f"{f(v.estimate)} {ci(v.lo, v.hi)}"]
    ez = {"OS": "总生存", "PFI": "无进展间期"}[v.endpoint]
    r9e.append(
        [
            f"A · {v.endpoint}",
            ML[v.comparator][0],
            ML[v.model][0],
            v.metric.replace("continuous NRI", "Continuous NRI"),
            *c,
        ]
    )
    r9z.append([f"A · {ez}", ML[v.comparator][1], ML[v.model][1], MZ[v.metric], *c])
for v in PF.itertuples():
    if v.model not in ML:
        continue
    c = [f"{f(v.C)} {ci(v.lo, v.hi)}"]
    ez = {"OS": "总生存", "PFI": "无进展间期"}[v.endpoint]
    r9e.append([f"B · {v.endpoint}", "—", ML[v.model][0], "Harrell's C", *c])
    r9z.append([f"B · {ez}", "—", ML[v.model][1], "Harrell C", *c])
add(
    9,
    "Out-of-fold discrimination and incremental value",
    "折外判别与增量价值",
    [
        "Panel · endpoint",
        "Base model",
        "Model or addition",
        "Metric",
        "Estimate (95% CI)",
    ],
    ["部分 · 终点", "基础模型", "模型或新增项", "指标", "估计值 (95% CI)"],
    r9e,
    r9z,
    "Fivefold patient-level cross-validation in the same 441 patients (205 deaths, 180 PFI events); radiotherapy was excluded from prediction. IDI and continuous NRI are for 3-year risk. Intervals from 1,000 paired patient resamples with predictions fixed. MIL, attention-based multiple-instance model pooling 256 patches per patient.",
    "在同一批441名患者（205例死亡，180例PFI事件）中作患者级五折交叉验证；预测模型不含放疗。IDI与连续NRI针对3年风险。固定预测后按患者配对重抽样1,000次求区间。MIL为基于注意力的多示例模型，每名患者汇聚256个图块。",
)

(N / "supp_tables.json").write_text(
    json.dumps(dict(tables=TABLES, requirement=REQ), ensure_ascii=False, indent=1),
    encoding="utf8",
)

# ---- workbook
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

wb = Workbook()
wb.remove(wb.active)
thin = Side(style="thin", color="000000")


def sheet(name, title, head, rows, note):
    ws = wb.create_sheet(name)
    ws.append([title])
    ws["A1"].font = Font(bold=True, size=11)
    ws.append(head)
    for c in ws[2]:
        c.font = Font(bold=True)
        c.border = Border(top=thin, bottom=thin)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    for r in rows:
        ws.append(r)
    for c in ws[ws.max_row]:
        c.border = Border(bottom=thin)
    ws.append([])
    ws.append([note])
    ws.cell(ws.max_row, 1).alignment = Alignment(wrap_text=False)
    for j in range(1, len(head) + 1):
        ws.column_dimensions[get_column_letter(j)].width = min(
            48, max(10, max(len(str(r[j - 1])) for r in [head] + rows) + 2)
        )
    ws.freeze_panes = "A3"


for t in TABLES:
    sheet(
        f"ST{t['no']}",
        f"Supplementary Table S{t['no']}. {t['title_en']}",
        t["header_en"],
        t["rows_en"],
        t["note_en"],
    )
for m in ["matched", "shrunken"]:
    q = (
        F[F["mode"] == m]
        .pivot(index="r_ep", columns="r_cd", values="icc_mean")
        .round(3)
    )
    ws = wb.create_sheet(f"Fidelity grid, {m}")
    ws.append([f"Mean ICC, rows epithelial map r, columns CD8 map r ({m})"])
    ws.append(["r_ep \\ r_cd"] + list(q.columns))
    for i, row in q.iterrows():
        ws.append([i] + list(row.values))
for nm, d in [
    ("Source deletion", SD),
    ("Programme survival", pd.read_csv(N / "programme_survival.csv")),
    ("Programme reliability", R.reset_index()),
    ("Xenium cells", D),
]:
    ws = wb.create_sheet(nm)
    ws.append(list(d.columns))
    for row in d.itertuples(index=False):
        ws.append(
            [
                (
                    None
                    if (isinstance(x, float) and not np.isfinite(x))
                    else (round(x, 6) if isinstance(x, float) else x)
                )
                for x in row
            ]
        )
wb.save(OUT / "Supplementary_Tables.xlsx")
print(
    "tables",
    len(TABLES),
    "requirement",
    {k: tuple(round(x, 3) for x in v) for k, v in REQ.items()},
    "sheets",
    len(wb.sheetnames),
)
