
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from io import StringIO
from pathlib import Path
import zipfile

CSV_DATA = r"""project,MURSA_AUC,MURSA_MCC,Coupled_b_AUC,Coupled_b_MCC,Refined_c_AUC,Refined_c_MCC,Direct_c_AUC,Direct_c_MCC,Random_AUC,Random_MCC,Pooled_AUC,Pooled_MCC,TwoSided_AUC,TwoSided_MCC
Activemq-5.0.0,0.84,0.45,0.8391554395855381,0.44038327821534096,0.8408778576060328,0.44342625423404197,0.8317629287871712,0.41626879564058344,0.8082504217551616,0.379472216574551,0.7934107651954182,0.39230286236392115,0.7476824016891275,0.3558845682776486
Camel-2.10.0,0.85,0.23,0.8760019896632107,0.25796173875723394,0.826399455841246,0.20952524191475086,0.8453114356308058,0.22230696092468277,0.8240262747226207,0.20995765062776905,0.8129532354615788,0.12579434985396581,0.8647045118474068,0.20423863678529974
Derby-10.2.1.6,0.82,0.44,0.8150823725814382,0.4356409636646743,0.7999190502997605,0.44723495623920434,0.7925208135284503,0.4369147011983819,0.7894785012102712,0.45253904967612385,0.7867304905080658,0.36709095613364673,0.761224773513965,0.3952839591655034
Groovy-1_5_7,0.85,0.26,0.8184045775525073,0.23078350883677223,0.8355205583194808,0.1843858850535796,0.8062853299208718,0.15888978198811926,0.7869046815931123,0.11526875389938371,0.7714414742652491,0.16453341558281248,0.7876608201148869,0.1485514283420627
Hbase-0.94.0,0.81,0.38,0.7892582043272234,0.3685054252738016,0.8310847101239585,0.3947556761404621,0.8001191923642779,0.361813657240456,0.7878908453657336,0.32638691799573394,0.7819638246289048,0.32592309451178086,0.7100856170994152,0.2554555062067291
Hive-0.10.0,0.84,0.36,0.82959741628554,0.3109765514050162,0.8648968789928849,0.41785013976792484,0.8473764222368677,0.35359094508982686,0.8068846877845665,0.34921637728491084,0.8050006243480845,0.3155182074409996,0.7588083784631705,0.2518023746389141
Jruby-1.1,0.9,0.47,0.8943951141087678,0.4633403126475691,0.8862639043231076,0.41614230754117704,0.868781826459542,0.3847282362440792,0.8962834420693397,0.41956074306822727,0.8928996419401661,0.482286653944256,0.8460478082683989,0.45286471185872856
Lucene-2.3.0,0.88,0.53,0.877957901463584,0.5625686985882561,0.8616627862141923,0.5792080245155623,0.8574145199098772,0.6063643875680199,0.8786030331262069,0.6223884425252707,0.8768727613936383,0.5227810538229776,0.8685103945826738,0.46768409128524635
Wicket-1.3.0-incubating-beta-1,0.88,0.28,0.8715996198017837,0.28286204554243066,0.9044810190414567,0.36566788084556373,0.8905256308802004,0.35641991046191435,0.8271932450125484,0.25458395206879625,0.8091203828321214,0.23098943246190098,0.8294031658155827,0.1767498339329985
Ant-1.7,0.83,0.42,0.8266075130626143,0.45179175840119,0.8113353791472668,0.40036280906425326,0.8088526181274373,0.4329740193005557,0.8182306122492687,0.4203593562266737,0.8136131126669384,0.3717496783512853,0.7860603790279003,0.3346761702904939
Camel-1.0,0.76,0.16,0.7384243487987642,0.13582659806005365,0.7860094271894452,0.1756034292219261,0.7628551526410141,0.14727278058758933,0.7496722138218833,0.10275401641212605,0.7415876207120359,0.13295665309594917,0.7448135544124136,0.15624862850038101
Forrest-0.8,0.67,0.07,0.6739288374308425,0.0891249393572747,0.6537713292727309,0.030380966101509185,0.6509641791220379,0.03503393029571273,0.6841392954331034,0.07397015367366974,0.6911680121485252,0.1345635889063372,0.6055607139544861,0.013054509592536075
Ivy-1.1,0.74,0.35,0.7449706359697725,0.36409530809752494,0.7136029988260005,0.3283026890190342,0.72613200807591,0.35651474367683295,0.7142837092770399,0.34315827297085205,0.7050197458739869,0.2005447163526352,0.6974736285758217,0.2441633452616991
Jedit-4.1,0.81,0.53,0.8159424552031113,0.5342816736225683,0.7848844868350899,0.44620208787282584,0.7934247532000988,0.4546793838191895,0.8034076027179646,0.4707372923146419,0.8050673459736912,0.5212513390143009,0.7593149218561197,0.47235620776472376
Lucene-2.4,0.74,0.34,0.7462686508601499,0.35981512820680384,0.7413966217273494,0.3191637147605373,0.743465798750354,0.32957989529305043,0.70991933224528,0.27062022256770074,0.7002744047611948,0.26158253939644516,0.6594993155134352,0.17855662624356536
Synapse-1.1,0.7,0.27,0.6809759220770157,0.2457242500736041,0.6887681348924998,0.22132859015494954,0.662309343500991,0.18118341329150442,0.662299444793344,0.1665239271872391,0.6446106248518086,0.19209065579517573,0.6300214747550322,0.1712691636464953
Velocity-1.6,0.7,0.29,0.7180428067948601,0.2980358376340345,0.6975241560701434,0.27463028363325775,0.7127115650890016,0.27595532571528847,0.6679387716488775,0.2340718932069583,0.6646716422986357,0.2523464205210849,0.6324088931040244,0.21936140314392016
Xalan-2.6,0.63,0.25,0.59979383472326,0.20332510373250837,0.6336075170675358,0.23567057316154233,0.6105465699878359,0.20228611328813073,0.597949403123224,0.18288024742206171,0.5834590712114935,0.14347483406847794,0.5665612597680592,0.12262965489941619
Xerces-1.3,0.74,0.24,0.7411815603720887,0.31143479832112503,0.7327826321599759,0.24623466610568534,0.7245066371249138,0.2977543536125089,0.7029732535047942,0.20946400648265753,0.6908223508185463,0.16670489560482563,0.6654559158578061,0.13204207296478293
Apache,0.73,0.3,0.7353555681574929,0.2925171300430605,0.7221115379731978,0.29931319370429327,0.7196478256925952,0.27519176287116287,0.7074530085676377,0.2731345891917084,0.6960353426794494,0.2832367374408896,0.6908541618055165,0.25865764724844803
Safe,0.76,0.4,0.7481810877936623,0.4293066470540883,0.7547996464371085,0.40407773344106407,0.7367833820223363,0.41998967607828325,0.7447200251240959,0.3916983283191836,0.7370161390483086,0.305742949427521,0.694034356170117,0.35111859690471964
Zxing,0.63,0.19,0.5873245128791439,0.1536643091234875,0.6184305474700654,0.15207162030339033,0.5747609208185075,0.11274765036547434,0.598117385760163,0.12819861113595338,0.5893169915655178,0.1952326568042927,0.5855398098663943,0.13674693299402865
Equinox,0.8,0.45,0.7806748155563364,0.44711798029204486,0.7936898672366199,0.481179911252415,0.7801756819055414,0.48891988976962997,0.7749856058513139,0.4614540527618306,0.7640185499791385,0.3938020179505078,0.741151983280502,0.37216229911923393
Jdt,0.77,0.35,0.7573650514929287,0.29710902546452095,0.7591201650082778,0.3342085248108709,0.7482292773996999,0.2838056720723787,0.7147767834733617,0.26418017985616904,0.6918157668124638,0.17918850592436397,0.6836588381067792,0.3042592938676425
Lucene,0.78,0.3,0.7669599309371576,0.27277503397481634,0.775489021192499,0.2794427786610521,0.7624203833346148,0.25116067504578493,0.7009566828667092,0.17513983590799764,0.6760201649642693,0.14989138831497759,0.7396757657256033,0.39026064361878776
Mylyn,0.63,0.19,0.622965447842589,0.17908707285774095,0.6342508314840186,0.14715138225533375,0.6279126251730248,0.13663114680590904,0.5594364005967009,0.04542319966166916,0.5381131216987004,0.1050605765786709,0.6006061750322903,0.11524536218906328
Pde,0.73,0.22,0.7158294781702902,0.23011571291125696,0.7399247597367896,0.24314837494936317,0.719107464035388,0.2389705401172366,0.7216097026689835,0.22097541217462377,0.7228168260232141,0.19922846263656865,0.6775124980541083,0.11146425230048815
"""

df = pd.read_csv(StringIO(CSV_DATA))

EXPECTED = {
    "MURSA_AUC": 0.771111,
    "MURSA_MCC": 0.322963,
    "Coupled_b_AUC": 0.763416,
    "Coupled_b_MCC": 0.320303,
    "Refined_c_AUC": 0.766393,
    "Refined_c_MCC": 0.313951,
    "Direct_c_AUC": 0.755737,
    "Direct_c_MCC": 0.304368,
    "Random_AUC": 0.742162,
    "Random_MCC": 0.280153,
    "Pooled_AUC": 0.732809,
    "Pooled_MCC": 0.263551,
    "TwoSided_AUC": 0.716086,
    "TwoSided_MCC": 0.251585,
}

assert len(df) == 27
for col, expected in EXPECTED.items():
    actual = float(df[col].mean())
    if not np.isclose(actual, expected, atol=5e-6):
        raise ValueError(f"{col} mean mismatch: {actual:.6f} vs {expected:.6f}")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "figure.titlesize": 12,
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
})

OUT = Path("RQ2_Figures")
OUT.mkdir(exist_ok=True)

def save_figure(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", pad_inches=0.04)

def panel_label(ax, label):
    ax.text(-0.12, 1.04, label, transform=ax.transAxes,
            fontsize=12, fontweight="bold", va="bottom", ha="left")

def p_text(p):
    if p < 0.001:
        exponent = int(np.floor(np.log10(p)))
        mantissa = p / (10 ** exponent)
        return rf"$p_H={mantissa:.1f}\times10^{{{exponent}}}$"
    return rf"$p_H={p:.3f}$"

claim_labels = [
    "Directional evidence\nvs. two-sided",
    "Multi-view design\nvs. pooled",
    "Semantic grouping\nvs. random",
    "Coupling\n$b$ vs. $c$",
    "Graph refinement\nrefine($c$) vs. $c$",
]

auc_gains = [
    df["MURSA_AUC"].mean() - df["TwoSided_AUC"].mean(),
    df["MURSA_AUC"].mean() - df["Pooled_AUC"].mean(),
    df["MURSA_AUC"].mean() - df["Random_AUC"].mean(),
    df["Coupled_b_AUC"].mean() - df["Direct_c_AUC"].mean(),
    df["Refined_c_AUC"].mean() - df["Direct_c_AUC"].mean(),
]

mcc_gains = [
    df["MURSA_MCC"].mean() - df["TwoSided_MCC"].mean(),
    df["MURSA_MCC"].mean() - df["Pooled_MCC"].mean(),
    df["MURSA_MCC"].mean() - df["Random_MCC"].mean(),
    df["Coupled_b_MCC"].mean() - df["Direct_c_MCC"].mean(),
    df["Refined_c_MCC"].mean() - df["Direct_c_MCC"].mean(),
]

auc_p = [2.682209e-7, 1.415610e-6, 1.415610e-6, 0.036230, 0.004084]
mcc_p = [1.510978e-5, 2.764165e-5, 8.355379e-4, 0.112072, 0.271695]

auc_effect = ["$\\hat{A}_{12}=0.680$ M",
              "$\\hat{A}_{12}=0.631$ S",
              "$\\hat{A}_{12}=0.606$ S",
              "",
              ""]
mcc_effect = ["$\\hat{A}_{12}=0.667$ M",
              "$\\hat{A}_{12}=0.653$ M",
              "$\\hat{A}_{12}=0.605$ S",
              "",
              ""]

# ------------------------------------------------------------------
# FIGURE 1
# Claim-level contribution gains
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.16, 4.65), sharey=True,
                         constrained_layout=True)

for ax, vals, pvals, effects, title, tag in [
    (axes[0], auc_gains, auc_p, auc_effect, "ROC-AUC", "(a)"),
    (axes[1], mcc_gains, mcc_p, mcc_effect, "MCC", "(b)"),
]:
    y = np.arange(len(claim_labels))
    bars = ax.barh(y, vals, height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels(claim_labels)
    ax.invert_yaxis()
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Mean performance gain")
    ax.grid(axis="x", alpha=0.22)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.02f"))
    ax.set_xlim(0, max(vals) * 1.48)

    for i, (bar, val, p, effect) in enumerate(zip(bars, vals, pvals, effects)):
        sig = "n.s." if p >= 0.05 else p_text(p)
        note = f"+{val:.3f}\n{sig}"
        if effect:
            note += f"\n{effect}"
        ax.text(
            val + max(vals) * 0.025,
            bar.get_y() + bar.get_height() / 2,
            note,
            va="center",
            ha="left",
            fontsize=8.4,
        )

    panel_label(ax, tag)

fig.suptitle(
    "RQ2: Contribution of MURSA design choices",
    fontweight="bold",
    y=1.02,
)
save_figure(fig, "RQ2_Fig1_ClaimLevel_Component_Gains")
plt.show()


# ------------------------------------------------------------------
# FIGURE 2
# Cross-project distributions relative to full MURSA
# Positive values mean full MURSA performs better
# ------------------------------------------------------------------
variant_specs = [
    ("Two-sided\nextremeness", "TwoSided_AUC", "TwoSided_MCC"),
    ("Pooled\ndirectional", "Pooled_AUC", "Pooled_MCC"),
    ("Random\npartitions", "Random_AUC", "Random_MCC"),
    ("Direct\nviews $c$", "Direct_c_AUC", "Direct_c_MCC"),
    ("Coupled\n$b$", "Coupled_b_AUC", "Coupled_b_MCC"),
    ("Refined\n$c$", "Refined_c_AUC", "Refined_c_MCC"),
]

auc_delta = [df["MURSA_AUC"].to_numpy() - df[a].to_numpy()
             for _, a, _ in variant_specs]
mcc_delta = [df["MURSA_MCC"].to_numpy() - df[m].to_numpy()
             for _, _, m in variant_specs]

fig, axes = plt.subplots(1, 2, figsize=(7.16, 5.15), sharey=True,
                         constrained_layout=True)
rng = np.random.default_rng(20261123)

for ax, arrays, title, tag in [
    (axes[0], auc_delta, "ROC-AUC", "(a)"),
    (axes[1], mcc_delta, "MCC", "(b)"),
]:
    labels = [x[0] for x in variant_specs]
    bp = ax.boxplot(
        arrays,
        vert=False,
        tick_labels=labels,
        widths=0.55,
        showfliers=False,
        medianprops={"linewidth": 1.5},
        whiskerprops={"linewidth": 1.0},
        capprops={"linewidth": 1.0},
        boxprops={"linewidth": 1.0},
    )

    for row, values in enumerate(arrays, start=1):
        jitter = rng.normal(0, 0.055, len(values))
        ax.scatter(values, row + jitter, s=13, alpha=0.48, zorder=3)

    ax.axvline(0, linewidth=1.1)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("MURSA minus ablation")
    ax.grid(axis="x", alpha=0.22)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.02f"))
    panel_label(ax, tag)

fig.suptitle(
    "Cross-project effect of removing or replacing MURSA components",
    fontweight="bold",
    y=1.02,
)
save_figure(fig, "RQ2_Fig2_Project_Level_Delta_Distributions")
plt.show()


# ------------------------------------------------------------------
# FIGURE 3
# Semantic view test against matched-size random partitions
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.65),
                         constrained_layout=True)

for ax, xcol, ycol, metric, tag in [
    (axes[0], "Random_AUC", "MURSA_AUC", "ROC-AUC", "(a)"),
    (axes[1], "Random_MCC", "MURSA_MCC", "MCC", "(b)"),
]:
    x = df[xcol].to_numpy()
    y = df[ycol].to_numpy()

    low = min(x.min(), y.min())
    high = max(x.max(), y.max())
    margin = (high - low) * 0.07
    low -= margin
    high += margin

    ax.scatter(x, y, s=32, alpha=0.75)
    ax.plot([low, high], [low, high], linewidth=1.1)
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Matched random-partition mean")
    ax.set_ylabel("MURSA")
    ax.set_title(metric, fontweight="bold")
    ax.grid(alpha=0.20)

    wins = int(np.sum(y > x))
    ties = int(np.sum(np.isclose(y, x)))
    losses = int(np.sum(y < x))
    ax.text(
        0.04,
        0.96,
        f"MURSA better: {wins}/27\nW/T/L: {wins}/{ties}/{losses}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "alpha": 0.12},
    )
    panel_label(ax, tag)

fig.suptitle(
    "Semantic views versus matched-size random partitions",
    fontweight="bold",
    y=1.03,
)
save_figure(fig, "RQ2_Fig3_Semantic_Views_vs_Random_Partitions")
plt.show()


# ------------------------------------------------------------------
# Compact console verification
# ------------------------------------------------------------------
print("\nValidated means")
for col, expected in EXPECTED.items():
    print(f"{col:22s} {df[col].mean():.6f}")

print("\nClaim-level mean gains")
for label, a, m in zip(claim_labels, auc_gains, mcc_gains):
    short = label.replace("\n", " ")
    print(f"{short:38s} AUC +{a:.6f}   MCC +{m:.6f}")

# ------------------------------------------------------------------
# Zip all exports for convenient Colab download
# ------------------------------------------------------------------
zip_path = Path("RQ2_Publication_Figures.zip")
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for file in sorted(OUT.iterdir()):
        zf.write(file, arcname=file.name)

print(f"\nSaved publication figures in: {OUT.resolve()}")
print(f"Created archive: {zip_path.resolve()}")

try:
    from google.colab import files
    files.download(str(zip_path))
except Exception:
    pass
