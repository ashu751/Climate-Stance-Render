"""Draws docs/architecture.png (block diagram of training pipeline + inference pipeline)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(15, 8.2)); ax.set_xlim(0, 150); ax.set_ylim(0, 82); ax.axis("off")
C = dict(data="#dfe7f5", prep="#f9e4c8", model="#d9efe0", fuse="#f4d6d6", out="#e6dcf2", grey="#eeeeee")

def box(x, y, w, h, text, color, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=color, ec="#444", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")
    return (x, y, w, h)

def arrow(a, b, side=("r", "l"), style="-|>", color="#333", rad=0.0):
    def pt(bx, s):
        x, y, w, h = bx
        return {"r": (x + w, y + h / 2), "l": (x, y + h / 2), "t": (x + w / 2, y + h), "b": (x + w / 2, y)}[s]
    ax.add_patch(FancyArrowPatch(pt(a, side[0]), pt(b, side[1]), arrowstyle=style, mutation_scale=12, lw=1.3, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))

def group(x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5", fc="none", ec="#888", lw=1.2, ls="--"))
    ax.text(x + 1.5, y + h - 2.2, title, fontsize=10, fontweight="bold", color="#333", va="top")

# ---------------- training lane ----------------
group(1, 44, 148, 36, "A. Training data construction (offline)")
t1 = box(4, 52, 20, 14, "TweetEval\nstance_climate\n(English, SemEval-16)\n355 / 40 / 169", C["data"])
t2 = box(30, 52, 22, 14, "NLLB-200 (600M)\nmachine translation\nEnglish to Hindi and\nBengali", C["prep"])
t3 = box(58, 52, 24, 14, "LaBSE similarity filter\ncos(source, translation)\n>= 0.70 kept\n(11.7% of train dropped)", C["prep"])
t4 = box(88, 52, 24, 14, "Romanised copies\n(50% of train rows)\nHinglish / Banglish\nimitation", C["prep"])
t5 = box(118, 52, 28, 14, "Training set\n940 comments\nFavour 54.8% | None 41.6%\nAgainst 3.6%", C["data"], bold=True)
for a, b in [(t1, t2), (t2, t3), (t3, t4), (t4, t5)]: arrow(a, b)
ax.text(75, 47.2, "Validation (80) and translated test (338) are never filtered. Fine tuning: AdamW, lr 2e-5, batch 16, class weighted cross entropy, best epoch on validation macro F1.",
        ha="center", fontsize=8, style="italic", color="#444")

# ---------------- inference lane ----------------
group(1, 2, 148, 40, "B. Inference (deployed web app and predict.py)")
i1 = box(3, 16, 16.5, 12, "Input comment\nHindi / Bengali,\nnative script or\nromanised", C["data"], fs=8.5)
i2 = box(22, 16, 21, 12, "Preprocessing\nNFC normalise, mask URL\nand @user, emoji to text,\ncollapse repeated chars", C["prep"], fs=8.5)
i3 = box(47, 16, 17, 12, "Pair builder\nwith fixed claim\n\"Climate change ... is a\nserious concern.\"", C["prep"], fs=8.5)
arrow(i1, i2); arrow(i2, i3)

m1 = box(70, 30, 26, 8, "XLM-R base (fine tuned)\ninput: [claim] [SEP] [comment]", C["model"], fs=8.5)
m2 = box(70, 19.5, 26, 8, "MuRIL base (fine tuned)\ninput: [claim] [SEP] [comment]", C["model"], fs=8.5)
m3 = box(70, 8, 26, 9.5, "mDeBERTa-v3 XNLI (fine tuned)\nNLI input: premise = comment,\nhypothesis = claim", C["model"], fs=8.5)
for m in (m1, m2, m3): arrow(i3, m, rad=0.0)
p3 = box(100, 8.75, 12, 8, "map NLI labels\nentail > Favour\ncontra > Against\nneutral > None", C["grey"], fs=7.5)
arrow(m3, p3)
fuse = box(116, 17, 14, 14, "Soft vote\nmean of the\n3 softmax\ndistributions", C["fuse"], fs=9, bold=True)
arrow(m1, fuse, rad=-0.05); arrow(m2, fuse); arrow(p3, fuse, side=("r", "b"), rad=0.0)
out = box(134, 17, 13, 14, "argmax\n\nFavour\nAgainst\nNone", C["out"], fs=9, bold=True)
arrow(fuse, out)
arrow(out, (134, 6, 13, 3), side=("b", "t"), style="->")
box(134, 4, 13, 3.8, "output_<group>.csv", C["grey"], fs=7.5)

# training -> inference link: the training set fine tunes the three models
ax.add_patch(FancyArrowPatch((83, 44), (83, 38.6), arrowstyle="-|>", mutation_scale=12, lw=1.3, color="#777"))
ax.text(85, 41.2, "fine tunes the three models; weights are exported to the app", fontsize=8, color="#666", style="italic", va="center")

# legend
for k, (lab, col) in enumerate([("Data", C["data"]), ("Preprocessing", C["prep"]), ("Model", C["model"]), ("Fusion", C["fuse"]), ("Output", C["out"])]):
    ax.add_patch(FancyBboxPatch((4 + k * 22, 3.5), 3.2, 2.4, boxstyle="round,pad=0.2", fc=col, ec="#444", lw=0.8)); ax.text(8.2 + k * 22, 4.7, lab, fontsize=8.5, va="center")
plt.savefig("docs/architecture.png", dpi=200, bbox_inches="tight", facecolor="white")
print("saved docs/architecture.png")
