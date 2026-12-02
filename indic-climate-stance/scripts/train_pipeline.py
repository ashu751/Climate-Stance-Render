"""Training / evaluation pipeline (generated from notebooks/stance_pipeline.ipynb).
Run on a GPU machine. Flags (FAST, EXPORT, HIDDEN_TEST, GROUP_ID, ...) are at the top of section 0.
"""
try:
    display
except NameError:
    display = print

# !pip -q install emoji sentencepiece indic-transliteration sentence-transformers peft protobuf

import os, re, json, random, unicodedata, zlib, collections, warnings, sys, time
import numpy as np, pandas as pd, torch, emoji
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.feature_selection import chi2
from sklearn.pipeline import make_union
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
warnings.filterwarnings("ignore")

# ------------------------- switches -------------------------
FAST          = True    # True: 1 seed, 3 epochs (quick check). False: 3 seeds, 5 epochs (final report)
RUN_ABLATIONS = True
RUN_LLM       = False   # LoRA fine tune of a small multilingual LLM (slow on a T4)
RUN_GOLD_CV   = False   # few shot: add part of gold to training, 5 fold cross validation
SIM_T         = 0.70    # LaBSE similarity threshold for the translation quality filter
ROMAN_FRAC    = 0.5     # share of training comments that also get a romanised copy
SEEDS  = [42] if FAST else [42, 43, 44]
EPOCHS = 3 if FAST else 5

# ------------------------- data paths -------------------------
GOLD_PATH   = None   # CSV: comment,label,lang   (real comments labelled by the team)
SYNTH_PATH  = None   # CSV: comment,label,lang   (LLM generated, manually checked)
HIDDEN_TEST = None   # CSV: Id,text              (the instructor's input.csv)
GROUP_ID    = "GROUP_ID"   # your group id, used in the output file name output_<GROUP_ID>.csv
YT_API_KEY  = None   # optional, for collecting real comments with the official YouTube Data API

CLAIM  = "Climate change and global warming is a serious concern."
LABELS = ["Favour", "Against", "None"]; L2I = {l: i for i, l in enumerate(LABELS)}
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "./out"
os.makedirs(f"{OUT}/probs", exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
set_seed(42)
print("device:", DEV, "| torch", torch.__version__)

from datasets import load_dataset
try:    ds = load_dataset("cardiffnlp/tweet_eval", "stance_climate")
except Exception: ds = load_dataset("tweet_eval", "stance_climate")

TW_MAP = {0: "None", 1: "Against", 2: "Favour"}
def clean_en(t):
    t = re.sub(r"@\w+|#SemST|https?://\S+", "", t).replace("#", "")
    return re.sub(r"\s+", " ", t).strip()

en = pd.concat([ds[s].to_pandas().assign(split=s) for s in ds.keys()], ignore_index=True)
en["uid"] = np.arange(len(en)); en["label"] = en["label"].map(TW_MAP); en["en"] = en["text"].apply(clean_en)
print(en.groupby("split")["label"].value_counts().unstack())

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup
NLLB = "facebook/nllb-200-distilled-600M"   # CC-BY-NC 4.0, cite Costa-jussa et al. 2022

def translate(texts, tgt, bs=32):
    tk = AutoTokenizer.from_pretrained(NLLB, src_lang="eng_Latn")
    m = AutoModelForSeq2SeqLM.from_pretrained(NLLB, torch_dtype=torch.float16 if DEV == "cuda" else torch.float32).to(DEV).eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tk(texts[i:i+bs], return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEV)
        with torch.no_grad():
            g = m.generate(**b, forced_bos_token_id=tk.convert_tokens_to_ids(tgt), max_new_tokens=128, num_beams=4)
        out += tk.batch_decode(g, skip_special_tokens=True)
    del m; torch.cuda.empty_cache(); return out

cache = f"{OUT}/silver_v2.csv"
if os.path.exists(cache): silver = pd.read_csv(cache, keep_default_na=False)
else:
    parts = []
    for lang, c in [("Hindi", "hin_Deva"), ("Bengali", "ben_Beng")]:
        parts.append(en[["uid", "split", "label", "en"]].assign(lang=lang, comment=translate(en["en"].tolist(), c)))
    silver = pd.concat(parts, ignore_index=True); silver.to_csv(cache, index=False)
print(silver.shape)

from sentence_transformers import SentenceTransformer
labse = SentenceTransformer("sentence-transformers/LaBSE", device=DEV)
a = labse.encode(silver["en"].tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
b = labse.encode(silver["comment"].tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
silver["sim"] = (a * b).sum(1); silver["keep"] = silver["sim"] >= SIM_T
del labse; torch.cuda.empty_cache()

print(silver.groupby("lang")["sim"].describe().round(3))
print("training pairs dropped:", (~silver[silver.split == "train"]["keep"]).mean().round(3))
silver["sim"].hist(bins=40); plt.title("LaBSE similarity, English vs translation"); plt.axvline(SIM_T, c="r")
plt.savefig(f"{OUT}/fig_translation_similarity.png", dpi=200); plt.show()
print(silver.sort_values("sim").head(4)[["en", "comment", "sim"]].to_string())

STARTER = [
 ("जलवायु परिवर्तन सच में बहुत गंभीर समस्या है, पेड़ काटना बंद करो वरना हमारे बच्चे भुगतेंगे", "Favour", "Hindi"),
 ("दिल्ली का प्रदूषण देखकर समझ आता है कि ग्लोबल वार्मिंग कितना खतरनाक है", "Favour", "Hindi"),
 ("global warming bahut serious issue hai, sarkar ko abhi action lena chahiye", "Favour", "Hindi"),
 ("ये सब पश्चिमी देशों का प्रोपेगैंडा है, जलवायु हमेशा से बदलती रही है", "Against", "Hindi"),
 ("ग्लोबल वार्मिंग एक झूठ है, ये बस पैसा कमाने का तरीका है", "Against", "Hindi"),
 ("climate change sirf ek scam hai, pehle bhi garmi sardi hoti thi", "Against", "Hindi"),
 ("वीडियो अच्छा था, चैनल को सब्सक्राइब करो", "None", "Hindi"),
 ("इस वीडियो में कौन सा म्यूजिक है भाई?", "None", "Hindi"),
 ("first comment", "None", "Hindi"),
 ("জলবায়ু পরিবর্তন সত্যিই একটা গুরুতর সমস্যা, এখনই ব্যবস্থা না নিলে বাংলাদেশ তলিয়ে যাবে", "Favour", "Bengali"),
 ("গাছ কাটা বন্ধ করো, নইলে আমাদের ভবিষ্যৎ প্রজন্ম কষ্ট পাবে", "Favour", "Bengali"),
 ("global warming niye ekhon na bhable onek deri hoye jabe", "Favour", "Bengali"),
 ("এসব পশ্চিমা দেশের ষড়যন্ত্র, জলবায়ু আগেও বদলেছে", "Against", "Bengali"),
 ("বিশ্ব উষ্ণায়ন একটা ভাঁওতাবাজি", "Against", "Bengali"),
 ("global warming sob mithya, ager moto i to garom thakto", "Against", "Bengali"),
 ("ভিডিওটা ভালো লেগেছে, চ্যানেলটা সাবস্ক্রাইব করুন", "None", "Bengali"),
 ("এই গানটা কার?", "None", "Bengali"),
 ("প্রথম কমেন্ট", "None", "Bengali"),
]
GOLD_IS_PLACEHOLDER = GOLD_PATH is None
gold = pd.read_csv(GOLD_PATH) if GOLD_PATH else pd.DataFrame(STARTER, columns=["comment", "label", "lang"])
gold = gold.dropna(subset=["comment", "label"]).drop_duplicates("comment").reset_index(drop=True)
assert set(gold["label"]) <= set(LABELS), "labels must be Favour / Against / None"
synth = pd.read_csv(SYNTH_PATH) if SYNTH_PATH else pd.DataFrame(columns=["comment", "label", "lang"])
print("GOLD:", len(gold), "| placeholder:", GOLD_IS_PLACEHOLDER); print(gold.groupby(["lang", "label"]).size().unstack(fill_value=0))
if GOLD_IS_PLACEHOLDER or len(gold) < 150:
    print("\n*** WARNING: gold set is too small for conclusions. Gold numbers below are PRELIMINARY. ***")

# OPTIONAL: collect real comments with the official YouTube Data API (v3), then label them in a sheet.
import requests
def fetch_comments(video_id, api_key, max_n=500):
    rows, tok = [], None
    while len(rows) < max_n:
        r = requests.get("https://www.googleapis.com/youtube/v3/commentThreads",
            params=dict(part="snippet", videoId=video_id, maxResults=100, order="relevance", textFormat="plainText", key=api_key, pageToken=tok)).json()
        for it in r.get("items", []):
            s = it["snippet"]["topLevelComment"]["snippet"]
            rows.append(dict(video=video_id, comment=s["textDisplay"], likes=s["likeCount"]))   # no usernames stored
        tok = r.get("nextPageToken")
        if not tok: break
    return pd.DataFrame(rows)

# Example (set YT_API_KEY first). Then open the CSV in Google Sheets, fill label (Favour/Against/None) and lang (Hindi/Bengali).
# Two annotators per comment: report Cohen's kappa (sklearn.metrics.cohen_kappa_score).
# df = pd.concat([fetch_comments(v, YT_API_KEY) for v in ["VIDEO_ID_1", "VIDEO_ID_2"]]); df["label"] = ""; df["lang"] = ""
# df.to_csv(f"{OUT}/to_label.csv", index=False)

from indic_transliteration import sanscript
SCRIPT_OF = {"Hindi": sanscript.DEVANAGARI, "Bengali": sanscript.BENGALI}

def clean(text):
    t = unicodedata.normalize("NFC", str(text))
    t = re.sub(r"https?://\S+|www\.\S+", " <URL> ", t)
    t = re.sub(r"@\w+", " <USER> ", t)
    t = emoji.demojize(t, delimiters=(" ", " "))
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)
    return re.sub(r"\s+", " ", t).strip()

def to_roman(text, lang):
    t = sanscript.transliterate(str(text), SCRIPT_OF[lang], sanscript.ITRANS)
    t = unicodedata.normalize("NFKD", t)
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    t = re.sub(r"[~^]", "", t)
    for a, b in [("aa", "a"), ("ii", "i"), ("uu", "u")]: t = t.replace(a, b)
    return t

def _rng(text, seed): return random.Random(zlib.crc32(str(text).encode()) + seed)

def add_noise(text, lang=None, p=0.07, seed=0):
    r, out, chars = _rng(text, seed), [], list(str(text))
    i = 0
    while i < len(chars):
        c = chars[i]
        if c.isalpha() and r.random() < p:
            op = r.choice(["drop", "dup", "swap"])
            if op == "dup": out += [c, c]
            elif op == "swap" and i + 1 < len(chars): out += [chars[i + 1], c]; i += 1
            elif op == "drop": pass
            else: out.append(c)
        else: out.append(c)
        i += 1
    return "".join(out)

SUBS = {"जलवायु परिवर्तन": "climate change", "प्रदूषण": "pollution", "पर्यावरण": "environment", "सरकार": "government",
        "বিশ্ব উষ্ণায়ন": "global warming", "জলবায়ু পরিবর্তন": "climate change", "দূষণ": "pollution", "পরিবেশ": "environment", "সরকার": "government"}
def code_mix(text, lang=None, seed=0):
    t = str(text)
    for k, v in SUBS.items(): t = t.replace(k, v)
    return t

def social(text, lang=None, seed=0):
    r = _rng(text, seed); t = str(text).rstrip()
    t += " " + r.choice(["😡😡", "🔥", "🌍", "😭😭", "👏👏", "🤣"])
    if r.random() < 0.5: t += r.choice([" http://youtu.be/xyz", " @user"])
    if t and r.random() < 0.5 and t[0].isalpha(): t = t[0] * 3 + t[1:]
    return t

PERTS = {"roman": to_roman, "noise": add_noise, "mix": code_mix, "social": social}

def prep(texts, cfg):
    return [clean(t) if cfg.get("clean", True) else str(t).strip() for t in texts]

# quick self test
for lg, s in [("Hindi", "जलवायु परिवर्तन बहुत गंभीर है"), ("Bengali", "জলবায়ু পরিবর্তন গুরুতর সমস্যা")]:
    print(lg, "|", to_roman(s, lg), "|", code_mix(s), "|", add_noise(s), "|", social(s))

# Training pool (always from the official TweetEval TRAIN split) and evaluation sets
s_train = silver[silver.split == "train"].copy()
roman_pool = s_train.sample(frac=ROMAN_FRAC, random_state=0).copy()
roman_pool["comment"] = [to_roman(t, l) for t, l in zip(roman_pool["comment"], roman_pool["lang"])]

def make_train(cfg):
    d = s_train[s_train.keep] if cfg.get("filter", True) else s_train
    parts = [d[["comment", "label", "lang"]]]
    if cfg.get("roman_aug", True):
        r = roman_pool[roman_pool.keep] if cfg.get("filter", True) else roman_pool
        parts.append(r[["comment", "label", "lang"]])
    if len(synth): parts.append(synth[["comment", "label", "lang"]])
    return pd.concat(parts, ignore_index=True)

EVAL_RAW = {"val": silver[silver.split == "validation"][["comment", "label", "lang"]].reset_index(drop=True),
            "silver_test": silver[silver.split == "test"][["comment", "label", "lang"]].reset_index(drop=True),
            "gold": gold[["comment", "label", "lang"]].reset_index(drop=True)}
for base in ["silver_test", "gold"]:
    for pn, fn in PERTS.items():
        d = EVAL_RAW[base].copy(); d["comment"] = [fn(t, l) for t, l in zip(d["comment"], d["lang"])]
        EVAL_RAW[f"{base}|{pn}"] = d
HIDDEN = None
if HIDDEN_TEST:
    HIDDEN = pd.read_csv(HIDDEN_TEST, dtype=str, keep_default_na=False).rename(columns={"text": "comment", "Id": "ID"}); EVAL_RAW["hidden"] = HIDDEN.assign(label="None", lang="Hindi")[["comment", "label", "lang"]]
Y = {k: v["label"].map(L2I).values for k, v in EVAL_RAW.items() if k != "hidden"}
print({k: len(v) for k, v in EVAL_RAW.items()}); print("train rows (default cfg):", len(make_train({})))

def script_counts(t):
    return (len(re.findall(r"[\u0900-\u097F]", t)), len(re.findall(r"[\u0980-\u09FF]", t)), len(re.findall(r"[A-Za-z]", t)))
def describe(df, name):
    d = df.copy(); sc = d["comment"].astype(str).apply(script_counts); d["dev"], d["ben"], d["lat"] = zip(*sc)
    tot = (d.dev + d.ben + d.lat).clip(lower=1)
    d["romanised"] = d.lat / tot > 0.8; d["mixed"] = (np.minimum(d.lat, d.dev + d.ben) / tot) > 0.1
    d["tokens"] = d["comment"].astype(str).str.split().str.len()
    print(f"\n=== {name}: n={len(d)} ===")
    print((d["label"].value_counts(normalize=True) * 100).round(1).to_dict(), "| duplicates:", d["comment"].duplicated().sum())
    print("tokens mean/median:", round(d.tokens.mean(), 1), d.tokens.median(), "| romanised:", round(d.romanised.mean(), 3), "| code mixed:", round(d.mixed.mean(), 3))
    print(d.groupby(["lang", "label"]).size().unstack(fill_value=0).to_string())
for n in ["val", "silver_test", "gold"]: describe(EVAL_RAW[n], n)
describe(make_train({}), "TRAIN (default config)")

fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
for a_, (n, d) in zip(ax, [("train", make_train({})), ("silver_test", EVAL_RAW["silver_test"]), ("gold", EVAL_RAW["gold"])]):
    d["label"].value_counts().reindex(LABELS).fillna(0).plot.bar(ax=a_, title=n, color=["#3b7", "#d54", "#999"])
plt.tight_layout(); plt.savefig(f"{OUT}/fig_class_distribution.png", dpi=200); plt.show()

# tokenizer fertility
smp = EVAL_RAW["silver_test"]["comment"].sample(300, random_state=0).tolist()
for m in ["google/muril-base-cased", "xlm-roberta-base"]:
    tk = AutoTokenizer.from_pretrained(m); print(m, "subwords per word:", round(np.mean([len(tk.tokenize(t)) / max(1, len(t.split())) for t in smp]), 2))

# class discriminative words (chi2) on the training pool
d = make_train({"roman_aug": False}); cv = CountVectorizer(token_pattern=r"[\u0900-\u097F\u0980-\u09FFA-Za-z]+", min_df=3)
X = cv.fit_transform(d["comment"]); names = cv.get_feature_names_out()
for lab in LABELS:
    sc, _ = chi2(X, (d["label"] == lab).astype(int)); print(lab, list(names[np.argsort(-np.nan_to_num(sc))[:12]]))

def macro_f1(y, p): return f1_score(y, p, average="macro", labels=[0, 1, 2], zero_division=0)

def boot_ci(y, p, n=1000, seed=0):
    r = np.random.RandomState(seed); idx = r.randint(0, len(y), (n, len(y)))
    s = [macro_f1(y[i], p[i]) for i in idx]; return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))

def paired_boot(y, pa, pb, n=2000, seed=0):
    """Return mean F1 difference (a minus b) and one sided p-value for 'a is not better than b'."""
    r = np.random.RandomState(seed); idx = r.randint(0, len(y), (n, len(y)))
    diff = np.array([macro_f1(y[i], pa[i]) - macro_f1(y[i], pb[i]) for i in idx]); return float(diff.mean()), float((diff <= 0).mean())

def ece(probs, y, bins=10):
    conf, pred = probs.max(1), probs.argmax(1); acc = (pred == y).astype(float); e = 0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)

# sanity test of the metric code
_y = np.array([0, 1, 2, 0, 1, 2] * 10); _p = _y.copy(); _p[:6] = (_p[:6] + 1) % 3
print("macro F1", round(macro_f1(_y, _p), 3), "CI", boot_ci(_y, _p), "paired", paired_boot(_y, _y, _p))

NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"   # labels: 0 entailment, 1 neutral, 2 contradiction
NLI_PERM = np.array([0, 2, 1])   # our order (Favour, Against, None) <-> NLI order; self inverse
BASE = dict(clean=True, filter=True, roman_aug=True, pair=True, weighted=True, epochs=EPOCHS, lr=2e-5, bs=16)

class DS(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tok, cfg, maxlen=128):
        texts = list(texts)
        if cfg.get("llm"):          enc = tok([f"Claim: {CLAIM}\nComment: {t}\nStance:" for t in texts], truncation=True, max_length=maxlen + 40)
        elif not cfg["pair"]:       enc = tok(texts, truncation=True, max_length=maxlen)
        elif cfg.get("nli"):        enc = tok(texts, [CLAIM] * len(texts), truncation=True, max_length=maxlen)   # premise = comment, hypothesis = claim
        else:                       enc = tok([CLAIM] * len(texts), texts, truncation=True, max_length=maxlen)   # claim [SEP] comment
        self.enc, self.y = enc, labels
    def __len__(self): return len(self.enc["input_ids"])
    def __getitem__(self, i):
        d = {k: v[i] for k, v in self.enc.items()}
        if self.y is not None: d["labels"] = int(self.y[i])
        return d

@torch.no_grad()
def predict(model, tok, texts, cfg, bs=64):
    model.eval(); out = []
    for b in torch.utils.data.DataLoader(DS(texts, None, tok, cfg), batch_size=bs, collate_fn=DataCollatorWithPadding(tok)):
        b = {k: v.to(DEV) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
            lg = model(**b).logits.float()
        out.append(torch.softmax(lg, -1).cpu().numpy())
    p = np.concatenate(out); return p[:, NLI_PERM] if cfg.get("nli") else p

def fit_predict(cfg, seed, tr_df, eval_texts, keep=False):
    set_seed(seed); name = cfg["model"]
    tok = AutoTokenizer.from_pretrained(name, use_fast=not cfg.get("slow_tok", False))
    if cfg.get("llm"):
        from peft import LoraConfig, get_peft_model
        tok.pad_token = tok.pad_token or tok.eos_token; tok.padding_side = "right"
        model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=3, torch_dtype=torch.float16)
        model.config.pad_token_id = tok.pad_token_id
        model = get_peft_model(model, LoraConfig(task_type="SEQ_CLS", r=16, lora_alpha=32, lora_dropout=0.05,
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()      # trainable LoRA + head weights in fp32
            else:
                p.data = p.data.half()       # frozen base weights stay fp16
    else:
        model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=3, ignore_mismatched_sizes=True)
        model = model.float()   # some checkpoints (mDeBERTa) are stored in fp16; AMP needs fp32 master weights
    model.to(DEV)
    y = tr_df["label"].map(L2I).values; ymap = NLI_PERM if cfg.get("nli") else np.arange(3)
    if cfg["epochs"] > 0:
        ds_ = DS(prep(tr_df["comment"], cfg), ymap[y], tok, cfg)
        dl = torch.utils.data.DataLoader(ds_, batch_size=cfg["bs"], shuffle=True, collate_fn=DataCollatorWithPadding(tok))
        cnt = np.bincount(y, minlength=3); w = len(y) / (3 * np.maximum(cnt, 1)) if cfg["weighted"] else np.ones(3)
        wt = torch.tensor(w[np.argsort(ymap)] if cfg.get("nli") else w, dtype=torch.float, device=DEV)
        lossf = torch.nn.CrossEntropyLoss(weight=wt)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.01)
        sch = get_linear_schedule_with_warmup(opt, int(0.1 * len(dl) * cfg["epochs"]), len(dl) * cfg["epochs"])
        scaler = torch.amp.GradScaler("cuda", enabled=(DEV == "cuda")); best, best_state = -1, None
        for ep in range(cfg["epochs"]):
            model.train(); tot = 0
            for b in dl:
                b = {k: v.to(DEV) for k, v in b.items()}; lab = b.pop("labels")
                with torch.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                    loss = lossf(model(**b).logits.float(), lab)
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); sch.step(); tot += loss.item()
            vf1 = macro_f1(Y["val"], predict(model, tok, eval_texts["val"], cfg).argmax(1))
            print(f"  [{name.split('/')[-1]} seed {seed}] epoch {ep+1} loss {tot/len(dl):.3f} val macroF1 {vf1:.3f}")
            if vf1 > best: best, best_state = vf1, {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in best_state: p.copy_(best_state[n].to(p.device))
    res = {k: predict(model, tok, v, cfg) for k, v in eval_texts.items()}
    if keep: return res, model, tok
    del model; torch.cuda.empty_cache(); return res

def run_cfg(name, cfg, seeds=None):
    seeds = seeds or SEEDS
    if cfg["epochs"] == 0: seeds = seeds[:1]   # zero shot needs no training, so one run is enough
    for s in seeds:
        f = f"{OUT}/probs/{name}__{s}.npz"
        if os.path.exists(f) and set(k.replace("~", "|") for k in np.load(f).files) >= set(EVAL_RAW): continue
        t0 = time.time(); texts = {k: prep(v["comment"], cfg) for k, v in EVAL_RAW.items()}
        res = fit_predict(cfg, s, make_train(cfg), texts)
        np.savez_compressed(f, **{k.replace("|", "~"): v for k, v in res.items()}); print(f"{name} seed {s} done in {time.time()-t0:.0f}s")

def load_probs(name):
    out = collections.defaultdict(list)
    for f in sorted(os.listdir(f"{OUT}/probs")):
        if f.startswith(name + "__"):
            z = np.load(f"{OUT}/probs/{f}")
            for k in z.files: out[k.replace("~", "|")].append(z[k])
    return out

def run_tfidf(name="tfidf_lr", cfg=BASE):
    tr = make_train(cfg); vec = make_union(TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                                           TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True))
    X = vec.fit_transform(prep(tr["comment"], cfg)); clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=3).fit(X, tr["label"].map(L2I))
    res = {k: clf.predict_proba(vec.transform(prep(v["comment"], cfg))) for k, v in EVAL_RAW.items()}
    np.savez_compressed(f"{OUT}/probs/{name}__0.npz", **{k.replace("|", "~"): v for k, v in res.items()})
run_tfidf()
print("baseline done")

MAIN = {
 "xlmr_pair":   {**BASE, "model": "xlm-roberta-base"},
 "muril_pair":  {**BASE, "model": "google/muril-base-cased"},
 "mdeberta_nli_zeroshot": {**BASE, "model": NLI_MODEL, "nli": True, "slow_tok": True, "epochs": 0},
 "mdeberta_nli_ft":       {**BASE, "model": NLI_MODEL, "nli": True, "slow_tok": True},
}
ABL = {
 "xlmr_single":      {**MAIN["xlmr_pair"], "pair": False},          # RQ2: no claim in the input
 "xlmr_noclean":     {**MAIN["xlmr_pair"], "clean": False},
 "xlmr_nofilter":    {**MAIN["xlmr_pair"], "filter": False},        # RQ4: no LaBSE filter
 "xlmr_noromanaug":  {**MAIN["xlmr_pair"], "roman_aug": False},
 "xlmr_unweighted":  {**MAIN["xlmr_pair"], "weighted": False},
}
if RUN_LLM: MAIN["qwen_lora"] = {**BASE, "model": "Qwen/Qwen2.5-1.5B-Instruct", "llm": True, "bs": 8, "lr": 1e-4}

for n, c in MAIN.items(): run_cfg(n, c)
if RUN_ABLATIONS:
    for n, c in ABL.items(): run_cfg(n, c)
json.dump({"MAIN": MAIN, "ABL": ABL, "seeds": SEEDS, "SIM_T": SIM_T, "ROMAN_FRAC": ROMAN_FRAC, "nllb": NLLB}, open(f"{OUT}/run_config.json", "w"), indent=1)

def table(names, ev):
    rows = []
    for n in names:
        P = load_probs(n)
        if ev not in P: continue
        y = Y[ev]; per = [macro_f1(y, p.argmax(1)) for p in P[ev]]; pm = np.mean(P[ev], 0); pr = pm.argmax(1); lo, hi = boot_ci(y, pr)
        rows.append(dict(model=n, f1_mean=round(np.mean(per), 4), f1_std=round(np.std(per), 4), f1_ci=f"[{lo:.3f}, {hi:.3f}]",
                         accuracy=round(accuracy_score(y, pr), 4), ece=round(ece(pm, y), 3)))
    return pd.DataFrame(rows)

ALL = ["tfidf_lr"] + list(MAIN) + (list(ABL) if RUN_ABLATIONS else [])
res_gold = table(ALL, "gold"); res_silver = table(ALL, "silver_test")
print("GOLD (real comments, transfer from translated data)" + ("  *** PRELIMINARY: placeholder/small gold ***" if GOLD_IS_PLACEHOLDER or len(gold) < 150 else ""))
display(res_gold); print("SILVER TEST (translated TweetEval test, in distribution)"); display(res_silver)
res_gold.to_csv(f"{OUT}/results_gold.csv", index=False); res_silver.to_csv(f"{OUT}/results_silver_test.csv", index=False)
print(res_gold.to_latex(index=False))

members = [m for m in ["xlmr_pair", "muril_pair", "mdeberta_nli_ft", "qwen_lora"] if load_probs(m)]
Pm = {m: {k: np.mean(v, 0) for k, v in load_probs(m).items()} for m in members}
wts = np.array([macro_f1(Y["val"], Pm[m]["val"].argmax(1)) for m in members]); wts = wts / wts.sum()
for nm, w in [("ens_soft", np.ones(len(members)) / len(members)), ("ens_weighted", wts)]:
    res = {k: sum(wi * Pm[m][k] for wi, m in zip(w, members)) for k in EVAL_RAW}
    np.savez_compressed(f"{OUT}/probs/{nm}__0.npz", **{k.replace("|", "~"): v for k, v in res.items()})
print("ensemble members:", members, "weights:", wts.round(3))

ALL2 = ["tfidf_lr"] + members + ["ens_soft", "ens_weighted"]
for ev in ["gold", "silver_test"]:
    print("\n", ev); display(table(ALL2, ev))
    y = Y[ev]; get = lambda n: np.mean(load_probs(n)[ev], 0).argmax(1)
    for a_, b_ in [("ens_weighted", "tfidf_lr"), ("ens_weighted", members[0]), ("mdeberta_nli_ft", "xlmr_pair")]:
        if a_ in ALL2 + members and b_ in ALL2 + members:
            d, p = paired_boot(y, get(a_), get(b_)); print(f"  {a_} minus {b_}: dF1={d:+.3f}  p(not better)={p:.3f}")

rows = []
for n in ["tfidf_lr", "xlmr_pair", "muril_pair", "mdeberta_nli_ft", "ens_weighted"]:
    P = load_probs(n)
    if not P: continue
    for base in ["silver_test", "gold"]:
        f0 = macro_f1(Y[base], np.mean(P[base], 0).argmax(1))
        for pn in PERTS:
            f1_ = macro_f1(Y[f"{base}|{pn}"], np.mean(P[f"{base}|{pn}"], 0).argmax(1))
            rows.append(dict(model=n, data=base, perturbation=pn, clean_f1=round(f0, 3), perturbed_f1=round(f1_, 3), drop=round(f0 - f1_, 3)))
rob = pd.DataFrame(rows); rob.to_csv(f"{OUT}/results_robustness.csv", index=False)
piv = rob[rob.data == "silver_test"].pivot(index="model", columns="perturbation", values="drop"); display(piv)
plt.figure(figsize=(5.5, 3)); plt.imshow(piv.values, cmap="Reds"); plt.xticks(range(piv.shape[1]), piv.columns); plt.yticks(range(piv.shape[0]), piv.index)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]): plt.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
plt.title("Macro F1 drop (silver test)"); plt.colorbar(); plt.tight_layout(); plt.savefig(f"{OUT}/fig_robustness.png", dpi=200); plt.show()

BEST = "ens_weighted"; P = {k: v[0] for k, v in load_probs(BEST).items()}
NEG = r"नहीं|नही|मत\b|\bna\b|nahi|nahin|না\b|নি\b|নেই|\bnei\b|\bnot\b|\bno\b"
def tags(df):
    t = df["comment"].astype(str); sc = t.apply(script_counts); lat = np.array([s[2] for s in sc]); nat = np.array([s[0] + s[1] for s in sc])
    return pd.DataFrame({"question": t.str.contains(r"\?|\u061f"), "short(<=3 tokens)": t.str.split().str.len() <= 3, "negation_cue": t.str.contains(NEG, case=False, regex=True),
                         "romanised": lat / np.maximum(1, lat + nat) > 0.8, "has_emoji": t.apply(lambda x: emoji.emoji_count(x) > 0), "has_url_or_mention": t.str.contains(r"http|@\w+")})
rows, errs = [], []
for ev in ["silver_test", "gold"]:
    d = EVAL_RAW[ev].copy(); d["pred"] = [LABELS[i] for i in P[ev].argmax(1)]; d["wrong"] = d["label"] != d["pred"]; tg = tags(d)
    for lg in d["lang"].unique(): rows.append(dict(data=ev, slice=f"lang={lg}", n=int((d.lang == lg).sum()), macroF1=round(macro_f1(Y[ev][(d.lang == lg).values], P[ev].argmax(1)[(d.lang == lg).values]), 3)))
    for c in tg.columns:
        m = tg[c].values
        if m.sum() > 0: rows.append(dict(data=ev, slice=c, n=int(m.sum()), macroF1=round(macro_f1(Y[ev][m], P[ev].argmax(1)[m]), 3), error_rate=round(d.wrong[m].mean(), 3)))
    errs.append(pd.concat([d[d.wrong], tg[d.wrong.values]], axis=1).assign(set=ev))
sl = pd.DataFrame(rows); display(sl); sl.to_csv(f"{OUT}/results_slices.csv", index=False)
err = pd.concat(errs); err["error_type"] = ""   # fill manually: sarcasm / implicit stance / None-vs-Favour / noisy translation / label noise
err.to_csv(f"{OUT}/errors_to_annotate.csv", index=False); print(len(err), "errors saved. Annotate error_type by hand for the report.")

for ev in ["silver_test", "gold"]:
    cm = confusion_matrix(Y[ev], P[ev].argmax(1), labels=[0, 1, 2]); print(ev, "confusion matrix (rows true, cols pred):", LABELS); print(cm)
    print(classification_report(Y[ev], P[ev].argmax(1), target_names=LABELS, zero_division=0))

XAI_CFG = MAIN["xlmr_pair"]
_, xmodel, xtok = fit_predict(XAI_CFG, SEEDS[0], make_train(XAI_CFG), {"val": prep(EVAL_RAW["val"]["comment"], XAI_CFG)}, keep=True)

def occlusion(text, topk=5):
    words = clean(text).split(); base = predict(xmodel, xtok, [" ".join(words)], XAI_CFG)[0]; c = int(base.argmax())
    var = [" ".join(words[:i] + words[i+1:]) for i in range(len(words))]
    drops = base[c] - predict(xmodel, xtok, var, XAI_CFG)[:, c]
    return LABELS[c], float(base[c]), sorted(zip(words, drops.round(3)), key=lambda x: -x[1])[:topk]

demo = EVAL_RAW["gold"].sample(min(8, len(EVAL_RAW["gold"])), random_state=1)
for t, y_ in zip(demo["comment"], demo["label"]):
    lab, pr, top = occlusion(t); print(f"TRUE={y_:8s} PRED={lab:8s} ({pr:.2f}) | {t[:90]}\n    key words: {top}")
del xmodel; torch.cuda.empty_cache()

if RUN_GOLD_CV:
    from sklearn.model_selection import StratifiedKFold
    cfg = MAIN["xlmr_pair"]; oof = np.zeros((len(gold), 3)); g = EVAL_RAW["gold"]
    for k, (tr_i, te_i) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(g, g["label"])):
        extra = pd.concat([g.iloc[tr_i]] * 5, ignore_index=True)      # upweight real data x5
        res = fit_predict(cfg, SEEDS[0], pd.concat([make_train(cfg), extra], ignore_index=True),
                          {"val": prep(EVAL_RAW["val"]["comment"], cfg), "fold": prep(g.iloc[te_i]["comment"], cfg)})
        oof[te_i] = res["fold"]
    zero = np.mean(load_probs("xlmr_pair")["gold"], 0)
    print("gold macro F1  zero gold:", round(macro_f1(Y["gold"], zero.argmax(1)), 3), "| + gold CV:", round(macro_f1(Y["gold"], oof.argmax(1)), 3))
else: print("RUN_GOLD_CV is False")

if HIDDEN is not None:
    ph = {k: v[0] for k, v in load_probs("ens_weighted").items()}["hidden"]
    pd.DataFrame({"Id": HIDDEN["ID"], "label": [LABELS[i] for i in ph.argmax(1)]}).to_csv(f"{OUT}/output_{GROUP_ID}.csv", index=False)
    print(f"output_{GROUP_ID}.csv written")
else: print("No hidden test set yet. Set HIDDEN_TEST and re-run sections 1.3 to 6 (cached models are re-used where possible).")
import transformers, sklearn
json.dump({"torch": torch.__version__, "transformers": transformers.__version__, "sklearn": sklearn.__version__, "seeds": SEEDS, "epochs": EPOCHS,
           "gold_rows": len(gold), "gold_placeholder": GOLD_IS_PLACEHOLDER}, open(f"{OUT}/environment.json", "w"), indent=1)
print(sorted(os.listdir(OUT)))

EXPORT = False                      # set True for the final run
HF_REPO = None                      # e.g. "your-username/indic-climate-stance"; needs HF_TOKEN in Kaggle secrets
EXPORT_DIR = f"{OUT}/export"
EXPORT_MEMBERS = ["xlmr_pair", "muril_pair", "mdeberta_nli_ft"]   # same members as the soft vote ensemble in the report

if EXPORT:
    os.makedirs(EXPORT_DIR, exist_ok=True); meta = []
    for n in EXPORT_MEMBERS:
        cfg = MAIN[n]
        _, model, tok = fit_predict(cfg, 42, make_train(cfg), {"val": prep(EVAL_RAW["val"]["comment"], cfg)}, keep=True)
        d = f"{EXPORT_DIR}/{n}"; model.half().save_pretrained(d); tok.save_pretrained(d)
        meta.append(dict(dir=n, nli=bool(cfg.get("nli")), slow_tok=bool(cfg.get("slow_tok")), base=cfg["model"]))
        del model; torch.cuda.empty_cache(); print("saved", d)
    json.dump(dict(claim=CLAIM, labels=LABELS, members=meta, weights=[1 / len(meta)] * len(meta)), open(f"{EXPORT_DIR}/ensemble.json", "w"), indent=1)
    if HF_REPO:
        from huggingface_hub import HfApi
        from kaggle_secrets import UserSecretsClient
        api = HfApi(token=UserSecretsClient().get_secret("HF_TOKEN"))
        api.create_repo(HF_REPO, private=True, exist_ok=True); api.upload_folder(folder_path=EXPORT_DIR, repo_id=HF_REPO)
        print("uploaded to", HF_REPO)
else:
    print("EXPORT is False")

