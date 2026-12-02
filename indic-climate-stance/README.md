# Stance Detection on Hindi and Bengali Climate Comments

CSET346 Natural Language Processing, final evaluation. Classifies a YouTube comment (Hindi, Bengali, or their romanised forms) as **Favour**, **Against** or **None** toward the claim *"Climate change and global warming is a serious concern."* Metric: macro F1.

Team: Ashutosh Kumar Singh (S24CSEU0706), Vedansh Sharma (S24CSEU2381), Jaiveer Saharan (S24CSEU1132), Rudraksh Singh Bargali (S24CSEU0380), Shivam Shrivastav (S24CSEU0507)

![architecture](docs/architecture.png)

## Model in one paragraph
Three fine tuned transformers read the claim together with the comment: XLM-R base, MuRIL base and mDeBERTa-v3 (XNLI checkpoint, stance framed as NLI). Their softmax outputs are averaged (soft vote) and the arg max is the label. Training data is TweetEval `stance_climate` translated to Hindi and Bengali with NLLB-200, filtered with LaBSE and extended with romanised copies. Details and all numbers: `docs/DATASET_AND_DISCLOSURE.md`.

## Repository layout
```
predict.py                    input.csv -> output_<group_id>.csv   (the evaluation entry point)
app/main.py                   FastAPI service: web page, JSON API, CSV upload
src/stance/                   preprocessing + ensemble inference (shared by predict.py and the app)
notebooks/stance_pipeline.ipynb   full experiment notebook (data build, training, ablations, robustness, export)
scripts/train_pipeline.py     the same pipeline as a plain script (generated from the notebook)
scripts/make_architecture_diagram.py   draws docs/architecture.png
docs/                         architecture diagram, dataset statistics and disclosures, paper checklist, deploy notes
Dockerfile, render.yaml       container and Render blueprint
requirements.txt              full environment      requirements-serve.txt   serving only
```

## 1. Train and export (Kaggle, GPU on, Internet on)
1. Upload `notebooks/stance_pipeline.ipynb` to Kaggle. Set `FAST = False` in section 0 for the final run (3 seeds, 5 epochs), or keep `True` for a quick run.
2. Run all cells. This builds the dataset (translation is cached in `silver_v2.csv`), trains every model and writes the result tables.
3. In section 10 set `EXPORT = True` and `HF_REPO = "your-username/indic-climate-stance"`, add a Kaggle secret named `HF_TOKEN` (Hugging Face token with write access) and run the cell. It retrains the three ensemble members once, saves them in half precision with `ensemble.json`, and uploads the folder to a private Hugging Face model repo. Without `HF_REPO` the folder is left in `/kaggle/working/export` for download.

## 2. Generate the evaluation file locally
```bash
pip install -r requirements.txt
python predict.py --input input.csv --group-id <group_id> --model your-username/indic-climate-stance
# private repo: export HF_TOKEN=... first. A local folder also works: --model models/export
```
Writes `output_<group_id>.csv` with columns `Id,label`. The script checks that IDs match the input exactly and in the same order, and that every label is one of Favour, Against, None. `--mock` exists only to test the wiring and is not a real model.

The same thing happens inside the notebook when `HIDDEN_TEST` points to `input.csv` and `GROUP_ID` is set (section 9).

## 3. Run the web app
```bash
export MODEL_REPO=your-username/indic-climate-stance GROUP_ID=<group_id>   # plus HF_TOKEN if private
uvicorn app.main:app --port 7860
```
Open http://localhost:7860. API:
```bash
curl -X POST $URL/predict -H 'Content-Type: application/json' -d '{"text": "जलवायु परिवर्तन बहुत गंभीर समस्या है"}'
curl -X POST "$URL/predict_csv?group_id=<group_id>" -F file=@input.csv -o output_<group_id>.csv
```
Other endpoints: `GET /health`, `POST /predict_batch`, interactive docs at `/docs`.

## 4. Deploy (Render)
Docker web service on Render, weights stored in a private Hugging Face model repo and downloaded at startup. Plans, environment variables and troubleshooting: `docs/DEPLOY.md`. The 3 model ensemble needs a paid instance with at least 2 GB RAM (Standard); the free 512 MB instance is too small.

## Results (translated TweetEval test, 338 comments, seed 42, 3 epochs)
| Model | Macro F1 [95% CI] | Accuracy |
| --- | --- | --- |
| TF-IDF + Logistic Regression | 0.428 [0.387, 0.464] | 0.698 |
| XLM-R base | 0.497 [0.459, 0.532] | 0.778 |
| MuRIL base | 0.471 [0.435, 0.506] | 0.737 |
| mDeBERTa NLI, zero shot | 0.180 [0.150, 0.209] | 0.275 |
| mDeBERTa NLI, fine tuned | 0.527 [0.475, 0.581] | 0.772 |
| Ensemble (soft vote) | 0.497 [0.461, 0.532] | 0.769 |

Known limitation: the Against class is under 4% of the training data and the ensemble recovers none of it on the translated test set. Training data is machine translated, so scores on real YouTube comments can differ from the table.
