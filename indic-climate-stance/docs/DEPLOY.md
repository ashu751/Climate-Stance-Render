# Deploying on Render

The app runs on Render. The trained weights (about 1.7 GB for three models) live in a **private Hugging Face model repo that is used only as file storage**; the app downloads them on startup using `MODEL_REPO` and `HF_TOKEN`. GitHub cannot hold files that large, and Render has no upload button for them, so this is the simplest route.

## Which Render plan
| Plan | RAM / CPU | Cost (Render pricing page) | Use it for |
| --- | --- | --- | --- |
| Free, Starter | 512 MB | free / $7 per month | does **not** fit these models |
| **Standard** (`1c-2g`) | 2 GB / 1 CPU | $25 per month | the default here: models load one at a time |
| Pro (`2c-4g`) | 4 GB / 2 CPU | $85 per month | fast single predictions, all models resident |
Check the pricing page before you pay. Render bills by usage time, so as far as I know a few days costs a few dollars. Suspend or delete the service after your evaluation.

## Steps
1. **Weights in Hugging Face** (README section 1). Create a token at huggingface.co/settings/tokens with read access.
2. **GitHub:** push the latest code. Everything must be committed, including `Dockerfile`, `requirements-serve.txt`, `src/`, `app/`.
3. **Render dashboard:** New, Web Service, connect `ashu751/Climate-Stance`.
   * Root Directory: `indic-climate-stance` (leave empty if you moved the code to the repo root)
   * Language / Runtime: **Docker**
   * Instance type: **Standard**
   * Health Check Path: `/health`
   * Environment variables: `MODEL_REPO` = `your-username/indic-climate-stance`, `HF_TOKEN` = your token, `GROUP_ID` = your group id, `STANCE_SEQUENTIAL` = `1`, `STANCE_DTYPE` = `fp32`
4. Create the service. The first build takes several minutes. The page opens as soon as the service is up, while the weights download in the background: `/health` shows `"status": "loading"`, then `"ready"`. Predictions return 503 until it says ready.
5. Your link is `https://<service-name>.onrender.com`. Test:
   ```bash
   curl https://<service-name>.onrender.com/health
   curl -X POST https://<service-name>.onrender.com/predict -H 'Content-Type: application/json' -d '{"text":"ग्लोबल वार्मिंग एक झूठ है"}'
   ```
   Then upload a small CSV on the web page.

## Behaviour and tuning
* **Sequential mode (`STANCE_SEQUENTIAL=1`)**: each request loads the three models one after another and frees them. Peak memory is about one model. The cost is speed: a single comment can take roughly 10 to 30 seconds, and a 1,000 row file a few minutes on 1 CPU. Warn the evaluator or run a small file first.
* **Out of memory crash** (Render logs show the instance restarting): set `STANCE_DTYPE=bf16`. This halves memory but can change a few borderline predictions.
* **Fast demo**: switch the plan to Pro, set `STANCE_SEQUENTIAL=0` and `STANCE_DTYPE=bf16`. All three models stay in memory and a comment takes about a second.
* The submitted `output_<group_id>.csv` should come from one fixed setup. Generate it with `predict.py` (fp32) and use the web app to show that the deployed model works on new data.
* Free and Starter instances are not an option for the full ensemble; if you must stay cheap, deploy a single member by uploading only that folder and an `ensemble.json` that lists just it.
