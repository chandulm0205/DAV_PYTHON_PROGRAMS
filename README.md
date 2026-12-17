# ✈️ FlyPredict

A flight-delay analytics and prediction dashboard built with Python, scikit-learn, Plotly and Streamlit.

- **Overview**: key numbers and headline charts
- **Delay analytics**: delays by airline, airport, hour, weekday, month, weather and route
- **Predict a flight**: pick a route, time and weather and get the chance of a 15+ minute delay, the expected delay in minutes, and "what if" charts (best departure hour, other airlines)
- **Model performance**: accuracy, ROC-AUC, confusion matrix and what drives the predictions
- **Data explorer**: filter and download a sample of the data

> **About the data:** `data/flights.csv` is **synthetic** (60,000 generated flights between 14 Indian airports on fictional airlines). It shows realistic patterns but is not real operational data. See [Using real data](#using-real-data) to swap it.

---

## Project structure

```
FlyPredict/
├── app.py                        ← the Streamlit dashboard (main file)
├── flypredict_utils.py           ← shared feature code used by the app and training
├── requirements.txt              ← Python libraries Streamlit Cloud installs
├── README.md                     ← this guide
├── .gitignore                    ← keeps secrets and junk out of GitHub
├── .streamlit/config.toml        ← colour theme (no secrets)
├── data/
│   ├── flights.csv               ← full dataset (3.8 MB), used for training and the notebook
│   ├── flights_sample.csv        ← 3,000-row sample shown in "Data explorer"
│   └── analytics/                ← small precomputed summaries the dashboard reads
├── models/
│   ├── flight_model.pkl          ← trained classifier + regressor
│   └── preprocessing_pipeline.pkl← fitted preprocessing pipeline
├── notebooks/
│   ├── FlyPredict_DAV_Project.ipynb   ← full analysis (already run, outputs included)
│   └── requirements-notebook.txt
└── scripts/                      ← rebuild everything from scratch (optional)
    ├── generate_dataset.py
    ├── train_model.py
    └── build_analytics.py
```

No `packages.txt` is needed: every dependency installs with `pip`, so nothing special has to be set up on the server.

**Why does the app not load the full dataset?** The deployed dashboard reads only tiny summary files in `data/analytics/` (a few KB each), so it starts fast and uses little memory. The full `flights.csv` is only for training and the notebook.

---

# Beginner's deployment guide

You need: a free [GitHub](https://github.com) account and a free [Streamlit Community Cloud](https://share.streamlit.io/) account (you sign in to it *with* GitHub). No command line is required.

## Part 1: Put the project on GitHub

1. **Extract the ZIP.** Right-click `FlyPredict.zip` → *Extract All* (Windows) or double-click it (Mac). Open the extracted `FlyPredict` folder. You should see `app.py` directly inside it.
2. **Create or log in to GitHub** at <https://github.com>.
3. **Create the repository.**
   1. Click the **+** at the top right → **New repository**.
   2. Repository name: **`FlyPredict`**
   3. Choose **Public** (Streamlit's free plan deploys from public repositories).
   4. Leave "Add a README", ".gitignore" and "license" **unchecked**, because the project already has them.
   5. Click **Create repository**.
4. **Upload the files.**
   1. On the new empty repository page, click **uploading an existing file**.
   2. Open the extracted `FlyPredict` folder, press `Ctrl+A` (`Cmd+A` on Mac) to select **everything inside it**, and drag it all into the browser window. Drag the *contents*, not the outer folder, so `app.py` ends up at the top level.
   3. Wait for every file to finish uploading, then click **Commit changes**.
   4. Hidden files: `.gitignore` and `.streamlit/config.toml` start with a dot, and on a Mac they are hidden in Finder (press `Cmd+Shift+.` to show them). The app works without them, but upload them if you can.
5. **Check the result.** The repository's front page should list `app.py`, `requirements.txt`, `README.md`, `flypredict_utils.py` and the folders `data`, `models`, `notebooks`, `scripts` (and `.streamlit`). If you instead see a single `FlyPredict` folder, the files are nested one level too deep: delete the repository and upload again, dragging the *contents*.

<details>
<summary>Prefer the command line or GitHub Desktop?</summary>

```bash
cd FlyPredict
git init
git add .
git commit -m "Initial FlyPredict commit"
git branch -M main
git remote add origin https://github.com/<your-username>/FlyPredict.git
git push -u origin main
```
With **GitHub Desktop**: *File → Add local repository* → choose the folder → *Publish repository* (untick "Keep this code private").
</details>

## Part 2: Deploy on Streamlit Community Cloud

1. Go to **<https://share.streamlit.io/>**.
2. Click **Continue with GitHub** and sign in. Approve Streamlit's request to read your repositories.
3. Click **Create app** (or **New app**) and choose to deploy from an existing GitHub repository.
4. **Repository:** select `<your-username>/FlyPredict`.
5. **Branch:** `main` (the default branch on GitHub; if you see `master`, choose that).
6. **Main file path:** `app.py`
7. *(Recommended)* Click **Advanced settings** → set **Python version** to **3.12**. You do not need to add any secrets.
8. *(Optional)* Pick a custom web address such as `flypredict`.
9. Click **Deploy**.
10. Wait a few minutes. The first build installs the libraries from `requirements.txt` (a log panel shows progress). When it finishes, the dashboard opens at `https://<your-app-name>.streamlit.app`. Share that link with anyone.

Button names change occasionally, but the five choices (repository, branch, main file, Python version, Deploy) stay the same.

**Updating later:** edit a file on GitHub (or upload a new version) and commit. Streamlit redeploys automatically within a minute or so.

**Sleeping apps:** free apps go to sleep after a period with no visitors. Opening the link shows a "Yes, get this app back up" button; click it and wait about 30 seconds.

## Part 3: Troubleshooting

| What you see | Likely cause | Fix |
|---|---|---|
| **"Missing file: `models/flight_model.pkl`"** (or another file) | File not uploaded, or the folder is nested, or the name's capitalisation differs (Linux servers are case-sensitive) | Check the file exists on GitHub at exactly that path. Upload it again. |
| **"The model files exist but could not be loaded"** / `ModuleNotFoundError` / pickle or `sklearn` errors | scikit-learn on the server differs from the version that trained the model | Keep `scikit-learn==1.9.1` in `requirements.txt` and Python 3.12 in Advanced settings. Or retrain with `python scripts/train_model.py` using the versions you deploy, and commit the new `models/` files. |
| **"This file does not exist" / "Main module does not exist"** | Wrong main file path, or `app.py` is inside a subfolder | Make sure `app.py` is at the top of the repo. In Streamlit, use **Manage app → Settings** to correct the path. |
| **`ModuleNotFoundError: No module named 'xyz'`** | A library is missing from `requirements.txt` | Add its name on a new line in `requirements.txt` and commit; the app rebuilds. |
| **"Error installing requirements"** | Typo in `requirements.txt`, or a version that does not exist | Open the build log (**Manage app**), find the failing line, fix it. |
| **File begins with `version https://git-lfs...`** or a pickle error on a big file | A Git LFS pointer was deployed instead of the real file | Use external hosting instead (see below). |
| **App stuck on "Please wait…" or restarts** | Memory limit hit, usually by loading a huge file | This project is tiny and will not hit it. If you add large data, precompute summaries as done in `scripts/build_analytics.py`. |
| **`git push` rejected: file larger than 100 MB** | GitHub's per-file limit | See "Large files" below. |
| **Changes are not showing** | Cached page or not yet redeployed | Refresh. In **Manage app**, choose **Reboot app**. |

Always check the **build log** first: click **Manage app** (bottom-right of the deployed app), which shows the exact error line.

---

## Dataset and model deployment notes

**Keep the deployed app lightweight.** `app.py` reads only `data/analytics/*` and `data/flights_sample.csv`, plus the two model files (about 0.2 MB). Loading is cached with `st.cache_data` and `st.cache_resource`, so files are read once per server process.

**Large files.** GitHub blocks files over 100 MB (and the browser uploader stops at 25 MB). Today the whole project is under 5 MB. If you replace the dataset with a very large one:

1. *Best option*: keep the big raw file **out** of GitHub (add it to `.gitignore`), run `python scripts/build_analytics.py` on your computer to create the small summaries, and commit only those and the trained models. The deployed app never needs the raw file.
2. *If a model or data file the app needs is too big for GitHub*, host it externally (for example a Hugging Face Hub dataset or model repository, or any direct-download link) and download it on first use:

   ```python
   import urllib.request
   from pathlib import Path
   import streamlit as st

   @st.cache_resource
   def fetch(url: str, dest: Path) -> Path:
       if not dest.exists():
           dest.parent.mkdir(exist_ok=True)
           urllib.request.urlretrieve(url, dest)
       return dest
   # URL kept outside the code:  fetch(st.secrets["MODEL_URL"], Path("models/flight_model.pkl"))
   ```
   Put `MODEL_URL = "https://..."` in **Advanced settings → Secrets** on Streamlit Cloud.
3. *Git LFS* (`git lfs install`, `git lfs track "*.pkl"`, commit `.gitattributes`) lets Git store large files, but the app can receive only a small pointer file instead of the real one on some hosts. If you try it, test the deployed app, and fall back to option 2 if you see the `version https://git-lfs...` symptom above.

**Private data.** Everything in a public repository is public. Do not upload private or licensed datasets; the `.gitignore` already excludes `data/raw/`, `data/private/`, `.env` files and `secrets.toml`.

**Secrets.** This project needs none. If you add API keys later, never write them in code: locally put them in `.streamlit/secrets.toml` (git-ignored) and on Streamlit Cloud paste them in **Advanced settings → Secrets**; read them with `st.secrets["KEY"]`.

## Using real data

Replace `data/flights.csv` with a file containing the same columns:

`flight_date, airline, origin, destination, distance_km, scheduled_dep_hour, day_of_week, month, is_weekend, is_peak_period, weather, inbound_delay_min, departure_delay_min, is_delayed`

(Public sources include the US Bureau of Transportation Statistics on-time performance data; you will need to map its columns to the ones above and update the airport and airline lists in `flypredict_utils.py`.) Then rebuild:

```bash
pip install -r requirements.txt
python scripts/train_model.py        # trains and writes models/*.pkl
python scripts/build_analytics.py    # writes data/analytics/* and the sample file
```

Commit the changed files to GitHub and the app redeploys.

## Run it on your own computer (optional)

```bash
pip install -r requirements.txt
streamlit run app.py
```

To run the notebook as well: `pip install -r notebooks/requirements-notebook.txt` then `jupyter notebook`.

## Tech notes

- Models: scikit-learn `HistGradientBoostingClassifier` (delay probability) and `HistGradientBoostingRegressor` (minutes), after a one-hot-encoding and scaling pipeline. The departure hour is encoded as a sine/cosine pair so 23:00 sits next to 00:00.
- Evaluated on a held-out 20% test set (ROC-AUC about 0.79; the regressor beats a median-guess baseline). Random disruptions cannot be predicted, so the dashboard presents probabilities and treats minutes as a guide.
- Only relative paths (`Path(__file__).parent`) are used, so the app runs the same on Streamlit Cloud, Windows, Mac and Linux.
