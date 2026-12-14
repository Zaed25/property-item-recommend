# Property recommender API

The "similar properties" service from **TrustAsset**, my graduation project (Arab International University, 2025): a marketplace for real estate and vehicles.

A new listing has no views or clicks yet, so it cannot be recommended from user behaviour (the cold-start problem). This service recommends from the listing's own features instead: a neural network turns each listing into a short vector (an embedding), and listings whose vectors point the same way are treated as similar.

## How it works

1. **Training (offline, in the notebook).** The data is the [USA Real Estate dataset](https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset) on Kaggle (2,226,382 listings). After cleaning, I trained on a random sample of 300,000 listings. The model is an autoencoder: the encoder goes 256 → 128 → **10**, and the decoder learns to rebuild the original features from those 10 numbers. Loss is MSE, with early stopping and learning-rate reduction on validation loss. Only the encoder is used in production.
2. **Preprocessing.** A scikit-learn pipeline with custom transformers (`preprocessing_classes.py`): impossible values (a 0.001-acre lot, 50 bedrooms) become missing; two derived features (sold before or not, a price band); a log transform plus IQR capping for skewed numbers; and frequency encoding for high-cardinality columns like city and zip code.
3. **Serving.** On startup the API loads the pipeline, the encoder and a pre-computed table of the top 50 similar listings for every listing, so a lookup for a known listing does no model work.
4. **Refresh.** `POST /update-similarities` re-fetches the marketplace's listings, recomputes all embeddings and rebuilds the top-50 table in a background task, then swaps it into memory.

## Decisions worth noting

- **Top-50 table instead of computing at request time:** reads are a dictionary lookup.
- **No N × N similarity matrix:** the refresh compares one listing against all others at a time (a 1 × N row), so memory grows with N instead of N². This is what let it run on a small server.
- **Unseen listings still work:** `POST /find-similar-to-new-property` embeds a listing that is not in the table yet and searches against all stored embeddings.

## Endpoints

All endpoints except `/` need an `X-API-Key` header that matches the `RECOMMENDATION_API_KEY` environment variable.

| Method | Path | What it does |
|---|---|---|
| GET | `/` | Health check |
| GET | `/get-similar-properties/{property_id}` | Top 50 similar listings for a known listing |
| POST | `/find-similar-to-new-property` | Top 50 similar listings for features you send |
| POST | `/generate-embedding` | Returns the 10-number embedding for the features you send |
| POST | `/update-similarities` | Rebuilds the similarity table in the background |

## Run it

```bash
pip install -r requirements.txt
export RECOMMENDATION_API_KEY=change-me
uvicorn main:app --reload
```

Then open http://127.0.0.1:8000/docs.

## Files

| File | What it is |
|---|---|
| `main.py` | The FastAPI app |
| `preprocessing_classes.py` | Custom transformers the saved pipeline needs |
| `preprocessor.pkl` | Fitted preprocessing pipeline |
| `encoder_model_exp4.keras` | Trained encoder |
| `similarity_lookup.pkl` | Pre-computed top-50 table |
| `all_properties.csv` | Listings the table was built from |
| `batch_similarity.py` | First version of the offline batch job (later moved into the API) |

## Limitations

- The model was judged by how well it rebuilds listings (reconstruction loss). There is no ranking metric such as precision@k, because the marketplace had no user interaction data to test against.
- `/update-similarities` depends on the TrustAsset backend URL in `main.py`, which may no longer be online.
- The training notebook is not in this repo. It is linked from my [portfolio](https://zaed25.github.io/cv/) with the project report.
