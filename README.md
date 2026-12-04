# Restaurant recommendations by location

A small, runnable K-Means baseline inspired by the original Yelp notebook. The
demo ships with twelve fictional Las Vegas restaurants. It downloads no
dataset and uses no map credentials.

```powershell
uv sync --frozen --python 3.12
uv run --frozen python -m unittest -v
uv run --frozen jupyter nbconvert --execute --to html --output-dir build Restaurant_recommendation_system.ipynb
```

Open `build/Restaurant_recommendation_system.html` for the cluster selection
plots, coordinate map, and ranked example. The query near (36.09, -115.25)
returns nearby sample restaurants. A query outside the 5 km coverage returns
an empty list.

To use real data, obtain the business JSON Lines file from the
[Yelp Open Dataset](https://www.yelp.com/dataset), review its terms, and point
`YELP_BUSINESS_JSONL` to your local file. The notebook expects open businesses
with a Restaurants category and city Las Vegas. Available cities can vary by
release. The original exploratory notebook is retained in Git history.

The model fits seeded K-Means candidates, selects the highest silhouette
score with a smaller-cluster tie break, and ranks by review count, stars,
distance, and name. The map shows straight-line geography and the results
favor established venues. Neither represents travel time or user preference.
