# Working on Restaurant-recommender-system

Edit recommender.py before the notebook. Execute from a clean kernel. Keep the twelve fictional restaurants independent of map services.

## Local checks

After the README setup, run from the repository root.

```sh
uv run --frozen python -m unittest -v
```

The [verification workflow](.github/workflows/notebook.yml) retains `build/Restaurant_recommendation_system.html` for seven days after a successful run. Report skipped integration checks separately.
