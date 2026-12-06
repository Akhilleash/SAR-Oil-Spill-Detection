# data/

Not committed to git, except `splits/`. See [docs/datasets.md](../docs/datasets.md).

| Folder | Contents | Mutable? |
|--------|----------|----------|
| `raw/` | Original dataset downloads, original formats | No (read-only) |
| `external/` | Auxiliary data (coastlines, land masks) | No |
| `interim/` | Intermediate outputs from preprocessing scripts | Regenerable |
| `processed/` | Model-ready tiles/patches | Regenerable |
| `splits/` | Train/val/test ID lists | Versioned, generated once |
