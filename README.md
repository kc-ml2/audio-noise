# The Corrupted Yardstick

![Two audio agents compare head selection with a clean reference and a text anchor under a corrupted audio pipeline.](assets/the-corrupted-yardstick-poster.png)

Code release for **The Corrupted Yardstick: Clean References Can Mislead Head Attribution under Audio-Pipeline Corruption** (AAAI 2027).

The curated experiment scripts, frozen prompt choices, and claims-to-scripts manifest are in [`paper/supplementary_code/`](paper/supplementary_code/). Datasets, model weights, and large result artifacts are not included.

## Quick check

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r paper/supplementary_code/requirements.txt
cd paper/supplementary_code
make smoke
```

See the [reproduction guide](paper/supplementary_code/README.md) for datasets, optional dependencies, and per-result commands.
