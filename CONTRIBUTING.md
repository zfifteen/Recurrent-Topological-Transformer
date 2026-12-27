# Contributing

Start with the [roadmap](docs/roadmap.md) and [lab guide](docs/lab-guide.md). Small changes that isolate one mathematical or experimental question are easiest to review.

## Local checks

```sh
python -m unittest discover -s tests -v
python matched.py
python rtt.py --k 0
```

Add a hand-checkable example for a new graph statistic. For any change to routing or recurrent state, test that appending bytes leaves earlier states unchanged. Preserve the tiny NumPy reference when introducing faster backends so that numerical differences can be investigated.

## Research changes

Use the [run template](docs/run-template.md). Include the baseline, seeds, resource budget and negative outcomes. If a change alters a saved trace, explain which step changes first and why. Keep private inputs, large model files and local environments out of commits.

Label a hypothesis as a hypothesis. Cite primary sources for published results. Distinguish a replicated finding from a result reported by the original authors. Keep a short, plain-language entry in [the log](CHANGELOG.md) when an experiment changes the direction of the project.
