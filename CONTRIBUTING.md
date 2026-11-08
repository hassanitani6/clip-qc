# Contributing

Thanks for helping! Small, focused pull requests are easiest to review.

## Set up

```bash
uv sync
uv run pytest
uv run ruff check .
```

## Ground rules

- Bug fixes come with a test that fails before the fix and passes after it.
- Test clips are generated in the tests (`tests/conftest.py`); never commit recorded video.
- Changes to the measurements must update the golden values in `tests/test_metrics.py` with an explanation.
- No network access or telemetry, and no new required dependencies without an issue first.

## Where things are

`metrics.py` holds the focus, noise and jitter maths on plain arrays; `video.py` reads frames with ffmpeg;
`score.py` scores clips and flags outliers; `cli.py` checks inputs and writes the report; `demo.py` makes the
synthetic demo clips; `doctor.py` the environment report.
