# Tests

This directory contains automated tests for reusable functions and core mathematical behavior in the repository.

## Run tests

From the repository root:

```bash
pytest
```

For a more verbose report:

```bash
pytest -v
```

## Testing guidelines

- Test expected outputs and important edge cases.
- Use small synthetic inputs so tests remain fast and reproducible.
- Avoid requiring external datasets or network access.
- Test mathematical conventions explicitly, such as empty-mask Dice behavior.
- Keep tests independent of execution order.
- Do not treat a passing unit test as proof of model accuracy or research validity.

Add tests alongside new functionality and update this README when test organization changes.
