# tests

## Overview

Pytest suite. It checks that each alias resolves to the intended dtype at runtime, and the type checkers check that each alias accepts the arrays it should.

## Components

| Component | Description |
| --------- | ----------- |
| [`test_aliases.py`](./test_aliases.py) | Runtime resolution and static acceptance of every public alias |

## Examples

```bash
uv run pytest
uv run mypy && uv run basedpyright
```
