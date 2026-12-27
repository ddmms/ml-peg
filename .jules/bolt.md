## 2024-05-19 - Caching YAML Load for Model Parsing
**Learning:** `yaml.safe_load` on large configuration files like `models.yml` is significantly slower than parsing JSON or doing other basic IO. It can become a bottleneck when called repeatedly throughout an application's lifecycle (e.g., getting subsets of models, instantiating apps).
**Action:** Always memoize or `@lru_cache` functions that load static, read-only configuration files (like `models.yml`) to prevent repeated disk I/O and parsing overhead.

## 2024-05-19 - Caching YAML Load for Test Suite Registry
**Learning:** `yaml.safe_load` on `test_suites.yml` within `load_test_suite_registry()` was taking ~2-3 ms per call and it was repeatedly called for every test suite entry via `get_test_suite_config()`. This was a micro-bottleneck, especially when dealing with lists or multiple test suites.
**Action:** Applied the `@lru_cache` and `deepcopy` pattern successfully again to `load_test_suite_registry()` and `get_test_suite_config()` to avoid caching a mutable dictionary directly and avoid repeated YAML I/O parsing.
