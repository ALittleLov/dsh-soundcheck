"""Runtime invariants shared by direct and RPC bridge calls (stdlib only)."""
from math import isfinite


def number(x):
    return type(x) in (float, int) and abs(x) < 1e308 and isfinite(x)


def text(x):
    return isinstance(x, str) and bool(x.strip())


def require(condition, path):
    if not condition:
        raise ValueError(f"Invalid or missing {path}")


def _finite(value, path):
    if isinstance(value, dict):
        for key, item in value.items():
            _finite(item, f"{path}.{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _finite(item, f"{path}[{i}]")
    elif isinstance(value, float):
        require(isfinite(value), path)


def _interval(obj, path, start, end):
    a, b = obj.get(start), obj.get(end)
    for key, v in [(start, a), (end, b)]:
        require(v is None or number(v), f"{path}.{key}")
    require(a is None or b is None or a <= b, path)


def validate_bundle(bundle, sources):
    require(bundle.get("schema_version") in ("1.0", "1.1", "1.2"), "schema_version")
    require(text(bundle.get("bundle_id")), "bundle_id")
    require(bundle.get("timebase", "unknown") in
            ("seconds", "bar_beat", "score_position", "unknown"), "timebase")
    for field in ("uncertainty", "limitations", "derived_from"):
        require(isinstance(bundle.get(field), list) and
                all(isinstance(t, str) for t in bundle[field]), field)
    p = bundle.get("producer")
    require(isinstance(p, dict) and text(p.get("name")) and "version" in p
            and (p["version"] is None or isinstance(p["version"], str)), "producer")
    c = bundle.get("coverage")
    require(isinstance(c, dict) and {"start", "end"} <= c.keys(), "coverage")
    _interval(c, "coverage", "start", "end")
    g = bundle.get("granularity")
    require(isinstance(g, dict) and g.get("kind") in
            ("frame", "event", "section", "score_bar", "phrase", "unknown")
            and "resolution_ms" in g, "granularity")
    r = g["resolution_ms"]
    require(r is None or (type(r) is int and r >= 0), "granularity.resolution_ms")
    require(text(bundle.get("source_type")) and bundle["source_type"] in sources, "source_type")
    require(isinstance(bundle.get("observations"), list), "observations")
    for i, obs in enumerate(bundle["observations"]):
        path = f"observations[{i}]"
        require(isinstance(obs, dict), path)
        for field in ("observation_id", "observation_type"):
            require(text(obs.get(field)), f"{path}.{field}")
        require(obs.get("value") is not None, path + ".value")
        require(obs.get("target") is None or isinstance(obs["target"], str), path + ".target")
        if "source_type" in obs:
            require(text(obs["source_type"]) and obs["source_type"] in sources, path + ".source_type")
        _interval(obs, path, "time_start", "time_end")
        _finite(obs["value"], path + ".value")
