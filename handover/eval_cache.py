"""Content-addressed evaluation records. No cache reuse without provenance."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path


def file_digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def evaluation_record(policy, cfg, seeds, duration, mode, force_only, traffic_aware, micro_slots=None):
    root = Path(__file__).resolve().parent
    sources = sorted(root.glob("*.py")) + [root.parent / f for f in ("config.py", "models.py", "env.py")]
    code = {str(p.relative_to(root.parent)): file_digest(p) for p in sources if p.name != "plot_results.py"}
    agent = getattr(policy, "agent", policy)
    # Only scalar options affect the static policy. Weights have a separate digest.
    params = {k: v for k, v in vars(policy).items() if isinstance(v, (bool, str, int, float))}
    params.update({k: getattr(agent, k, None) for k in
                   ("twin_eval_mode", "fixed_alpha", "gated_risk", "cvar_blend", "checkpoint_sha256")})
    payload = dict(
        policy=type(policy).__name__, options=params, atomic=getattr(policy, "use_atomic_batch", False),
        config=asdict(cfg), seeds=list(seeds), duration=duration, mode=mode,
        force_only=force_only, traffic_aware=traffic_aware, micro_slots=micro_slots,
        code_sha256=sha256(json.dumps(code, sort_keys=True).encode()).hexdigest(),
    )
    if mode in ("mappo_local", "mappo_coop"):
        payload["scheduler_sha256"] = file_digest(getattr(cfg, mode + "_ckpt"))
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False)
    return {"sha256": sha256(encoded.encode()).hexdigest(), **json.loads(encoded)}


def matching_results(existing, records):
    """Filter removed policies, partial runs, pre-fingerprint records and stale rows."""
    return {
        label: row for label, row in (existing or {}).items()
        if label in records and row.get("evaluation") == records[label]
        and row.get("seeds") == records[label]["seeds"]
        and len(row.get("cases", [])) == len(records[label]["seeds"])
        and row.get("mean") and row.get("ci95")
    }
