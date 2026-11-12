#!/usr/bin/env python
"""Pipeline orchestrator.

    python -m pipeline.run --config configs/pipeline_default.yaml --run-id exp01
    python -m pipeline.run --config ... --run-id exp01 --modules m1,m2

Each module writes <runs>/<run_id>/<module>/ plus a summary in status.json. Modules are
independent, so re-running one does not invalidate the others - which is what makes
parameter sweeps iterative rather than all-or-nothing.
"""
import argparse, json, os, sys, time, traceback

from . import config as cfgmod
from . import m1_preprocess, m2_encode, m3_train, m4_test

MODULES = {"m1": ("m1_preprocess", m1_preprocess.run),
           "m2": ("m2_encode", m2_encode.run),
           "m3": ("m3_train", m3_train.run),
           "m4": ("m4_test", m4_test.run)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--modules", default="m1,m2,m3,m4",
                    help="comma-separated subset, in order, e.g. m1,m4")
    args = ap.parse_args(argv)

    cfg = cfgmod.load(args.config)
    run_path = cfgmod.run_dir(cfg, args.run_id)
    status_path = os.path.join(run_path, "status.json")
    status = json.load(open(status_path)) if os.path.isfile(status_path) else {}
    status.setdefault("run_id", args.run_id)
    status.setdefault("config", os.path.abspath(args.config))
    status.setdefault("modules", {})
    with open(os.path.join(run_path, "config_used.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)

    rc = 0
    for key in [m.strip() for m in args.modules.split(",") if m.strip()]:
        if key not in MODULES:
            raise SystemExit(f"unknown module {key!r}; choose from {sorted(MODULES)}")
        name, fn = MODULES[key]
        t0 = time.time()
        print(f"[{key}] {name} ...", flush=True)
        try:
            summary = fn(cfg, run_path)
            status["modules"][key] = {"name": name, "ok": True,
                                      "seconds": round(time.time() - t0, 2),
                                      "summary": summary}
            print(f"[{key}] ok  {json.dumps(summary)[:400]}", flush=True)
        except Exception as e:
            status["modules"][key] = {"name": name, "ok": False,
                                      "seconds": round(time.time() - t0, 2),
                                      "error_type": type(e).__name__, "error": str(e)[:2000]}
            print(f"[{key}] FAILED {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            traceback.print_exc()
            rc = 1
            break
        finally:
            with open(status_path, "w") as fh:
                json.dump(status, fh, indent=2)
    print(f"status -> {status_path}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
