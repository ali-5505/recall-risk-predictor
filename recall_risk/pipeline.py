"""End-to-end run: load -> SQLite -> panel -> spike detector -> ML model -> report."""
import time

from . import config, detect, features, load, model, report


def _step(msg, t0):
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def run(complaint_paths, recall_paths, db_path, out_dir):
    t0 = time.time()
    _step("Loading complaints (this is the slow part on the full file)", t0)
    complaints = load.load_complaints(complaint_paths)
    _step(f"  {len(complaints):,} vehicle complaints kept", t0)
    recalls = load.load_recalls(recall_paths)
    _step(f"  {recalls['campno'].nunique():,} vehicle recall campaigns kept", t0)

    load.to_sqlite(complaints, recalls, db_path)
    data_end = int(complaints["month"].max())
    n_complaints = int(complaints["odino"].nunique())
    del complaints
    _step(f"Saved to SQLite at {db_path}; data runs through {config.month_label(data_end)}", t0)

    monthly = load.monthly_counts(db_path)
    recalls = load.read_recalls(db_path)
    key_index = features.build_key_index(monthly)
    panel = features.build_panel(monthly, key_index, data_end)
    recalls_keyed = features.add_keys(recalls, key_index)
    panel = features.add_recall_context(panel, recalls_keyed)
    _step(f"Panel built: {len(panel):,} rows across {len(key_index):,} vehicle/component combinations", t0)

    det = detect.tune_and_test(panel, recalls_keyed, data_end)
    t = det["test"]
    _step(f"Spike detector: caught {t['caught']}/{t['detectable']} recalls early ({t['coverage']:.1%}), "
          f"median {t['median_lead']:.0f} months warning, precision {t['precision']:.1%}", t0)

    panel = model.add_alert_feature(panel, det["best"]["min_count"], det["best"]["ratio"])
    train, test = model.split(panel, data_end)
    _step(f"Training model on {len(train):,} rows, testing on {len(test):,} rows", t0)
    clf = model.train_model(train)
    ml, curves = model.evaluate(clf, test)
    imp = model.importance(clf, test)
    watch = model.watchlist(clf, panel, key_index, data_end)
    _step(f"Model: PR-AUC {ml['pr_auc']:.3f} vs baseline {ml['baseline_pr_auc']:.3f}; "
          f"top-{config.TOP_K} precision {ml['precision_at_k']:.1%} ({ml['lift_at_k']:.0f}x random)", t0)

    summary = {
        "data_end": config.month_label(data_end),
        "complaints": n_complaints,
        "recall_campaigns": int(recalls["campno"].nunique()),
        "tracked_keys": int(len(key_index)),
    }
    metrics = report.write(out_dir, summary, det, ml, curves, imp, watch)
    _step(f"Done. Open {out_dir}/report.md", t0)
    return metrics
