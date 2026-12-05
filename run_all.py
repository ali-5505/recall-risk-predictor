"""Run the whole project with one command.

Real data:
    python run_all.py --complaints data/FLAT_CMPL.zip --recalls data/FLAT_RCL_POST_2010.zip

Quick demo on fake sample data:
    python run_all.py --sample
"""
import argparse

from recall_risk import pipeline, sample_data


def main():
    ap = argparse.ArgumentParser(description="Vehicle recall early warning and risk prediction")
    ap.add_argument("--complaints", nargs="+", help="NHTSA complaints file(s): .zip or .txt")
    ap.add_argument("--recalls", nargs="+", help="NHTSA recalls file(s): .zip or .txt")
    ap.add_argument("--sample", action="store_true", help="Generate and use fake sample data")
    ap.add_argument("--db", default="data/recalls.db")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    if args.sample:
        cmpl, rcl = sample_data.generate("data/sample")
        args.complaints, args.recalls = [str(cmpl)], [str(rcl)]
        args.out = args.out if args.out != "results" else "results_sample"
    if not args.complaints or not args.recalls:
        ap.error("pass --complaints and --recalls, or --sample")

    pipeline.run(args.complaints, args.recalls, args.db, args.out)


if __name__ == "__main__":
    main()
