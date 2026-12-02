"""Generate the evaluation file.

    python predict.py --input input.csv --group-id 12 --model your-hf-user/indic-climate-stance
writes output_12.csv with columns Id,label (same IDs, same order as input.csv).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from stance import StanceEnsemble, MockEnsemble  # noqa: E402
from stance.io import check_output, read_input, to_output  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="input.csv")
    ap.add_argument("--group-id", required=True)
    ap.add_argument("--model", default=os.environ.get("MODEL_REPO", "models/export"), help="local folder or Hugging Face repo id")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--mock", action="store_true", help="wiring test only, NOT a real model")
    a = ap.parse_args()

    inp = read_input(a.input)
    model = MockEnsemble() if a.mock else StanceEnsemble(a.model)
    labels = model.predict(inp["text"].tolist())
    out = to_output(inp["Id"], labels)
    check_output(inp, out)
    path = os.path.join(a.out_dir, f"output_{a.group_id}.csv")
    out.to_csv(path, index=False)
    print(f"wrote {path} ({len(out)} rows)\n", out["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
