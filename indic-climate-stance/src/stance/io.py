"""Reading input.csv and writing output_<group_id>.csv in the format required by the evaluation."""
import pandas as pd


def read_input(path_or_buffer) -> pd.DataFrame:
    df = pd.read_csv(path_or_buffer, dtype=str, keep_default_na=False)
    cols = {c.lower().strip(): c for c in df.columns}
    if "id" not in cols or "text" not in cols:
        raise ValueError(f"input needs columns Id and text, found {list(df.columns)}")
    return df.rename(columns={cols["id"]: "Id", cols["text"]: "text"})[["Id", "text"]]


def to_output(ids, labels) -> pd.DataFrame:
    return pd.DataFrame({"Id": list(ids), "label": list(labels)})


def check_output(inp: pd.DataFrame, out: pd.DataFrame) -> None:
    assert list(out.columns) == ["Id", "label"], "columns must be exactly Id,label"
    assert len(inp) == len(out), f"row count differs: {len(inp)} vs {len(out)}"
    assert (inp["Id"].values == out["Id"].values).all(), "IDs must match input exactly and in the same order"
    assert out["label"].isin(["Favour", "Against", "None"]).all(), "unexpected label value"
