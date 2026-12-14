"""Preview the study tables and explain them in the Spyder Variable Explorer."""
import pandas as pd


def present(namespace, descriptions, previous=None):
    records = []
    for name, description in descriptions.items():
        value = namespace[name]
        shape = getattr(value, "shape", None)
        records.append({"variable": name, "type": type(value).__name__,
                        "shape": str(shape) if shape is not None else "—", "description": description})
        print(f"\n{name} — {description}")
        if isinstance(value, (pd.DataFrame, pd.Series)):
            print(value.head(5).to_string(max_cols=7) if isinstance(value, pd.DataFrame)
                  else value.head(5).to_string())
        else:
            print(value)
    current = pd.DataFrame(records)
    if previous is None:
        return current
    return pd.concat([previous, current], ignore_index=True).drop_duplicates(
        "variable", keep="last", ignore_index=True)
