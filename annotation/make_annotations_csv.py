import json
import pandas as pd

raw = json.load(open("annotation/exports/all_export_raw.json"))

user_ids = sorted({a["completed_by"] for t in raw for a in t["annotations"]})
names = {uid: f"annotator_{i+1}" for i, uid in enumerate(user_ids)}

rows = []
for t in raw:
    for a in t["annotations"]:
        res = a["result"]
        label = res[0]["value"]["choices"][0] if res else "skipped"
        rows.append({
            "example_id": t["data"]["example_id"],
            "annotator": names[a["completed_by"]],
            "label": label,
            "lead_time": a.get("lead_time"),
        })

df = pd.DataFrame(rows).sort_values(["example_id", "annotator"])
df.to_csv("annotation/exports/annotations.csv", index=False)
print(df.shape)
print(df.groupby("annotator")["label"].value_counts().unstack(fill_value=0))
