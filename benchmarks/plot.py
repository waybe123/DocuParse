import json

import matplotlib.pyplot as plt
import numpy as np

rows = json.load(open("benchmarks/summary.json"))["rows"]
labels = ["cer", "wer", "f1", "cell_accuracy", "order", "iou"]
fig, ax = plt.subplots(figsize=(9, 4))
for clean in (False, True):
    vals = [
        np.mean(
            [
                r[k]
                for r in rows
                if r["method"] == "ocr" and r["clean"] == clean and r[k] is not None
            ]
        )
        for k in labels
    ]
    print(vals)
    ax.bar(
        np.arange(6) + (0.18 if clean else -0.18),
        vals,
        0.36,
        label="Processed" if clean else "Original",
        color="#ad4728" if clean else "#253450",
    )
ax.set_xticks(range(6), labels)
ax.legend()
fig.tight_layout()
fig.savefig("docs/quality.png")
