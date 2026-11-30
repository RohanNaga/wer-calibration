"""New-family table: predict each recognizer without anchors of its own family (saved ablation predictions)."""

import json

import pandas as pd

from common import corpus, family, sign_flip, table

for split, folder in (("dev", "evaluation_ablations_reg0.3"), ("test", "evaluation_ablations")):
    frame = table(f"{split}/{folder}/predictions.csv")
    frame = frame[frame.source.map(corpus) != frame.target.map(corpus)].copy()
    own = frame[frame.reference_variant == "drop_" + frame.model.map(family)]
    mean = own.drop_duplicates(["model", "source", "target"]).assign(method="refmean")
    mean["absolute_error_pp"] = 100 * (mean.reference_target_wer - mean.actual_wer).abs()
    own = pd.concat([own, mean])
    own["family"] = own.model.map(family)
    print(f"\n== {split}: own family removed, {len(mean)} cross-corpus predictions per method")
    print(own.groupby("method").absolute_error_pp.mean().round(2).to_dict())
    print("anchors left:", own.groupby("family").reference_models.first().map(lambda s: len(json.loads(s))).to_dict())
    print(own.pivot_table(index="family", columns="method", values="absolute_error_pp").round(2).to_string())
    for tag, part in (("all", own), ("AMI targets", own[own.target.str.startswith("ami")])):
        wide = part.pivot_table(index="model", columns="method", values="absolute_error_pp")
        print(tag, wide.mean().round(2).to_dict())
        for method, baseline in (("ratio", "raw"), ("irt2d", "refmean"), ("irt2d", "ratio"), ("irt2d", "irt1d")):
            x = wide[baseline] - wide[method]
            print(f"   {method} vs {baseline}: gain {x.mean():+.2f}, better {(x > 0).sum()}/8, p={sign_flip(x):.3f}")

print("\n== cross-corpus run, AMI targets")
for label, name in (("dev", "dev/cross_corpus/predictions.csv"), ("test", "test/cross_corpus/predictions.csv"),
                    ("test, loops suppressed", "test/cross_corpus/guarded_predictions.csv")):
    frame = table(name)
    frame["e"] = 100 * (frame.predicted - frame.actual).abs()
    for tag, prefix in (("all AMI", "ami"), ("headset", "ami_ihm"), ("far-field", "ami_sdm")):
        wide = frame[frame.target.str.startswith(prefix)].pivot_table(index="model", columns="method", values="e")
        x, y = wide.irt1d - wide.irt2d, wide.refmean - wide.irt2d
        print(f"{label}, {tag}: {wide[['raw', 'refmean', 'ratio', 'irt1d', 'irt2d']].mean().round(2).to_dict()} "
              f"| 2D vs 1D {x.mean():+.2f} {(x > 0).sum()}/8 p={sign_flip(x):.2f} "
              f"| 2D vs mean {y.mean():+.2f} {(y > 0).sum()}/8 p={sign_flip(y):.2f}")
