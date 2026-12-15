import csv
import json

import numpy as np
from replay_cfp_guard import HERE, PCV, WET, digest, read, score

REMOTE = HERE / "verified_remote"


def main():
    protocol_path = HERE / "locked_protocol.json"
    protocol = read(protocol_path)
    receipt = read(REMOTE / "completed.json")
    pins = read(HERE / "remote_pins.json")
    classes = np.array(protocol["class_order"])
    assert digest(protocol_path) == pins["protocol"]
    assert digest(HERE / "remote_expected.npz") == pins["expected"]
    assert receipt["state"] == "COMPLETE" and not receipt["test_read"] and not receipt["training"]
    assert receipt["updates"] == 0 and receipt["frozen_state_SHA256"] == pins["state"]
    assert receipt["checkpoint_SHA256"] == pins["checkpoint"] and receipt["adapter_SHA256"] == pins["adapter"]
    remote_hashes = read(REMOTE / "remote_SHA256.json")
    assert all(digest(REMOTE / file) == hash_value for file,hash_value in remote_hashes.items())
    outputs = REMOTE / "msra_dual32_outputs.npz"
    assert digest(outputs) == receipt["output_SHA256"]
    with (
        np.load(HERE / "remote_expected.npz", allow_pickle=False) as ref,
        np.load(outputs, allow_pickle=False) as z,
    ):
        i = z["indices"]
        y = z["labels"]
        off = ref["offsets"][i]
        assert np.array_equal(i, np.flatnonzero(ref["counts"] == 2)) and len(i) == 32
        assert np.array_equal(z["ids"], ref["ids"][i]) and np.array_equal(y, ref["labels"][i])
        for out, expected in {"cfp":ref["f"][i], "first_view":ref["slice_scores"][off],
                              "second_view":ref["slice_scores"][off+1], "mean":ref["base"][i]}.items():
            assert np.array_equal(z[out], expected)
        anchor, mean, cfp, first, second = (z[k].argmax(axis=1) for k in ("anchor","mean","cfp","first_view","second_view"))
        disagreement = first != second
        trigger = disagreement & (mean != anchor)
        unique = (z["cfp"] == z["cfp"].max(axis=1, keepdims=True)).sum(axis=1) == 1
        confirm = (cfp == mean) & unique
        changes = trigger & ~confirm
        guard = np.where(changes, anchor, mean)
        results = {name:score(y, pred, anchor, mean) for name,pred in
                    (("A_first",anchor),("B_mean",mean),("C_CFP_guard",guard))}
        directions = {}
        for left,right in ((PCV,WET),(WET,PCV)):
            old = (y==left) & (anchor==right)
            directions[f"{classes[left]}_to_{classes[right]}"] = {
                name:{"corrected_to_true_from_A":int((old & (pred==left)).sum()),
                      "new_from_A_correct":int(((y==left)&(anchor==left)&(pred==right)).sum())}
                for name,pred in (("A_first",anchor),("B_mean",mean),("C_CFP_guard",guard))
            }
        rows = []
        for j in range(len(i)):
            rows.append(dict(
                record_id=z["ids"][j], true_class=classes[y[j]], first_prediction=classes[anchor[j]],
                mean_prediction=classes[mean[j]], guarded_prediction=classes[guard[j]],
                cfp_prediction=classes[cfp[j]], OCT_view1_prediction=classes[first[j]], OCT_view2_prediction=classes[second[j]],
                slice_disagreement=disagreement[j], rule_triggered=trigger[j],
                cfp_confirms=confirm[j], reverted=changes[j],
                **{f"{key}_{label}_logit":z[key][j,n] for key in
                   ("anchor","mean","cfp","first_view","second_view") for n,label in enumerate(classes)}
            ))
        summary = dict(state="COMPLETED_RECORD_LEVEL_FIXED_CHECK",dual_records=len(i),labels_by_class=np.bincount(y,minlength=len(classes)).tolist(),
                       disagreements=int(disagreement.sum()),triggers=int(trigger.sum()),reverted=int(changes.sum()),
                       results=results,directional_transitions=directions,patient_independence="UNKNOWN",
                       input_SHA256={"predictions":digest(outputs),"protocol":pins["protocol"],
                                     "source_expectations":pins["expected"]},
                       parameters_unchanged=True, test_read=False, training=False, runtime_seconds=receipt["seconds"])
    with (HERE / "msra_dual32_cfp_guard.csv").open("x",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (HERE / "msra_dual32_results.json").open("x",encoding="utf-8") as f:
        json.dump(summary,f,indent=2,ensure_ascii=False)
    print(json.dumps(summary,indent=2,ensure_ascii=False))


if __name__ == "__main__":
    main()
