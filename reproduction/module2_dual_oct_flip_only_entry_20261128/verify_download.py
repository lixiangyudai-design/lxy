"""Verify delivery hashes and exact scores independently of entry internals."""
from pathlib import Path
import hashlib
import json
import numpy as np
HERE=Path(__file__).resolve().parent
OUT=HERE/"verified_remote"
def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
pins=read(HERE/"remote_pins.json")
assert sha(HERE/"live_expected.npz")==pins["expected"]
assert sha(HERE/"locked_protocol.json")==pins["protocol"]
for name,h in read(OUT/"remote_SHA256.json").items():
    assert sha(OUT/name)==h
receipt=read(OUT/"completed.json")
assert receipt["state"]=="PASS_LIVE_FROZEN_ENTRY" and receipt["model_state_before_after"]==pins["state"]
assert receipt["checkpoint_SHA256"]==pins["checkpoint"] and receipt["adapter_SHA256"]==pins["adapter"]
assert receipt["candidate_parameters"]==receipt["parameter_updates"]==0 and not receipt["official_test_read"]
assert sha(OUT/"live_entry_outputs.npz")==receipt["output_SHA256"]
verified={}
with np.load(OUT/"live_entry_outputs.npz",allow_pickle=False) as o,np.load(HERE/"live_expected.npz",allow_pickle=False) as e:
    for role in ("calibration97","development122"):
        k=role+"_"
        for name,key in (("baseline","base"),("ids","ids"),("labels","labels"),("output","expected_output"),("committed","expected_flip")):
            assert np.array_equal(o[k+name],e[k+key]),(role,name)
        a,b,y=o[k+"baseline"],o[k+"output"],o[k+"labels"]
        no=~o[k+"committed"]
        assert a.dtype==b.dtype==np.float32
        assert np.array_equal(a[no],b[no]) and np.array_equal(a[:,:2],b[:,:2])
        assert np.array_equal(a.argmax(1)!=b.argmax(1),o[k+"committed"])
        verified[role]=dict(records=len(y),flips=int((~no).sum()),
                            old_correct=int((a.argmax(1)==y).sum()),new_correct=int((b.argmax(1)==y).sum()),
                            max_emitted_diff=float(np.abs(b-e[k+"expected_output"]).max()))
with (HERE/"live_entry_verified.json").open("x",encoding="utf-8") as f:
    json.dump(dict(state="VERIFIED",live=verified,not_independent_evaluation=True,
                   readout_file_sha256=sha(HERE/"conflict_readout.py"),input_sha256=receipt["output_SHA256"]),f,indent=2)
print(json.dumps(verified,indent=2))
