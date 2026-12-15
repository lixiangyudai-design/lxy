"""Reuse credential-in-RAM transport, with receipts in this new task only."""
from pathlib import Path
import importlib.util,json,sys
H=Path(__file__).resolve().parent
p=H.parent/'ei_correction_calibration_protocol_20261118/request.py'
s=importlib.util.spec_from_file_location('fca_transport',p)
m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.HERE=H
request=m.request
if __name__=='__main__':print(json.dumps(request(json.loads(sys.argv[1])),ensure_ascii=True))
