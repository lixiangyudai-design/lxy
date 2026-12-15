"""Use the existing authenticated transport; keep new-task receipts separate."""
from pathlib import Path
import importlib.util,sys,json
H=Path(__file__).resolve().parent
source=H.parent/'ei_correction_calibration_protocol_20261118/request.py'
spec=importlib.util.spec_from_file_location('readout_transport',source)
transport=importlib.util.module_from_spec(spec);spec.loader.exec_module(transport)
transport.HERE=H
request=transport.request
if __name__=='__main__':
    print(json.dumps(request(json.loads(sys.argv[1])),ensure_ascii=True))
