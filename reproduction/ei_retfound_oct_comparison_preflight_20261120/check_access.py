"""Official artifact HEAD only; do not transfer weights, credentials or redirect URLs."""
import importlib.metadata as md
import json
from pathlib import Path
import re
import shutil
import sys
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, HTTPRedirectHandler, Request

MODEL_URL = ("https://huggingface.co/YukunZhou/RETFound_mae_natureOCT/"
             "resolve/main/RETFound_mae_natureOCT.pth")

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None

def inspect(path):
    try:
        from huggingface_hub import get_token
        token = get_token()
        token_lookup = "credential_found" if token else "none"
    except (ImportError, OSError) as error:
        token = None
        token_lookup = type(error).__name__
    headers = {"User-Agent": "RETFound-OCT-access-preflight"}
    if token:
        headers["Authorization"] = "Bearer " + token
    response = None
    try:
        response = build_opener(NoRedirect).open(Request(MODEL_URL, headers=headers, method="HEAD"), timeout=12)
        status = response.status
    except HTTPError as error:
        response = error
        status = error.code
    except (URLError, TimeoutError) as error:
        status = type(error).__name__
    result=dict(url=MODEL_URL, method="HEAD", followed_redirect=False, status=status,
                credential_lookup=token_lookup,
                packages={n:version(n) for n in ("torch","torchvision","timm","huggingface_hub","numpy","scikit-learn")},
                free_bytes=shutil.disk_usage(path).free)
    if response is not None:
        with response:
            for key, field, pattern in (
                ("X-Linked-Size","artifact_bytes",r"[0-9]+"),
                ("X-Linked-ETag","artifact_lfs_sha256",r"[0-9a-f]{64}"),
                ("X-Repo-Commit","model_revision",r"[0-9a-f]{40}"),
                ("X-Error-Code","error_code",r"[a-zA-Z0-9_]+")):
                value = response.headers.get(key,"").strip('"')
                if re.fullmatch(pattern,value): result[field]=value
    result["classification"] = "GATED" if status in (401,403) and result.get("error_code") == "GatedRepo" else (
        "FORBIDDEN_OR_NO_ACCESS" if status in (401,403) else (
        "ARTIFACT_ENDPOINT_ACCESSIBLE_UNVERIFIED" if status in (200,302,303,307,308) else "ACCESS_UNCONFIRMED"))
    return result

if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd())))