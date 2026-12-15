"""Start the existing trusted-host SSH bridge in this run directory."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
for name in ("commands", "processed_commands"):
    (HERE / name).mkdir(exist_ok=True)
source = HERE.parent / "ei_upstream_excluded_single_chain_20261116/persistent_auth_bridge.py"
script = source.read_text(encoding="utf-8")
script = script.replace("EI 训练外留出单组实验：SSH认证", "EI OCT 原图细节对照：SSH认证")
script = script.replace("HERE=Path(__file__).resolve().parent", f"HERE=Path({str(HERE)!r})", 1)
exec(compile(script, str(source), "exec"), {"__file__": str(source), "__name__": "__main__"})
