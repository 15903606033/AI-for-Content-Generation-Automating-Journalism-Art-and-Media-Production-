"""Install an optional, whitelisted helper package into the project virtual environment."""
import sys, subprocess, argparse
ALLOWED = {"hf_xet", "hf_transfer"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    a = ap.parse_args()
    assert a.pkg in ALLOWED, "package not allowed"
    sys.exit(subprocess.call([sys.executable, "-m", "pip", "install", a.pkg]))
