"""E1b: print the results section from the committed artifacts in this folder.

Usage: python docs/reproductions/e1b/report.py  (from the repository root)
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).parent


def timing(name):
    text = (HERE / name).read_text()
    get = lambda label: re.search(re.escape(label) + r".*?: (.+)", text).group(1).strip()
    return dict(wall=get("Elapsed (wall clock) time"), user=float(get("User time (seconds)")),
                system=float(get("System time (seconds)")), rss_kib=int(get("Maximum resident set size (kbytes)")))


def main():
    env = json.loads((HERE / "environment.json").read_text())
    c = json.loads((HERE / "comparison.json").read_text())
    hashes = dict(line.split()[::-1] for line in (HERE / "sha256.txt").read_text().splitlines())
    print(f"- **Environment:** {env['platform']}, CPython {env['python']}, NumPy {env['numpy']}, "
          f"PyTorch {env['torch']}, torch threads {env['torch_threads']}, "
          f"{', '.join(f'{k}={v}' for k, v in env['thread_env'].items())}.")
    print(f"- **Report hashes (sha256):** " + "; ".join(f"`{k}` {v}" for k, v in hashes.items()) + ".")
    same = len(set(hashes.values())) == 1
    print(f"- **Byte identity:** Linux run, Linux repeat and `examples/trained-routing.json` identical: {same}.")
    for label, name in (("Run", "time-run.txt"), ("Repeat (concurrent)", "time-repeat.txt"),
                        ("power.py check", "time-power.txt")):
        t = timing(name)
        print(f"- **{label}:** wall {t['wall']}, user {t['user']:.2f} s, system {t['system']:.2f} s, "
              f"CPU {t['user'] + t['system']:.2f} s ({(t['user'] + t['system']) / 60:.2f} min), "
              f"peak RSS {t['rss_kib']} KiB ({t['rss_kib'] / 1024:.0f} MiB).")


if __name__ == "__main__":
    main()
