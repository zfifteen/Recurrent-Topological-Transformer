"""Apply the original route interventions to all six-key endpoint fits."""
import json
from pathlib import Path

from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.conflict_links import ARMS
from rtt_train.identity_routes import interventions


def endpoint(seed):
    k, offset = ARMS["endpoint"]
    cfg = Config(seed=seed, k=k)
    model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1, conflict_offset=offset)
    return model, f"runs/conflict-links/endpoint-{seed}.pt"


if __name__ == "__main__":
    report = interventions(endpoint)
    before = json.loads(Path("runs/visibility.json").read_bytes())["k6_endpoint"]["runs"]
    fits = json.loads(Path("runs/conflict-links.json").read_bytes())
    for group, fitted in ((report, fits), (report["repeat"], fits["repeat"])):
        if group["scores"]["adaptive"]["correct_bits"] != fitted["endpoint"]["scores"]["true"]["correct_bits"]:
            raise AssertionError("Endpoint predictions changed on reload")
        for run, fit in zip(group["runs"], fitted["runs"], strict=True):
            initial = before[run["seed"] - 37]
            if run["seed"] != fit["seed"] or initial["seed"] != run["seed"]:
                raise AssertionError("Seed mismatch")
            for stage, expected in (("before", initial), ("after", fit["endpoint"]["true"]["visible"])):
                if run[stage]["adaptive"]["odd_ids"] != expected["odd_ids"]:
                    raise AssertionError("Endpoint witnesses changed on reload")
    print(json.dumps(report, indent=2))
