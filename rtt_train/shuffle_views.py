"""Score fixed crossed checkpoints on graph-preserving changes of presentation."""

import torch

from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.crossed import batches, COLUMNS
from rtt_train.crossed_summary import grid
from scheduling import family, parse


def views(text):
    body = text[2:-1]
    edges = [body[i : i + 2] for i in range(0, len(body), 2)]
    rename = {ord(c): chr(65 + i) for i, c in enumerate(reversed(sorted(set(body))))}
    return (
        text,
        text.translate(rename),
        text[:2] + "".join(reversed(edges)) + "?",
        text[:2] + "".join(edge[::-1] for edge in edges) + "?",
    )


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    data = grid()
    print("batch\tseed\tcolumn\toriginal\trename\torder\tendpoints")
    for b, rows, y in batches():
        groups = list(zip(*(views(r["text"]) for r in rows)))
        for texts in groups:
            if any(family(*parse(t)) != r["family"] for t, r in zip(texts, rows)):
                raise ValueError("Graph changed")
        # The model sees where letters agree, independent of their names.
        patterns = [tuple(t.index(c) for c in t[2:-1]) for group in (0, 2, 3) for t in groups[group]]
        if len(set(patterns)) != 192:
            raise ValueError("Repeated pattern after tying names")
        for s in range(37, 57):
            cfg = Config(k=0, seed=s)
            model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1, match_gain=1)
            for c in COLUMNS[b]:
                model.load_state_dict(torch.load(f"runs/crossed/{b}-{s}-{c}.pt", weights_only=True))
                logits = [model(texts)[0][:, 48:50] for texts in groups]
                hits = [int((z.argmax(1).numpy() == y[:, c]).sum()) for z in logits]
                if hits[0] != int(data[b, s, c]["hits600"]) or not torch.equal(logits[0], logits[1]):
                    raise ValueError((b, s, c, hits))
                print(b, s, c, *hits, sep="\t")


if __name__ == "__main__":
    main()
