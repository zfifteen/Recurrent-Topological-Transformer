"""Backend-neutral layer scheduling for an uncached pretrained RTT experiment.

Callers supply the original block objects, a backend-specific apply function
and a bridge for later passes. Embeddings, final norm and logits stay outside.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class LoopPlan:
    depth: int
    start: int
    stop: int

    def __post_init__(self):
        if (any(type(i) is not int for i in (self.start, self.stop, self.depth))
                or not 0 <= self.start < self.stop <= self.depth):
            raise ValueError("Expected a nonempty block inside the original layer stack")

    def forward(self, layers, state, *, loops=1, apply, bridge=None):
        """Apply an intact stack with a shared middle interval [start, stop).

        apply(layer, state, index, pass_number) runs one layer. Pass numbers
        are one-based in the middle and zero outside it. bridge(prelude,
        state, pass_number) prepares each subsequent pass. Use pure callbacks.
        """
        if len(layers) != self.depth:
            raise ValueError("Checkpoint depth differs from the plan")
        if type(loops) is not int or not 1 <= loops <= 8:
            raise ValueError("Set loops between one and eight")
        if loops > 1 and bridge is None:
            raise ValueError("Supply an explicit re-entry bridge for later passes")
        for i in range(self.start):
            state = apply(layers[i], state, i, 0)
        prelude = state
        for step in range(1, loops + 1):
            if step > 1:
                state = bridge(prelude, state, step)
            for i in range(self.start, self.stop):
                state = apply(layers[i], state, i, step)
        for i in range(self.stop, self.depth):
            state = apply(layers[i], state, i, 0)
        return state


# Initial experimental splits. Load no weights or backend at import time.
PLANS = {
    "HuggingFaceTB/SmolLM2-135M": LoopPlan(30, 8, 22),
    "Qwen/Qwen2.5-0.5B-Instruct": LoopPlan(24, 6, 18),
}
