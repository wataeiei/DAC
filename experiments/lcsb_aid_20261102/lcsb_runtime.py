"""DiT4SR port of LCSB; explicit two-stream identity mapping, no shape guessing."""
import inspect
import math
import random
import torch

class Identity(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output, reference):
        return output
    @staticmethod
    def backward(ctx, grad):
        return None, grad

def reconnect(output, reference):
    if output is None:
        return None
    if not torch.is_tensor(reference) or output.shape != reference.shape:
        raise RuntimeError('Unsupported residual stream: stop rather than silently fall back')
    return Identity.apply(output, reference)

class LCSB:
    def __init__(self, model, names, ratio, warmup, seed):
        if not 0 < ratio <= 1 or warmup < 0:
            raise ValueError('Require 0 < ratio <= 1 and warmup >= 0')
        self.names = list(names)
        self.count = math.ceil(ratio * len(names))
        self.warmup = warmup
        self.rng = random.Random(seed)  # Does not consume data/noise RNG.
        self.skipped = set()
        self.executed = set()
        self.original = []
        self.block_params = {}
        self.active = False
        for name in self.names:
            module = model.get_submodule(name)
            forward = module.forward
            signature = inspect.signature(forward)
            if not {'hidden_states','encoder_hidden_states'} <= set(signature.parameters):
                raise RuntimeError(f'{name}: unsupported DiT joint-block signature')
            self.block_params[name] = [p for p in module.parameters() if p.requires_grad]
            def wrapped(*args, _name=name, _fn=forward, _sig=signature, **kwargs):
                if not self.active or _name not in self.skipped:
                    return _fn(*args, **kwargs)
                bound = _sig.bind(*args, **kwargs)
                with torch.no_grad():
                    output = _fn(*args, **kwargs)
                if not isinstance(output, tuple) or len(output) != 2:
                    raise RuntimeError(f'{_name}: expected (context, hidden) output')
                context, hidden = output
                rebuilt = (reconnect(context, bound.arguments['encoder_hidden_states']),
                           reconnect(hidden, bound.arguments['hidden_states']))
                self.executed.add(_name)
                return rebuilt
            self.original.append((module, forward))
            module.forward = wrapped
    def begin(self, step):
        selected = self.names if step <= self.warmup else self.rng.sample(self.names, self.count)
        self.skipped = set(self.names) - set(selected)
        self.executed.clear()
        self.active = True
        return sorted(self.skipped, key=self.names.index)
    def finish_backward(self):
        if self.executed != self.skipped:
            raise RuntimeError(f'Requested/executed mask mismatch: {self.skipped ^ self.executed}')
        zeroed = 0
        for name in self.skipped:
            for p in self.block_params[name]:
                if p.grad is not None:
                    raise RuntimeError(f'{name}: bypassed parameter unexpectedly received gradient')
                p.grad = torch.zeros_like(p)  # AdamW must see zero, not None.
                zeroed += 1
        self.active = False
        return zeroed
    def close(self):
        for module, fn in self.original:
            module.forward = fn
