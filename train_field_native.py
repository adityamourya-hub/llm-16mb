import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm import load
import numpy as np
import argparse
import time
import glob
from pathlib import Path
from mlx.utils import tree_flatten

def parse_args():
    parser = argparse.ArgumentParser(description="SSIS 16MB Sovereign Checkmate — Vectorized")
    parser.add_argument("--teacher", type=str, default="mlx-community/SmolLM2-135M-Instruct")
    parser.add_argument("--dataset", type=str, default="/Users/adi/work/parameter-golf/data/datasets/fineweb10B_sp1024")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--output", type=str, default="ssis_16mb.safetensors")
    return parser.parse_args()

class TokenLoader:
    def __init__(self, data_path: str):
        self.files = [Path(p) for p in sorted(glob.glob(f"{data_path}/fineweb_train_*.bin"))]
        self.tokens = self._load_shard(self.files[0])
        self.pos = 0

    def _load_shard(self, path):
        header = np.fromfile(path, dtype="<i4", count=256)
        return np.fromfile(path, dtype="<u2", count=int(header[2]), offset=1024).astype(np.int32)

    def next_batch(self, bsz, seq_len):
        n = bsz * seq_len + 1
        if self.pos + n >= self.tokens.size: self.pos = 0
        chunk = self.tokens[self.pos : self.pos + n]
        self.pos += n - 1
        return mx.array(chunk[:-1].reshape(bsz, seq_len)), mx.array(chunk[1:].reshape(bsz, seq_len))

class FieldLinear(nn.Module):
    def __init__(self, dim, harmonics=64):
        super().__init__()
        self.dim = dim
        self.num_harmonics = harmonics
        self.coeffs = mx.random.normal((harmonics,)) * 0.02
        self.bias = mx.zeros((dim,))
        # Pre-cache freq index to save GPU cycles
        self.freqs = mx.arange(1, harmonics + 1, dtype=mx.float32)

    def synthesize_weights(self):
        # VECTORIZED GPU PHYSICS: One-shot synthesis
        total_elements = self.dim * self.dim
        coords = mx.linspace(0, 1, total_elements)
        
        # Manifold: [Total, Harmonics]
        # Memory consumption: 4M * 64 * 4 bytes = 1.07GB per layer during forward
        manifold = mx.sin(coords[:, None] * (self.freqs[None, :] * np.pi * 0.375))
        w = mx.sum(manifold * self.coeffs[None, :], axis=1)
        
        # Binary Collapse (1-bit manifestation)
        w_bin = mx.where(w > 0, 1.0, -1.0)
        return w + mx.stop_gradient(w_bin - w)

    def __call__(self, x):
        w = self.synthesize_weights().reshape(self.dim, self.dim)
        # Eagerly eval weights to recycle the 1GB manifold before matmul
        mx.eval(w)
        return x @ w + self.bias

class SSIS_16MB(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.dim = 2048 
        self.num_layers = 12 # Balanced for speed and 16MB target
        self.tok_emb = nn.Embedding(vocab_size, self.dim)
        self.layers = [FieldLinear(self.dim) for _ in range(self.num_layers)]
        self.norms = [nn.RMSNorm(self.dim) for _ in range(self.num_layers)]
        self.head = nn.Linear(self.dim, vocab_size)

    def __call__(self, x):
        x = self.tok_emb(x)
        for l, n in zip(self.layers, self.norms):
            # Synthesis happens here; mx.eval inside layer keeps peak RAM low
            x = n(x + l(x))
        return self.head(x)

def train(args):
    print("STEP 1: Full-Stack Startup...")
    teacher, _ = load(args.teacher, lazy=True)
    vocab_size = teacher.model.embed_tokens.weight.shape[0] if hasattr(teacher, "model") else teacher.embed_tokens.weight.shape[0]
    
    model = SSIS_16MB(vocab_size)
    mx.eval(model.parameters())
    
    optimizer = optim.Adam(learning_rate=args.learning_rate)
    data = TokenLoader(args.dataset)

    print(f"🔥 Distillation active (1000 iters). Estimated 50 min.")
    for i in range(args.iterations):
        x, y = data.next_batch(args.batch_size, args.context_length)
        t_logits = teacher(x)
        
        def loss_fn(m):
            s_logits = m(x)
            p = nn.log_softmax(s_logits / 2.0, axis=-1)
            q = nn.softmax(t_logits / 2.0, axis=-1)
            return -mx.mean(mx.sum(q * p, axis=-1)) * 4.0
            
        loss_val, grads = nn.value_and_grad(model, loss_fn)(model)
        optimizer.update(model, grads)
        
        # Periodic sync
        if i % 2 == 0:
            mx.eval(model.parameters(), optimizer.state, loss_val)
        
        if i % 10 == 0:
            print(f"ITER {i} | LOSS {loss_val.item():.4f} | RAM {mx.get_active_memory()/1e9:.2f}GB")
            mx.clear_cache()

    mx.save_safetensors(args.output, dict(tree_flatten(model.parameters())))
    print("FINISHED.")

if __name__ == "__main__":
    train(parse_args())
