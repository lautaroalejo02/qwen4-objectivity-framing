"""Loads Qwen4-35B-A3B on a single GPU with limited memory.

Weights are moved to the GPU tensor by tensor, and the n-gram embedding table
stays on disk and is read through mmap. The standard loader ran out of memory.
"""
import gc, glob, json, os, re, struct, time, warnings, numpy as np, torch
warnings.filterwarnings('ignore')
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer, GenerationConfig, Qwen4MoeForConditionalGeneration as ModelClass

REPO = 'Qwen/Qwen4-35B-A3B'
TABLE = 'model.language_model.layers.1.ple.ple_embedding.ngram_embedding'


def memory_line(text):
    """Prints GPU, process and free memory in GiB. Returns free memory."""
    info = {}
    for line in open('/proc/meminfo'):
        parts = line.split(); info[parts[0][:-1]] = int(parts[1]) / 1048576
    rss = 0
    for line in open('/proc/self/status'):
        if line.startswith('VmRSS'): rss = int(line.split()[1]) / 1048576
    print(f"{text} | GPU {torch.cuda.memory_allocated() / 2**30:5.1f} | RSS {rss:5.1f} | free {info['MemAvailable']:5.1f}", flush=True)
    return info['MemAvailable']


class DiskTable(torch.nn.Module):
    """The n-gram table split into shards that live on disk. Looks up each row in its shard."""
    def __init__(self, shards):
        super().__init__(); self.shards = shards
        self.limits = torch.tensor(np.cumsum([s.shape[0] for s in shards]))
        self.starts = torch.cat([torch.zeros(1, dtype=torch.long), self.limits[:-1]])
        self.embedding_dim = shards[0].shape[1]; self.num_embeddings = int(self.limits[-1])
    @property
    def weight(self): return self.shards[0]
    def forward(self, ids):
        flat = ids.reshape(-1).cpu(); which = torch.bucketize(flat, self.limits, right=True)
        out = torch.empty(flat.numel(), self.embedding_dim, dtype=self.shards[0].dtype)
        for s in which.unique().tolist():
            mask = which == s; out[mask] = self.shards[s][flat[mask] - self.starts[s]]
        return out.view(*ids.shape, self.embedding_dim)


def load_model():
    t0 = time.time()
    path = snapshot_download(REPO, local_files_only=True)
    with init_empty_weights():
        model = ModelClass(ModelClass.config_class.from_pretrained(path))
    model.eval()
    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    header = {}
    for f in sorted(glob.glob(path + '/*.safetensors')):
        with open(f, 'rb') as fh:
            n = struct.unpack('<Q', fh.read(8))[0]; h = json.loads(fh.read(n))
        for k, v in h.items():
            if k != '__metadata__': header[k] = (f, 8 + n + v['data_offsets'][0], v['shape'], v['dtype'])
    is_table = lambda k: k.startswith(TABLE + '.')
    extra = [k for k in header if not is_table(k) and k not in expected and not k.startswith('mtp.')]
    missing = [k for k in expected if not is_table(k) and k not in header]
    if extra or missing: raise SystemExit(f'tensor names do not match: extra {extra[:5]} missing {missing[:5]}')

    by_file = {}
    for k in header:
        if not is_table(k) and k in expected: by_file.setdefault(header[k][0], []).append(k)
    total = sum(len(v) for v in by_file.values()); i = 0
    for f, keys in by_file.items():
        with safe_open(f, framework='pt', device='cpu') as sf:
            for k in keys:
                t = sf.get_tensor(k)
                if tuple(t.shape) != expected[k]: raise SystemExit(f'shape mismatch in {k}')
                *parents, leaf = k.split('.'); m = model.get_submodule('.'.join(parents))
                t = t.to('cuda')
                if leaf in m._parameters: m._parameters[leaf] = torch.nn.Parameter(t, requires_grad=False)
                else: m._buffers[leaf] = t
                del t; i += 1
                if i % 400 == 0 or i == total:
                    if memory_line(f'loading {i:5d}/{total}') < 5: raise SystemExit('ABORT: less than 5 GiB free')
        fd = os.open(f, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd); gc.collect()
    for name, m in model.named_modules():
        if name == TABLE or name.startswith(TABLE + '.'): continue
        for buffer_name, b in list(m._buffers.items()):
            if b is not None and b.device.type != 'cuda': m._buffers[buffer_name] = b.to('cuda')

    def memmap(k):
        f, offset, shape, dtype = header[TABLE + '.' + k]
        assert dtype == 'BF16', dtype
        return torch.from_numpy(np.memmap(f, dtype=np.int16, mode='r', offset=offset, shape=(int(np.prod(shape)),))).view(torch.bfloat16).view(*shape)
    table_keys = [k[len(TABLE) + 1:] for k in header if is_table(k)]
    table_shape = expected[TABLE + '.weight']
    assert all(re.fullmatch(r'shard_\d+\.weight', k) for k in table_keys), 'the table is not stored as shard_N pieces'
    shards = [memmap(k) for k in sorted(table_keys, key=lambda k: int(k.split('.')[0].split('_')[1]))]
    assert sum(s.shape[0] for s in shards) == table_shape[0] and shards[0].shape[1] == table_shape[1], 'the shards do not add up to the table'
    disk_table = DiskTable(shards)
    # check: rows at the shard edges must equal reading them directly
    n0 = shards[0].shape[0]
    ids = torch.tensor([0, n0 - 1, n0, table_shape[0] - 1])
    direct = torch.stack([shards[0][0], shards[0][-1], shards[1][0], shards[-1][-1]])
    assert torch.equal(disk_table(ids).view(torch.int16), direct.view(torch.int16)), 'the disk table does not return the right rows'
    parent, child = TABLE.rsplit('.', 1); setattr(model.get_submodule(parent), child, disk_table)
    unloaded = [n for n, p in model.named_parameters() if p.device.type == 'meta']
    if unloaded: raise SystemExit(f'{len(unloaded)} parameters were left without weights, e.g. {unloaded[:5]}')
    try: model.generation_config = GenerationConfig.from_pretrained(path)
    except Exception as e: print('no generation_config:', str(e)[:100])
    tok = AutoTokenizer.from_pretrained(REPO, trust_remote_code=True)
    memory_line(f'model ready in {round(time.time() - t0)} s, disk table verified ({len(shards)} shards)')
    return model, tok


def build_inputs(tok, user, system=None):
    """Returns (prompt text with the chat template applied, inputs ready on the GPU)."""
    messages = ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': user}]
    text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, reasoning_effort='off')
    ids = tok(text)['input_ids']
    inputs = {'input_ids': torch.tensor([ids], device='cuda'), 'attention_mask': torch.ones(1, len(ids), dtype=torch.long, device='cuda')}
    return text, inputs
