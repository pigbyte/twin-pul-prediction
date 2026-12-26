"""Only local, safe-tensor checkpoints. Arrays are protein by feature, one per layer."""
import os
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "settings.json").read_text(encoding="utf8"))


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signatures(proteins):
    return np.array([hashlib.sha256((r.pul_id+"\t"+r.protein_id+"\t"+r.sequence).encode()).hexdigest()
                     for r in proteins.itertuples()])


def load_model(name, local=None):
    import torch
    from transformers import EsmModel, T5EncoderModel
    repo, depth, width, mid = CFG["models"][name]
    if local is None:
        home = Path(os.getenv("HF_HOME", Path.home()/".cache/huggingface"))
        base = Path(os.getenv("HF_HUB_CACHE", home/"hub"))/("models--"+repo.replace("/", "--"))
        local = base/"snapshots"/(base/"refs/main").read_text().strip()
    local = Path(local).resolve(strict=True)
    t5 = name == "t5"
    cls = T5EncoderModel if t5 else EsmModel
    opts = {} if t5 else dict(add_pooling_layer=False)
    weights = local
    if t5 and not (local/"model.safetensors").exists():
        from transformers import T5Config
        matches = list(local.parent.glob("*/model.safetensors"))
        if len(matches) != 1 or local.parent.name != "snapshots":
            raise FileNotFoundError("Provide one unambiguous local T5 safetensors snapshot")
        weights = matches[0].parent
        opts["config"] = T5Config.from_pretrained(str(local), local_files_only=True)
    if t5:
        from transformers import T5Config
        from safetensors import safe_open
        model = cls(T5Config.from_pretrained(str(local), local_files_only=True))
        with safe_open(str(weights/"model.safetensors"), framework="pt") as f:
            aliases = f.metadata() or {}
            # Tied embedding may be stored only under the decoder key.
            state = {k:f.get_tensor(aliases.get(k,k)) for k in model.state_dict()}
            model.load_state_dict(state,strict=True)
        info = dict(missing_keys=[])
    else:
        model, info = cls.from_pretrained(str(weights), local_files_only=True, use_safetensors=True,
            dtype=torch.float32, output_loading_info=True, **opts)
    missing = [k for k in info["missing_keys"] if "contact_head" not in k]
    if missing or info.get("mismatched_keys"):
        raise ValueError(str(info))
    model.cpu().eval()
    if t5:
        import sentencepiece
        sp = sentencepiece.SentencePieceProcessor(model_file=str(local/"spiece.model"))
        aa = dict(zip("ACDEFGHIKLMNPQRSTVWYXBZUO",
           "Ala Cys Asp Glu Phe Gly His Ile Lys Leu Met Asn Pro Gln Arg Ser Thr Val Trp Tyr Xaa Asx Glx Sec Pyl".split(), strict=True))
        def tokenize(s):
            ids = sp.encode(" ".join(aa[c] for c in s))
            if sp.unk_id() in ids or len(ids) != len(s):
                raise ValueError("Invalid ProtT5 tokenization")
            return ids+[sp.eos_id()], 0
    else:
        vocab = {s:i for i,s in enumerate((local/"vocab.txt").read_text().splitlines())}
        def tokenize(s):
            return [vocab["<cls>"], *(vocab[c] for c in s), vocab["<eos>"]], 1
    return model, tokenize, local, weights


def extract(name, sequences, local=None, variants=False):
    import torch
    model, tokenize, path, weights = load_model(name, local)
    _, depth, width, mid = CFG["models"][name]
    result, errors = {}, []
    cache = {}
    if name != "t5":
        norm = model.encoder.emb_layer_norm_after
        def capture(module, args):
            cache["pre"] = args[0]
        hook = norm.register_forward_pre_hook(capture)
    with torch.inference_mode():
        for i, seq in enumerate(sequences):
            s = seq[:CFG["max_aa"]]
            if not s:
                raise ValueError("Empty protein")
            ids, start = tokenize(s)
            x = torch.tensor([ids], dtype=torch.long)
            out = model(input_ids=x, attention_mask=torch.ones_like(x), output_hidden_states=True)
            layers = dict(enumerate(out.hidden_states[1:], 1))
            if len(layers) != depth or layers[depth].shape[-1] != width:
                raise ValueError("Unexpected model shape")
            layers[depth] = out.last_hidden_state
            if name != "t5":
                pre = cache.pop("pre")
                err = float((norm(pre)-layers[depth]).abs().max())
                errors.append(err)
                if err > 1e-5:
                    raise ValueError("Final normalization mismatch")
                layers["pre"] = pre
                if variants:
                    for k, h in (("mid",layers[mid]), ("end",pre)):
                        layers[k+"_unit"] = torch.nn.functional.layer_norm(h,(width,),eps=norm.eps)
                        layers[k+"_esm"] = norm(h)
            for k, h in layers.items():
                v = h[0,start:start+len(s)].mean(0).numpy()
                if not np.isfinite(v).all():
                    raise ValueError("Non-finite output")
                result.setdefault("L"+str(k), []).append(v)
    if name != "t5":
        hook.remove()
    meta = dict(model=name, revision=path.name, weights_revision=weights.name, weights_sha256=sha(weights/"model.safetensors"),
                max_ln_error=max(errors, default=None), max_aa=CFG["max_aa"])
    return {k:np.stack(v) for k,v in result.items()}, meta


def save(name, proteins, destination, local=None, variants=False):
    data, meta = extract(name, proteins.sequence, local, variants)
    destination = Path(destination)
    destination.parent.mkdir(exist_ok=True, parents=True)
    np.savez(destination, signature=signatures(proteins), metadata=json.dumps(meta), **data)
    return meta


def smoke():
    from importlib.metadata import version
    import platform
    log = {"test":"artificial short strings only; no PUL training or inference",
           "python":platform.python_version(), "packages":{x:version(x) for x in
            "numpy pandas scipy scikit-learn matplotlib torch transformers safetensors sentencepiece pytest".split()}}
    for name in CFG["models"]:
        s = "ACDEFGHIKLMNPQRSTVWYXBZUO"
        a, m = extract(name,[s,s],variants=True)
        m["shapes"] = {k:list(x.shape) for k,x in a.items()}
        m["max_repeat_error"] = max(float(np.max(abs(x[0]-x[1]))) for x in a.values())
        log[name] = m
        print(name, m["max_repeat_error"], m["max_ln_error"], flush=True)
    (ROOT/"evidence").mkdir(exist_ok=True)
    (ROOT/"evidence/offline.json").write_text(json.dumps(log,indent=2),encoding="utf8")


if __name__ == "__main__":
    smoke()
