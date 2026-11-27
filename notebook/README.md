# UniFaceHash code

| File | Contents |
|---|---|
| `unifacehash.py` | Core components: key matrix, neural hashing network (`HashHead`), loss functions, PK batch sampler, training loop. |
| `full_pipeline.py` | Full pipeline in order: ArcFace embeddings and split, training and ablation, evaluation pairs and LFW, baselines (fixed-threshold, BioHashing, MLP-Hash, PolyProtect), recognition accuracy, irreversibility, unlinkability, revocability, 512-bit templates, figures. Cells are separated by `# %%`. |

MLP-Hash and PolyProtect follow the official implementations
(`bob.paper.eusipco2023_mlphash`, `bob.paper.polyprotect_2021`).
