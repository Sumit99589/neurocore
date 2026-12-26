# Released checkpoints

All three directories contain inference-ready CPU FP32 weights in Safetensors, the fitted tokenizer, resolved configuration, data provenance, hardware, best-step pointer and actual metric logs. They were trained from random initialization on the project's MIT-licensed synthetic fixture using seed 42. They have no pretrained inputs. The license for the released weights is [MIT](../LICENSE). This directory contains no TinyStories weights or training documents. Separate releases have model cards for the [one-pass study](../docs/full-checkpoints.md) and the [sampling comparison](../docs/sampling-checkpoints.md).

| Model card | Update | Parameters | Validation loss | Intended demonstration |
| --- | ---: | ---: | ---: | --- |
| [Smoke](smoke/README.md) | 100 | 111,232 | 0.4563 | Reference decoder and smoke workflow |
| [RoPE ablation](abl-rope-42/README.md) | 80 | 107,136 | 0.4960 | One member of the paired study |
| [Fixture demo](fixture-demo/README.md) | 400 | 99,136 | 0.2776 | GQA, RoPE, SDPA and longer training |

The budgets differ. The [controlled comparisons](../reports/ABLATIONS.md) use a separate matched protocol. All use 400 training documents with BPE fit on the first 300, 50 validation documents and 50 held-out test documents. The text follows one English story pattern. The synthetic vocabulary and repeated sentences make overfitting easy. Expect errors in spelling, identity and factual consistency. Use these models for teaching and software checks only. They were never assessed for general language use, safety, real-world decisions or performance in other languages.

```sh
neurocore generate --checkpoint examples/fixture-demo/best --temperature 0 --max-new-tokens 72
neurocore evaluate --checkpoint examples/smoke/best
```

No training resume state is included in published examples. `python scripts/freeze_examples.py` rebuilds the distribution directories from the named local training and ablation runs. It copies the best weight file and local evidence only. Check SHA-256 values in the model cards after any retraining.

## Optional Hugging Face Hub packaging

The snapshot format is native to NeuroCore. To prepare a model repository locally, copy one complete example directory, preserving its step subdirectory. Include the root LICENSE. Revise relative documentation links and make sure all metadata is appropriate for public release. The Hub can host arbitrary files. In a separate authorized publishing session, install the Hub CLI, authenticate with `hf auth login` and run `hf upload YOUR_NAMESPACE/YOUR_MODEL examples/smoke . --repo-type model` after placing the license in that folder. Review account and visibility first. No Hub upload is required by NeuroCore. With `hf download YOUR_NAMESPACE/YOUR_MODEL --local-dir downloaded`, load using `neurocore generate --checkpoint downloaded/best`. Consumers need the matching NeuroCore package. Transformers AutoModel and its tokenizer ID conventions are incompatible with this native snapshot.
