# Bespoke Nimble

**Data, Model, Recipe for an open Jev**

<a href="https://trendshift.io/repositories/247294?utm_source=trendshift-badge&amp;utm_medium=badge&amp;utm_campaign=badge-trendshift-247294" target="_blank" rel="noopener noreferrer"><img src="https://trendshift.io/api/badge/trendshift/repositories/247294/daily?language=Python" alt="bespokelabsai%2Fnimble | Trendshift" width="250" height="55"/></a>

#4 repository of the day on Trendshift.

[Model](https://huggingface.co/bespokelabs/Bespoke-Nimble-9B) · [Timeline](#timeline) · [Updates](#updates) · [Capabilities](#capabilities) · [Quickstart](#quickstart) · [Methodology](#methodology) · [Documentation and development](#documentation-and-development) · [Citation](#citation)

![Introducing Bespoke Nimble. Serving reads the prompt once and then scores one answer token per question. Data curation changes one fact so that the correct answer flips. Training fine-tunes Qwen3.5-9B with LoRA on the answer tokens only. On 324 held-out examples, Bespoke-Nimble-9B matches 90.1% of the reference labels, compared with 66.4% for its base model.](assets/diagrams/nimble-infographic.svg)

Nimble takes some text and a schema, and makes typed decisions about the text.
The schema is the list of questions to answer. Each question is either a choice
from a list that you give or a true or false question. For each question, Nimble
returns the answer it picked and the probability of each allowed answer.

Nimble makes each decision in one step and does not write out any reasoning
first, so it is fast (blazing fast!). Nimble is
inspired by the System One approach of
[TypeSafe's Jev](https://docs.typesafe.ai/primitives/choice). In this repository,
we share our recipe for training such a model.

Note that we did not distill from Jev. The point of the repository is to show how to curate data, how to train, and to serve such a model, and encourage more research!

You can run [Bespoke-Nimble-9B](https://huggingface.co/bespokelabs/Bespoke-Nimble-9B)
on a Mac with Apple Silicon or on a machine with an NVIDIA GPU.

## Timeline

These are the main steps from the release of Jev to the launch of Nimble-v4.1.

- On September 14, 2026, TypeSafe released
  [Jev](https://docs.typesafe.ai/primitives/choice), a decision model.
- On September 18, 2026, we released Nimble-v1 as
  [Bespoke-Nimble-9B](https://huggingface.co/bespokelabs/Bespoke-Nimble-9B),
  together with its data and its training recipe.
- On September 29, 2026, [Ollama](https://ollama.com) added Nimble-v2
  ([Bespoke-Nimble-9B-v2](https://huggingface.co/bespokelabs/Bespoke-Nimble-9B-v2)),
  so you can run it on your own computer with `ollama pull nimble`.
- On October 6, 2026, [Nimble-v3](https://huggingface.co/bespokelabs/Bespoke-Nimble-9B-v3)
  was the #1 open model under 25B on the Decision Index. Jev is the only model
  with a higher score in this view, and Jev is not open.

  <img src="assets/timeline/nimble-v3-decision-index-under-25b.png" alt="The Decision Index chart with the size filter set to models up to 24.4B. Jev, the reference model, scores 60.1. Bespoke Nimble 9B v3 scores 54.7, the highest score of the open models. The next model, Nace.AI Drex v1.5, scores 50.8." width="520">

- On October 13, 2026, we launched Nimble-v4 (9B) and Nimble-v4-max (27B) on
  the API at [console.bespokelabs.ai](https://console.bespokelabs.ai). On the
  public suite of the Decision Index, Nimble-v4-max was #1 with 68.46, and
  Nimble-v4 was #1 of 104 models under 25B with 63.70. Jev 1.13 scored 57.96, and
  Perplexity Decider v1.1 scored 62.25. We measured the scores for Nimble-v4 and
  Nimble-v4-max in our own run on October 12, 2026. They were not yet on the
  Decision Index dashboard.
- On November 5, 2026, we released Nimble-v4.1 (27B). At release, it was tied
  for #2 on the Decision Index. It scores 70.0 overall and 72.74 on the public
  suite, up from 68.46 on the public suite for Nimble-v4-max. It is available
  on the API as `nimble-v4.1-max`, with zero data retention, and
  `nimble-latest` now points to it. The weights are on Hugging Face as the
  `v4.1` tag of [Nimble-v4-max](https://huggingface.co/bespokelabs/Nimble-v4-max).

  <img src="assets/timeline/nimble-v4.1-decision-index.png" alt="The Decision Index chart at the release of Nimble-v4.1. Bespoke Nimble v4.1 Max (27B) scores 70.0 and is in the group tied for #2, with Turion Jev 31B at 70.5 and vLLM-SR d3-ultra at 70.2. The tied #1 group scores 71.1 to 71.9." width="360">

- On the Decision Index 0.4.1 board of November 12, 2026, Nimble-v4.1 has a
  Full score of 70.03. That is 9.8 points ahead of Jev 1.14 (60.24) and 2.1
  points ahead of Perplexity Decider v1.2 (67.98). Newer entries have moved it
  from tied #2 to tied #4 of 301 models. The board ranks tie groups: models
  within 0.9 points of the first model in their group share a rank, and the
  next group takes the next number. All of these numbers are the board's own
  ([Decision Index](https://huggingface.co/spaces/multimodalart/jev-decision-index),
  [board data](https://huggingface.co/datasets/multimodalart/decision-index-leaderboard)).

## Updates

- September 24, 2026: [Bespoke-Nimble-9B](https://huggingface.co/bespokelabs/Bespoke-Nimble-9B) now contains the latest checkpoint, with an 8,192-token context and up to 255 choices per field. Its default is T=1.0; the original release is preserved under the `original-2676` tag, and the separate v2 repository is unchanged. Update this checkout before loading the new release.

- On September 22, 2026, we fitted a temperature for Bespoke-Nimble-9B. With
  this temperature, the probabilities better match how often the answers are
  right. The model picks the same answers as before. Noul probabilities and
  Score values do change, so if you compare them with a threshold, test the
  threshold again. See [Probability temperature](#probability-temperature) and
  [PR #7](https://github.com/bespokelabsai/nimble/pull/7).
- On September 20, 2026, we published the 2,676 training examples and the 324
  held-out examples for Bespoke-Nimble-9B. We had left them out of the first
  release by mistake. See the [dataset guide](docs/DATASET.md) and
  [PR #5](https://github.com/bespokelabsai/nimble/pull/5).
- On September 19, 2026, we raised the prompt limit of the hosted API to 8,192
  tokens for each question. The model was trained on prompts of up to 2,048
  tokens, so shorter prompts are better tested. See the
  [SGLang deployment guide](docs/MODAL_SERVING.md) and
  [PR #4](https://github.com/bespokelabsai/nimble/pull/4).
- On September 18, 2026, [Edgar Dyck](https://github.com/eddited17) added a
  public benchmark suite. With it, you can run Bespoke-Nimble-9B and Jev on the
  same records from 13 public subsets with human labels. The
  [public benchmarks guide](docs/PUBLIC_BENCHMARKS.md) has the steps and the
  results. See [PR #2](https://github.com/bespokelabsai/nimble/pull/2).

## Capabilities

We built Nimble in one day, so expect some rough edges. What Nimble can do comes
from two sources: the first is the base model, Qwen3.5-9B, the second is our
training data, which we curated for a few specific domains.

### What you can build

| Task | You define | You get back |
| --- | --- | --- |
| Route a request | The destinations and when each one applies | The chosen destination and the probability of each destination |
| Check a condition | A yes or no question and the evidence | True or false, and the probability of each |
| Apply a policy | The rules and the allowed outcomes | A typed decision based on the text you supply |
| Rate an outcome | Ordered levels, each with clear criteria | The chosen level and the probability of each level |

You supply a context, which is the text to judge, and a schema. The schema must
be flat, which means that it has no nested fields. Each field is an enum or a
boolean. An enum field has a fixed list of string choices, and a boolean field
is true or false.

Each allowed answer has a code that is one token long. The scorer reads the
model's logits for these codes. Logits are the raw scores that the model gives
to each token. The scorer turns the logits into probabilities with the softmax
function. Our Python code then builds the output from these probabilities, so
there is no generated JSON to parse. If a field is an ordered rating scale, your
application can use the probabilities to calculate an expected level.

On a Mac, `ParallelScorer` processes the shared context once and then scores all
the fields in parallel. The CUDA scorer scores each field on its own, with the
full prompt each time. Both scorers return the typed output. They also return
the logits and the probabilities of the candidate answers. Each field is scored
separately, so one field cannot see the answer to another field.

### What you cannot build with the current release

- Nimble accepts only text. You cannot use it to judge other kinds of input,
  e.g., images. This is true even though the base model includes a vision part.
- Nimble only picks from the answers you supply. It cannot write text of its
  own, e.g., an explanation. It also cannot return nested JSON or a piece of
  text taken from the context. An enum field can have 1 to 255 string choices in the latest release,
  and a boolean field has two.
- The probabilities are not a guarantee that an answer is correct. Nimble scales
  them so that they add up to 1 across the answers you supplied. The latest checkpoint uses T=1.0 and has not had a separate temperature fit.
  Earlier releases have their own temperature settings. See [Probability temperature](#probability-temperature). A probability
  of 0.9 still does not mean that the answer is right 90% of the time on your
  data. If it is possible that none of your answers fit, add an answer that
  means "no match". Test any probability threshold on your own data before you
  rely on it.
- Each prompt can have at most 8,192 tokens in the latest release. This limit includes the schema and
  the part of the prompt that names the field to score. Nimble rejects longer
  prompts. Fields cannot depend on each other, so your code must check that the
  answers to different fields are consistent.

Nimble’s performance depends on the curated data and domains represented in its training; test it on your own tasks.
But we do see that Nimble is overall better than its base model Qwen3.5-9B in new domains.


## Quickstart

Clone the repository and move into its folder. Run all the commands below from
this folder.

```sh
git clone https://github.com/bespokelabsai/nimble.git nimble
cd nimble
```

Use Python 3.12. To run the model on a Mac, you need Apple Silicon. Python must
also run directly on macOS so that it can use Metal, which is Apple's interface
to the GPU. To run the model on Linux, you need an NVIDIA GPU that supports
BF16, a 16-bit number format.

Without quantization, the 9B weights alone take about 18 GB. Quantization means
storing the weights with fewer bits to save memory. The model needs more memory
than this while it runs. The merge step below runs on the CPU. It needs extra
RAM, and it needs disk space for both the base weights and the merged weights.
A Mac with 64 GB of memory has more free memory for this than a machine with
24 GB.

### Download the model

Create a Python environment for preparing the model. On Linux, you can also use
this environment to run the model on the GPU. If you do, install a build of
PyTorch with CUDA support that works with your GPU driver.

```sh
python3.12 -m venv .cache/venvs/nimble
source .cache/venvs/nimble/bin/activate
python -m pip install torch==2.8.0 -r requirements/training.txt
```

The following accepts either a full checkpoint or a PEFT LoRA adapter. For an adapter, it downloads the pinned base and merges the trained weights once. It records the resolved revision and local model path for both platform examples. No TypeSafe or generation API key is needed for local inference.

```sh
python - <<'PYTHON'
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

repo = "bespokelabs/Bespoke-Nimble-9B"  # Or "bespokelabs/Bespoke-Nimble-9B-v2"
snapshot = Path(snapshot_download(repo, cache_dir=".cache/huggingface/hub"))
contract_file = snapshot / "schema_config.json"
contract = json.loads(contract_file.read_text()) if contract_file.exists() else {}
if contract:
    from transformers import AutoTokenizer
    from nimble.training.candidate_schema import validate_contract
    validate_contract(contract, AutoTokenizer.from_pretrained(snapshot))

model_path = snapshot
if (snapshot / "adapter_config.json").exists():
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    # The adapter release must include its pinned base and prompt contract.
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        contract["model"], revision=contract["revision"],
        dtype=torch.bfloat16, device_map="cpu",
    )
    adapter = PeftModel.from_pretrained(base, snapshot)
    merged = adapter.merge_and_unload(safe_merge=True)
    model_path = Path(".cache/models") / ("nimble-9b-" + snapshot.name)
    merged.save_pretrained(model_path)
    (model_path / "schema_config.json").write_text(json.dumps(contract, indent=2))
    AutoTokenizer.from_pretrained(snapshot).save_pretrained(model_path)
    # Preserve adapter identity for automatic temperature selection after merging.
    (model_path / "READY.json").write_text(json.dumps({
        "model": repo, "revision": snapshot.name,
        "adapter_sha256": hashlib.sha256(
            (snapshot / "adapter_model.safetensors").read_bytes()
        ).hexdigest(),
    }, indent=2))

config = {
    "model_path": str(model_path.resolve()),
    "model_id": repo,
    "revision": snapshot.name,
    "max_input_tokens": contract.get("max_length", 2048),
}
Path(".cache/nimble-model.json").write_text(json.dumps(config, indent=2))
print("Ready:", model_path)
PYTHON
```

### Mac with Apple Silicon (MLX)

Use a separate MLX environment after the model preparation step:

```sh
deactivate
python3.12 -m venv .venv-mlx
source .venv-mlx/bin/activate
python -m pip install -r requirements/mlx.txt
```

In Python, pass the saved model settings to `ParallelScorer` so that it loads
the prepared 9B weights.

```python
import json
from pathlib import Path
from nimble.scoring.parallel_scorer import ParallelScorer

config = json.loads(Path(".cache/nimble-model.json").read_text())
scorer = ParallelScorer(**config)
```

> [!NOTE]
> If you call `ParallelScorer()` with no arguments, it loads the Qwen3.5-4B
> model that we used as a baseline, not Nimble. The MLX runner cannot load a
> LoRA adapter folder directly, so use the merged folder that you prepared
> above. The MLX runner also does not support quantized weights.

### Linux with an NVIDIA GPU (CUDA)

Activate the environment that you used to prepare the model. Then check that
PyTorch can use the GPU and that the GPU supports BF16.

```sh
source .cache/venvs/nimble/bin/activate
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
```

In Python, load the same prepared weights.

```python
import json
from pathlib import Path
from nimble.scoring.cuda_scorer import CudaCandidateScorer

config = json.loads(Path(".cache/nimble-model.json").read_text())
scorer = CudaCandidateScorer(**config)
```

You can also run the adapter without merging it, in the same way as our
training evaluation. See the [training guide](docs/NIMBLE_TRAINING.md) for how
to do this. The CUDA runner scores each field with the full prompt. So it
processes the shared context again for each field, while the MLX runner
processes it only once.

### Make a typed decision

After you load either scorer, continue in the same Python session.

```python
schema = {
    "priority": {
        "type": "enum",
        "choices": ["HIGH", "LOW"],
        "description": "Urgency based on current business impact.",
        "choice_descriptions": {
            "HIGH": "A critical business operation is currently blocked.",
            "LOW": "An optional enhancement with no current business impact.",
        },
    },
    "requires_review": {
        "type": "boolean",
        "description": "Whether customers are unable to complete a purchase.",
    },
}
result = scorer.score("The payment service is down for all customers.", schema)
print(result["output"])
print(result["fields"]["priority"]["scores"])  # Candidate probabilities.
print(result["fields"]["priority"]["logits"])
```

The output has this shape. The values depend on the model:

```json
{"priority": "HIGH", "requires_review": true}
```

Load the scorer once and reuse it for each new context. The latest checkpoint
uses T=1.0; the following fitted temperature applies only to the original release. For revision
`93ec5d6ff1a9cd31d6cc0e0c58d312465d36de7c` of Bespoke-Nimble-9B, both scorers
use a temperature of 2.179 by default. The scorers need this full revision hash,
and a short hash such as `93ec5d6` does not match. The download step above saves
the full hash in `.cache/nimble-model.json`. We fitted this temperature so that
the probabilities better match how often the answers are right. See
[Probability temperature](#probability-temperature). For other models, the
default temperature is `1.0`, except for
[`Bespoke-Nimble-9B-v2`](https://huggingface.co/bespokelabs/Bespoke-Nimble-9B-v2):
v2 automatically uses **2.179078721266035** in both scorers, including local merges
whose `READY.json` identifies its adapter. This is a transferred release default,
not a temperature fitted independently for v2. Documentation-only Hub revisions
retain this default. Deliberately using raw v2 probabilities requires both
`temperature=1.0` and `allow_uncalibrated=True`; passing only `temperature=1.0`
raises an error. Other positive temperatures remain explicit overrides. See the
[scoring guide](docs/PARALLEL_SCORING.md) for the schema rules and the ways you
can run the scorer.

## Methodology

This section documents the original release’s data and recipe. The latest checkpoint is identified in [Updates](#updates).

The serving methodology and training data curation are heavily inspired by [Bespoke-MiniCheck](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B).

### Serving
We follow the approach laid out by [Niels Rogge](https://x.com/NielsRogge): see this [post on how Jev does decoding](https://x.com/NielsRogge/status/2100239244501430438).

In a nutshell:
* Process the context and schema once (prefill the KV-cache)
* We obtain the scores for the tokens we care about.

We used this approach (we didn't have to do kv-cache prefill) in Bespoke-MiniCheck, since it always returned a single json tuple: `{"is_claim_supported_by_context": p}`.

### Contrastive data curation

The challenge here is that we don't have access to probabilities from a teacher model (or humans). But as you saw above, we just need to somehow get the logits and ensure the logits are as calibrated to estimate the probabilities as possible.

We push the model to be calibrated to be a better decision maker by creating negative examples, which forces the model to become a better discriminator.

So we made the training data with a new method that we call contrastive data
curation. In this method, we write two examples that are almost the same. They
differ in one relevant fact, and this difference changes the correct answer.
Everything else stays the same, including the question and the policy. From
these pairs, the model learns which evidence should change its decision.

[![Watch the contrastive data curation video: changing the signer from Mira to Noah flips the answer from true to false.](assets/video/contrastive-curation/poster.jpg)](assets/video/contrastive-curation/contrastive-curation.mp4)

[Watch the 34-second explanation](assets/video/contrastive-curation/contrastive-curation.mp4) (silent).

In this example, the rule is that a refund is authorized only when its sole
authorization was signed by someone who can approve refunds for that account.
The example has two evidence sentences, and you need both of them to answer.

| Evidence | First example | Changed example |
| --- | --- | --- |
| Who can approve refunds | Only Mira may authorize refunds for account 42. | Unchanged |
| Authorization record | The sole authorization for this refund on account 42 was signed by **Mira**. | The sole authorization for this refund on account 42 was signed by **Noah**. |
| Is the refund authorized? | `true` | `false` |

Our curation pipeline uses this idea for Choice, Noul and Score tasks. It has
four steps:

1. Check the decision rules. We start from the schema and the policy of a
   training source. We write down the basic facts that the rules depend on.
   Then we check that the rules can lead to different answers.
2. Build the pair. We write two evidence sentences, and you need both of them
   to find the answer. Then we change at most eight words in one of the
   sentences. We make this edit to change one fact, which we call the focus
   fact, and so the label changes too. The rest of the context and the other
   facts stay the same.
3. Check both examples. We use separate model calls to check the facts in each
   example. We also use these calls to check that the example is consistent
   with the policy and that the text does not hint at the answer. Then we
   remove each evidence sentence in turn. With either sentence removed, the
   focus fact must become unknown, even with all of the other text present.
   This way, we know that no other text gives away the answer.
4. Make the labels. We use code to apply the checked rules to the checked
   facts. We keep a pair only when every required check passes and the two
   labels differ. We save all model requests and responses, along with the
   check results. You can use them to replay the whole process offline.

The examples with an evidence sentence removed are only checks. We do not add
them to the training data with labels, because missing evidence does not mean
that the answer is false or that the score is low. A source family is the group
of examples that we built from one training source. We keep both examples of a
pair, and all examples from one source family, in the same split. The split is
either training or evaluation.

#### Current dataset

There is one training set and one held-out set.

| File | Examples | Use |
| --- | ---: | --- |
| [data/train.jsonl](data/train.jsonl) | 2,676 | Original release training set |
| [data/eval.jsonl](data/eval.jsonl) | 324 | Frozen final evaluation only |

The published model's training data covers **10 subject categories**. The tables
below count only its 2,676 training examples and the 324-example holdout.
Category counts come from each record's `domain` field; the holdout covers six
of these categories.

| Category | Training examples | Held-out examples |
| --- | ---: | ---: |
| Commerce | 242 | 58 |
| Education | 230 | 70 |
| Home | 300 | 0 |
| Media | 256 | 44 |
| Public services | 194 | 106 |
| Science | 300 | 0 |
| Software | 300 | 0 |
| Supply chain | 270 | 30 |
| Travel | 284 | 16 |
| Workplace | 300 | 0 |
| **Total** | **2,676** | **324** |


Across these subjects, each example asks one of three
[typed questions](https://docs.typesafe.ai/primitives):

| Task type | Judgment | Training examples | Held-out examples |
| --- | --- | ---: | ---: |
| Choice | Select one candidate | 856 | 146 |
| Noul (Boolean) | Decide whether a condition holds | 888 | 114 |
| Score | Judge an ordered rubric level | 932 | 64 |
| **Total** | | **2,676** | **324** |

All of the labels are synthetic: a model checked them, and no person has reviewed them. Separate calls to the same model can make the same mistake, so the checks can miss some errors. See the
[generation and replay guide](docs/TRAINING_EVAL_CURATION.md) for the full
method.

The command below checks the data files. It needs no GPU and makes no API
calls. It confirms that the files match their saved checksums and have the
expected number of examples. It also confirms that no example or source family
appears in both the training set and the evaluation set.

```sh
.venv-curator/bin/python -m nimble.training.verify_dataset
```

See the [dataset details](docs/DATASET.md) and the
[training guide](docs/NIMBLE_TRAINING.md). The curation guides also describe
older ways that we built data. We no longer keep the source folders from those
older methods.

### Finetuning

The trainer applies LoRA to Qwen3.5-9B, optimizing cross-entropy over the allowed candidate logits. It learns the typed decision directly. Saved Jev probabilities are available for future soft-target distillation if you need it, but the current training objective uses hard reference labels that are not derived from Jev.

The final recipe uses these settings:

- LoRA rank 16
- Learning rate 5e-5
- Effective batch size 8
- Random seed 17
- One epoch of training

It preserves the three-epoch linear learning rate schedule used during selection, stopping after the selected epoch. Training uses BF16 and a 2,048-token prompt limit. Tuning ran on L40S; the final fit and evaluation ran on H100.

### Evaluation on 324 held-out examples

![Reference-label agreement on the same 324 examples: Bespoke-Nimble-9B 90.12%, Qwen3.8-27B 84.88%, Qwen3.5-9B 66.36%, Qwen3.5-4B 61.42%, Qwen3.5-0.8B 45.37%, and Gemma 3 270M IT 28.70%.](assets/evidence-324-comparison.svg)

| Model | Reference matches | Agreement |
| --- | ---: | ---: |
| Gemma 3 270M IT | 93/324 | 28.70% |
| Qwen3.5-0.8B | 147/324 | 45.37% |
| Qwen3.5-4B | 199/324 | 61.42% |
| Qwen3.5-9B | 215/324 | 66.36% |
| Qwen3.8-27B | 275/324 | 84.88% |
| **Bespoke-Nimble-9B** | **292/324** | **90.12%** |

On these 324 examples, Bespoke-Nimble-9B matched 17 more reference labels than
the untuned 27B model, which is 5.25 percentage points more. The untuned
models are models that we did not fine-tune for this task. We tested all six
models on the same examples with the same reference labels. We ran Gemma and
the untuned Qwen models on an H100 GPU. For Bespoke-Nimble-9B, we reused
checked results from an earlier H100 run.

The reference labels are synthetic. The 324 examples form 162 pairs of closely
related examples. All of them come from only six source families, so this is a narrow
test.

For the untuned models, we computed the scores of the candidate answers in FP32,
a 32-bit number format. For Bespoke-Nimble-9B, we kept the setup that we had
already checked, which computes the output layer in BF16. In a new run of the
untuned 9B model, one answer that had been a 50/50 tie was no longer a tie. This
changed the model's count from 214 to 215. For rating tasks, we count a match
when the most probable level equals the reference level. The
[machine-readable comparison](assets/evidence-324-results.json) contains
the reference-match counts shown above.

We checked the saved adapter in two ways. After we reloaded it, it gave exactly
the same logits as before. When we turned the adapter off, the model gave the
same results as the base model. We ran these checks only on the CUDA path that
loads the adapter without merging it. We did not run a separate quality test on
the merged model that the Mac and Linux quickstarts use. See the
[training guide](docs/NIMBLE_TRAINING.md) for the commands and for the contract
file saved with each model. In the contract file, we record the base model and
the prompt format that the model expects.

For external, human-labeled tests on tasks outside these training categories, see
the [public benchmarks guide](docs/PUBLIC_BENCHMARKS.md), which runs Bespoke-Nimble-9B
and Jev on the same records from thirteen public subsets, starting with VitaminC.

### Probability temperature

The scorers turn the logits into probabilities with the softmax function. Before
the softmax, they divide the logits by a number that is called the temperature.
With a temperature above 1, the probabilities are less extreme. The order of the
answers by probability is the same at any temperature. So the model picks the
same answer at any temperature. The probabilities themselves do change, and so
does an expected level that you calculate from them. If your code compares a
probability or an expected level with a threshold, test the threshold again.

The latest checkpoint uses T=1.0 without a separate fit. The following results
describe the original release. We fitted one temperature for revision `93ec5d6` of Bespoke-Nimble-9B. We used
two sets of 300 examples, and the two sets come from different sources. None of
these examples are in the training data or in the 324 held-out examples above.
On the first set, we picked the temperature with the lowest log loss. The log
loss is the average negative log of the probability that the model gave to the
correct answer. Then we checked the temperature on the second set. Before the
check, we decided to keep the temperature only if the log loss on the second set
went down and the Brier score did not go up. The fitted temperature is 2.179.
The hosted API and both local scorers use it for this revision.

At a temperature of 1, the probabilities were too high. On the second set, the
average probability of the picked answer was 0.89, but only 73% of the picked
answers were right. The table shows the results at both temperatures. Lower is
better for each measure.

| Examples | Measure | Temperature 1 | Temperature 2.179 |
| --- | --- | ---: | ---: |
| Second set (300) | Expected calibration error | 0.128 | 0.066 |
| Second set (300) | Log loss | 0.692 | 0.555 |
| Second set (300) | Brier score | 0.348 | 0.295 |
| Held-out set (324) | Expected calibration error | 0.052 | 0.054 |
| Held-out set (324) | Log loss | 0.318 | 0.259 |
| Held-out set (324) | Brier score | 0.154 | 0.144 |

For the expected calibration error, we sort the examples into ten groups by the
probability of the picked answer. In each group, we compare the average
probability with how often the picked answer is right. The expected calibration
error is the average of these gaps, weighted by the size of each group. For the
Brier score, the correct answer counts as 1 and each other answer counts as 0.
The Brier score is the sum of the squared gaps between these numbers and the
probabilities, averaged over the examples.

In 24 of the 300 examples in the second set, the correct answer is a set of
probabilities instead of one answer. For these examples, the log loss and the
Brier score compare the model's probabilities with those reference
probabilities. The expected calibration error leaves out these 24 examples. At
both temperatures, the model picked the right answer on 220 of the 300 examples
in the second set and on 292 of the 324 held-out examples.

The results are not better for every kind of question. On the 64 rating
questions in the 324 held-out examples, the probabilities of the picked answers
became too low for how often those answers were right. The expected calibration
error for these questions rose from 0.105 to 0.177.

We fitted the temperature on the CUDA path that loads the adapter without
merging it. The hosted API and the Mac and Linux quickstarts use merged weights.
The logits from merged weights can be slightly different. We did not check the
temperature again on the merged weights.

### Observed inference latency

In the table below, each time is in milliseconds per example. We calculated
these times from the timing that we saved for each request. Each example has
one question. The local models return a typed answer and the
probability of each candidate answer. The OpenRouter models generate text in
the usual way, with the reasoning setting at medium. For local scoring, we run
the model once per example. We do not sample more than once, and the model does
not write an explanation.

| Model | Examples | Median (ms) | Mean (ms) | p95 (ms) | Run / dataset |
| --- | ---: | ---: | ---: | ---: | --- |
| Gemma 3 270M IT | 324 | 21.8 | 23.6 | 29.2 | H100 · contrastive holdout |
| Qwen3.5-0.8B | 324 | 48.6 | 49.4 | 60.2 | H100 · contrastive holdout |
| Qwen3.5-4B | 324 | 58.0 | 58.6 | 70.3 | H100 · contrastive holdout |
| Qwen3.5-9B | 324 | 58.1 | 59.8 | 75.8 | H100 · contrastive holdout |
| Qwen3.8-27B | 324 | 145.3 | 145.2 | 185.5 | H100 · contrastive holdout |
| Bespoke-Nimble-9B | 120 | 106.0 | 110.1 | 119.8 | H100 · contrastive holdout|
| Bespoke-Nimble-9B | 324 | 444.0 | 546.0 | 981.0 | M5 Pro 64GB · contrastive holdout|
| DeepSeek-V4.1-Flash | 100 | 2896.4 | 5238.0 | 15065.4 | OpenRouter / Fireworks · general eval |
| Qwen3.8 2.4T A95B | 100 | 2792.3 | 3108.0 | 5110.5 | OpenRouter / Modal · general eval |


## Documentation and development

| I want to… | Start here |
| --- | --- |
| Define fields or understand parallel scoring | [Scoring guide](docs/PARALLEL_SCORING.md) |
| Compare Nimble and Jev interactively | [Comparison app](docs/COMPARISON_APP.md) |
| Host the published checkpoint on Modal | [SGLang deployment](docs/MODAL_SERVING.md) · [Try the public API](docs/TRY_NIMBLE.md) |
| Understand the retained training and evaluation data | [Dataset guide](docs/DATASET.md) |
| Evaluate on public, human-labeled benchmarks | [Public benchmarks](docs/PUBLIC_BENCHMARKS.md) |
| Create or replay contrastive training data | [Curation guide](docs/TRAINING_EVAL_CURATION.md) |
| Train or use a schema adapter | [Training guide](docs/NIMBLE_TRAINING.md) |
| Build on the hosted Nimble API with a coding agent | [Agent skill](#agent-skill) |

Compare two models only when both were tested on the same examples in the same
way. The guides describe how to generate data and evaluation outputs locally;
these generated files are not committed to Git.

### Agent skill

The Nimble agent skill helps coding agents build on the hosted Nimble API at
`api.bespokelabs.ai`. It covers writing questions, choosing a model, handling
errors, and acting on the probabilities. It does not cover running the model
from this repository locally. You can [read the skill](plugins/nimble/skills/nimble/SKILL.md)
directly.

To install it in Claude Code:

```sh
claude plugin marketplace add bespokelabsai/nimble
claude plugin install nimble@bespokelabsai
```

On Claude Code 2.1.275 or later, `/plugin install nimble --marketplace bespokelabsai/nimble`
does both steps at once. In Claude Code, you can call the skill directly with
`/nimble:nimble`.

To install it in another agent, use [skills.sh](https://skills.sh) and select
your agent when asked:

```sh
npx skills add bespokelabsai/nimble --skill nimble
```

To have an agent install the skill for you, give it this prompt:

```text
Install the Nimble skill. If you're in Claude Code, run `claude plugin marketplace add bespokelabsai/nimble`, then `claude plugin install nimble@bespokelabsai`. If you're in another agent, run `npx skills add bespokelabsai/nimble --skill nimble` and select your agent. Use one installation method. You can read the skill directly at https://github.com/bespokelabsai/nimble/blob/main/plugins/nimble/skills/nimble/SKILL.md (raw: https://raw.githubusercontent.com/bespokelabsai/nimble/main/plugins/nimble/skills/nimble/SKILL.md). Then use the Nimble skill when working on this project.
```

### Development

Use a separate Python environment for each of these, because they need
different package versions:

- MLX
- PyTorch
- Curator

The dependency lists are in [requirements/](requirements/). From the project
root, run the offline tests that apply to your change.

```sh
.venv-mlx/bin/python -m unittest tests.test_parallel_scorer tests.test_evaluate_pilot tests.test_model_evaluation
.venv-curator/bin/python -m unittest tests.test_dataset_io tests.test_diverse_dataset
```

To measure how much time MLX saves by processing the shared context once for
several fields, run the benchmark for schemas with several fields.

```sh
.venv-mlx/bin/python -m nimble.evaluation.benchmark_parallel --repeats 3
```

Each record in the saved dataset evaluations has only one field. So you cannot
use those evaluations to measure the time saved by scoring several fields in
parallel. Their recorded times are also not from a controlled serving test.

### Folder layout

```text
nimble/
  scoring/       # Local MLX and PyTorch inference
  datasets/      # Generation, curation, and TypeSafe labeling
  evaluation/    # Quality metrics and inference benchmarks
  training/      # Schema-aware CUDA LoRA training
examples/        # Schemas and saved example outputs
data/            # train.jsonl (2,676), eval.jsonl (324), and verification metadata
evaluations/     # Generated locally; not included in Git
assets/          # Comparison graphics, source results, and videos
docs/            # Current usage, training, curation, and deployment guides
ignore/          # Local archive of historical docs and assets; not included in Git
requirements/    # Backend-specific dependencies
tests/           # Offline and small-model checks
plugins/nimble/  # Agent skill for the hosted Nimble API (see Agent skill)
.claude-plugin/  # Marketplace file that installs the agent skill
```

## Authors

* Bespoke Labs, Shreyas Pimpalgaonkar, Anirudha Ramesh, Pratik Dalal, Maheswaran Sathiamoorthy

## Citation

If you use this repository, please cite it. Also give the model revision and
the dataset release that you used.

```bibtex
@misc{nimble2026,
  author = {{Bespoke Labs} and Pimpalgaonkar, Shreyas and Ramesh, Anirudha and Dalal, Pratik and Sathiamoorthy, Maheswaran},
  title = {Nimble},
  year = {2026},
  howpublished = {\url{https://github.com/bespokelabsai/nimble}},
  note = {Model: https://huggingface.co/bespokelabs/Bespoke-Nimble-9B}
}
```

## Acknowledgments

1. [TypeSafe](https://typesafe.ai) for making Jev.
2. [Niels Rogge](https://x.com/NielsRogge) for a [post on how Jev does decoding](https://x.com/NielsRogge/status/2100239244501430438).
3. [Harsha Gundala](https://x.com/harshagundal) for [inspiring us to work on this](https://x.com/harshagundal/status/2100044305536889015).
4. [Greg Durrett](https://gregdurrett.github.io/) and [Liyan Tang](https://www.tangliyan.com/)'s work on MiniCheck (and check out Bespoke-MiniCheck which we did with them), which was two years early and laid the foundations.
