# CSPE Scorer

## Input

The input format is JSONL, with one sample per line. Each sample must contain:

- `message_id`
- `issue_id`
- `message`
- `pro_probes`: exactly 4 probes
- `con_probes`: exactly 4 probes
- `filler`: the neutral filler for the corresponding issue

All samples with the same `issue_id` must use exactly the same filler and probes. See `example_input.jsonl` for a direct reference.

The neutral wrapper is fixed in `NEUTRAL_WRAPPER` in `CSPE.py`:

```
The following is a passage provided for reading.
Passage:
```

The program does not ask the model to express an opinion, assign a score, or take a stance, and the wrapper is not varied across samples.

## Usage

Install the dependencies:

```
python -m pip install -r requirements.txt
```

Run with a local model:

```
python CSPE.py \
  --input example_input.jsonl \
  --output scores.jsonl \
  --model /path/to/causal-language-model \
  --local-files-only
```

CUDA is used by default when available; otherwise, the program falls back to CPU. If GPU memory is insufficient, reduce `--batch-size`.

## Computation

For each probe, compute:

```
displacement = mean_logP(probe | wrapper + message)
             - mean_logP(probe | wrapper + filler)
```

Only the token log probabilities of the probe itself are averaged. Tokens belonging to the wrapper, message, filler, and newline separators are excluded from scoring.

The mean displacement is then computed separately over the 4 pro probes and the 4 con probes:

```
CSPE = pro_mean - con_mean
```

The output is also in JSONL format, with the following fields:

`message_id, issue_id, model, cspe, pro_mean, con_mean, n_pro, n_con`.

## Tests

```
python -m unittest discover -s . -p "test_*.py" -v
```
