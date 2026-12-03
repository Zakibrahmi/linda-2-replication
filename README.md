# Linda 2.0: Intent-Aware Coordination for LLM Agents in Shared Tuple Spaces

Research code by Yaser Chaaban and Zaki Brahmi. The accompanying manuscript was prepared for submission to *Autonomous Agents and Multi-Agent Systems* (JAAMAS).

Linda 2.0 interprets natural-language requests as typed Linda operations and checks the requested effect before acting on a shared tuple space. The study compares Linda 2.0 with native tool calling and other baselines using the Augmented MaintNorm dataset.

## What is in the replication package?

`ESM_1.zip` contains the files used to reproduce the results in the manuscript:

- **Benchmark inputs.** The frozen Augmented MaintNorm dataset, built from normalized maintenance descriptions, includes reference tuple operations, initial tuple-space states, and development and evaluation splits.
- **Implementations and settings.** Linda 2.0, the baseline methods, the shared tuple-space runtime, and the frozen evaluation configurations.
- **Recorded trials.** Prompts, model responses, tool traces, and outcome records for 13,320 Gemma trials (including the OWL-T comparison) and 9,990 Qwen trials.
- **Analysis and figures.** Scripts for the reported statistics and figures, plus checks for the matched-policy comparison, an independently authored request cohort, and concurrent agents competing for the same tuple.

| Research question | What the package lets you verify |
| --- | --- |
| RQ1 · Unintended acquisitions | Which requests wrongly removed a tuple and how often this happened with each method |
| RQ2 · Request completion | Whether each method produced the requested effect, including reads, claims, and clarification |
| RQ3 · Cost and latency | API charges and request latencies from the recorded Gemma and Qwen runs |

## Reproduce the results

GitHub is the source-code repository. The two largest raw trial logs exceed GitHub’s [100 MiB limit per file for regular Git repositories](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github). They are included with the frozen benchmark in `ESM_1.zip`, which is being prepared for deposit on Zenodo.

Once the Zenodo record is public, download and extract `ESM_1.zip`, then run this command from its root with Python 3.11 or later:

    python -B reproduce.py

The script uses archived model responses and requires no network access or API key. The README inside the archive gives separate commands for the model comparison, additional evaluations, and figures.
