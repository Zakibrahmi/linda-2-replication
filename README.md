# Linda 2.0: Intent-Aware Coordination for LLM Agents in Shared Tuple Spaces

Research code by Yaser Chaaban and Zaki Brahmi. The accompanying manuscript was prepared for submission to *Autonomous Agents and Multi-Agent Systems* (JAAMAS).

Linda 2.0 interprets natural-language requests as typed Linda operations and checks the requested effect before acting on a shared tuple space. The study compares Linda 2.0 with native tool calling and other baselines using the Augmented MaintNorm dataset.

## Project structure

| Path | Purpose |
| --- | --- |
| [`Experiments/`](Experiments/) | Linda tuple-space runtime, Linda 2.0 and baseline coordination logic, and shared experiment settings. |
| [`Aug_MaintNorm/`](Aug_MaintNorm/) | Builds the benchmark, runs the evaluation, computes safety metrics, and compares against OWL-T. |
| [`Aug_MaintNorm/QwenReplication/`](Aug_MaintNorm/QwenReplication/) | Qwen evaluation plans and Gemma–Qwen comparison scripts. |
| [`Robustness/`](Robustness/) | Matched-policy replay, independent-request scoring, and concurrent acquisition tests. |
| [`Figures/`](Figures/) | Generates the results plot and architecture diagrams. |
| [`reproduce.py`](reproduce.py) | Main entry point for offline verification using the full archive. |
| [`paired_error_analysis.py`](paired_error_analysis.py) | Exploratory analysis of paired errors, company breakdowns, and error penalties. |

## Run the code

Use Python 3.11 or later. Offline verification uses the frozen benchmark and recorded trial logs in `ESM_1.zip`. The Zenodo link for these inputs will be added after the deposit is published.

Extract the archive and run this command from its root:

    python -B reproduce.py

The command verifies the reported results using archived model responses and runs without network access or an API key.
