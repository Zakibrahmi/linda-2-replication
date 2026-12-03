# Linda 2.0: Intent-Aware Coordination for LLM Agents in Shared Tuple Spaces

Research code by Yaser Chaaban and Zaki Brahmi. The accompanying manuscript was prepared for submission to *Autonomous Agents and Multi-Agent Systems* (JAAMAS).

Linda 2.0 interprets natural-language requests as typed Linda operations and checks the requested effect before acting on a shared tuple space. The study compares Linda 2.0 with native tool calling and other baselines using the Augmented MaintNorm dataset.

## Replication package

The full replication package includes the frozen benchmark, trial logs, and analysis scripts. After extracting the archive, run the following command at its root to reproduce the reported results offline, without an API key.

    python -B reproduce.py
