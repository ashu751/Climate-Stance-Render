# Technical document checklist (max 6 pages, research paper format)

The instructor's rule is that the paper must be written by the team without Generative AI, so this file contains no draft text. It lists the sections the evaluation expects, where each fact lives in this repo, and what only you can supply. Write the prose yourselves, in your own words, from your own runs.

| Section | What must be there | Where to get it |
| --- | --- | --- |
| Abstract, Introduction | problem, why Hindi/Bengali stance is hard, contributions | your own understanding; Milestone 1 literature review |
| Related work | cite the papers you actually read | your Milestone 1 references |
| Dataset (items 9 to 12 of the brief) | how data was created, annotation scheme, statistics, external data | `docs/DATASET_AND_DISCLOSURE.md` (resolve every TODO first) |
| Method | preprocessing, translation + LaBSE filter, romanised copies, three models, claim/comment pairing, NLI framing, soft vote | notebook sections 2 and 5; diagram `docs/architecture.png` (needs a figure caption) |
| Experimental setup | optimiser, learning rate, batch size, epochs, seeds, hardware, class weighted loss, metrics | notebook cell with `BASE`, `results` of `run_config.json` |
| Results | main table with macro F1 and 95% CI, per class F1, confusion matrix, final hidden set score if you get it | `results_*.csv`, notebook section 6 and 7.1 |
| Ablations and robustness | claim removed, no cleaning, no filter, no romanised copies, unweighted loss; romanisation, noise, code mixing, social noise | notebook sections 5.2 and 6.2 |
| Error analysis | Against class failure, keyword shortcut, examples | notebook section 7, `errors_to_annotate.csv` (fill `error_type` yourselves) |
| Deployment | where it is hosted, how to call it | `docs/DEPLOY.md` and the live URL |
| Limitations, conclusion | translated training data, tiny Against class, noisy validation | your own analysis |
| Originality statement | say whether any Generative AI was used anywhere in the work | the brief asks for honesty here |

Page budget suggestion: 0.5 intro and related work, 1 dataset, 1 method with the diagram, 0.5 setup, 1.5 results, 0.5 error analysis, 0.5 deployment and limitations, 0.5 references. Use a conference two column template.
