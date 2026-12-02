# Dataset, annotation and disclosure sheet

All numbers come from the notebook output (sections 1 and 3). Re-run the notebook if anything changes and update this sheet. Items marked **TODO** need a decision or a number only the team has.

## Task and labels
Claim: "Climate change and global warming is a serious concern." Labels: Favour (comment supports the claim), Against (comment opposes or denies it), None (neutral, unrelated or no stance).

## 9. How the dataset was created
* **Source:** TweetEval `stance_climate` (English tweets, SemEval 2016 Task 6, target "Climate Change is a Real Concern"), Hugging Face `cardiffnlp/tweet_eval`. Official train, validation and test splits kept.
* **Creation method:** machine translation of the English tweets into Hindi and Bengali with NLLB-200 distilled 600M (`facebook/nllb-200-distilled-600M`, CC-BY-NC 4.0).
* **Not used:** no web scraping, no YouTube data, no Generative AI generated training comments. **TODO:** if you add any LLM generated or scraped comments before the final run (`SYNTH_PATH` or `GOLD_PATH` in the notebook), change this paragraph and say exactly how they were produced and checked.
* **Hand written examples:** 18 short example comments (9 Hindi, 9 Bengali, 6 per class) written by the team, used only as a smoke test. Too small for conclusions.
* **Romanised copies:** half of the training comments also appear in Latin script, made by rule based transliteration (`indic-transliteration`, ITRANS then simplification) to imitate Hinglish and Banglish.

## 10. Annotation scheme
No new annotation was done for the training or translated evaluation data. Labels are inherited from the English TweetEval/SemEval-2016 annotations (mapping 0 to None, 1 to Against, 2 to Favour) and carried over unchanged to the translations. **TODO:** confirm in the SemEval-2016 Task 6 paper how those labels were collected before you describe the original annotation in the paper. If you annotate real Hindi/Bengali comments, describe the guideline above, the number of annotators and Cohen's kappa.

## 11. Dataset statistics
| Split | Comments | Hindi | Bengali | Favour | Against | None |
| --- | --- | --- | --- | --- | --- | --- |
| English source train / val / test | 355 / 40 / 169 | | | 191 / 21 / 123 | 13 / 2 / 11 | 151 / 17 / 35 |
| Train (after LaBSE filter, with romanised copies) | 940 | 478 | 462 | 515 (54.8%) | 34 (3.6%) | 391 (41.6%) |
| Validation (translated, unfiltered) | 80 | 40 | 40 | 42 (52.5%) | 4 (5.0%) | 34 (42.5%) |
| Test (translated, unfiltered) | 338 | 169 | 169 | 246 (72.8%) | 22 (6.5%) | 70 (20.7%) |

Translation quality: LaBSE similarity between English source and translation, mean 0.823 (Hindi) and 0.804 (Bengali); threshold 0.70; 11.7% of training pairs dropped, mostly degenerate repeated words. Mean length 15.5 words; 33% of training text is romanised, 12% code mixed. Subwords per word: MuRIL 1.51, XLM-R 2.06. Training set has 2 duplicate comments.

## 12. External data and pretrained resources
| Resource | Used for | Source |
| --- | --- | --- |
| TweetEval stance_climate | source of all labelled data | huggingface.co/datasets/cardiffnlp/tweet_eval |
| NLLB-200 distilled 600M | translation to Hindi and Bengali | Costa-jussa et al. 2022, `facebook/nllb-200-distilled-600M` |
| LaBSE | translation quality filter | `sentence-transformers/LaBSE` |
| XLM-R base, MuRIL base | fine tuned classifiers | `xlm-roberta-base`, `google/muril-base-cased` |
| mDeBERTa-v3 XNLI | fine tuned classifier (stance as NLI); the checkpoint was already trained on multilingual NLI data by its authors | `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` |
No other labelled dataset was used. IndicXNLI and a LoRA LLM were planned in the Milestone 2 report but are **not** part of the current pipeline; **TODO:** remove or add them to match what you finally submit.
