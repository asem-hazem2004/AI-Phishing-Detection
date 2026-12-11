# A Comparative Study of Machine Learning Algorithms for Phishing Email Detection

University Critical Thinking course · 29 November 2026

## Abstract

This study compares Multinomial Naive Bayes, Logistic Regression, and LinearSVC using TF-IDF email text features. It retains the original Spanish random holdout and adds five-fold stratified group cross-validation on 1,333 historical Spanish emails and 1,900 publisher-generated English simulations. Groups combine near-duplicate wording and, for English, the published template families. Every fold fitted its own TF-IDF vocabulary and contained zero detected groups shared with training. Spanish LinearSVC led with 95.20% mean F1. English Naive Bayes led with 85.07% mean F1 and a sample standard deviation of 16.70 percentage points. The English results characterize template generalization in the simulation. Accuracy on real English inboxes remains unmeasured.

## Introduction

Phishing emails can imitate trusted communication and persuade recipients to disclose information or take unsafe actions [1]. A classifier that flags ordinary email can disrupt work, while one that misses phishing can give a reader false reassurance. This project compares both errors and examines whether the evaluation reflects the kinds of messages a classifier will encounter. The local Streamlit app demonstrates how classifiers can disagree on the same redacted text.

## Literature Review

Fette, Sadeh, and Tomasic showed that supervised phishing detection can combine signals from different parts of an email [1]. This project studies the narrower text-only task. Work by Salton and Buckley establishes the use of term weighting in document representations [2]. Here, TF-IDF keeps the representation shared across all three classifiers and allows repeatable training on a standard computer.

Kapoor and Narayanan describe how leakage can make machine learning results more optimistic than the intended use warrants [3]. Broder shows how overlap between sets of word sequences can quantify document resemblance [4]. These ideas motivate grouping near-duplicate messages before partitioning and learning vocabulary and weights from only each fold's training records.

## Research Question

How do three TF-IDF classifiers compare on historical Spanish email and simulated English email when related messages are kept in the same fold, and how do the Spanish results differ from the archived random holdout?

The objectives were to compare accuracy, precision, recall, and F1 on shared folds, quantify fold-to-fold variation, check for group overlap, and document the limits of the resulting predictions.

## Methodology

1. **Clean the data.** Use sanitized subject and body words for Spanish and sanitized body text for English. Strip link and contact strings, markup, digits, and punctuation. Normalize the labels to `0` (legitimate) and `1` (phishing). Drop empty text, invalid labels, all exact-text label conflicts, and same-label text repetitions. For English, merge the source templates behind identical sanitized text before dropping repeated rows.
2. **Identify related messages.** For each clean message, form a set of contiguous word trigrams. Compare pairs by Jaccard similarity, the intersection size divided by the union size. Join pairs at or above 0.75, and join English records sharing a source family. Use the connected components of these links as groups so that chains of related messages stay together. Group identification uses fixed, label-independent rules.
3. **Split and audit.** Use scikit-learn's `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` [5], [6]. Each model receives the same partitions. Every cleaned row receives one out-of-fold prediction, every group receives one test fold, and both classes appear in each training and test partition. The first fold is the predeclared reference fold. Its three fitted classifiers are the ones loaded by the app for that language.
4. **Learn features inside each fold.** Fit a new TF-IDF vectorizer on the training texts, then use it to transform the test texts. Use the baseline settings of word unigrams and bigrams, minimum document frequency of two, at most 40,000 features, sublinear term frequency, and L2 normalization. Only text enters the vectorizer. The group and template identifiers determine the split.
5. **Train and score.** Use Multinomial Naive Bayes with Laplace smoothing (`alpha=1`), Logistic Regression with `C=1` and the L-BFGS solver, and LinearSVC with `C=1` and squared hinge loss. Keep the original model settings and default decision rules. Treat phishing as the positive class. Accuracy is the share of correct labels, precision is the share of flagged emails labeled phishing, recall is the share of phishing emails flagged, and F1 is the harmonic mean of precision and recall.
6. **Summarize the experiment.** Report the arithmetic mean and sample standard deviation (`n - 1` denominator) across the five folds for each metric. Benchmark fit and the median of 25 warm batch predictions on precomputed matrices. Report the reference fold separately as one of the five folds. The recorded experiment used Python 3.13.2 and scikit-learn 1.9.1.

## Dataset Description

SpaPhish v5 contains 1,395 real Spanish-language emails from contributor-managed inboxes, with records spanning 2014–2025. Its creators manually anonymized identifying details [7], [8]. The original sanitized derivative and label mapping are used for both the archived and grouped studies. Cleaning removed 62 exact-text repetitions, yielding 663 legitimate and 670 phishing messages.

The CC BY 4.0 English *Phishing validation emails dataset* version 3 has 1,000 records per class [9]. This project uses its 1,900 publisher-generated texts and their 52 documented templates. It excludes 100 carried-forward messages of mixed or uncertain origin. The authors describe the overall release primarily as a validation resource. This study uses the generated portion for a bounded classroom simulation with entire templates held out. The verified public MeAJOR v2.0 Parquet listed only TREC sources among its nonmissing source entries, so it was excluded from phishing training [10]. [Dataset provenance and file checksums](../dataset/README.md)

| Corpus and stage | Legitimate | Phishing | Total |
| --- | ---: | ---: | ---: |
| Spanish published release | 664 | 731 | 1,395 |
| Spanish after cleaning | 663 | 670 | 1,333 |
| Spanish reference training | 530 | 536 | 1,066 |
| Spanish reference test | 133 | 134 | 267 |
| English published release | 1,000 | 1,000 | 2,000 |
| English simulation input and after cleaning | 923 | 977 | 1,900 |
| English reference training | 744 | 785 | 1,529 |
| English reference test | 179 | 192 | 371 |

## Experimental Results

The archived Spanish split used the original 80/20 stratified row holdout with seed 42. Its model files and results are retained. The grouped Spanish reference fold has the same test class counts and different test messages. The English grouped reference fold tests 10 template groups. FP and FN denote false positives and false negatives. The saved measurements also include true positives, true negatives, fit times, and batch prediction times. [Archived Spanish metrics](../results/20261129T160501Z-9ff9db7b/metrics.csv) · [Grouped Spanish reference metrics](../results/grouped/es/20261129T165529Z-a77fb62f/metrics.csv) · [Grouped English reference metrics](../results/grouped/en/20261129T165535Z-a48a52f8/metrics.csv)

| Evaluation | Model | Accuracy | Precision | Recall | F1 | FP | FN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Spanish | Multinomial Naive Bayes | 89.89% | 94.21% | 85.07% | 89.41% | 7 | 20 |
| Original Spanish | Logistic Regression | 88.76% | 96.43% | 80.60% | 87.80% | 4 | 26 |
| Original Spanish | LinearSVC | 91.76% | 96.67% | 86.57% | 91.34% | 4 | 18 |
| Grouped Spanish, fold 1 | Multinomial Naive Bayes | 94.01% | 99.17% | 88.81% | 93.70% | 1 | 15 |
| Grouped Spanish, fold 1 | Logistic Regression | 92.88% | 99.15% | 86.57% | 92.43% | 1 | 18 |
| Grouped Spanish, fold 1 | LinearSVC | 96.25% | 99.21% | 93.28% | 96.15% | 1 | 9 |
| Grouped English, fold 1 | Multinomial Naive Bayes | 99.46% | 98.97% | 100.00% | 99.48% | 2 | 0 |
| Grouped English, fold 1 | Logistic Regression | 100.00% | 100.00% | 100.00% | 100.00% | 0 | 0 |
| Grouped English, fold 1 | LinearSVC | 100.00% | 100.00% | 100.00% | 100.00% | 0 | 0 |

## Cross-Validation Results

The entries are fold means in percent followed by sample standard deviations in percentage points. Test folds contained 266–267 Spanish emails and 368–395 English emails. All ten folds had zero shared detected groups. [Spanish cross-validation](../results/grouped/es/20261129T165529Z-a77fb62f/cv_summary.csv) · [English cross-validation](../results/grouped/en/20261129T165535Z-a48a52f8/cv_summary.csv) · [Spanish fold audit](../results/grouped/es/20261129T165529Z-a77fb62f/folds.csv) · [English fold audit](../results/grouped/en/20261129T165535Z-a48a52f8/folds.csv)

| Dataset | Model | Accuracy | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Spanish | Multinomial Naive Bayes | 91.67 ± 1.78 | 96.10 ± 2.31 | 87.01 ± 3.32 | 91.29 ± 1.98 |
| Spanish | Logistic Regression | 91.90 ± 1.74 | 98.13 ± 1.07 | 85.52 ± 3.40 | 91.36 ± 2.04 |
| Spanish | LinearSVC | 95.28 ± 1.58 | 97.36 ± 1.93 | 93.13 ± 1.70 | 95.20 ± 1.61 |
| English simulation | Multinomial Naive Bayes | 86.16 ± 13.64 | 86.86 ± 12.88 | 84.28 ± 21.00 | 85.07 ± 16.70 |
| English simulation | Logistic Regression | 85.55 ± 12.69 | 87.19 ± 12.75 | 83.03 ± 19.80 | 84.50 ± 15.42 |
| English simulation | LinearSVC | 84.99 ± 13.68 | 86.65 ± 13.62 | 81.98 ± 21.71 | 83.62 ± 17.11 |

The charts show interval lines within the 0–100% score scale. The table reports the full sample standard deviations. [Spanish mean and standard-deviation chart](../results/grouped/es/20261129T165529Z-a77fb62f/cross_validation.png) · [English mean and standard-deviation chart](../results/grouped/en/20261129T165535Z-a48a52f8/cross_validation.png)

## Classifier Agreement and Disagreement Analysis

We joined the three archived out-of-fold predictions on each original, one-based sanitized dataset row ID within its language. Each of the 3,233 emails appears once, scored by models trained on the other folds. We counted a case as unanimous when all three predicted labels matched. For each classifier pair we divided its matching predictions by the number of evaluated emails. The equal-weight majority rule predicts phishing when at least two classifiers did. Accuracy, precision, recall, and F1 below pool all held-out predictions for each corpus. The preceding cross-validation table weights the five folds equally and reports their sample standard deviations. [Spanish predictions](../results/grouped/es/20261129T165529Z-a77fb62f/cv_predictions.csv) · [English predictions](../results/grouped/en/20261129T165535Z-a48a52f8/cv_predictions.csv)

| Corpus | Evaluated | Unanimous | Disagreed | 3 correct | 2 correct | 1 correct | 0 correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Spanish, historical | 1,333 | 1,249 (93.70%) | 84 (6.30%) | 1,199 | 36 | 48 | 50 |
| English, simulated | 1,900 | 1,862 (98.00%) | 38 (2.00%) | 1,606 | 10 | 28 | 256 |

| Classifier pair | Spanish matches | English matches |
| --- | ---: | ---: |
| Naive Bayes and Logistic Regression | 1,296 (97.22%) | 1,867 (98.26%) |
| Naive Bayes and LinearSVC | 1,265 (94.90%) | 1,870 (98.42%) |
| Logistic Regression and LinearSVC | 1,270 (95.27%) | 1,887 (99.32%) |

| Corpus | Classifier | Accuracy | Precision | Recall | F1 | False positives | False negatives |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spanish | Multinomial Naive Bayes | 91.67% | 96.05% | 87.01% | 91.31% | 24 | 87 |
| Spanish | Logistic Regression | 91.90% | 98.12% | 85.52% | 91.39% | 11 | 97 |
| Spanish | LinearSVC | 95.27% | 97.35% | 93.13% | 95.19% | 17 | 46 |
| Spanish | Majority vote | 92.65% | 97.83% | 87.31% | 92.27% | 13 | 85 |
| English | Multinomial Naive Bayes | 85.95% | 87.53% | 84.75% | 86.12% | 118 | 149 |
| English | Logistic Regression | 85.37% | 87.46% | 83.52% | 85.45% | 117 | 161 |
| English | LinearSVC | 84.79% | 87.23% | 82.50% | 84.80% | 118 | 171 |
| English | Majority vote | 85.05% | 87.30% | 83.01% | 85.10% | 118 | 166 |

The equal-weight vote fell below the strongest individual F1 by 2.92 percentage points in Spanish and 1.02 points in English. In Spanish it flagged four fewer legitimate messages and missed 39 more phishing messages than LinearSVC. In English it matched Naive Bayes's 118 false alarms and missed 17 more phishing messages. A vote preserves every shared error. All three classifiers missed 41 Spanish phishing messages and flagged 9 Spanish legitimate messages in error. The equivalent counts for English were 142 and 114. Of the unanimous predictions, 4.00% in Spanish and 13.75% in English were incorrect. False negatives can expose inbox users to phishing. False positives can delay legitimate correspondence and add review work.

Naive Bayes estimates class-conditional term profiles, Logistic Regression optimizes logistic loss, and LinearSVC fits a margin-based boundary. These objectives can produce different scores on the same TF-IDF vectors. Shared inputs and training folds also give the classifiers opportunities to make correlated errors. The results describe where predicted labels coincide. They do not identify which terms caused any prediction or establish that one voting rule will generalize to a different corpus. The Spanish data come from a limited historical collection, and the English data are simulated with held-out template families. Language, collection, class mix, and template structure vary together.

The companion explorer shows up to ten archived rows per language and agreement category. Seed 42 is the starting point, and each refresh advances it by one. Sampling prioritizes distinct correctness patterns, both actual labels, and available redacted previews. The explorer uses excerpts for qualitative inspection. All metrics use the full set of rows. English IDs refer to the sanitized subset's row order. Preview words are limited to neutral vocabulary and never used to recompute scores.

## Discussion

LinearSVC had the best mean Spanish accuracy, recall, and F1. Logistic Regression had the highest mean Spanish precision, 98.13%, with a lower recall of 85.52%. In English, Naive Bayes had the highest mean F1, with about 0.56 percentage points between it and Logistic Regression based on unrounded values. The English standard deviations were much larger than the gap between those model means. The ranking is descriptive and provides weak evidence for choosing one English classifier over another. [Spanish per-fold metrics](../results/grouped/es/20261129T165529Z-a77fb62f/cv_metrics.csv) · [English per-fold metrics](../results/grouped/en/20261129T165535Z-a48a52f8/cv_metrics.csv)

Two English classifiers reached 100% on the reference fold, but all three scored between 55.45% and 59.57% F1 on fold 4. This spread makes the five-fold dashboard more informative than the single reference fold for understanding the simulation. Language, collection process, and template structure all differ between the two datasets, so the results leave the effect of language itself unresolved.

## Critical Analysis

Spanish grouping found 1,304 qualifying pairs and 1,083 connected components. The 93 multi-message components contained 343 emails. When the same grouping rule was applied retrospectively to the archived split, 34 groups straddled the original training and test partitions and contained 57 of the 267 old test emails. The English grouping found 241 qualifying lexical pairs. Its final 52 groups coincide with the released template families. [Spanish experiment record](../results/grouped/es/20261129T165529Z-a77fb62f/experiment.json) · [English experiment record](../results/grouped/en/20261129T165535Z-a48a52f8/experiment.json)

The Spanish LinearSVC mean F1 increased from 91.34% on the original random holdout to 95.20% under grouped CV, a difference of 3.86 percentage points. The first grouped fold scored 96.15% F1. Group isolation addresses one source of dependence, and the new test assignments also change which messages are scored. The numerical increase leaves the isolated effect of removing overlap uncertain. The original similarity audit used a separate TF-IDF cosine rule and identified 62 close test neighbors. That count measures a different relation from the 57 messages found by the new component rule. [Baseline comparison](../results/grouped/es/20261129T165529Z-a77fb62f/baseline_comparison.csv) · [Original cosine audit](../results/20261129T160501Z-9ff9db7b/similarity_audit.csv)

## Limitations

- **Data coverage.** Spanish messages are historical and drawn from a limited collection of inboxes. The verified English examples are synthetic. Evaluation on independent, anonymized real English email remains future work.
- **Grouping resolution.** Trigram overlap can miss paraphrases or widely varying instances of a campaign. English template IDs cover documented generation families. Real campaign labels and chronological partitions would support stronger validation.
- **Statistical scope.** Five overlapping training partitions yield descriptive variation across folds. Sample standard deviation reflects that variation. A separate external test and group-aware uncertainty estimates would give a stronger basis for comparing models.
- **Prediction scope.** The models use wording. Sender authentication, link destinations, attachments, and message history are outside the experiment. Either output can be wrong. The app asks for more text when a submission yields no vocabulary matches.

## Conclusion

Grouping provides an auditable way to keep related messages in the same partition. The Spanish study favors LinearSVC on mean phishing F1. The English simulation shows why a high score on one set of templates can give an incomplete impression of performance. A natural follow-up is to evaluate the same fixed configurations on a licensed, anonymized collection of real English email with documented campaigns and dates.

## References

[1] I. Fette, N. Sadeh, and A. Tomasic, “Learning to detect phishing emails,” in *Proc. 16th Int. Conf. World Wide Web (WWW)*, Banff, AB, Canada, 2007, pp. 649–656, doi: [10.1145/1242572.1242660](https://doi.org/10.1145/1242572.1242660).

[2] G. Salton and C. Buckley, “Term-weighting approaches in automatic text retrieval,” *Inf. Process. Manage.*, vol. 24, no. 5, pp. 513–523, 1988, doi: [10.1016/0306-4573(88)90021-0](https://www.sciencedirect.com/science/article/pii/0306457388900210).

[3] S. Kapoor and A. Narayanan, “Leakage and the reproducibility crisis in machine-learning-based science,” *Patterns*, vol. 4, no. 9, Art. no. 100804, 2023, doi: [10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804).

[4] A. Z. Broder, “On the resemblance and containment of documents,” in *Proc. Compression and Complexity of Sequences*, 1997, pp. 21–29, doi: [10.1109/SEQUEN.1997.666900](https://doi.org/10.1109/SEQUEN.1997.666900).

[5] F. Pedregosa *et al*., “Scikit-learn: Machine learning in Python,” *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011. [Publisher record](https://www.jmlr.org/papers/v12/pedregosa11a.html)

[6] Scikit-learn developers, “StratifiedGroupKFold,” *Scikit-learn 1.9.1 Documentation*. Accessed: Nov. 29, 2026. [API reference](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)

[7] L. Bustio-Martínez *et al*., “SpaPhish: A Spanish Dataset for Phishing and Psychological Pattern Detection,” ver. 5, Mendeley Data, 2026, doi: [10.17632/hz2d6gz7pc.5](https://doi.org/10.17632/hz2d6gz7pc.5).

[8] L. Bustio-Martínez *et al*., “Spanish phishing and legitimate email dataset with technical and psychological annotations,” *Data Brief*, vol. 67, Art. no. 112890, 2026, doi: [10.1016/j.dib.2026.112890](https://doi.org/10.1016/j.dib.2026.112890).

[9] R. Miltchev, D. Rangelov, and E. Genchev, “Phishing validation emails dataset,” ver. 3, Zenodo, Nov. 2026, doi: [10.5281/zenodo.23954793](https://doi.org/10.5281/zenodo.23954793).

[10] F. Cardoso, J. Vitorino, P. Mendes, E. Maia, and I. Praça, “MeAJOR: Merged email Assets from Joint Open-source Repositories,” ver. 2.0, Zenodo, Feb. 2026, doi: [10.5281/zenodo.18471483](https://doi.org/10.5281/zenodo.18471483).

The commands and run locations are in the [project README](../README.md).
