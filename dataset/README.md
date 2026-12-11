# Datasets and licenses

The public repository contains provenance, a redacted Spanish subject file, and numerical experiment outputs. Directions for preparing local message text are in the project README. [Project setup](../README.md#prepare-local-data-and-train-models)

## Spanish · SpaPhish v5

**SpaPhish v5** is a public corpus of 1,395 real Spanish-language emails collected from contributor-managed inboxes between 2014 and 2025. The publishers manually removed or replaced identifying details before public release. The release and the project's redacted subject derivative are licensed under **Creative Commons Attribution 4.0 International**. [Publisher record](https://data.mendeley.com/datasets/hz2d6gz7pc/5) · [Dataset paper](https://doi.org/10.1016/j.dib.2026.112890) · [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/)

### Attribution

Bustio-Martínez, L., Fuentes-Fuentes, V., Agudelo-Fuentes, L. F., Herrera-Semenets, V., Llanes-Guilarte, D., Trujillo-Fernández, F. A., Cardeña-Matamoros, C. A., Betancourt-Moreno, C. F., Haase-Hernández, J. I., Molano-Jiménez, A. G., & van den Berg, J. (2026). *SpaPhish: A Spanish Dataset for Phishing and Psychological Pattern Detection* (Version 5). Mendeley Data. [DOI 10.17632/hz2d6gz7pc.5](https://doi.org/10.17632/hz2d6gz7pc.5)

### Local derivative

The preparation script reads `subject`, `body`, and `Label` from the checksum-verified, comma-separated release file. It combines subject and body, reduces HTML to text, removes URL and contact patterns, and normalizes the remaining words to lowercase Unicode letters separated by spaces. Numeric identifiers and punctuation are removed in the same pass. The script keeps the binary label and drops all headers, attachment metadata, URL fields, message hashes, and annotator fields. The normalized message CSV is generated locally for research and training.

| Column | Meaning |
| --- | --- |
| `text` | Normalized subject and body words |
| `label` | `0` for legitimate email and `1` for phishing email |

| Stage | Legitimate | Phishing | Total |
| --- | ---: | ---: | ---: |
| Release and local export | 664 (47.60%) | 731 (52.40%) | 1,395 |
| After training cleanup | 663 (49.74%) | 670 (50.26%) | 1,333 |
| Training subset | 530 | 536 | 1,066 |
| Test subset | 133 | 134 | 267 |

Training cleanup removed 62 exact repeats in the normalized text. No rows were dropped for missing text, unsupported labels, or conflicting labels in this release. The original row order is retained in the derivative so the test predictions can be matched by 1-based data-row number.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| Publisher’s `Spaphish dataset - DiB.csv` | 5,098,917 | `656b2245d58da72d640680e5c2a168673a130b38607f2a427c773bbb167e995e` |
| `spaphish_v5_sanitized.csv` (local) | 1,369,651 | `b64d4120f11de43bed48a18b668e0cbd455dde743a3b9923de98836e050ac972` |

The reviewed display file contains 635 short, redacted subjects indexed by the one-based CSV row number. Preparation verifies the publisher file and checks each released subject and body against the normalized text and label. Whole subjects and subject fragments are restricted to the display vocabulary. The file contains the source and normalized CSV checksums. [Redacted subject derivative](spaphish_v5_redacted_subjects.json)

The normalized CSV supports research on message wording in this historical corpus. The publisher’s anonymization and the local transformation change the available cues. Language, collection setting, and class prevalence should be considered when interpreting the results.

## English · Phishing Validation Emails v3

R. Miltchev, D. Rangelov, and E. Genchev published *Phishing validation emails dataset*, version 3, on Zenodo in 2026. The release includes 2,000 labeled English text records. Its 1,900 publisher-generated records use fictional or generic names and 52 templates. The study excludes 100 carry-over records from mixed email or SMS sources. The release is licensed under CC BY 4.0. The project generates its text derivative locally. [Publisher record](https://zenodo.org/records/23954793) · [DOI 10.5281/zenodo.23954793](https://doi.org/10.5281/zenodo.23954793) · [Data dictionary](https://zenodo.org/records/23954793/files/data_dictionary.md?download=1) · [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/)

### Local derivative

Preparation verifies the two publisher CSVs by length and checksum, then matches labels and the row IDs in the companion metadata. It keeps only records marked `generated_v3` and removes URL and contact strings, markup, digits, and punctuation from the selected message bodies. The output columns are `text`, `label`, and `source_family`. The numeric family identifier links source templates during splitting. TF-IDF uses only `text`.

| Stage | Legitimate | Phishing | Total |
| --- | ---: | ---: | ---: |
| Published release | 1,000 (50.00%) | 1,000 (50.00%) | 2,000 |
| Excluded carry-over rows | 77 | 23 | 100 |
| Simulation input and after cleaning | 923 (48.58%) | 977 (51.42%) | 1,900 |
| Grouped reference training | 744 | 785 | 1,529 |
| Grouped reference test | 179 | 192 | 371 |

| File | Bytes | Checksum |
| --- | ---: | --- |
| Published `Phishing_validation_emails_v3.csv` | 378,741 | MD5 `7047687b5a0040907f40b8728cfd3d68` |
| Published `phishing_v3_metadata.csv` | 119,412 | MD5 `3b79f7817d7f9f631032689c506b3414` |
| `english_validation_v3_sanitized.csv` (local) | 288,618 | SHA-256 `bd37d7668a8aa18717ec559da484f0a1a6f4566f9e68a04639dfafc7da245e7c` |

The generated texts are short and tied to a controlled set of templates. The authors recommend the release primarily for validation. This project evaluates it as a classroom simulation, with all examples from each template assigned to one test fold. Performance on actual English inboxes remains unmeasured. The MeAJOR v2.0 Parquet was considered and excluded because the verified file's nonmissing source identifiers were all TREC corpora, leaving the phishing-specific provenance unresolved. [English derivative provenance](english_validation_v3_metadata.json) · [MeAJOR release considered](https://zenodo.org/records/18471483)
