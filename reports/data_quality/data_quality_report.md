# GPT Data Quality Report

This report scans the full processed FineWeb-Edu train and validation gzip files.

## Split Counts

| split | rows | mean chars | mean words |
| --- | --- | --- | --- |
| train | 1964883 | 4750.3 | 786.8 |
| validation | 19690 | 4811.3 | 795.4 |

## Duplicate And Contamination Signals

| signal | count | rate |
| --- | --- | --- |
| exact train duplicates after preprocessing | 54 | 0.0027% |
| exact train-validation contamination | 2 | 0.0001% |
| approximate SimHash train-validation near matches | 55541 | 2.8267% |
| exact SimHash train duplicates | 5790 | 0.2947% |

## Quality Flags

| flag | train count | validation count |
| --- | --- | --- |
| boilerplate_signal | 78204 | 779 |
| high_digit_ratio | 7 | 0 |
| high_repetition | 384 | 2 |
| high_symbol_ratio | 8 | 0 |
| low_alpha_ratio | 3 | 0 |

## Read

- The preprocessing output is already length-filtered and exact-deduplicated; exact duplicate counts here verify the final files.
- SimHash near-match counts are approximate contamination signals, not proof of semantic duplicates.
- The next expensive ablation would be to train the same small GPT config on a stricter filtered output and compare validation loss.
