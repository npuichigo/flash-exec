# Speech benchmark tables

Medians in milliseconds unless marked. All clocks are client-side.

## Paired CUDA requests

30 of 30 pairs have identical PCM hashes.

| Prompt | Serial first | Overlap first | Serial active | Overlap active | Serial wall | Overlap wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paris | 114.4 | 7.0 | 116.5 | 31.3 | 123.8 | 118.9 |
| Meeting | 220.2 | 7.0 | 221.9 | 31.5 | 238.6 | 220.7 |
| Saturday | 407.7 | 6.9 | 409.3 | 31.7 | 444.5 | 420.2 |
| All | 220.2 | 7.0 | 221.9 | 31.4 | 238.6 | 220.7 |

## Standalone TTS runs

| Stack | First | Active | Continuous | Lead | Onset | Gaps >5 ms | Wall ms/audio s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flash Exec CUDA | 6.9 | 31.4 | 6.9 | 440 | 446.7 | 0/30 | 39.7 |

| Stack | Matching transcripts | Word edits / reference words | Longest wait for first PCM |
| --- | ---: | ---: | ---: |
| Flash Exec CUDA | 28/30 | 2/480 | 16.6 |

| Prompt | Stack | First | Active | Wall | Audio s | Wall ms/audio s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Paris | Flash Exec CUDA | 6.8 | 31.1 | 117.7 | 2.96 | 39.6 |
| Meeting | Flash Exec CUDA | 6.9 | 31.3 | 219.2 | 5.56 | 39.6 |
| Saturday | Flash Exec CUDA | 7.0 | 31.7 | 424.2 | 10.48 | 40.3 |
