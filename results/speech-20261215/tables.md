# Speech benchmark tables

Medians in milliseconds unless marked. All clocks are client-side.

## Paired CUDA requests

30 of 30 pairs have identical PCM hashes.

| Prompt | Serial first | Overlap first | Serial active | Overlap active | Serial wall | Overlap wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paris | 120.6 | 7.1 | 122.3 | 33.2 | 129.5 | 124.9 |
| Meeting | 229.4 | 7.3 | 231.7 | 33.8 | 249.2 | 238.5 |
| Saturday | 430.7 | 7.2 | 432.6 | 33.8 | 466.5 | 440.4 |
| All | 229.4 | 7.2 | 231.7 | 33.5 | 249.2 | 238.5 |

## Standalone TTS runs

| Stack | First | Active | Continuous | Lead | Onset | Gaps >5 ms | Wall ms/audio s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flash Exec CUDA | 6.9 | 33.1 | 6.9 | 435 | 442.2 | 0/30 | 42.5 |
| Flash Exec PyTorch | 20.6 | 104.8 | 20.6 | 440 | 460.6 | 0/30 | 145.0 |
| vLLM-Omni fused | 13.9 | 102.9 | 22.9 | 440 | 462.6 | 29/30 | 48.1 |
| vLLM-Omni priority | 12.6 | 106.0 | 25.9 | 440 | 465.4 | 30/30 | 48.7 |
| SGLang-Omni | 23.2 | 50.8 | 23.2 | 360 | 384.1 | 0/30 | 53.6 |
| SGLang-Omni CuTeDSL | 23.6 | 49.7 | 23.6 | 360 | 383.2 | 0/30 | 47.2 |

| Stack | Matching transcripts | Word edits / reference words | Longest wait for first PCM |
| --- | ---: | ---: | ---: |
| Flash Exec CUDA | 29/30 | 2/480 | 7.6 |
| Flash Exec PyTorch | 27/30 | 3/480 | 21.7 |
| vLLM-Omni fused | 28/30 | 2/480 | 19.8 |
| vLLM-Omni priority | 28/30 | 2/480 | 22.9 |
| SGLang-Omni | 26/30 | 5/480 | 268.8 |
| SGLang-Omni CuTeDSL | 30/30 | 0/480 | 92.5 |

| Prompt | Stack | First | Active | Wall | Audio s | Wall ms/audio s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Paris | Flash Exec CUDA | 6.7 | 32.9 | 123.6 | 2.92 | 42.4 |
| Paris | Flash Exec PyTorch | 20.6 | 104.6 | 431.0 | 3.04 | 142.7 |
| Paris | vLLM-Omni fused | 14.2 | 104.9 | 157.4 | 3.04 | 50.7 |
| Paris | vLLM-Omni priority | 13.4 | 108.0 | 157.1 | 3.04 | 51.4 |
| Paris | SGLang-Omni | 23.3 | 51.2 | 176.1 | 3.00 | 57.2 |
| Paris | SGLang-Omni CuTeDSL | 23.5 | 49.9 | 155.1 | 2.96 | 50.9 |
| Meeting | Flash Exec CUDA | 6.9 | 33.2 | 235.2 | 5.56 | 42.3 |
| Meeting | Flash Exec PyTorch | 20.7 | 105.2 | 783.1 | 5.40 | 145.0 |
| Meeting | vLLM-Omni fused | 14.1 | 102.4 | 251.2 | 5.24 | 47.9 |
| Meeting | vLLM-Omni priority | 12.4 | 103.9 | 257.7 | 5.24 | 48.3 |
| Meeting | SGLang-Omni | 23.8 | 51.5 | 264.0 | 4.96 | 53.4 |
| Meeting | SGLang-Omni CuTeDSL | 23.6 | 50.0 | 251.0 | 5.24 | 47.2 |
| Saturday | Flash Exec CUDA | 6.9 | 33.5 | 443.8 | 10.28 | 43.1 |
| Saturday | Flash Exec PyTorch | 20.6 | 104.8 | 1585.0 | 10.68 | 148.6 |
| Saturday | vLLM-Omni fused | 13.5 | 102.9 | 516.2 | 11.00 | 46.2 |
| Saturday | vLLM-Omni priority | 12.9 | 105.5 | 524.5 | 11.00 | 47.8 |
| Saturday | SGLang-Omni | 22.7 | 49.6 | 551.3 | 10.96 | 50.6 |
| Saturday | SGLang-Omni CuTeDSL | 23.5 | 49.5 | 470.1 | 10.56 | 44.7 |

## Qwen2.5-Omni

| Prompt | Stack | First text | First audio | Continuous | Wall | Audio s | Chunks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paris | Flash Exec | 12.0 | 629.5 | 629.5 | 3,021.3 | 6.12 | 7 |
| Paris | vLLM-Omni | 61.2 | 3,053.7 | 3,053.7 | 3,054.7 | 8.10 | 1 |
| Red | Flash Exec | 134.9 | 717.2 | 717.2 | 1,913.9 | 3.44 | 4 |
| Red | vLLM-Omni | 194.9 | 2,094.4 | 2,094.4 | 2,095.0 | 4.04 | 1 |
| Blue | Flash Exec | 122.5 | 725.7 | 725.7 | 2,723.4 | 5.34 | 6 |
| Blue | vLLM-Omni | 202.6 | 2,465.2 | 2,465.2 | 2,465.9 | 5.34 | 1 |
