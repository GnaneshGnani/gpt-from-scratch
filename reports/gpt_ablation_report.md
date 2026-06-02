# GPT Ablation Report

## Results

| Run | Params | Parallel | World | Pos | Attention | Ctx | Layers | Heads | Embd | Dropout | Steps | Tokens | Val Loss | Val PPL | Tok/s | MFU | Max GPU GB |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fine_tune_sft | 98130432 | ddp | 8 | learned | sdpa | 1024 | 12 | 12 | 768 | 0.10 | 600 | 78643200 | 3.2502 | 25.80 | 64111 | 0.039 | 4.27 |
| rope_no_dropout | 97344000 | ddp | 8 | rope | sdpa | 1024 | 12 | 12 | 768 | 0.00 | 1200 | 235929600 | 3.7320 | 41.76 | 94540 | 0.046 | 5.29 |
| rope | 97344000 | ddp | 8 | rope | sdpa | 1024 | 12 | 12 | 768 | 0.10 | 1200 | 235929600 | 3.7768 | 43.67 | 97360 | 0.031 | 5.72 |
| fsdp_05b_a6000_long | 492741120 | fsdp | 4 | rope | sdpa | 1024 | 24 | 20 | 1280 | 0.00 | 2000 | 131072000 | 3.8154 | 45.40 | 9841 | 0.059 | 2.35 |
| no_dropout | 98130432 | ddp | 8 | learned | manual | 1024 | 12 | 12 | 768 | 0.00 | 1200 | 235929600 | 3.8778 | 48.32 | 62390 |  | 5.07 |
| sdpa_no_dropout | 98130432 | ddp | 8 | learned | sdpa | 1024 | 12 | 12 | 768 | 0.00 | 1200 | 235929600 | 3.8879 | 48.81 | 99159 | 0.050 | 5.67 |
| short_context | 97737216 | ddp | 8 | learned | manual | 512 | 12 | 12 | 768 | 0.10 | 1200 | 235929600 | 3.9138 | 50.09 | 63267 |  | 5.12 |
| baseline | 98130432 | ddp | 8 | learned | manual | 1024 | 12 | 12 | 768 | 0.10 | 1200 | 235929600 | 3.9669 | 52.82 | 62509 |  | 5.13 |
| sdpa | 98130432 | ddp | 8 | learned | sdpa | 1024 | 12 | 12 | 768 | 0.10 | 1200 | 235929600 | 3.9727 | 53.13 | 93421 | 0.050 | 5.36 |
| fsdp_medium | 98130432 | fsdp | 4 | learned | sdpa | 1024 | 12 | 12 | 768 | 0.00 | 1200 | 117964800 | 4.0518 | 57.50 | 41081 | 0.050 | 2.05 |
| quality_filtered_small | 33936384 | ddp | 8 | learned | manual | 1024 | 8 | 8 | 512 | 0.10 | 1200 | 235929600 | 4.3147 | 74.79 | 171679 |  | 2.71 |
| small | 33936384 | ddp | 8 | learned | manual | 1024 | 8 | 8 | 512 | 0.10 | 1200 | 235929600 | 4.3327 | 76.15 | 171243 |  | 2.71 |
| scale_medium_100m | 98130432 | ddp | 8 | learned | manual | 1024 | 12 | 12 | 768 | 0.10 | 1000 | 98304000 | 4.3553 | 77.89 | 61942 |  | 5.13 |
| ddp_300m | 319744000 | ddp | 4 | learned | sdpa | 1024 | 24 | 16 | 1024 | 0.00 | 800 | 52428800 | 4.6706 | 106.76 | 6173 | 0.022 | 8.83 |
| scale_small_100m | 33936384 | ddp | 8 | learned | manual | 1024 | 8 | 8 | 512 | 0.10 | 1000 | 98304000 | 4.7072 | 110.74 | 169853 |  | 2.71 |
| fsdp_05b_block1024 | 492741120 | fsdp | 8 | rope | sdpa | 1024 | 24 | 20 | 1280 | 0.00 | 600 | 39321600 | 4.7182 | 111.97 | 6708 | 0.030 | 1.97 |
| fsdp_05b_block2048 | 492741120 | fsdp | 8 | rope | sdpa | 2048 | 24 | 20 | 1280 | 0.00 | 600 | 39321600 | 4.8411 | 126.61 | 12798 | 0.057 | 1.97 |
| scale_tiny_100m | 7517696 | ddp | 8 | learned | manual | 1024 | 4 | 4 | 256 | 0.10 | 1000 | 98304000 | 5.2614 | 192.76 | 667279 |  | 1.50 |
| fsdp_1b_smoke | 1044513792 | fsdp | 8 | rope | sdpa | 1024 | 36 | 24 | 1536 | 0.00 | 300 | 9830400 | 5.5378 | 254.12 | 3142 | 0.021 | 4.01 |
| attention_manual_small | 33936384 | ddp | 4 | learned | manual | 1024 | 8 | 8 | 512 | 0.10 | 400 | 39321600 | 5.5981 | 269.91 | 210877 | 0.036 | 5.44 |
| attention_flash_small | 33936384 | ddp | 4 | learned | flash | 1024 | 8 | 8 | 512 | 0.10 | 400 | 39321600 | 5.6117 | 273.61 | 461466 | 0.125 | 2.80 |
| attention_sdpa_small | 33936384 | ddp | 4 | learned | sdpa | 1024 | 8 | 8 | 512 | 0.10 | 400 | 39321600 | 5.6118 | 273.64 | 470414 | 0.126 | 2.80 |
| training_50m | 98130432 | ddp | 8 | learned | manual | 1024 | 12 | 12 | 768 | 0.10 | 256 | 50331648 | 5.7872 | 326.11 | 59148 |  | 5.13 |
| pipeline_parallel_medium_400 | 110418432 | pipeline |  | learned | sdpa | 1024 | 12 | 12 | 768 | 0.00 | 400 | 9830400 | 5.8027 | 331.18 | 62032 | 0.100 | 2.24 |
| fsdp_medium_400 | 98130432 | fsdp | 4 | learned | sdpa | 1024 | 12 | 12 | 768 | 0.00 | 400 | 9830400 | 5.8429 | 344.79 | 18925 | 0.025 | 1.52 |
| pipeline_parallel_05b_l40s_200 | 513221120 | pipeline |  | rope | sdpa | 1024 | 24 | 20 | 1280 | 0.00 | 200 | 4915200 | 5.8464 | 346.00 | 10119 | 0.046 | 2.86 |
| ddp_medium_400 | 98130432 | ddp | 4 | learned | sdpa | 1024 | 12 | 12 | 768 | 0.00 | 400 | 9830400 | 5.8580 | 350.04 | 13908 | 0.015 | 3.18 |
| tensor_parallel_medium | 98130432 | tensor | 4 | learned | sdpa | 1024 | 12 | 12 | 768 | 0.00 | 400 | 9830400 | 5.8732 | 355.39 | 9741 | 0.012 | 0.00 |
| tensor_parallel_05b_l40s_200 | 492741120 | tensor | 4 | rope | sdpa | 1024 | 24 | 20 | 1280 | 0.00 | 200 | 4915200 | 5.9001 | 365.09 | 6467 | 0.028 | 0.00 |
| tensor_parallel_small | 33936384 | tensor | 8 | learned | sdpa | 1024 | 8 | 8 | 512 | 0.10 | 400 | 9830400 | 6.0199 | 411.56 | 19840 | 0.006 | 0.00 |

## Best Run

Best validation loss: `fine_tune_sft` with `3.2502` loss and `25.80` perplexity.

## Generations

### fine_tune_sft

- Generation file: `None`
- Preview: 

### rope_no_dropout

- Generation file: `None`
- Preview: 

### rope

- Generation file: `None`
- Preview: 

### fsdp_05b_a6000_long

- Generation file: `None`
- Preview: 

### no_dropout

- Generation file: `artifacts/ablations/no_dropout/generations/generated.txt`
- Preview: The future of artificial intelligence isOccasionally, we take a look at the origins of a human being when we are thinking about the origin of the creature. We don’t know why they are being a human being to be a human being that is a human being. The human being is a human being that is a human being. What is a human being? You can see how it is, and

### sdpa_no_dropout

- Generation file: `None`
- Preview: 

### short_context

- Generation file: `artifacts/ablations/short_context/generations/generated.txt`
- Preview: The future of artificial intelligence isThe use of a wide variety of scientific instruments is to identify any of the most important aspects of the universe. Although many of us are interested in this subject, it is not only a matter of the scientific knowledge, but also to which we should consider. We will be able to understand the theory of the universe, to interpret the objects in a particular 

### baseline

- Generation file: `artifacts/runs/baseline_bpe/generations/generated.txt`
- Preview: The future of artificial intelligence isOccasionally, we take a look at the history of a human being able to do everything. Sundamentalists are interested in the history of human life and are concerned about human life. What is a human being? As human bodies have become increasingly different from human life, we can look at the history of human life. You can see how human beings, cultures

### sdpa

- Generation file: `None`
- Preview: 

### fsdp_medium

- Generation file: `None`
- Preview: 

### quality_filtered_small

- Generation file: `None`
- Preview: 

### small

- Generation file: `artifacts/ablations/small/generations/generated.txt`
- Preview: The future of artificial intelligence isby Robert C. Paul Bergus, and T. Thomas Bergus The book is the author of the National Science Foundation, which provides support and provides an overview of the impact of the science of science. The History of Science The History of the United States is also located within the world, and is an excellent source of the world's lives and the environment for all

### scale_medium_100m

- Generation file: `None`
- Preview: 

### ddp_300m

- Generation file: `None`
- Preview: 

### scale_small_100m

- Generation file: `None`
- Preview: 

### fsdp_05b_block1024

- Generation file: `None`
- Preview: 

### fsdp_05b_block2048

- Generation file: `None`
- Preview: 

### scale_tiny_100m

- Generation file: `None`
- Preview: 

### fsdp_1b_smoke

- Generation file: `None`
- Preview: 

### attention_manual_small

- Generation file: `None`
- Preview: 

### attention_flash_small

- Generation file: `None`
- Preview: 

### attention_sdpa_small

- Generation file: `None`
- Preview: 

### training_50m

- Generation file: `artifacts/ablations/training_50m/generations/generated.txt`
- Preview: The future of artificial intelligence isCFUHASERANEIURICANEENTESERIC OFERAL AREESAES. BO SATIT What is on your brain and can be able to achieve a child’s. It’s a whole school’s how to improve the school, I’s. CENUO and a good-

### pipeline_parallel_medium_400

- Generation file: `None`
- Preview: 

### fsdp_medium_400

- Generation file: `None`
- Preview: 

### pipeline_parallel_05b_l40s_200

- Generation file: `None`
- Preview: 

### ddp_medium_400

- Generation file: `None`
- Preview: 

### tensor_parallel_medium

- Generation file: `None`
- Preview: 

### tensor_parallel_05b_l40s_200

- Generation file: `None`
- Preview: 

### tensor_parallel_small

- Generation file: `None`
- Preview: 
