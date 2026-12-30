# Supported models

[Endpoints](/docs/guide/endpoints) run the models listed
below, or compatible custom weights, on isolated, autoscaling containers.
Learn more about model capabilities in the [Model Library](https://modal.com/library).

<span id="shared-endpoint-models"></span>

For Model APIs, see [models and pricing](/docs/guide/model-api-pricing).

<span id="dedicated-endpoint-models"></span>

## Endpoint models

Endpoints bill for compute required to serve the model; see
[Endpoint pricing](/docs/guide/endpoints#pricing).

For entries shown as model IDs, pass the ID to `modal endpoint create --model`.

| Model                                                                                              | Input Modalities   |
| -------------------------------------------------------------------------------------------------- | ------------------ |
| [DeepSeek V4 Flash Preview](/library/deepseek/deepseek-v4-flash-preview)                           | Text               |
| [DeepSeek V4 Pro Preview](/library/deepseek/deepseek-v4-pro-preview)                               | Text               |
| [DeepSeek V4.1 Flash](/library/deepseek/deepseek-v4-1-flash)                                       | Text, Image        |
| [DeepSeek V4.1 Flash 1017](/library/deepseek/deepseek-v4-1-flash-1017)                             | Text, Image        |
| [Gemma 4 26B A4B IT](/library/google/gemma-4-26b-a4b-it)                                           | Text, Image        |
| [Gemma 4 31B IT](/library/google/gemma-4-31b)                                                      | Text, Image        |
| [Gemma 4 E4B IT](/library/google/gemma-4-e4b-it)                                                   | Text, Image        |
| [GLM 5.2 NVFP4](/library/zai/glm-5-2-nvfp4)                                                        | Text               |
| [GLM 5.3](/library/zai/glm-5-3-nvfp4)                                                              | Text               |
| [GLM 5.3 Flash](/library/zai/glm-5-3-flash)                                                        | Text, Image        |
| [GPT-OSS 120B](/library/openai/gpt-oss-120b)                                                       | Text               |
| [Inkling NVFP4](/library/thinking-machines/inkling)                                                | Text, Image, Audio |
| [Kimi K2.6 NVFP4](/library/moonshot/kimi-k2-6-nvfp4)                                               | Text               |
| [Kimi K3](/library/moonshot/kimi-k3)                                                               | Text, Image        |
| [Muse Glimmer 30B BF16](/library/meta/muse-glimmer-30b-bf16)                                       | Text               |
| [Nemotron 3.5 Lightning 30B A3B NVFP4](/library/nvidia/nemotron-3-5-lightning-30b-a3b-nvfp4)       | Text               |
| [Nemotron 3.5 Super VL 120B A12B NVFP4](/library/nvidia/nemotron-3-5-super-vl-120b-a12b-nvfp4)     | Text, Image        |
| [NVIDIA Nemotron 3 Ultra 550B A55B NVFP4](/library/nvidia/nvidia-nemotron-3-ultra-550b-a55b-nvfp4) | Text               |
| [Qwen3 Embedding 0.6B](/library/qwen/qwen3-embedding-0-6b)                                         | Text               |
| [Qwen3 Embedding 8B](/library/qwen/qwen3-embedding-8b)                                             | Text               |
| [Qwen3.5 27B FP8](/library/qwen/qwen3-5-27b-fp8)                                                   | Text, Image        |
| [Qwen3.5 2B](/library/qwen/qwen3-5-2b)                                                             | Text, Image        |
| [Qwen3.5 35B A3B FP8](/library/qwen/qwen3-5-35b-a3b-fp8)                                           | Text, Image        |
| [Qwen3.5 397B A17B FP8](/library/qwen/qwen3-5-397b-a17b-fp8)                                       | Text, Image        |
| [Qwen3.5 4B](/library/qwen/qwen3-5-4b)                                                             | Text, Image        |
| [Qwen3.5 9B](/library/qwen/qwen3-5-9b)                                                             | Text, Image        |
| [Qwen3.6 27B](/library/qwen/qwen3-6-27b)                                                           | Text, Image        |
| [Qwen3.6 27B FP8](/library/qwen/qwen3-6-27b-fp8)                                                   | Text, Image        |
| [Qwen3.6 35B A3B](/library/qwen/qwen3-6-35b-a3b)                                                   | Text, Image        |
| [Qwen3.6 35B A3B FP8](/library/qwen/qwen3-6-35b-a3b-fp8)                                           | Text, Image        |
| [Qwen3.8 27B](/library/qwen/qwen3-8-27b)                                                           | Text               |
| [Qwen3.8 Flash Next FP8](/library/qwen/qwen3-8-flash-next-fp8)                                     | Text, Image        |
