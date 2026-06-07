# T2IEval 基准扩展提交说明

## 1. 项目概述

本项目基于 T2IEval 考核版，在原有 geneval 参考实现基础上，新增并接入了两个 text-to-image benchmark：

- ELLA
- GenAI-Bench

本项目的目标不是只写外部独立脚本，而是将新的 benchmark 接入 T2IEval 的统一 evaluator 框架，使其能够通过统一 CLI 命令或 YAML 配置运行，并输出统一格式的 JSON 结果文件。

本次实现重点包括：

- 跑通并理解原有 geneval 参考实现；
- 将 ELLA 实现为框架内 evaluator；
- 将 GenAI-Bench 实现为框架内 evaluator；
- 支持 YAML 配置方式运行；
- 支持不同模型、生成参数、评测参数和输出目录；
- 生成可复现的结果文件；
- 对结果与官方 report 之间可能存在的差异进行说明。

## 2. 运行环境

本项目在 Bitahub 指定服务器环境中完成开发、调试和运行。

主要环境如下：

- 平台：Bitahub
- GPU：NVIDIA A100
- 项目路径：/t2ieval-dev/T2IEval-test
- Python 环境：由 uv sync 创建和管理
- 主要生成模型：
  - runwayml/stable-diffusion-v1-5
  - stabilityai/stable-diffusion-xl-base-1.0
- 本地评测模型：
  - Salesforce/blip-vqa-base
  - OpenCLIP ViT-B-32

## 3. 安装方式

进入项目根目录：

    cd /t2ieval-dev/T2IEval-test

安装依赖：

    uv sync

如果 Hugging Face 下载较慢，可以使用镜像源或提前缓存的模型与数据。实际运行中，模型和数据会缓存在服务器环境中，后续重复运行不需要重新下载已缓存内容。

## 4. 运行 geneval

### 4.1 运行命令

    uv run t2i-eval -f examples/run_basic.yaml -o results_basic

### 4.2 配置文件

    examples/run_basic.yaml

### 4.3 结果文件

    results_basic/results_geneval_diffusers.json

### 4.4 说明

geneval 是原始 T2IEval 考核版中保留的参考 evaluator，用于理解框架的注册机制、数据加载流程、生成流程、后处理流程和结果汇总方式。

本项目中，geneval 使用 SD1.5 作为测试生成模型。

## 5. 运行 ELLA

本项目将 ELLA 接入为 T2IEval 内部 evaluator，而不是外部独立脚本。

新增代码位置：

    src/t2i_eval/eval/ella/evaluator.py
    src/t2i_eval/eval/ella/__init__.py

注册入口：

    src/t2i_eval/eval/__init__.py

其中新增导入：

    from .ella import EllaEvaluator

ELLA 当前实现了两个 scorer 版本：

- scorer=clip：OpenCLIP 图文余弦相似度代理打分器；
- scorer=vqa：DPG-style 本地 BLIP-VQA 问答式打分器。

### 5.1 ELLA-CLIP 子集版本

运行命令：

    uv run t2i-eval -f examples/run_ella_submit.yaml -o results_ella

配置文件：

    examples/run_ella_submit.yaml

结果文件：

    results_ella/results_ella_diffusers.json

说明：

该版本使用 SD1.5 生成图像，并使用 OpenCLIP cosine similarity 作为图文整体对齐的代理分数。该版本主要用于验证 ELLA evaluator 的最小闭环，包括数据读取、prompt 组织、模型生成、后处理打分和 JSON 输出。

### 5.2 ELLA-DPG-style 子集版本

运行命令：

    uv run t2i-eval -f examples/run_ella_dpg_submit.yaml -o results_ella_dpg

配置文件：

    examples/run_ella_dpg_submit.yaml

结果文件：

    results_ella_dpg/results_ella_diffusers.json

说明：

该版本使用 DPG-style local BLIP-VQA scorer。相比 OpenCLIP 版本，它更接近 ELLA / DPG-Bench 的问答式评测思路。每条 prompt 生成 4 张图，并通过本地 BLIP-VQA 模型进行细粒度问答判断。

### 5.3 ELLA-DPG-style 全量版本

运行命令：

    uv run t2i-eval -f examples/run_ella_dpg_full.yaml -o results_ella_dpg_full

配置文件：

    examples/run_ella_dpg_full.yaml

结果文件：

    results_ella_dpg_full/results_ella_diffusers.json

说明：

该版本去除了 num_samples 限制，对完整 validation split 进行评测。生成模型仍为 SD1.5，评测方式为 DPG-style 本地 BLIP-VQA scorer，每条 prompt 生成 4 张图。

## 6. 运行 GenAI-Bench

本项目将 GenAI-Bench 接入为 T2IEval 内部 evaluator，而不是外部独立脚本。

新增代码位置：

    src/t2i_eval/eval/genaibench/evaluator.py
    src/t2i_eval/eval/genaibench/__init__.py

注册入口：

    src/t2i_eval/eval/__init__.py

其中新增导入：

    from .genaibench import GenAIBenchEvaluator

GenAI-Bench 使用的数据配置为：

    dataset_name = Vertsineu/genaibench
    dataset_config_name = image_generation
    split = test_v1

生成模型使用：

    stabilityai/stable-diffusion-xl-base-1.0

### 6.1 GenAI-Bench 子集基准版本

运行命令：

    uv run t2i-eval -f examples/run_genaibench_submit.yaml -o results_genaibench

配置文件：

    examples/run_genaibench_submit.yaml

结果文件：

    results_genaibench/results_genaibench_diffusers.json

说明：

该版本使用 image_generation / test_v1 中采样的 16 条样本进行测试。生成模型为 SDXL，生成分辨率为 1024×1024，采样步数为 20，guidance_scale 为 7.5，随机种子为 42。本地 BLIP-VQA scorer 得到的子集结果为 0.5。

### 6.2 GenAI-Bench 全量版本

运行命令：

    uv run t2i-eval -f examples/run_genaibench_full.yaml -o results_genaibench_full

配置文件：

    examples/run_genaibench_full.yaml

结果文件：

    results_genaibench_full/results_genaibench_diffusers.json

说明：

该版本去除了 num_samples 限制，对 image_generation / test_v1 完整 split 进行评测。生成模型为 SDXL，生成分辨率为 1024×1024，采样步数为 20，guidance_scale 为 7.5，随机种子为 42。最终 full 版本结果为 0.7066 左右。

## 7. 新增和修改的主要文件

### 7.1 新增 ELLA 相关文件

    src/t2i_eval/eval/ella/evaluator.py
    src/t2i_eval/eval/ella/__init__.py
    src/t2i_eval/eval/ella/evaluator_clip_backup.py

### 7.2 新增 GenAI-Bench 相关文件

    src/t2i_eval/eval/genaibench/evaluator.py
    src/t2i_eval/eval/genaibench/__init__.py

### 7.3 修改注册入口

    src/t2i_eval/eval/__init__.py

新增导入：

    from .ella import EllaEvaluator
    from .genaibench import GenAIBenchEvaluator

### 7.4 新增运行配置文件

    examples/run_ella_submit.yaml
    examples/run_ella_dpg_submit.yaml
    examples/run_ella_dpg_full.yaml
    examples/run_genaibench_submit.yaml
    examples/run_genaibench_full.yaml

## 8. 最终结果文件

    results_basic/results_geneval_diffusers.json
    results_ella/results_ella_diffusers.json
    results_ella_dpg/results_ella_diffusers.json
    results_ella_dpg_full/results_ella_diffusers.json
    results_genaibench/results_genaibench_diffusers.json
    results_genaibench_full/results_genaibench_diffusers.json

## 9. 结果汇总

### 9.1 geneval

- 模型：SD1.5
- 输出文件：results_basic/results_geneval_diffusers.json
- 作用：参考实现，用于验证原框架流程

### 9.2 ELLA

| 版本 | 模型 | scorer | 数据范围 | 输出文件 |
|---|---|---|---|---|
| ELLA-CLIP subset | SD1.5 | OpenCLIP cosine similarity | 16 条 validation subset | results_ella/results_ella_diffusers.json |
| ELLA-DPG subset | SD1.5 | BLIP-VQA | 16 条 validation subset | results_ella_dpg/results_ella_diffusers.json |
| ELLA-DPG full | SD1.5 | BLIP-VQA | full validation split | results_ella_dpg_full/results_ella_diffusers.json |

### 9.3 GenAI-Bench

| 版本 | 模型 | 数据划分 | scorer | 输出文件 |
|---|---|---|---|---|
| subset baseline | SDXL | image_generation / test_v1，16 条 subset | BLIP-VQA | results_genaibench/results_genaibench_diffusers.json |
| full | SDXL | image_generation / test_v1 full split | BLIP-VQA | results_genaibench_full/results_genaibench_diffusers.json |

## 10. 与官方结果差异说明

本项目重点是完成 T2IEval 统一框架内的 benchmark 接入和可复现运行，因此本地结果可能与论文或官方 report 存在差异。主要原因包括：

1. 生成模型 checkpoint 不完全一致；
2. 采样步数、guidance_scale、随机种子和分辨率不同；
3. prompt 过长时存在 CLIP token 截断；
4. 本地 scorer 与官方 scorer 的实现细节不同；
5. 本项目使用 BLIP-VQA 作为本地问答式评测模型，可能与官方 API 或官方评测模型不同；
6. subset 版本和 full 版本的数据范围不同；
7. 依赖库版本和模型缓存来源可能不同。

因此，本文结果主要用于验证框架接入、流程复现和本地评测闭环。对于官方 report 的严格数值复现，需要进一步对齐官方 scorer、模型版本、数据预处理和评测协议。

## 11. 常见问题

### 11.1 Hugging Face 下载慢

可以使用镜像源，或提前准备本地缓存。若使用镜像或缓存，需要在最终说明中注明。

### 11.2 GenAI-Bench 的 split=validation 报错

GenAI-Bench 的 image_generation 配置中没有 validation，实际 split 为：

    test_v1

因此需要使用：

    split=test_v1

### 11.3 prompt 过长导致截断

运行 SD1.5 或 SDXL 时，长 prompt 可能超过文本编码器最大 token 长度，日志中会出现 token truncation warning。该现象属于模型文本编码器限制，不是框架错误。

### 11.4 dataset_config_name 报错

GenAI-Bench 数据集需要指定 config，例如：

    dataset_config_name=image_generation

本项目已在 GenAIBenchConfig 中加入该参数，并传入 load_hf_records。

## 12. AI 工具使用说明

本项目开发过程中使用 AI 工具辅助完成以下工作：

1. 阅读和理解 T2IEval 框架结构；
2. 分析 geneval 参考实现；
3. 设计 ELLA 和 GenAI-Bench evaluator；
4. 辅助定位环境、依赖、数据集 split、参数配置等问题；
5. 生成和检查运行命令；
6. 整理 README、结果说明和答辩材料。

所有 AI 生成的代码和命令均已在 Bitahub 服务器环境中实际运行验证。最终提交内容由小组成员负责确认。

## 13. 小组成员分工说明

待根据实际情况填写。

建议填写格式：

成员 A：

- 负责 Bitahub 环境配置、geneval 复现、ELLA evaluator 接入、ELLA 结果运行与分析。

成员 B：

- 负责 GenAI-Bench evaluator 接入、SDXL 模型运行、GenAI-Bench 结果运行与分析、README 和演示材料整理。

共同完成：

- 框架理解、debug、结果检查、演示视频和答辩 PPT 准备。

## 14. 最终提交清单

    修改后的完整代码包或 Git 仓库链接
    README_SUBMISSION.md
    FINAL_RESULTS_SUMMARY.md
    results_basic/results_geneval_diffusers.json
    results_ella/results_ella_diffusers.json
    results_ella_dpg/results_ella_diffusers.json
    results_ella_dpg_full/results_ella_diffusers.json
    results_genaibench/results_genaibench_diffusers.json
    results_genaibench_full/results_genaibench_diffusers.json
    demo.mp4
    答辩 PPT
    AI 工具使用说明
    小组成员分工说明
