# 多模态眼底分类实验归档

本仓库汇总本机 EI 课题的历史与最终实验脚本、配置及汇总结果。历史结果保留原评价口径。同一测试划分上的事后比较属于回顾性分析。TOPCON-MM 的共同标签实验只覆盖相应配对检查子集。

## 主要实验

- [最终三模块消融](reproduction/ei_final_three_module_factorial_20261207/)，6 个文件。
- [四方法对比](reproduction/ei_four_method_benchmark_20261208/)，15 个文件。
- [随机种子](reproduction/ei_full_solution_three_seeds_20261207/)，6 个文件。
- [TOPCON-MM 共同标签泛化](reproduction/topcon_final111_common_labels_20261208/)，5 个文件。
- [模块一分支选择](reproduction/msra_extra_oct_selector_formal_20261128/)，7 个文件。
- [模块二聚合与校正](reproduction/module3_ped_readout_current_m12_dev79_20261201/)，4 个文件。
- [模块三区域复核](reproduction/module3_retfiner_region_formal_test79_20261207/)，6 个文件。

## 运行依赖

最终八组消融入口为 reproduction/ei_final_three_module_factorial_20261207/run_factorial.py。它依赖归档输入，预检也会读取缓存。从干净克隆独立复现尚未核验。基础框架由 [EI 作者仓库](https://github.com/ruc-aimc-lab/EI) 提供。模型权重与数据由有权限的研究者自行获取并配置。作者分发许可未确认的基础源码和第三方代码副本保留在本机。

PUBLICATION_MANIFEST.csv 记录文件和 SHA-256。报告 Markdown 保留汇总表。病例级预测、医疗图像、特征缓存、权重和认证信息未收入发布版本。
