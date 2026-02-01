# AI药物发现必备资源｜从数据库到教程，一站式汇总

> 在AI驱动的药物发现时代，选对工具和资源库事半功倍。今天为大家盘点最权威、最全面的AIDD参考资源。

## 📚 一、综合化学数据库与资源

做AI药物发现，数据是基础。这里为大家推荐6个业界公认的权威数据库：

### 🏆 Therapeutic Data Commons (TDC)
**网站**: https://tdcommons.ai/
**GitHub**: https://github.com/mims-harvard/TDC

**规模**: 1,000+多模态数据集，8500万+细胞数据，29个公开排行榜

**亮点**:
- 覆盖药物发现全流程的统一平台
- 提供AI-ready数据集，预计算嵌入向量
- 22个学习任务，17个分子生成预言机
- 标准化的数据划分，便于模型对比

**适用场景**: 需要标准化基准测试的AI模型开发

---

### 🔬 ChEMBL
**网站**: https://www.ebi.ac.uk/chembl/

**规模**: 240万+化合物，2000万+活性记录

**亮点**:
- 人工精选的生物活性分子数据库
- 包含2D结构、活性数据和靶点信息
- 数据质量控制严格，特别适合训练ML模型

**适用场景**: 构建QSAR模型、虚拟筛选模型训练

---

### 💊 ZINC20
**网站**: https://zinc20.docking.org/

**规模**: 1.2亿+可购买化合物，370亿+可合成分子

**亮点**:
- 超大规模商业化合物数据库
- 支持按需合成合作伙伴
- 适合十亿级虚拟筛选

**适用场景**: 大规模虚拟筛选、先导化合物发现

---

### 🧪 PubChem
**网站**: https://pubchem.ncbi.nlm.nih.gov/

**规模**: 1.1亿+化合物，130万+生物测定

**亮点**:
- NCBI维护的综合化学信息数据库
- 与其他NCBI资源深度整合
- 丰富的生物活性测定数据

**适用场景**: 文献调研、化合物性质查询、生物活性筛选

---

### 🎯 BindingDB
**网站**: https://www.bindingdb.org/

**规模**: 290万+结合数据，9000+蛋白靶点

**亮点**:
- 专注于蛋白-配体结合亲和力数据
- 实验测量的结合常数
- 覆盖广泛的靶点类型

**适用场景**: 结合亲和力预测模型训练、靶点选择

---

### 💼 DrugBank
**网站**: https://go.drugbank.com/

**规模**: 17,000+药物条目

**亮点**:
- 结合药学和药理学数据
- 包含已批准药物、临床试验药物
- 详细的药物-靶点-通路信息

**适用场景**: 药物重定位、药物机制研究

---

## 🎯 二、基准测试与评估平台

有了数据，如何评估模型性能？这些标准化基准平台帮你科学评估：

### 📊 MoleculeNet
**资源**: https://deepchem.io/
**论文**: https://pubs.rsc.org/en/content/articlelanding/2018/sc/c7sc02664a

**规模**: 70万+化合物，跨越量子力学、物理化学、生物物理学和生理学任务

**基准分类**:
- **量子力学**: QM7, QM7b, QM8, QM9 - 分子性质预测
- **物理化学**: ESOL (溶解度), FreeSolv (溶剂化), Lipophilicity
- **生物物理**: BACE, BBBP (血脑屏障), HIV, MUV
- **生理学**: Tox21, ToxCast, SIDER, ClinTox - 毒性和副作用预测

**特点**: 提供标准化数据集和评估指标，避免随机划分的陷阱

---

### 🧬 DeepChem
**网站**: https://deepchem.io/
**GitHub**: https://github.com/deepchem/deepchem

**特点**:
- 集成MoleculeNet的开源深度学习工具包
- 多种特征化器和ML算法
- 简洁的API，3行代码即可加载数据集

**适用场景**: 快速搭建药物发现ML模型原型

---

### 🔧 Open Drug Discovery Toolkit (ODDT)
**GitHub**: https://github.com/oddt/oddt
**文档**: https://oddt.readthedocs.io/

**特点**:
- Python模块化工具包
- 实现ML评分函数 (RF-Score, NNScore)
- 分子对接工具和分子描述符

**适用场景**: 化学信息学流水线开发

---

### ⚡ Deep Docking
**论文**: https://www.nature.com/articles/s41596-021-00659-2

**特点**:
- AI赋能的超大规模虚拟筛选
- 100倍加速
- 迭代对接结合ML预测
- 可处理数十亿化合物

**适用场景**: 工业级大规模虚拟筛选项目

---

## 📖 三、教育资源与教程

想系统学习AIDD？这里有从入门到精通的完整学习路径：

### 🎓 入门级（免费）

**EMBL-EBI 机器学习在药物发现中的应用**
- **网站**: https://www.ebi.ac.uk/training/online/courses/machine-learning-drug-discovery/
- **特点**: 无需ML经验，使用WEKA实操
- **适合**: 完全零基础的科研人员

**DeepChem 交互式教程**
- **网站**: https://deepchem.io/tutorials/
- **特点**: Jupyter Notebook，涵盖特征化、模型、MoleculeNet
- **适合**: 有Python基础，想快速上手的开发者

---

### 🎯 进阶级

**NPTEL AI在药物发现中的应用（12周课程）**
- **网站**: https://onlinecourses.nptel.ac.in/noc25_ch96/
- **时间**: 2025年11月1日考试
- **特点**:
  - 从基础到生成式AI的全面覆盖
  - 包含实操教程
  - 预测建模、生成式AI药物设计、药物重定位
- **费用**: 免费
- **适合**: 需要系统学习的研究生和科研人员

---

### 🏅 专业级

**剑桥 CamCID 专业证书**
- **网站**: https://camcid.org/aidd/
- **形式**: 4模块专业认证
- **特点**: 面向工业界专业人士
- **费用**: 付费
- **适合**: 制药企业研发人员

**利物浦大学 AI药物发现硕士**
- **网站**: https://www.liverpool.ac.uk/courses/drug-discovery-with-artificial-intelligence-msc
- **特点**: 药理学和化学系世界领先团队授课
- **学制**: 全日制硕士学位
- **适合**: 职业转型或深造的研究人员

---

### 📚 学习路径建议

**初学者路线**:
1. EMBL-EBI课程 → 了解ML在药物发现中的应用
2. DeepChem教程 → 掌握实操技能
3. 练习使用PubChem、ChEMBL数据集

**中级路线**:
1. NPTEL 12周课程 → 系统掌握AI技术
2. 使用MoleculeNet基准测试 → 评估模型性能
3. 参与Kaggle相关竞赛 → 实战经验

**高级路线**:
1. 专业证书或学位项目 → 深度专业化
2. 使用TDC平台 → 进行前沿研究
3. 发表论文、开源贡献 → 学术/工业界影响力

---

## 💡 客观评价

### ✅ 优势

**1. 权威性高**
- 这些资源多由学术界（EBI、Harvard、MIT）或知名企业维护
- 数据经过严格质量控制，可靠性高
- 被广泛引用于顶级期刊文章

**2. 覆盖全面**
- 从数据获取→模型训练→基准测试→教育学习形成完整闭环
- 覆盖小分子、大分子、细胞与基因治疗等多种模态
- 涵盖靶点发现、活性建模、功效安全性评估全流程

**3. 开源友好**
- 大部分资源免费开放
- GitHub代码库便于集成到研究流程
- 活跃的社区支持

**4. AI-ready**
- 数据格式标准化，开箱即用
- 提供预处理工具和标准split
- 避免了数据清洗的重复劳动

### ⚠️ 局限性

**1. 学习曲线陡峭**
- 需要扎实的化学、生物学和计算机基础
- 部分平台（如DeepChem）对编程能力要求较高
- 缺乏统一的中文文档

**2. 计算资源要求高**
- 大规模虚拟筛选需要GPU集群
- 部分模型训练耗时较长
- 个人研究者可能面临资源瓶颈

**3. 实验验证缺口**
- 计算预测结果仍需实验验证
- AI模型可能存在过拟合或分布外泛化问题
- 从虚拟筛选到临床应用仍有很长的路

**4. 更新维护不均**
- 部分工具更新较慢
- 某些数据库可能存在滞后
- 需要关注社区活跃度

### 🎯 使用建议

**科研人员**:
- 优先使用TDC、MoleculeNet作为标准基准
- 结合ChEMBL、BindingDB构建自己的数据集
- 通过DeepChem快速验证想法

**学生群体**:
- 从免费教程入手（EMBL-EBI、DeepChem）
- 参加NPTEL系统课程建立知识框架
- 动手实践小项目积累经验

**企业研发**:
- 使用ZINC20、Deep Docking进行大规模筛选
- 投资专业培训（CamCID）提升团队能力
- 建立内部数据库与公开资源结合

---

## 🔗 GitHub项目地址

本文所有资源的整理和详细文档已开源：

**AIDD-toolkit**
https://github.com/mrfeixiang/AIDD-toolkit

项目包含：
- ✅ 文献检索与分析工具
- ✅ 分子对接与虚拟筛选
- ✅ 合成规划与故障排除
- ✅ 纯化策略
- ✅ 分析化学工具
- ✅ 手稿撰写辅助
- ✅ 韩语科技文献翻译指南
- ✅ 分子对接详细教程

**特色内容**:
- 📖 详细的工具分类和使用指南
- 🔧 实用脚本和代码示例
- 🌏 多语言支持（中英韩）
- 📚 从入门到进阶的完整资源体系

欢迎Star、Fork和贡献！

---

## 🤝 写在最后

AI正在重塑药物发现的范式，但工具再强大也只是辅助手段。真正的创新来自于对科学问题的深刻理解和跨学科的协作。

希望这份资源汇总能帮助更多研究者站在巨人的肩膀上，加速从分子到药物的转化过程。

如果觉得有帮助，欢迎点赞、分享、收藏三连！有问题也欢迎留言交流～

---

**参考文献**:
1. Wu et al. "MoleculeNet: a benchmark for molecular machine learning." Chemical Science 9.2 (2018): 513-530.
2. Huang et al. "Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery and Development." NeurIPS 2021.
3. Irwin et al. "ZINC20—A Free Ultralarge-Scale Chemical Database for Ligand Discovery." JCIM 2020.

---

*本文由AIDD-toolkit项目组整理，持续更新中*
*最后更新: 2025年2月*
