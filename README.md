# AIDD-toolkit
A comprehensive collection of AI tools for drug discovery workflows
# AI-Enhanced Drug Discovery Toolkit

A comprehensive collection of AI tools and resources to streamline drug discovery workflows, from literature search to manuscript preparation.

## Table of Contents
- [Overview](#overview)
- [Comprehensive Chemical Databases & Resources](#comprehensive-chemical-databases--resources)
- [Benchmarking & Evaluation Platforms](#benchmarking--evaluation-platforms)
- [Educational Resources & Tutorials](#educational-resources--tutorials)
- [Literature Search & Analysis](#literature-search--analysis)
- [Journal Study & Translation](#journal-study--translation)
- [Molecular Docking & Virtual HTS](#molecular-docking--virtual-hts)
- [Synthesis Planning & Troubleshooting](#synthesis-planning--troubleshooting)
- [Purification Strategies](#purification-strategies)
- [Analytical Chemistry Tools](#analytical-chemistry-tools)
- [Manuscript Preparation](#manuscript-preparation)
- [Getting Started](#getting-started)
- [Contributing](#contributing)

## Overview

This repository serves as a curated hub of AI-powered tools designed to enhance productivity across the entire drug discovery pipeline. From initial literature searches to final manuscript preparation, these resources aim to streamline workflows and overcome common challenges in pharmaceutical research.

## Comprehensive Chemical Databases & Resources

Essential databases providing access to chemical structures, bioactivity data, and drug-like properties for AI-driven drug discovery.

| Database | Description | Scale | Link | Access |
|----------|-------------|-------|------|--------|
| Therapeutic Data Commons (TDC) | Unified platform with 1,000+ multimodal datasets, 22 learning tasks, and 29 public leaderboards spanning the entire drug discovery pipeline | 85M+ cells, 66+ datasets | [Website](https://tdcommons.ai/) / [GitHub](https://github.com/mims-harvard/TDC) | Free |
| ChEMBL | Manually curated database of bioactive molecules with drug-like properties, including 2D structures, activity data, and targets | 2.4M+ compounds, 20M+ activity records | [Website](https://www.ebi.ac.uk/chembl/) | Free |
| ZINC20 | Ultra-large scale database of commercially available compounds for virtual screening | 120M+ purchasable compounds, 37B+ for synthesis | [Website](https://zinc20.docking.org/) | Free |
| PubChem | Comprehensive chemical information database with bioassay results maintained by NCBI | 110M+ compounds, 1.3M+ bioassays | [Website](https://pubchem.ncbi.nlm.nih.gov/) | Free |
| BindingDB | Database of measured binding affinities for protein-ligand complexes | 2.9M+ binding data, 9,000+ protein targets | [Website](https://www.bindingdb.org/) | Free |
| DrugBank | Comprehensive drug and drug target database combining pharmaceutical and pharmacological data | 17,000+ drug entries | [Website](https://go.drugbank.com/) | Free/Paid |

### Key Features

- **TDC** provides AI-ready datasets with pre-calculated embeddings, standardized splits, and 17 molecule generation oracles
- **ChEMBL** offers curated bioactivity data ideal for training ML models with quality-controlled annotations
- **ZINC20** enables billion-scale virtual screening with make-on-demand synthesis partners
- **PubChem** integrates with NCBI resources and provides extensive bioassay data for hit identification

## Benchmarking & Evaluation Platforms

Standardized benchmarks and toolkits for evaluating AI models in drug discovery applications.

| Platform | Description | Components | Link | Access |
|----------|-------------|------------|------|--------|
| MoleculeNet | Large-scale benchmark for molecular machine learning with standardized datasets and metrics | 700K+ compounds across quantum mechanics, physical chemistry, biophysics, and physiology tasks | [DeepChem](https://deepchem.io/) / [Paper](https://pubs.rsc.org/en/content/articlelanding/2018/sc/c7sc02664a) | Free |
| DeepChem | Open-source toolkit for deep learning in drug discovery with MoleculeNet integration | Multiple featurizers, ML algorithms, and dataset loaders | [Website](https://deepchem.io/) / [GitHub](https://github.com/deepchem/deepchem) | Free |
| Open Drug Discovery Toolkit (ODDT) | Modular toolkit for cheminformatics and molecular modeling in Python | ML scoring functions (RF-Score, NNScore), docking tools, molecular descriptors | [GitHub](https://github.com/oddt/oddt) / [Docs](https://oddt.readthedocs.io/) | Free |
| Deep Docking | AI-enabled platform for ultra-large scale virtual screening with 100x acceleration | Iterative docking with ML prediction, handles billions of compounds | [Paper](https://www.nature.com/articles/s41596-021-00659-2) | Free (protocol) |

### Benchmark Categories

- **Quantum Mechanics**: QM7, QM7b, QM8, QM9 datasets for molecular property prediction
- **Physical Chemistry**: ESOL (solubility), FreeSolv (solvation), Lipophilicity
- **Biophysics**: BACE, BBBP (blood-brain barrier), HIV, MUV (maximum unbiased validation)
- **Physiology**: Tox21, ToxCast, SIDER, ClinTox for toxicity and adverse effects prediction

## Educational Resources & Tutorials

Comprehensive courses, tutorials, and learning materials for AI in drug discovery.

| Resource | Type | Description | Link | Cost |
|----------|------|-------------|------|------|
| EMBL-EBI Machine Learning in Drug Discovery | Online Course | Practical introduction to ML for scientists with no previous experience | [Website](https://www.ebi.ac.uk/training/online/courses/machine-learning-drug-discovery/) | Free |
| NPTEL AI in Drug Discovery | 12-week Course | Comprehensive course from foundations to generative AI for drug design, includes hands-on tutorials | [NPTEL](https://onlinecourses.nptel.ac.in/noc25_ch96/) | Free |
| DeepChem Tutorials | Interactive Notebooks | Step-by-step tutorials on molecular ML, covering featurization, models, and MoleculeNet benchmarks | [Website](https://deepchem.io/tutorials/) | Free |
| Cambridge CamCID | Professional Certificate | 4-module program on AI in drug discovery and development for industry professionals | [Website](https://camcid.org/aidd/) | Paid |
| Coursera Drug Discovery | Online Courses | Multiple courses including capstone projects on identifying drug targets | [Coursera](https://www.coursera.org/courses?query=drug+discovery) | Free/Paid |
| University of Liverpool MSc | Degree Program | MSc in Drug Discovery with Artificial Intelligence, taught by world-leading departments | [University](https://www.liverpool.ac.uk/courses/drug-discovery-with-artificial-intelligence-msc) | Paid |

### Learning Paths

**Beginners**: Start with EMBL-EBI or DeepChem tutorials to understand ML fundamentals in drug discovery context

**Intermediate**: Progress to NPTEL course for comprehensive coverage of AI techniques including generative models

**Advanced**: Pursue professional certificates or degree programs for in-depth specialization

## Literature Search & Analysis

| Tool | Description | Link | Free/Paid |
|------|-------------|------|-----------|
| Semantic Scholar | AI-powered academic search engine with relevance ranking | [Website](https://www.semanticscholar.org/) | Free |
| Elicit | Research assistant that finds papers and extracts key information | [Website](https://elicit.org/) | Free/Paid |
| Iris.ai | AI research assistant for scientific literature exploration | [Website](https://iris.ai/) | Free/Paid |
| Connected Papers | Visual exploration of academic papers based on similarity | [Website](https://www.connectedpapers.com/) | Free |
| Dimensions | Research data platform with advanced analytics | [Website](https://www.dimensions.ai/) | Free/Paid |
| ChatPaper | Summarizes research papers using large language models | [GitHub](https://github.com/kaixindelele/ChatPaper) | Free |

## Journal Study & Translation

| Tool | Description | Link | Free/Paid |
|------|-------------|------|-----------|
| DeepL | Neural machine translation with specialized scientific vocabulary | [Website](https://www.deepl.com/) | Free/Paid |
| Naver Papago | Translation service with strong Asian language support, especially Korean | [Website](https://papago.naver.com/) | Free |
| Langchain | Framework for developing applications with LLMs for document processing | [GitHub](https://github.com/langchain-ai/langchain) | Free |
| SciSpace | Research platform with paper explanations and summaries | [Website](https://scispace.com/) | Free/Paid |
| Claude | AI assistant for technical research understanding and translation | [Website](https://claude.ai/) | Free/Paid |
| PubMed LLM Tools | Custom LLM tools for biomedical literature analysis | [GitHub](https://github.com/ncbi-nlp/bluebert) | Free |

## Molecular Docking & Virtual HTS

| Tool | Description | Link | Free/Paid |
|------|-------------|------|-----------|
| DeepDock | Deep learning tool for molecular docking | [GitHub](https://github.com/BioinfoMachineLearning/DeepDock) | Free |
| Autodock-GPU | GPU-accelerated molecular docking | [GitHub](https://github.com/ccsb-scripps/AutoDock-GPU) | Free |
| DiffDock | Diffusion model for flexible protein-ligand docking | [GitHub](https://github.com/gcorso/DiffDock) | Free |
| EquiBind | SE(3)-equivariant graph neural network for molecular docking | [GitHub](https://github.com/HannesStark/EquiBind) | Free |
| GNINA | Deep learning scoring for molecular docking | [GitHub](https://github.com/gnina/gnina) | Free |
| BioSolveIT | Suite of virtual screening and docking tools | [Website](https://www.biosolveit.de/) | Paid |
| VIHT | AI-accelerated virtual high-throughput screening platform | [Website](https://www.atomwise.com/) | Paid |

## Synthesis Planning & Troubleshooting

| Tool | Description | Link | Free/Paid |
|------|-------------|------|-----------|
| IBM RXN | AI-powered synthesis prediction and retrosynthesis planning | [Website](https://rxn.res.ibm.com/) | Free |
| AiZynthFinder | Open-source tool for retrosynthesis planning | [GitHub](https://github.com/MolecularAI/aizynthfinder) | Free |
| ASKCOS | Computer-aided synthesis planning | [Website](https://askcos.mit.edu/) | Free |
| SciFinder-n | Comprehensive chemistry information and synthesis planning | [Website](https://scifinder-n.cas.org/) | Paid |
| Reaxys | Chemical synthesis database with reaction data | [Website](https://www.reaxys.com/) | Paid |
| Pharmacia | Chemical and pharmaceutical database with synthesis information | [Website](https://www.pharmacodia.com/en) | Paid |
| SynthIA | AI assistant for synthetic chemistry guidance | [GitHub](https://github.com/open-reaction-database/synthia) | Free |

## Purification Strategies

| Tool | Description | Link | Free/Paid |
|------|-------------|------|-----------|
| ChromatographyAI | ML models for predicting chromatographic behavior | [GitHub](https://github.com/sustainable-processes/ChromatographyAI) | Free |
| PyChrom | Python package for chromatography optimization | [GitHub](https://github.com/open-source-sps/pychrom) | Free |
| ACD/Labs | Software for purification method development | [Website](https://www.acdlabs.com/) | Paid |
| HPLC-AI | AI-assisted HPLC method development | [GitHub](https://github.com/Theano-Deepchem/HPLC-AI) | Free |
| AutoPurif | Automated purification parameter selection | [GitHub](https://github.com/molecularai/autopurif) | Free |

## Analytical Chemistry Tools

| Tool | Description | Link | Free/Paid |
|------|-------------|------|-----------|
| NMRNet | Neural network for NMR spectrum prediction | [GitHub](https://github.com/hesther/nmrnet) | Free |
| nmrglue | Processing and analyzing NMR data in Python | [Website](https://www.nmrglue.com/) | Free |
| SMART | Structure elucidation from NMR data | [GitHub](https://github.com/dejankos/smart-nmr) | Free |
| CACTVS | Comprehensive chemoinformatics toolkit with spectral analysis | [Website](https://www.xemistry.com/) | Free/Paid |
| ACD/Labs NMR | Commercial NMR processing and prediction software | [Website](https://www.acdlabs.com/products/spectroscopy/nmr/) | Paid |
| DeepNMR | Deep learning for NMR structure elucidation | [GitHub](https://github.com/sherwinwangs/DeepNMR) | Free |

## Manuscript Preparation

| Tool | Description | Link | Free/Paid |
|------|-------------|------|-----------|
| SciSpace | AI writing assistant for scientific papers | [Website](https://typeset.io/) | Free/Paid |
| Paperpal | Scientific writing and editing assistant | [Website](https://paperpal.com/) | Free/Paid |
| Writefull | Language feedback for academic writing | [Website](https://www.writefull.com/) | Free/Paid |
| ChatGPT | AI assistant for drafting and editing scientific text | [Website](https://chat.openai.com/) | Free/Paid |
| Claude | Anthropic's AI assistant for complex scientific writing | [Website](https://claude.ai/) | Free/Paid |
| Quillbot | Paraphrasing and grammar checking tool | [Website](https://quillbot.com/) | Free/Paid |
| Grammarly | Grammar and style improvement tool | [Website](https://www.grammarly.com/) | Free/Paid |

## Getting Started

To use this repository:

1. Clone the repository
```bash
git clone https://github.com/yourusername/ai-drug-discovery-toolkit.git
cd ai-drug-discovery-toolkit
```

2. Explore the directories corresponding to your area of interest
3. Follow the README files in each directory for specific instructions on using the tools
4. For Korean translation tools, see the dedicated guide in `docs/korean-translation-guide.md`

## Contributing

We welcome contributions from the community! To contribute:

1. Fork the repository
2. Create a new branch for your feature
```bash
git checkout -b feature/new-tool
```
3. Add your changes and commit them
```bash
git commit -m "Add new tool for molecular docking"
```
4. Push to your branch
```bash
git push origin feature/new-tool
```
5. Create a Pull Request

Please ensure your contributions include appropriate documentation and follow our coding standards.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgements

Special thanks to all the open-source projects and researchers who have made their tools available to the community.
