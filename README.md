# M²-PDR

**A Multi-Objective Deep Reinforcement Learning Framework for Personalized Cancer Drug Recommendation with Multi-Omics Integration**

## Overview

M²-PDR integrates multi-omics profiles and drug molecular representations to capture heterogeneous cell line–drug interactions. By formulating personalized drug recommendation as a sequential decision-making process, M²-PDR jointly considers therapeutic efficacy and predicted drug toxicity risk to generate personalized drug rankings.

## Highlights

- A multi-objective deep reinforcement learning framework for personalized cancer drug recommendation with multi-omics integration.
- A Dynamic Historical Preference Module (DHPM) that captures sequential drug selection history and dynamic preferences.
- A Hybrid-Actor network incorporating contrastive learning to enhance the discriminability of interaction-aware representations.
- A Dual-Critic network that separately estimates efficacy and safety values to facilitate multi-objective optimization.
- Experimental evaluation on multiple datasets demonstrating improved recommendation accuracy and reduced predicted toxicity risk.

## Framework

The overall architecture of M²-PDR is illustrated below.


## Datasets

Three publicly available datasets are used in this study.

| Dataset | Description | Application |
|---------|-------------|-------------|
| GDSC | Genomics of Drug Sensitivity in Cancer | Model training and internal evaluation |
| CCLE | Cancer Cell Line Encyclopedia | External validation |
| TCGA-BRCA | The Cancer Genome Atlas – Breast Invasive Carcinoma | Clinical case analysis and molecular consistency evaluation |

### Data Sources

- **GDSC:** https://www.cancerrxgene.org/
- **CCLE:** https://depmap.org/portal/
- **TCGA-BRCA:** https://portal.gdc.cancer.gov/

### Multi-Omics Data

The following molecular profiles are integrated into the proposed framework:

- Gene expression (GEX)
- Whole-exome sequencing (WES)
- Copy number variation (CNV)

### Drug Information

Drug molecular representations are derived from SMILES using Uni-Mol. Drug toxicity risk is characterized using predicted hERG inhibition scores obtained from ADMETlab 3.0.

- **Uni-Mol:** https://github.com/deepmodeling/Uni-Mol
- **ADMETlab 3.0:** https://admetlab3.scbdd.com/

Raw datasets are not included in this repository. Users can obtain the original datasets from the corresponding sources listed above.
