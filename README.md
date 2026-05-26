
# Patient Readmission Personas Using Advanced Clustering

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg?style=flat-square&logo=python)](https://www.python.org/)
[![ML](https://img.shields.io/badge/Machine%20Learning-Unsupervised-brightgreen.svg?style=flat-square)](https://scikit-learn.org/)
[![Domain](https://img.shields.io/badge/Domain-Healthcare%20Analytics-red.svg?style=flat-square)](https://archive.ics.uci.edu/ml/datasets/diabetes+130-us+hospitals+for+years+1999-2008)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](https://opensource.org/licenses/MIT)

An end-to-end unsupervised machine learning framework engineered to uncover hidden patient behavioral personas from over 100,000 hospital diabetic records across 130 US hospitals. This system transitions traditional clinical forecasting into operational risk stratification, using optimized feature engineering, principal component variance capture, and multi-algorithm clustering tournaments to profile healthcare utilization.



## Table of Contents

* [Problem Statement](#problem-statement)
* [Project Architecture & Core Workflow](#project-architecture--core-workflow)
* [Dataset Specifications](#dataset-specifications)
* [Advanced Feature Engineering](#advanced-feature-engineering)
* [Dimensionality Reduction & Preprocessing](#dimensionality-reduction--preprocessing)
* [Clustering Optimization Tournament](#clustering-optimization-tournament)
* [Discovered Patient Behavioral Personas](#discovered-patient-behavioral-personas)
* [Diagnostic Dashboards & Visualizations](#diagnostic-dashboards--visualizations)
* [Operational Value & Business Use Cases](#operational-value--business-use-cases)
* [Environment Setup & Installation](#environment-setup--installation)
* [Project Directory Structure](#project-directory-structure)
* [Conclusion](#conclusion)
* [Author Info](#author-info)



## Problem Statement

Modern healthcare facilities generate vast amounts of transaction and encounter data, yet they routinely struggle with unstructured readmission vectors and unprofiled chronic patient behaviors. Traditional supervised machine learning networks focus heavily on predicting singular binary status flags (e.g., `readmitted` vs. `not readmitted`), which frequently overlooks the complex behavioral patterns driving repeated hospitalizations.

This project addresses these gaps by using unsupervised machine learning to systematically segment overlapping historical patient behaviors. By analyzing the interactions between medical workload, emergency room utilization, and treatment intensity, this system builds clear, operationally actionable patient personas. These groupings allow hospital networks to optimize resource planning, structure proactive chronic care management pipelines, and lower readmission rates across volatile populations.



## Project Architecture & Core Workflow

The engineering architecture is divided into four modular steps, mapping out a direct data transformation pipeline from messy historical logs to production-ready dashboard profiles:




[ Ingest & Clean ] ──> [ Feature Engineering ] ──> [ Optimization & Reduction ] ──> [ Persona Profiling ]
│                         │                            │                            │
▼                         ▼                            ▼                            ▼
• Handle "?" inputs       • Total Visits               • Isolate 12 Key Metrics     • Profiling Clusters
• Drop Sparse Features    • Medication Density         • PCA Variance (90%)         • Benchmark Silhouette
• Save Cleaned Data       • Severity Matrix            • Multi-Model Tournament     • Operational Dashboards



### Modular Pipeline Execution

* **Notebook 1 — Data Understanding and EDA:** Initial data exploration, structural profile checks, missing value processing, and noise reduction.
* **Notebook 2 — Feature Engineering and Preprocessing:** Deriving specialized healthcare utilization metrics, implementing encoding constraints, and scaling multi-magnitude vectors.
* **Notebook 3 — Clustering and Patient Persona Discovery:** Baseline KMeans modeling using full feature spaces to establish initial separation boundaries and identify architectural bottlenecks.
* **Notebook 4 — Advanced Clustering Optimization:** Isolating targeted operational features, executing variance-driven dimensionality reduction, and running a multi-algorithm benchmark championship.



## Dataset Specifications

The analytical core evaluates the historical **Diabetes 130-US Hospitals for Years 1999–2008** data repository, tracking cross-institutional clinical records over a decade of operational activity.

* **Data Volume:** ~101,766 patient encounters across 130 distinct medical facilities.
* **Dimensionality:** 50+ base columns spanning demographic records, internal medication changes, and historical admissions.
* **Data Ingestion Clean-up:** Replaced native placeholder strings (`"?"`) with true null types. Dropped highly unpopulated or noisy attributes (`weight`, `payer_code`, `medical_specialty`, `max_glu_serum`, `A1Cresult`) to keep the clustering space clean.

### Core Tracking Attributes



```
                ┌────────────────────────────────────────┐
                │       Diabetic Dataset Features        │
                └────────────────────────────────────────┘
                                    │
    ┌───────────────────────────────┼───────────────────────────────┐
    ▼                               ▼                               ▼



[ Operational Activity ]       [ Demographic Elements ]       [ Medication Vectors ]
• time_in_hospital             • race                         • metformin
• num_lab_procedures           • gender                       • insulin
• num_procedures               • age                          • glipizide
• num_medications                                             • glyburide
• number_diagnoses                                            • pioglitazone
• number_outpatient/inpatient                                 • rosiglitazone
• number_emergency



## Advanced Feature Engineering

Because raw historical clinical categories frequently overlap, standard features alone cannot cleanly separate patient behaviors. To address this, the pipeline constructs four advanced, domain-specific continuous metrics designed to capture real-world hospital operational workloads:

### 1. Total Healthcare Utilization Frequency
Aggregates a patient's historical medical footprint across all hospital channels to measure overall service utilization.
$$\text{Total Visits} = \text{number\_outpatient} + \text{number\_emergency} + \text{number\_inpatient}$$

### 2. Clinical Medication Intensity
Calculates the density of prescribed medications relative to the duration of the hospital stay. This helps differentiate short, high-intensity interventions from long, stable observations.
$$\text{Medication Density} = \frac{\text{num\_medications}}{\text{time\_in\_hospital} + 1}$$

### 3. Operational Medical Workload Profile
Measures the volume of clinical diagnostic actions executed per unit of time, tracking institutional resource consumption.
$$\text{Procedure Density} = \frac{\text{num\_procedures} + \text{num\_lab\_procedures}}{\text{time\_in\_hospital} + 1}$$

### 4. Patient Comprehensive Severity Score
Constructs a single, weighted indicator of medical complexity by scaling acute inpatient and emergency room dependencies over general baseline diagnoses.
$$\text{Severity Score} = \text{number\_diagnoses} + (\text{number\_inpatient} \times 2) + (\text{number\_emergency} \times 2)$$



## Dimensionality Reduction & Preprocessing

To ensure optimal distance calculations across different data types, the pipeline applies strict preprocessing constraints prior to model execution:

* **Categorical Encoding Strategy:** Utilizes structural `LabelEncoder` protocols on binary and ordinal medical categories. One-hot encoding layouts were explicitly avoided to prevent creating an overly sparse, high-dimensional feature space that weakens distance calculations.
* **Feature Scaling Standardizations:** Implements standard normalizations across the entire training space:
  $$\mathbf{z} = \frac{\mathbf{x} - \mu}{\sigma}$$
  This ensures that large numerical values (such as laboratory procedure counts) do not distort distance calculations over low-magnitude features (such as inpatient visit counts).
* **Principal Component Analysis (PCA):** Configured with an automated variance constraint of `n_components = 0.90`. This preserves 90% of the overall structural dataset variance while removing redundant dimension noise and collinearity from the feature matrix.



## Clustering Optimization Tournament

To find the most operationally distinct groupings, the project ran a multi-algorithm benchmarking tournament, evaluating models based on feature isolation and structural cohesiveness:

### Algorithmic Leaderboard Analytics

| Architectural Pipeline Profile | Feature Space Processing Layer | Resulting Silhouette Score | Selection Target |
| :--- | :--- | :---: | :--- |
| Baseline KMeans Model | Unoptimized Full Columns (No PCA) | ~0.07 | Discarded Base |
| Gaussian Mixture Model (GMM) | Operational Columns + Optimized PCA | ~0.01 | Discarded Contender |
| **Optimized KMeans Pipeline** | **Operational Metrics Only + 90% PCA** | **~0.16** | **Selected Champion** |

### Critical Architectural Interpretations
1. **The Overlap Phenomenon:** Real-world hospital records rarely form perfectly separated, high-scoring geometric clusters due to the natural variations in human lifestyle and treatment patterns. However, narrowing the feature space to 12 core operational attributes significantly improved cluster definitions.
2. **KMeans Framework Superiority:** The optimized KMeans engine successfully doubled model separation capabilities, reaching a Silhouette Score of **0.16**.
3. **Gaussian Mixture Model Limitations:** The Gaussian Mixture Model performed poorly (0.01), proving that patient utilization patterns do not follow clean, normal probabilistic distributions.



## Discovered Patient Behavioral Personas

By analyzing cross-feature variations from the champion KMeans model, the system isolated five clear, operationally distinct patient personas:



           ┌────────────────────────────────────────────────┐
           │    Discovered Patient Behavioral Personas      │
           └────────────────────────────────────────────────┘
                                    │
 ┌───────────────────┬──────────────┼──────────────┬───────────────────┐
 ▼                   ▼              ▼              ▼                   ▼



[ Stable Low-Risk ]  [ Chronic High ] [ Moderate ] [ Acute Emergency ] [ Treatment Intensive ]
• Short stays        • Frequent     • Stable       • High ER           • Heavy meds
• Low ER visits      • High burden  • Recurring    • Acute focus       • Severe complexity



### Detailed Persona Profiles

* **1. Stable Low-Risk Patients:** Minimal emergency department footprints, low baseline severity metrics, and short, highly isolated hospital stays. Suitable for standard preventative outpatient tracking and basic health maintenance systems.
* **2. Chronic High Utilization Patients:** Frequent return admissions across all major tracking environments, high overall utilization burdens, and persistent institutional care requirements. High-priority candidates for proactive case management, home-health support structures, and targeted readmission mitigation initiatives.
* **3. Moderate Monitoring Patients:** Balanced medication workloads alongside predictable, recurring clinical contact milestones. Ideal for standardized chronic disease care frameworks and regular digital health checks.
* **4. Acute Emergency Patients:** High concentrations of emergency room admissions matched with unpredictable, sudden hospitalization timelines. Points to potential gaps in early preventative treatment; requires specialized outpatient triage interventions and community clinic support.
* **5. Treatment Intensive Patients:** High medication numbers combined with intense diagnostic procedures and multi-layered medical complexities. Requires high-resource specialist team coordination, detailed inpatient resource tracking, and intensive clinical follow-ups.



## Diagnostic Dashboards & Visualizations

The analytical environment includes a suite of professional, dark-themed dashboard visualizations built using Matplotlib and Seaborn:

* **Missing Value Allocation Matrix:** Maps placeholder distributions across features to simplify early column pruning.
* **Operational Correlation Map:** Displays structural relationships between feature densities, total visits, and underlying severity indicators.
* **Variance Retention Curves:** Plots individual principal components to show exactly where the 90% information-retention threshold is met.
* **Persona Behavioral Chart:** Multi-axis dashboard contrasting cross-persona variations across stay lengths, medical complexity, and ER visits.


## Operational Value & Business Use Cases

Transitioning unstructured hospital data into clear patient behavioral personas delivers immediate operational value for healthcare systems:

* **Dynamic Resource Allocation:** Allows hospital administrators to align nursing levels and clinical equipment directly with the volume of high-intensity patient personas currently admitted.
* **Targeted Readmission Reduction:** Provides clinical teams with a clear framework to flag and support high-utilization patients before discharge, reducing financial penalties associated with rapid readmissions.
* **Optimized Emergency Department Flows:** Identifies and routes emergency-prone patients into proactive outpatient care channels, reducing overcrowding in emergency rooms.
* **Predictive Strategic Planning:** Equips financial planning teams with long-term usage data to allocate annual budgets effectively across intensive care, outpatient, and specialized treatment units.


## Environment Setup & Installation

### Prerequisite Foundations
Ensure your local system environment is running **Python 3.13+** alongside updated virtual allocation managers.

### 1. Repository Acquisition
Clone the project repository to your local directory structure:
```bash
git clone [https://github.com/workkrishnpatel/patient-readmission-personas.git](https://github.com/workkrishnpatel/patient-readmission-personas.git)
cd patient-readmission-personas

```

### 2. Virtual Environment Configuration

Initialize a distinct virtual environment and activate it to isolate dependencies:

```bash
python -m venv venv
source venv/bin/activate  # On Windows platforms use: venv\Scripts\activate

```

### 3. Dependency Ingestion

Install all required preprocessing, machine learning, and visualization packages:

```bash
pip install pandas numpy scikit-learn catboost lightgbm xgboost matplotlib seaborn streamlit joblib

```


## Project Directory Structure

patient-readmission-personas/
├── data/
│   ├── diabetic_data.csv                    # Original raw encounter records
│   └── IDS_mapping.csv                      # Structural cross-reference index maps
├── artifacts/
│   ├── cleaned_diabetic_data.csv            # Output from initial data cleaning (Notebook 1)
│   ├── processed_clustering_data.csv        # Scaled, encoded feature matrix (Notebook 2)
│   ├── patient_persona_clustered_data.csv  # Baseline KMeans cluster labels (Notebook 3)
│   └── optimized_patient_personas.csv       # Final optimized persona dataset (Notebook 4)
├── notebooks/
│   ├── Data understanding and EDA.ipynb
│   ├── feature engineering and pre processing.ipynb
│   ├── clustering and patient persona discovery.ipynb
│   └── advanced clustering optimization.ipynb
├── app.py                                   # Operational dashboard script
├── requirements.txt                         # Pipeline dependencies list
└── README.md                                # System documentation portfolio



## Conclusion

This project demonstrates how unsupervised machine learning can transform unstructured hospital administrative records into an actionable patient risk stratification system. By shifting focus from simple binary classifications to multidimensional behavioral profiling, the optimized clustering framework successfully groups highly overlapping healthcare patterns into distinct, operationally useful personas. This allows healthcare networks to move away from reactive treatments and transition toward data-driven, proactive care management models.


## Author Info

* **Author:** Krishn Patel
* **Institutional Affiliation:** Indian Institute of Technology Bombay (IIT Bombay)
* **Academic Track:** Master of Science (M.Sc.) in Mathematics
* **Core Specialization:** Advanced Topological Structures, Linear Algebra, Real Analysis, and Python Data Architectures
* **GitHub Profile:** [workkrishnpatel](https://www.google.com/search?q=https://github.com/workkrishnpatel)
* **Email Contact:** work.krishnpatel@gmail.com
