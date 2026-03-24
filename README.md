# UMCA-Net: Uncertainty-aware Multi-stage Cross-Attention for Cost-Aware Multi-Omics Data Classification

### Abstract 
Multi-omics integration holds great promise for precision medicine, yet its clinical adoption is hindered by high acquisition costs and the complexity of heterogeneous data representations. To address these challenges, we propose an uncertainty-aware multi-view dynamic decision framework for efficient and trustworthy disease classification. Unlike conventional static fusion strategies, our approach leverages evidential deep learning grounded in Dempster–Shafer theory to explicitly disentangle predictive confidence from epistemic uncertainty, enabling cost-sensitive and progressive inference. Specifically, omics modalities are introduced adaptively, such that additional data are only acquired when the current evidence is insufficient to support a reliable decision. At the core of the UMCA-Net, a Transformer-based multi-stream architecture with global joint cross-attention captures rich cross-modal interactions and produces Dirichlet-based evidential representations. This design allows principled uncertainty quantification and supports dynamic decision-making. We evaluate the proposed method on four benchmark multi-omics datasets (ROSMAP, LGG, BRCA, and KIPAN). Experimental results demonstrate that our model achieves state-of-the-art performance while significantly reducing data acquisition requirements. Notably, in certain cohorts, over 90\% of samples can be confidently classified using only low-cost initial modalities without compromising accuracy. Overall, this work provides a scalable and practical solution for balancing diagnostic accuracy and economic cost, facilitating the deployment of multi-omics models in real-world clinical settings.

### How to run
1. Install deps: `pip install -r requirements.txt`
2. Run the train.py to start training / change hypereparameter as you needed

### Testing and Data Inspection
| Script / Tool | Description |
| :--- | :--- |
| `data_view.ipynb` | **Data Inspection:** Visualize the raw multi-view data streams. |
| `scaling.py` | **Scaling Test:** Evaluate model performance across different input scales. |
| `consistent.py` | **Consistency Test:** Verify the alignment of decision logic across different views. |
| `Multi_view_Framework.ipynb` | **Result Generation:** Generate comparative results for the multi-view framework. |

### Functional code 
UDD.py is the impelemention of the network.

