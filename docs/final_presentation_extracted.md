# Final Presentation — Extracted Slide Text

Original uploaded file: `24bca7906_24bca8053_24bce8227_24bca7839_FINALPPT.pptx`.

> This Markdown file preserves the text extracted from the supplied PowerPoint for repository search and review. It does not preserve slide layouts, images, charts, or animations. The GitHub file-writing integration available here accepts UTF-8 text, not binary PowerPoint uploads.























Traffic Flow Prediction using Graph Neural Networks

Traffic Flow Prediction using Graph Neural Networks
Deep Learning Project

Presented by:
Digvijay Dodde
Molaka Rahul Kumar Reddy
Korla Benarjy Chowdary
Metta Chanakya
Guide
Dr. A. Rajya Lakshmi
School of Computer Science and Engineering



Outline
•Abstract
•Introduction
•Problem Statement
•Objectives
•Literature Review
•Proposed Solution
•Methodology
•Results
•Conclusion
•References



ABSTRACT
Objective: Predict highway traffic flow using deep learning.
Dataset: PeMS08 with 170 sensors and 5-minute observations.
Models: LSTM, STGCN, AGCRN, and Robust AGCRN.
Approach: Stochastic sensor masking to improve fault tolerance.
Result: Robust AGCRN reduces MAE by approximately 36% under 30% sensor masking.



INTRODUCTION
Problem: Traffic forecasting involves complex spatial and temporal dependencies.
Challenge: Sensor failures can significantly degrade prediction accuracy.
Dataset: PeMS08 highway traffic measurements.
Methodology: Compare temporal learning, fixed-graph learning, and adaptive-graph learning.
Goal: Improve forecasting reliability under sensor-failure conditions.



PROBLEM STATEMENT
Traffic flow prediction is challenging because traffic conditions exhibit complex spatial and temporal dependencies across interconnected road networks.
Our approach: Use Graph Neural Networks to learn relationships between traffic locations and predict future traffic flow.



OBJECTIVES

01—Model the Road Network: Represent traffic locations as nodes and their relationships as edges.
02 — Learn Traffic Dependencies: Capture spatial and temporal patterns from historical traffic data.
03 — Predict Future Traffic Flow: Develop a GNN-based model for multi-step traffic-flow forecasting.
04 — Evaluate the Model: Compare performance using standard metrics such as MAE, RMSE and MAPE.


Literature Survey
Member-1: Digvijay Dodde
	S.No	Research paper	Author	 Methods in Prediction	Performance Metrics	Dataset	Advantages	Disadvantages	Future Work
	1	Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting (DCRNN), 2018	Yaguang Li, Rose Yu, Cyrus Shahabi, Yan Liu	Diffusion Convolution + DCGRU Seq2Seq + Scheduled Sampling	MAE, RMSE, MAPE; ~12–15% better than baselines	METR-LA (207 sensors), PEMS-BAY (325); 5-min speed	Spatial + temporal learning; directed graph; reduces multi-step error	Sequential computation; predefined graph; limited dynamic-graph modelling	Evolving graph structures; other spatio-temporal tasks
	2	STGCN (2018) – Spatio-Temporal Graph Convolutional Networks	Bing Yu, Haoteng Yin, Zhanxing Zhu	Graph Convolution + Gated Temporal Convolution; ST-conv blocks	MAE, RMSE, MAPE; PeMSD7(M): MAE 2.25/3.03/3.57	PeMSD7(M/L); traffic speed	Fully convolutional; faster training; captures spatial-temporal dependencies	Predefined graph; performance drops at longer horizons	Network/parameter optimization; broader spatio-temporal tasks
	3	Graph WaveNet (2019) – Graph WaveNet for Deep Spatial-Temporal Graph Modeling	Zonghan Wu, Shirui Pan, Guodong Long, Jing Jiang, Chengqi Zhang	Graph Convolution + Adaptive Adjacency + Dilated Causal Convolution	MAE, RMSE, MAPE; SOTA on METR-LA/PEMS-BAY	METR-LA, PEMS-BAY; 5-min speed	Learns hidden spatial dependencies; long-range temporal learning; parallel computation	Global adaptive graph; limited dynamic dependency modelling; scalability issue	Dynamic spatial dependencies; large-scale scalability
	4	ASTGCN (2019) – Attention Based Spatial-Temporal GCN	Shengnan Guo, Youfang Lin, Ning Feng, Chao Song, Huaiyu Wan	Spatial-Temporal Attention + Graph Convolution + Temporal Convolution; recent/daily/weekly patterns	RMSE, MAE; PeMSD4: 32.82/21.80; PeMSD8: 25.27/16.63	PeMSD4, PeMSD8; flow/speed/occupancy	Dynamic correlations; periodic patterns; attention; improved forecasting	Complex architecture; ignores weather/social factors	Add external factors; travel-time prediction
	5	GMAN (2020) – Graph Multi-Attention Network	Chuanpan Zheng, Xiaoliang Fan, Cheng Wang, Jianzhong Qi	Multi-Attention Encoder–Decoder + Gated Fusion + Transform Attention	MAE, RMSE, MAPE; up to 4% MAE improvement at 1 hr	Xiamen (95 sensors), PeMS (325); volume/speed	Strong long-term prediction; dynamic spatial-temporal learning; reduces error propagation	High computational complexity; depends on historical data/graph	Other spatio-temporal tasks; improved efficiency

Trend: Fixed graph → adaptive graph → attention-based spatial-temporal learning


	S.No	Research paper	Author	 Methods in Prediction	Performance Metrics	Dataset	Advantages	Disadvantages	Future Work
	6	AGCRN (2020) – Adaptive Graph Convolutional Recurrent Network for Traffic Forecasting	Lei Bai, Lina Yao, Can Li, Xianzhi Wang, Can Wang	Node Adaptive Parameter Learning (NAPL-GCN) + Data Adaptive Graph Generation (DAGG) + GRU; learns node-specific parameters and an adaptive graph without a predefined adjacency matrix	MAE, RMSE, MAPE. PeMSD4: 19.83 / 32.26 / 12.97%; PeMSD8: 15.95 / 25.22 / 10.09%	PeMSD4 (307 nodes), PeMSD8 (170 nodes); 5-min traffic-flow data	No predefined graph required; learns node-specific patterns; automatically learns spatial dependencies; strong multi-step forecasting	Additional node-adaptive parameters increase model complexity; embedding dimension affects the number of parameters and model performance; learned graph is less directly interpretable than a physical road graph	Investigate scalability to more time-series tasks and adapt NAPL/DAGG to other GCN-based models
	7	MTGNN (2020) – Connecting the Dots: Multivariate Time Series Forecasting with Graph Neural Networks	Zonghan Wu, Shirui Pan, Guodong Long, Jing Jiang, Xiaojun Chang, Chengqi Zhang	Graph Learning + Graph Convolution (mix-hop propagation) + Temporal Convolution (dilated inception); learns a latent graph jointly with forecasting	MAE, RMSE, MAPE. METR-LA at 15/30/60 min: MAE 2.69/3.05/3.49, RMSE 5.18/6.17/7.23, MAPE 6.86/8.19/9.87%	METR-LA (207 nodes), PEMS-BAY (325 nodes); 5-min traffic-speed data	Learns hidden graph structure automatically; no predefined topology required; captures spatial and temporal dependencies; applicable to general multivariate time series	Learned graph may not directly correspond to physical topology; graph-learning computation becomes more demanding as the number of variables/nodes increases	Improve scalability and computational efficiency of graph learning for larger multivariate time-series problems
	8	Dynamic-GRCNN (2020) – Spatial Temporal Incidence Dynamic Graph Neural Networks for Traffic Flow Forecasting	H. Peng et al.	Dynamic incidence graph + GCN + LSTM + periodic sampling + importance sampling	RMSE, MAP; reported to outperform traditional and deep-learning baselines on the evaluated datasets	Beijing Subway, Beijing Taxi, Beijing Bus passenger-flow datasets	Learns changing relationships between locations; captures short-, medium- and long-term temporal patterns; models dynamic spatial-temporal dependencies	Primarily designed for urban passenger-flow forecasting; dynamic graph construction and sampling mechanisms increase model complexity	Extend the dynamic graph framework to other traffic/passenger-flow forecasting applications and broader datasets
	9	STFGNN (2021) – Spatial-Temporal Fusion Graph Neural Networks for Traffic Flow Forecasting	Mengzhang Li, Zhanxing Zhu	Data-driven temporal graph generation using DTW/fast-DTW + spatial-temporal graph fusion + STFGN modules + gated dilated CNN	MAE, MAPE, RMSE; achieves strong/SOTA performance against reported baselines on PEMS03, PEMS04, PEMS07 and PEMS08. On PEMS04, reported best configuration: MAE 19.83, MAPE 13.02%, RMSE 31.88	PEMS03 (358), PEMS04 (307), PEMS07 (883), PEMS08 (170); 5-min traffic-flow data	Captures hidden temporal relationships; combines spatial and temporal graphs; models local and global spatial-temporal dependencies; gated dilated CNN captures long-range temporal patterns	Temporal-graph construction adds computational cost; performance depends on temporal-graph construction/sparsity; additional graph construction increases complexity	Improve efficiency and scalability of temporal-graph construction and investigate more effective spatial-temporal graph construction
	10	GLSTGCN (2022) – Graph Learning-based Spatial-Temporal Graph Convolutional Neural Networks for Traffic Forecasting	Na Hu, Dafang Zhang, Kun Xie, Wei Liang, Meng-Yen Hsieh	Dynamic graph-learning module + GCN + gated dilated causal convolution; learns a dynamic adjacency matrix from the current input	MAE, RMSE for 15/30/45-min forecasting; reports strong performance on the evaluated traffic datasets	PEMS-228, PEMS-142, NYC-50; 5-min traffic-speed data	Learns dynamic spatial relationships; captures long-range temporal dependencies; avoids relying solely on a fixed predefined graph	Dynamic graph learning adds computational/model complexity; learned relationships may be less interpretable than physical topology	Optimize the network structure and combine it with other deep-learning methods for improved dynamic spatial-dependency learning and prediction

Member-2: Rahul Kumar Reddy
Trend: Predefined topology → learned graph → dynamic spatial-temporal relationships


	S.No	Research paper	Author	 Methods in Prediction	Performance Metrics	Dataset	Advantages	Disadvantages	Future Work
	11	STSGCN (2020) – Spatial-Temporal Synchronous Graph Convolutional Networks: A New Framework for Spatial-Temporal Network Data Forecasting	Chao Song, Youfang Lin, Shengnan Guo, Huaiyu Wan	Spatial-temporal synchronous graph convolution + localized spatial-temporal graphs + gated linear unit (GLU)	MAE, RMSE, MAPE; e.g., PEMS03: MAE 17.48, RMSE 29.21, MAPE 16.78	PEMS03, PEMS04, PEMS07, PEMS08; traffic flow	Jointly captures localized spatial-temporal correlations; models heterogeneity across time periods; strong performance on four real-world datasets	Localized graph modeling; may not capture all global dependencies; sensitive to missing/noisy data	Extend spatial-temporal modeling to broader forecasting tasks and improve handling of more complex/global dependencies
	12	STFGNN (2021) – Spatial-Temporal Fusion Graph Neural Networks for Traffic Flow Forecasting	Mengzhang Li, Zhanxing Zhu	Data-driven temporal graph generation + spatial-temporal fusion graph + gated dilated convolution	MAE, MAPE, RMSE; PEMS04: MAE 19.83, MAPE 13.02%, RMSE 31.88	PEMS03, PEMS04, PEMS07, PEMS08; traffic flow	Learns hidden temporal/spatial dependencies; captures local and global correlations; handles long sequences	Temporal-graph sparsity is an important hyperparameter; DTW-based graph construction adds computation; robustness to missing/noisy data can be challenging	Improve robustness and efficiency of temporal-graph construction and long-range forecasting
	13	STGODE (2021) – Spatial-Temporal Graph ODE Networks for Traffic Flow Forecasting	Zheng Fang, Qingqing Long, Guojie Song, Kunqing Xie	Tensor-based Neural ODE + geographical and semantic adjacency graphs + dilated temporal convolution	MAE, RMSE, MAPE; PEMS03: MAE 16.50, RMSE 27.84, MAPE 16.69	PEMS03, PEMS04, PEMS07, PEMS08; traffic flow	Captures long-range spatial-temporal dependencies; reduces over-smoothing through continuous ODE propagation; uses semantic as well as geographic relations	Neural ODE solving is computationally more complex; relies on additional semantic graph information; model is more difficult to implement than basic GCN models	Further develop continuous-time graph forecasting and extend the ODE framework to broader spatial-temporal tasks
	14	Dynamic Multi-scale Spatial-Temporal Graph Convolutional Network for Traffic Flow Prediction (2024)	Na Hu, Dafang Zhang, Kun Xie, Wei Liang, Kuan-Ching Li, Albert Y. Zomaya	Adaptive multi-graph convolution + spatial attention + dynamic multi-branch temporal network using time and frequency domains	MAE, RMSE; MAE improvement over best baselines: 5.27%, 2.44%, 3.27%, 7.34% across four datasets	PEMS03, PEMS04, PEMS07, PEMS08; traffic flow	Models dynamic spatial dependencies; captures local/global and multi-scale temporal features; uses both time- and frequency-domain information	More complex architecture; multiple graph/temporal branches increase computational and implementation complexity	Further improve dynamic multi-scale spatial-temporal modeling and investigate broader traffic forecasting settings
	15	Spatial-Temporal Correlation Graph Convolutional Networks for Traffic Forecasting (STCGCN, 2023)	Ru Huang, Zijian Chen, Guangtao Zhai, Jianhua He, Xiaoli Chu	Multi-head attention-based fused spatial-temporal correlation graph + spatial-temporal graph convolution + gated temporal convolution	MAE, RMSE, MAPE; evaluated across five public traffic datasets and outperformed the reported baselines	Five public real-world traffic datasets; traffic forecasting	Fuses spatial and temporal correlations in one graph; captures local and global dependencies; robust performance across five datasets	Graph construction adds complexity; model was designed around the studied traffic-network setting and general dynamic graphs were not fully explored	Apply the model to general dynamic graphs and use graph-theory techniques to better understand traffic-network mechanisms

Member-3: Benarjy Chowdary
Trend: Local ST modelling → multi-graph learning → continuous-time → multi-scale and correlation-aware architectures



9

	S.No	Research paper	Author	 Methods in Prediction	Performance Metrics	Dataset	Advantages	Disadvantages	Future Work
	16	HieraMix: A Hierarchical MLP-Mixer for Large-Scale Traffic Forecasting (2025/2026)	Yongyao Wang, Xie Yu, Jingyuan Wang, Jiahao Ji, Chao Li	Hierarchical Spatio-Temporal MLP-Mixer + Temporal Aggregation Mixer + Spatial Cascade Mixer + Adaptive Region Mixer + hierarchical feature propagation	MAE, RMSE, MAPE; average improvement of 5.32%, 3.64%, and 3.55% respectively over the best baselines	LargeST: SD (716 nodes), GBA (2,352), GLA (3,834), CA (8,600); 15-min traffic data	Linear scalability; handles very large traffic networks; captures multi-scale spatial-temporal patterns; lower computational cost than many GNN/Transformer models	Linear scalability; handles very large traffic networks; captures multi-scale spatial-temporal patterns; lower computational cost than many GNN/Transformer models	Extend HieraMix to multivariate time-series prediction and anomaly detection
	17	Global Spatio-Temporal Fusion-based Traffic Prediction Algorithm with Anomaly Aware (2024)	Chaoqun Liu, Xuanpeng Li, Chen Gong, Guangyu Li	Anomaly Detection Network + Anomalous Factors Impacting Module (AFIM) + Multi-scale Spatio-Temporal Feature Fusion + Transformer	MAE, RMSE, MAPE; achieves state-of-the-art performance on PEMS04 and PEMS08	PEMS04 and PEMS08; real-world public transportation traffic sensor datasets	Models unexpected external/anomalous factors; captures long- and short-term dependencies; global spatio-temporal fusion improves traffic prediction	Anomaly detection and multi-scale Transformer modules increase complexity; performance depends on the quality of anomaly information	Integrate more external factors such as weather, holidays, accidents and traffic events for more robust forecasting
	18	Foresight Plus: Serverless Spatio-Temporal Traffic Forecasting (2024)	Joe Oakley, Chris Conlan, Gunduz Vehbi Demirci, Alexandros Sfyridis, Hakan Ferhatosmanoglu	DCRNN-based Spatio-Temporal Forecasting + Flow-based GNN Adjacency + Dynamic Urban Events + Streaming Data Pipeline + Serverless Inference	MAE, MAPE, Error Coefficient of Variation (ECV); evaluates 15, 30, 45 and 60-min forecasts and extended forecasting up to 48 hours	West Midlands, UK; real-world ANPR traffic data at 15-min intervals with roadworks, vehicle-flow and urban-event information	Supports real-time streaming; serverless and cost-efficient deployment; handles sporadic workloads; supports multi-horizon forecasting and dynamic urban events	Deployment depends on cloud/serverless infrastructure; real-world data availability is restricted; infrastructure is more complex than offline forecasting	Integrate additional exogenous data sources and further improve real-time scalability, forecasting range and cost efficiency
	19	TFGCRN: Temporal-Frequency Graph Convolutional Recurrent Network for Incomplete Traffic Forecasting (2025)	Jiazhan Hu, Tao Feng	Spatial-Temporal Embedding + Temporal-Frequency Graph Convolutional Network (TFGCN) + GRU + Global and Local Spatial Relationship Modeling	MAE, RMSE, MAPE; reduces forecasting error by approximately 2–6% compared with the state-of-the-art baseline under incomplete data	Four real-world traffic datasets including METR-LA and PEMS04; experiments conducted under different missing-data rates	Robust to missing sensor values; avoids separate imputation stage; combines global frequency and local temporal information; adapts to different missing rates	Higher computational complexity; mainly focuses on missing data and does not incorporate weather or other external factors	Integrate weather and holiday information, optimize computational efficiency, and deploy the model on real-world big-data platforms
	20	An Adaptive Spatiotemporal Dynamic Graph Convolutional Network for Traffic Prediction (2025)	Zhiguo Xiao, Qi Shen, Changgen Li, Dongni Li, Qian Liu	Node Embedding + Self-Attention Dynamic Graph Generation + Adaptive Graph Convolution + GRU + Encoder-Decoder + Residual Correction	MAE, RMSE, MAPE; achieves competitive state-of-the-art performance across four public traffic datasets	PEMS03, PEMS04, PEMS07 and PEMS08; real-world traffic-flow datasets with 170–883 sensors	Generates time-evolving graphs; captures changing spatial relationships; jointly models spatial and temporal dependencies; improves prediction accuracy	Dynamic graph generation increases computational complexity; learned relationships are less interpretable than physical road topology; continual learning is not explicitly implemented	Develop true continual/online learning so the model can continuously adapt to long-term changes in traffic patterns and network conditions

Member-4: Chanakya
Trend: Accurate forecasting → robustness → anomaly awareness → large-scale and real-world deployment


Software and Hardware Requirements
	SOFTWARE	HARDWARE
	Operating System: Windows 10/11 (64-bit) / Ubuntu 20.04/22.04 LTS	Processor (CPU): Intel Core i5 / i7 (8th Gen+) or AMD Ryzen 5 / 7 (Min. 4 Cores, 8 Threads)
	Programming Language: Python 3.10+	Graphics Card (GPU): NVIDIA Dedicated GPU
	Deep Learning Framework: PyTorch 2.x (torch, torch.nn)	System Memory (RAM): 8 GB DDR4 minimum
	Computation & Math Libraries: NumPy, SciPy (Sparse Graph Laplacian & Distance Matrix)	Storage: 20 GB available SSD space 
	Data Preprocessing & Metrics: Pandas, Scikit-learn (Z-Score Normalization)	System Architecture: 64-bit x86 architecture
	Development Environment (IDE): VS Code / PyCharm / Google Colab	
	Visualization Tools: Matplotlib, Seaborn (Loss Curves, MAE/RMSE Charts)	



PROPOSED SOLUTION











Evaluation Goal: Determine the trade-off between prediction accuracy, robustness and computational efficiency.








Dataset Details
Dataset Overview
Source: California Performance Measurement System (PeMS)
Region: San Bernardino, California
Sensors: 170
Sampling Interval: 5 minutes
Time Steps: 17,856
Duration: ~2 months
Features: Flow, Speed, Occupancy

 ●────●
     /│    │\
    ●─●────●─●
      \│   /
       ●─●
Nodes: Traffic sensors
Edges: Spatial relationships between sensors
Graph: G=(V,E)
Model Input → Output
Historical traffic observations + graph structure→ GNN → Future traffic flow

Why PEMS08?
Public benchmark • graph-structured traffic data • flow forecasting • manageable scale for experimentation



Methodology



EXPLANATION
Data Preprocessing: PeMS08 traffic data is normalized and divided chronologically into 70% training, 15% validation, and 15% testing.
Sequence Generation: The previous 12 time steps (60 minutes) are used to predict traffic flow for the next 5-minute interval across all 170 sensors.
Graph Construction: Traffic sensors are represented as nodes, with road-network relationships represented as edges.
Model Development: LSTM captures temporal patterns, STGCN V2 uses a physical graph, AGCRN learns adaptive spatial relationships, and Robust AGCRN incorporates stochastic sensor masking during training.
Dual-Track Evaluation: Models are evaluated under clean conditions and simulated sensor-masking levels of 10%, 20%, and 30%, using MAE, RMSE, and MAPE.
Performance Analysis: AGCRN achieves the best clean-data MAE of 14.21, while Robust AGCRN reduces MAE from 46.54 to 29.83 under 30% sensor masking.




MAE RESULTS


Under normal highway conditions (left), spatial graph networks outperform temporal LSTM, with AGCRN achieving the lowest baseline error of 14.21 MAE. However, under simulated 30% sensor failure (right), standard GNNs suffer catastrophic failure exceeding 46 MAE, whereas Robust AGCRN remains steady at 29.83 MAE—achieving a 36% error reduction under severe sensor outages.



RMSE Results


Clean benchmark testing (left) confirms AGCRN yields the lowest outlier variance with an RMSE of 21.66, reflecting consistent error distribution across all 170 detectors. Under 30% sensor outage stress (right), standard models experience extreme prediction spikes exceeding 81 RMSE, while Robust AGCRN caps deviation at 45.01 RMSE, demonstrating superior resilience against large localized forecasting shocks.



MAPE RESULTS


In uncorrupted traffic operations (left), AGCRN delivers the lowest relative flow distortion at 8.09% MAPE, tightly tracking actual vehicle volumes. Under 30% sensor dropouts (right), standard models degrade severely past 45% MAPE, while Robust AGCRN restricts relative error to 24.88%, preserving reliable proportional traffic estimates during network-wide hardware failures.



EFFICIENCY RESULTS


While non-graph LSTM trains fastest due to ignoring road topology, AGCRN and Robust AGCRN converge in just 5.5 to 7.6 minutes—over 2×2\times2× faster than STGCN (15.3 min). Both models maintain near-instantaneous test inference (~2.0 seconds across the entire multi-day evaluation dataset), proving that Robust AGCRN delivers industry-grade fault tolerance without incurring deployment latency bottlenecks.


CONCLUSION
GNN Performance: Graph-based models outperform LSTM in clean traffic-flow prediction.
Best Clean Accuracy: AGCRN achieves the lowest MAE of 14.21.
Robustness Improvement: Robust AGCRN reduces MAE by approximately 36% under 30% sensor masking.
Accuracy–Robustness Trade-off: Robust AGCRN sacrifices some clean-data accuracy for improved fault tolerance.
Future Scope: Explore adaptive masking strategies and evaluate performance under real-world sensor failures.



REFERENCES
[1] Y. Li, R. Yu, C. Shahabi, and Y. Liu, “Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting,” International Conference on Learning Representations (ICLR), 2018.

[2] B. Yu, H. Yin, and Z. Zhu, “Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting,” Proceedings of IJCAI, pp. 3634–3640, 2018.

[3] Z. Wu, S. Pan, G. Long, J. Jiang, and C. Zhang, “Graph WaveNet for Deep Spatial-Temporal Graph Modeling,” Proceedings of IJCAI, pp. 1907–1913, 2019.

[4] L. Bai, L. Yao, C. Li, X. Wang, and C. Wang, “Adaptive Graph Convolutional Recurrent Network for Traffic Forecasting,” Advances in Neural Information Processing Systems (NeurIPS), vol. 33, pp. 17804–17815, 2020.

[5] C. Zheng, X. Fan, C. Wang, and J. Qi, “GMAN: A Graph Multi-Attention Network for Traffic Prediction,” Proceedings of AAAI, vol. 34, no. 1, pp. 1234–1241, 2020.

[6] J. Hu and T. Feng, “TFGCRN: Temporal–Frequency Graph Convolutional Recurrent Network for Incomplete Traffic Forecasting,” Mathematics, vol. 13, no. 24, Art. no. 4003, 2025.



REFERENCES
[7] S. Guo, Y. Lin, N. Feng, C. Song, and H. Wan, “Attention Based Spatial-Temporal Graph Convolutional Networks for Traffic Flow Forecasting,” Proceedings of AAAI, vol. 33, no. 1, pp. 922–929, 2019.

[8] C. Chen, K. Petty, A. Skabardonis, P. Varaiya, and Z. Jia, “Freeway Performance Measurement System: Mining Loop Detector Data,” Transportation Research Record, vol. 1748, pp. 96–102, 2001.

[9] S. Hochreiter and J. Schmidhuber, “Long Short-Term Memory,” Neural Computation, vol. 9, no. 8, pp. 1735–1780, 1997.

[10] T. N. Kipf and M. Welling, “Semi-Supervised Classification with Graph Convolutional Networks,” International Conference on Learning Representations (ICLR), 2017.

[11] K. Cho et al., “Learning Phrase Representations Using RNN Encoder–Decoder for Statistical Machine Translation,” Proceedings of EMNLP, pp. 1724–1734, 2014.

[12] D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization,” International Conference on Learning Representations (ICLR), 2015.



