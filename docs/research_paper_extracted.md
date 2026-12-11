# Research Paper — Extracted Text

Original uploaded file: `24bca7906_24bca8053_24bce8227_24bca7839_RESEARCHPAPER.pdf`.

> This Markdown file preserves the text extracted from the supplied PDF for repository search and review. It is not a replacement for the original formatted PDF. The GitHub file-writing integration available here accepts UTF-8 text, not binary PDF uploads.

<PARSED TEXT FOR PAGE: 1 / 7>
    Traffic Flow Prediction Using Spatio-Temporal Graph
       Neural Networks: An Empirical Study on Clean
        Performance and Sensor Masking Robustness
        Digvijay Dodde              Molaka Rahul Kumar Reddy                 Korla Benarjy Chowdary               Metta Chanakya
 School of Computer Science and    School of Computer Science and          School of Computer Science and   School of Computer Science and
           Engineering                       Engineering                             Engineering                      Engineering
       VIT-AP University                 VIT-AP University                       VIT-AP University                VIT-AP University
     Andhra Pradesh, India             Andhra Pradesh, India                   Andhra Pradesh, India            Andhra Pradesh, India


Abstract— Traffic flow prediction models are typically evaluated           models compared include two non-learned baselines and four
with complete sensor data. The problem with this type of                   neural models.
evaluation is that sensor failures often occur in the field, leading
to incomplete data for prediction. In this paper, we evaluate the             The models chosen for this comparison are small and are re-
performance of various traffic flow prediction models with                 implemented for this study, not reproductions of the original
incomplete sensor data. The models are tested on the PEMS08                models proposed in the cited papers. In addition to assessing
dataset for 5-minute predictions with 12 time steps in the input           the performance of each model under the masked conditions,
window. We evaluate how the performance of these models                    the study also reports on the number of parameters of each
degrades with increasing fractions of sensors masked during                model, the time required to complete the training (or inference)
testing. The models included in this comparison are Sensor-mean,           process, the basis for these measurements and any weaknesses
Persistence, Multivariate LSTM, STGCN V2, and AGCRN. In
                                                                           of that measurement method. The limitations of the stress test
addition, we also include Robust AGCRN, which is trained with
10% random masking of sensors during training. The inclusion of            (both documented and undocumented) are described within the
this model allows us to compare the performance of regular                 paper. Furthermore, the models presented are not of a new
prediction models with one that is specifically designed to handle         architecture, and the models were not evaluated for their
missing sensor data. The reported results for Robust AGCRN are             performance on multi-step horizons. Finally, the study does not
based on 10% random sensor masking. They were also the result              claim to have found results that are statistically significant.
of a single training run with a one-step horizon. Thus, the reported       These limitations ensure that the findings of this paper are
results, including timings, have their stated limits.                      specific to the PEMS08 pipeline and the six models and
Index Terms—traffic flow forecasting, spatio-temporal graph                conditions tested.
neural networks, adaptive graph, sensor failure, masking
                                                                           Traffic flow prediction is dependent on the amount of sensor
robustness, PEMS08
                                                                           information that is available to the model. In this study, six
                      I. INTRODUCTION                                      different traffic flow prediction models are tested on the
                                                                           PEMS08 dataset under conditions with clean input and
   Reliable traffic flow forecasts assist with signal control,
                                                                           conditions where sensor information is limited. The sensors in
route guidance, and traffic management. However, traffic flow
                                                                           the PEMS08 dataset are masked to determine the effect of
is difficult to forecast when sensor readings are missing. This
                                                                           missing sensor information on the performance of the
is due to the fact that traffic flow on a segment of the road is
                                                                           prediction models. All six of the models are evaluated under the
related to the traffic flow on that road segment in the recent
                                                                           same process, and the models are tested in terms of parameters
past, and the traffic flow on nearby road segments. Graph
                                                                           and the time required to perform the prediction tasks.
neural networks are commonly used to represent the traffic
flow on road segments.                                                     Limitations in terms of the reproducibility of the study and the
                                                                           measurements of the time required for each model are
   Temporal models are also used in these forecasts to account
                                                                           acknowledged. No new architecture is introduced into the
for the impact that traffic flow in the recent past has on current
                                                                           traffic flow prediction field in this study. Instead, the
traffic flow. Most studies and benchmarks use complete data to
                                                                           performance of the six models is analyzed under the conditions
test these models. However, there are few studies that evaluate
                                                                           tested in the study.
the performance of these models with missing data. These
models are tested using the same masking protocol.
   It can be challenging to select the best traffic forecasting
models without a method for comparing them. This study offers
an empirical comparison to assist those interested in
implementing and evaluating these models. The study
investigates how these models perform when the inputs used to
train the models are incomplete.
   The study implements a PEMS08 pipeline in PyTorch. The
six predictors are tested under clean input conditions and
conditions with 10%, 20%, and 30% masking of the 170
sensors at the inference stage. This provides all models with the
same data pipeline and the same evaluation protocol. The


                                                                       1
<PARSED TEXT FOR PAGE: 2 / 7>
                       II. RELATED WORK                                           frequency graph convolution within a GRU to handle missing
TABLE I. Related methods (datasets and metrics as reported in each original       input data.
                                paper)                                               It tested masks of 25%, 50%, and 75%, in which the missing
Method                         Datasets                    Metrics                inputs were set to zero on the METR-LA, PEMS-BAY,
DCRNN [1]                 METR-LA, PEMS-BAY               MAE, RMSE,              PEMS04, and PEMS08 datasets. The tests were run five times,
                                                            MAPE                  and the results were averaged. The study is on a smaller scale
STGCN [2]                  BJER4, PeMSD7(M),              MAE, MAPE,
                                                                                  than the other studies, as it only tests 3 masking ratios and one
                              PeMSD7(L)                     RMSE
Graph WaveNet [3]         METR-LA, PEMS-BAY               MAE, RMSE,
                                                                                  dataset. The study does not propose any improvements over
                                                            MAPE                  these works.
ASTGCN [7]                  PeMSD4, PeMSD8                MAE, RMSE
GMAN [5]                 Xiamen, PeMS (Bay Area)          MAE, RMSE,                   III. DATASET AND PROBLEM FORMULATION
                                                            MAPE                    PEMS08 contains traffic flow measurements from 170 loop
AGCRN [4]                    PeMSD4, PeMSD8               MAE, RMSE,              detectors located in San Bernardino, California. The data
                                                            MAPE
                                                                                  covers the period from July 1 to August 31, 2016, with
TFGCRN [6]                METR-LA, PEMS-BAY,              MAE, MAPE
                            PEMS04, PEMS08                  (main)                measurements taken at 5-minute intervals. The data for the
                                                                                  dataset comes from the Caltrans Performance Measurement
                                                                                  System.
A. Predefined-graph models
                                                                                     The technical data for the dataset is available within
   Traffic forecasting models have changed in their description                   PEMS08.npz. The array for the data has a shape of 17,856 by
of movement on the roads and in the patterns of time. The                         170 by 3. This indicates that there are 17,856 time steps, 170
DCRNN model treats the movement of traffic as a diffusion                         detectors, and 3 channels within the data file. The scripts that
process on the graph of the sensors. The edges on this graph are                  use the dataset use channel 0 of this array, which contains the
determined by a thresholded Gaussian kernel based on the                          traffic flow for the dataset. The number of detectors, their
distance between sensors on the road network. DCRNN also                          locations, the period of time during which the data was
uses GRU sequence-to-sequence networks with diffusion                             collected, and the intervals at which the data was collected are
convolution and scheduled sampling.                                               indicated in the publications from which the dataset was
   STGCN uses gated 1D convolutions and graph convolutions                        sourced. These details indicate the scope of the dataset and how
instead of recurrence to describe movement on the roads. In its                   the data within it are organized.
own configurations, STGCN is 14 times faster than a recurrent                        Predictive modeling requires a clear way to organize the flow
graph model on the PeMSD7(M) dataset. ASTGCN adds                                 data collected from the sensors. Each input window consists of
spatial and temporal attention to the STGCN model and treats                      T_in = 12 steps, which corresponds to 60 minutes of flow data
the recent, daily, and weekly inputs to the model independently                   from each of the N = 170 sensors. The goal is to predict the
of each other. ASTGCN is evaluated on the PeMSD4 and                              flow of each sensor in the next step, T_out = 1, which
PeMSD8 datasets.                                                                  corresponds to 5 minutes into the future. Each input window
B. Learned graphs and attention                                                   uses a stride of 1, resulting in 17,844 input windows for the
   Graph-based forecasting models handle graph structure and                      dataset.
attention mechanisms in various ways. For instance, the                              The input windows are divided according to time into 70%
GMAN model uses a spatial, temporal, and transform attention                      of the windows used for training (12,490), 15% used for
mechanism within its encoder-decoder structure. To reduce the                     validation (2,676), and the remaining 15% used for testing
cost of this attention mechanism, it uses a grouped spatial                       (2,678). The values for the flow data are standardized using a
attention mechanism. Another model is the Graph WaveNet                           mean value of 230.26 and a standard deviation of 145.88. Both
model.                                                                            of these values were calculated using only the data from the
  It does not require the use of a prior graph. It uses a self-                   input windows used for training. Using standardized data
adaptive adjacency matrix that is generated from the softmax                      allows the models to learn from the data in a consistent manner,
of the product of the two matrices containing the node                            and errors are reported using the original, un-standardized
embeddings: softmax(ReLU(E1·E2T)). Finally, the AGCRN                             values.
model uses a node-adaptive parameter learning approach. The
data-adaptive graph is generated from the learned node
embeddings within its GRU.
  The adjacency matrix is based solely on the learned
parameters of the model; hence, the graph does not need to be
updated after the training process of the model.
C. Robustness to missing input
   Missing input data tests whether the model can work when                           Fig. 1. General workflow of the proposed framework for traffic flow
                                                                                                   prediction and sensor-masking evaluation.
some information is missing. The problem is investigated with
simplified models and compared with the results of GMAN and                                         IV. MODEL DESCRIPTIONS
TFGCRN. GMAN tests random missing inputs from 10% to
                                                                                  Baselines. Sensor flow prediction uses baseline methods to
90% dropout, finding that the model is more fault-tolerant than
                                                                                  provide simple reference points. The Persistence method uses
the models tested for comparison. TFGCRN uses a temporal-
                                                                                  the last observed value for each sensor as the prediction for the


                                                                              2
<PARSED TEXT FOR PAGE: 3 / 7>
next. The Historical Average baseline uses each sensor's mean             LSTM uses a batch size of 64, while the other models use a
traffic-flow value from the training data to create a predictive          batch size of 32.
model for that sensor. In the result files, this method is referred          There is no learning-rate schedule, early stopping, weight
to as "Historical Average" (HA).                                          decay, or hyperparameter search implemented in any of the
The method omits the time of day from its calculations. The               models. While the validation loss is monitored during the
omission of the time of day from the calculations is the reason           training process, it is the weights from the final epoch that are
behind its name: sensor-mean baseline.                                    evaluated for each model. Additionally, no random seed is set
LSTM. Sensor prediction in the proposed model utilizes a two-             for any of the models, and each is trained only once.
layer LSTM with 64 hidden units that takes in a 170-                      B. Metrics
dimensional input of all sensors over 12 steps. The last hidden              To examine the six predictors, the Mean Absolute Error
state of the LSTM is then passed through a linear layer to                (MAE), Root Mean Square Error (RMSE), and Mean Absolute
produce 170 predictions. The model uses dense layers to mix               Percentage Error (MAPE) are used. However, the target-value
the sensors, does not have any graph structure, and includes              threshold for the neural models and the two non-learned
104,746 parameters.                                                       baselines are different when calculating MAPE. Thus, the
STGCN V2. For traffic flow analysis, it is essential to build a           MAPE values for these models cannot be directly compared.
network that can account for both time and the connections                However, MAPE uses only targets ≥ 10 for the four neural
between the roads in the network. This network was inspired               models. MAE and RMSE are calculated for all test windows
by the design proposed in [2] but was not reproduced. The flow            and sensors for both models using all targets available for each
enters the network through a 1x1 convolution layer that                   model. MAPE is calculated differently for the four neural
increases the number of channels to 32. The two blocks in the             models.
network have the same design, consisting of a gated temporal                The four neural models use targets greater than or equal to
convolution with a kernel size of 3, followed by a first-order            10. The two non-learned baselines use all targets greater than
graph convolution, a second gated temporal convolution, a                 zero. The two non-learned baselines are scored using a separate
residual connection, and a batch normalization layer.                     script. Therefore, their MAPE values are not comparable to
The graph convolution layer performs the operation Z = ÂXW.               those of the neural models.
The weight matrix Â is computed from the distances between                  The difference in targets used to calculate MAPE for the
the roads represented in the dataset. Each edge in the network            neural models and the two non-learned baselines is indicated
has a weight of 1/distance. The rows of this matrix are                   by the dagger symbol (†) in Table II.
normalized, a unit self-loop is added to the matrix, and the rows
are normalized again. This approach is different from the                 C. Sensor-masking protocol
thresholded Gaussian kernel used in the design in [2]. The                   During training, some of the sensor inputs for each mini-
temporal convolution layers employ symmetric zero padding to              batch are replaced with a value of 0. Specifically, 17 out of the
prevent them from being causal with respect to the input data.            170 sensors are selected at a masking rate of 10%. The input
The final network has 29,281 parameters.                                  values for these selected sensors are set to 0 at all 12 input steps
                                                                          for the training data. This value of 0 corresponds to the training
AGCRN-style model. The original idea for AGCRN has been
                                                                          mean flow, so the masked sensors exhibit an average flow
reduced in this model to a simpler recurrent model. This model
                                                                          instead of zero vehicles.
features a single recurrent layer with a hidden size of 32. The
GRU gates use graph convolution to compute the gate values.                  For each mini-batch, the same 17 sensors are masked. For
Both the gate convolution and the candidate convolution                   the next mini-batch, a new group of 17 sensors is selected for
feature an embedding matrix of 170x10.                                    masking. The target data is not masked, and the validation data
                                                                          contains no masked inputs.
The weights are shared between all of the nodes in the model.
There is no node-adaptive parameter learning in this model.                  Before evaluation, each of the models had 10%, 20%, and
This model features 6,697 parameters in total. The original               30% masking prepared for them. The test inputs that were
AGCRN model featured 748,810 parameters.                                  masked were saved in arrays with the same dimensions as the
                                                                          clean test inputs. These test inputs are loaded from the arrays
Overall, this model is a reduced version of the original AGCRN
                                                                          saved to the files. The files for the project do not include the
idea. Therefore, the results obtained from this model should not
                                                                          script used to generate these test input arrays.
be considered to be the results for the original AGCRN model.
                                                                             Therefore, information regarding the sensor selection rule,
Robust AGCRN. In Section V-C, we see that the two models
                                                                          the random seed, and the fill value is not documented. It is not
share identical architecture, but Sensor masking is used during
                                                                          possible to make any claims about these variables, nor to
the training process for one.
                                                                          assume that the same masking pattern and fill value were used
                 V. EXPERIMENTAL SETUP                                    for training as were used for testing the models (Section VII).
                                                                          Thus, while the precomputed arrays for the test inputs are
A. Training
                                                                          available for use in evaluating the models, information about
   All the neural models in this study were trained with the same         their generation is not documented.
parameters. The training parameters were the same for all the
models in the study. The Adam optimizer is employed with a                   To evaluate the models, the performance of each model is
                                                                          compared when the inputs are masked at different ratios.
learning rate of 1e-3, and the MSE loss function is applied to
                                                                          Masking the inputs affects the inputs for each model, while the
the standardised flow. Each model is trained for 10 epochs. The
                                                                          target values are the true flow values. For each ratio, each


                                                                      3
<PARSED TEXT FOR PAGE: 4 / 7>
model is evaluated to determine the next-step flow values for           evaluation targets for the Mean Absolute Error (MAE) and
all 170 sensors. The predicted flow values for all 170 sensors          Root Mean Square Error (RMSE) calculations. However, for
are compared against the true flow values for all 170 sensors to        Mean Absolute Percentage Error (MAPE), the variable (𝑁𝑚 )
calculate the performance score for each model, even if the             represents the total number of valid evaluation targets, and (𝑆𝑚 )
input to that model was masked.                                         represents the set of indices of valid evaluation targets. In all of
   The 0% ratio is used to determine the result of each model           these calculations, (𝑦𝑖 ) is the actual traffic flow value for a
with clean inputs. To show the change in performance of each            target, and (𝑦̂)
                                                                                       𝑖 is the predicted traffic flow value for that same
model at each ratio, the relative increase formula is used, which       target.
is calculated as 100(m_p / m_0 - 1). The persistence and sensor            The cutoff value used for MAPE calculations is determined
mean models were not evaluated with masking.                            by the type of traffic flow prediction model being evaluated.
D. Timing basis                                                         For the neural network models, the actual traffic flow value
                                                                        must be greater than or equal to 10 for a target to be included
   Training and inference times were measured for each model
                                                                        in the MAPE calculations. For the two baseline traffic flow
in separate runs. For training, each model was trained for 10
                                                                        prediction models, the actual traffic flow value must be greater
epochs with validation in each epoch. The time for one epoch
                                                                        than zero for a target to be included in the MAPE calculations.
was determined by dividing the total time by 10. Inference time
                                                                        Due to these differing criteria for determining valid evaluation
was measured as the time required for the model to make one
                                                                        targets for the models, the calculated MAPE values are not
pass over the test set.
                                                                        directly comparable between the models.
   However, the time for each model was not measured in the
                                                                           The predictive accuracy of the AGCRN-style model is
same way. For LSTM, STGCN V2, and AGCRN-style models,
                                                                        stronger than that of the LSTM model. The MAE of the
the time required to copy the predictions to the host memory
                                                                        AGCRN-style model is 14.21, while the MAE of the LSTM
was included. The time for the Robust AGCRN model was
                                                                        model is 19.38. These comparisons are based on one run for
measured in a separate script, with one untimed warm-up batch
                                                                        each model.
and only forward passes. GPU synchronization was not
performed, and the hardware used for these tests was not                TABLE II. Clean test error, PEMS08, 5-min-ahead (flow units; single run). †
                                                                                       MAPE over all targets > 0, not comparable.
recorded.
                                                                        Model                         MAE             RMSE          MAPE (%)
   There is a timer within the training script, but no log was
                                                                        Persistence                   16.02           24.76          10.07†
available to confirm that the value was obtained from the timer.
                                                                        Sensor mean (HA)              90.17           113.15         85.40†
As a result, the value is marked with the † symbol and has an
                                                                        LSTM                          19.38           29.24           11.37
Unverified status. The timing results should, therefore, be             STGCN V2                      14.99           22.61           8.56
viewed as an indication of the relative cost rather than a              AGCRN-style                   14.21           21.66           8.09
confirmed measurement.                                                  Robust AGCRN                  18.57           26.67           11.50
             VI. RESULTS AND DISCUSSION
A. Clean accuracy
   To evaluate the short-term prediction performance, we can
utilize metrics like MAE and RMSE. When using clean inputs,
the STGCN V2 and the AGCRN-style model achieve smaller
MAE and RMSE than the baseline approach.
   To assess prediction performance, three standard metrics are
used: Mean Absolute Error (MAE), Root Mean Square Error
(RMSE), and Mean Absolute Percentage Error (MAPE). Each
of these metrics provides a way of assessing the performance
of predictions.
MAE:
                                                                         Fig. 2. Clean MAE and RMSE (flow units) from Table II; the sensor-mean
                                𝑁
                         1                                                        baseline (MAE 90.17, RMSE 113.15) is omitted for scale.
                    𝑀𝐴𝐸 = ∑|𝑦𝑖 − 𝑦̂|
                                   𝑖
                         𝑁
                                𝑖=1                                     B. Sensor-masking robustness
RMSE:                                                                      The models are evaluated under the condition that the
                                 𝑁
                                                                        sensors are hidden during testing. Table III and Fig. 3 show the
                          1                                             results of the 10–30% sensor masking. Table IV presents the
                  𝑅𝑀𝑆𝐸 = √ ∑(𝑦𝑖 − 𝑦̂)
                                    𝑖
                                      2
                                                                        increase in the error of each model relative to its error in the
                          𝑁
                                 𝑖=1                                    case where the sensors are clean.
MAPE:
                              100      |      ̂
                                           𝑦 −𝑦
                    𝑀𝐴𝑃𝐸 = 𝑁 ∑𝑖∈𝑆𝑚 𝑖𝑦 𝑖 |
                                𝑚            𝑖

   To compute the evaluation metrics for traffic flow
prediction errors, clear definitions of the variables used are
required. The variable (N) represents the total number of

                                                                    4
<PARSED TEXT FOR PAGE: 5 / 7>
 TABLE III. Error under test-time sensor masking (flow units; MAPE in %;        in the MAE and RMSE of each of the models when 10% of the
   single run). Only Robust AGCRN was trained with masking (10%).
                                                                                sensor data is masked, 20% of the sensor data is masked, and
Model / metric                   0%         10%         20%        30%          30% of the sensor data is masked, in comparison to the
LSTM MAE                        19.38       23.75       26.08      32.17        performance of the models on the clean data input.
LSTM RMSE                       29.24       36.13       37.12      45.79
                                                                                Masked training helps, at a cost. The document presents the
LSTM MAPE %                     11.37       14.29       15.60      18.97
                                                                                performance of Robust AGCRN under different masking levels
STGCN V2 MAE                    14.99       24.93       34.87      47.25
                                                                                of sensors. To measure the robustness of the AGCRN model,
STGCN V2 RMSE                   22.61       49.14       64.85      82.72
                                                                                the performance in terms of the Mean Absolute Error (MAE)
STGCN V2 MAPE %                  8.56       17.41       27.52      45.85
                                                                                under sensor masking is measured. The MAE of the model
AGCRN-style MAE                 14.21       24.22       34.20      46.54
                                                                                increases by 15.9% when 10% of the sensors are masked,
AGCRN-style RMSE                21.66       48.39       63.96      81.34
AGCRN-style MAPE %               8.09       16.88       27.13      45.54
                                                                                33.3% when 20% are masked, and 60.6% when 30% are
Robust AGCRN MAE                18.57       21.52       24.74      29.83
                                                                                masked. When comparing the results for Robust AGCRN and
Robust AGCRN RMSE               26.67       32.03       36.59      45.01
                                                                                LSTM, both models use MAE, RMSE, and MAPE as metrics
Robust AGCRN MAPE %             11.50       14.81       17.53      24.88        under three different masking ratios. Robust AGCRN has the
                                                                                lowest MAE and RMSE among all of the neural models that
                                                                                were tested under each masking ratio. LSTM, on the other
                                                                                hand, exhibits a lower MAPE in each of the three masking
                                                                                ratios. The Robust AGCRN model shows a performance loss
                                                                                under the 30% sensor masking scenario. It obtains an MAE of
                                                                                29.83 compared to the MAE of the clean input scenario, which
                                                                                is 18.57, representing a performance ratio of approximately 2.1.
                                                                                Interpretation and limits. When interpreting the results of
                                                                                clean-trained models and mask-augmented training, it is
 Fig. 3. MAE and RMSE versus the fraction of sensors masked at test time,
                                                                                important to consider the differences between the two models.
                           from Table III.
                                                                                A clean-trained model will react differently if one sensor
TABLE IV. Relative error increase over each model’s own clean result (%).       provides an uninformative value when the other sensors are still
Model               MAE       +20%      +30%    RMSE       +20%     +30%        providing inputs. This situation was not included in the training
                    +10%                        +10%
                                                                                of the clean-trained model. Although mask-augmented training
LSTM                 22.5      34.5      65.9    23.5      26.9      56.6
STGCN V2             66.3     132.6     215.2   117.4      186.9    265.9       provides models with this specific situation, the experiments
AGCRN-style          70.5     140.8     227.7   123.4      195.3    275.6       did not test whether this difference between the models
Robust AGCRN         15.9      33.3      60.6    20.1      37.2      68.7       accounts for the results.
                                                                                Robust AGCRN was the only model trained with masked data.
Clean-trained models degrade sharply. Although graph-                           However, the different training procedures used with each
based models can appear to be stronger when the data is clean,                  model make it impossible to attribute the results only to masked
masking impacts the performance of these models quite                           data training. Therefore, the effect of masked data training
severely. When sensor data is missing, model error                              remains inconclusive. The robust AGCRN model was trained
significantly increases. With 30% of the sensors masked,                        with 10% masking. Therefore, the result with 10% masking is
STGCN V2 experiences a 215.2% increase in MAE compared                          within the distribution of the training data for the robust
to its results with clean input. The AGCRN-style model                          AGCRN model.
experiences a 227.7% increase in MAE compared to its own                        The Robust AGCRN was tested under sensor masking rates that
results with clean input.                                                       were higher than those used during training. The model was
When masking 30% of the sensors, the LSTM model shows a                         trained with 10% masking, then tested with 20% and 30%
65.9% increase in MAE relative to the clean input, which                        masking to assess its performance beyond the training levels.
indicates a significant loss in performance. Sensor masking                     C. Model size and cost
introduces differences between the models. LSTM produces
                                                                                   The efficiency results presented in Table V are based on the
lower MAE, RMSE, and MAPE values than STGCN V2 and
                                                                                experimental setup described in Section V-D. Among the
the AGCRN-style model at each level of sensor masking. The
                                                                                evaluated models, LSTM contains the largest number of
Robust AGCRN model yields the lowest MAE and RMSE
values among the four neural models tested at each masking                      trainable parameters, with 104,746 parameters, approximately
                                                                                15.6 times the count of the AGCRN-style model. Despite its
ratio. However, in scenarios with clean-input conditions,
                                                                                larger parameter count, LSTM completes training in 12.14 s, as
STGCN V2 and the AGCRN-style model exhibit lower MAE
                                                                                its architecture does not involve graph-based computations. In
and RMSE values than LSTM. Thus, the best-performing
                                                                                contrast, STGCN V2, which contains 29,281 parameters,
model varies based on the condition of the sensor data. With
                                                                                requires 919.21 s for training. This duration is approximately
clean inputs, both models provide results that are nearly
                                                                                2.77 times the 332.40 s recorded for the AGCRN-style model.
identical. The AGCRN-style model produces a slightly lower
                                                                                STGCN V2 also takes 3.92 s for test-set inference, compared
MAE, giving it an advantage in terms of accuracy. However,
                                                                                with 2.27 s for the AGCRN-style model, representing a factor
sensor masking results in the model producing a larger error
rate than the STGCN V2 model.                                                   of approximately 1.73. For Robust AGCRN, the reported
                                                                                training duration of 456.16 s is manually specified in the
Table IV presents the performance of the neural models when                     efficiency script rather than obtained through an actual timing
sensor data is masked. The table displays the relative increase                 measurement, as clarified in Section V-D. Consequently, this


                                                                            5
<PARSED TEXT FOR PAGE: 6 / 7>
value is excluded from comparisons of masked-training costs.                          The other training time differences between the models should
Its inference duration of 2.02 s was measured using a warm-up                         only be considered indicative.
batch followed by forward-pass execution only. Because this                           These results were obtained from a single run in a one-step
procedure differs from the inference measurement protocols                            setting. The masking method that was utilized was not fully
used for the other models, the result should not be interpreted                       documented, meaning the results only apply to the Section VII
as a directly comparable timing measurement.                                          masking protocol. No statistical testing was performed. We
    TABLE V. Parameters and wall-clock times. Training: 10 epochs incl.               look at a few different forecasting models under specific
validation. Inference: one test-set pass. Separate runs, hardware not recorded.       conditions. We then compare how accurate each model is with
      † Typed into the efficiency script, not measured there; unverified.
                                                                                      the computational costs of running each model.
Model                  Params      Train total Train/epoch         Infer (s)
                                       (s)          (s)                               Section IX presents future directions for the study.
LSTM                   104,746       12.14         1.21               0.07            Recommendations include running the study again over a
STGCN V2                29,281       919.21       91.92               3.92            longer period, applying masked training to all models, and fully
AGCRN-style             6,697        332.40       33.24               2.27            documenting the masking and timing protocols.
Robust AGCRN            6,697       456.16†      45.62†               2.02
                                                                                                                IX. FUTURE WORK
                                                                                         To reliably test the LSTM and STGCN V2 models, more
                          VII. LIMITATIONS                                            than one set of results should be obtained. To compare the
 • Masking design. The masks used in the experiment came                              prediction performance, the results are required for 15, 30 and
   from a procedure that was not documented, making it                                60 minutes. For each experiment, multiple random seeds should
   impossible to state the distribution of failures that might                        be used, and the results should be provided with the mean and
   have occurred. The masks were tested with three different                          standard deviation. Each model should be trained using
   ratios. Additionally, only one model was trained with                              masking to evaluate the effect of masking independently of the
   masks, and those masks were created from sets of random                            effect of the model’s architecture. The study should also
   sensors filled with the training mean.                                             include an evaluation of the performance of the models using
                                                                                      node-adaptive parameter learning and to compare the results
                         VIII. CONCLUSION                                             with an AGCRN.
Traffic forecasting models need to be able to make the most of                          A time-of-day historical average should be added as a
the data from the sensors that are available. This document                           baseline for the models, as well as an ARIMA model if desired.
describes a PyTorch pipeline that evaluates six different                             Failure tests should be conducted for spatially contiguous and
predictors on the PEMS08 dataset under a variety of different                         temporally persistent failures, as well as other masking ratios.
masking conditions. The pipeline evaluates the predictors over                        Finally, cost measurements should be obtained using one script
12-step windows and uses a chronological split of the data into                       with controlled conditions, including the use of specific
70% training, 15% validation, and 15% testing sets. All data are                      hardware, synchronizing the GPU and CPU, and recording the
standardized according to the training set.                                           memory usage and the number of repetitions.
The six predictors evaluated include persistence, a sensor-mean                                               ACKNOWLEDGMENT
baseline, a multivariate LSTM, a STGCN V2, a simplified
AGCRN model, and a Robust AGCRN model, which includes                                   We would like to sincerely thank Dr. A. Rajya Lakshmi of
masked-training variant. Each model is trained for a single run.                      VIT-AP University for her academic support. Her guidance and
The models are evaluated on a test set that is free of sensor                         supervision throughout the project were highly valuable, and
masking, as well as on a test set with 10%, 20%, and 30%                              we are grateful for the support she provided.
masking of sensor data. The metrics used to evaluate the                                                            REFERENCES
models include MAE, RMSE, and MAPE.
                                                                                      [1] Li, Y., Yu, R., Shahabi, C., & Liu, Y. (2017). Diffusion convolutional
In addition, the parameter counts of each model and the wall-                               recurrent neural network: Data-driven traffic forecasting. arXiv preprint
                                                                                            arXiv:1707.01926.
clock time required for each model to complete its training are
also recorded. These metrics allow for a direct comparison of                         [2] Yu, B., Yin, H., & Zhu, Z. (2017). Spatio-temporal graph convolutional
the models in terms of both their forecasting performance and                              networks: A deep learning framework for traffic forecasting. arXiv
their practical implementation costs.                                                      preprint arXiv:1709.04875.

Model performance varies between the different masking
                                                                                      [3] Wu, Z., Pan, S., Long, G., Jiang, J., & Zhang, C. (2019). Graph wavenet
conditions. To evaluate each of the models, both error scores                              for deep spatial-temporal graph modeling. arXiv preprint
and training speed must be considered. When masked inputs                                  arXiv:1906.00121.
are applied, the comparison between the Robust AGCRN and
                                                                                      [4] Bai, L., Yao, L., Li, C., Wang, X., & Wang, C. (2020). Adaptive graph
the LSTM models is made based on the MAE, RMSE, and                                        convolutional recurrent network for traffic forecasting. Advances in
MAPE values. The Robust AGCRN model shows the best                                         neural information processing systems, 33, 17804-17815.
performance in the MAE and RMSE metrics for every masking
ratio tested, while the LSTM model exhibits the lowest MAPE                           [5] Zheng, C., Fan, X., Wang, C., & Qi, J. (2020, April). Gman: A graph
                                                                                           multi-attention network for traffic prediction. In Proceedings of the
among the neural models tested. The comparison between the                                 AAAI conference on artificial intelligence (Vol. 34, No. 01, pp. 1234-
STGCN V2 and LSTM models reveals that while the LSTM                                       1241).
model has the largest number of trainable parameters, it had the
shortest. In contrast, the STGCN V2 takes the longest to train.                       [6] Hu, J., & Feng, T. (2025). TFGCRN: Temporal–Frequency Graph
                                                                                           Convolutional Recurrent Network for Incomplete Traffic Forecasting.
                                                                                           Mathematics, 13(24), 4003.


                                                                                  6
<PARSED TEXT FOR PAGE: 7 / 7>
[7] Guo, S., Lin, Y., Feng, N., Song, C., & Wan, H. (2019, July). Attention
     based spatial-temporal graph convolutional networks for traffic flow
     forecasting. In Proceedings of the AAAI conference on artificial
     intelligence (Vol. 33, No. 01, pp. 922-929).

[8] Chen, C., Petty, K., Skabardonis, A., Varaiya, P., & Jia, Z. (2001).
     Freeway performance measurement system: mining loop detector data.
     Transportation research record, 1748(1), 96-102.

[9] Rawat, W., & Wang, Z. (2017). Deep convolutional neural networks for
     image classification: A comprehensive review. Neural computation,
     29(9), 2352-2449.

[10] Kipf, T. N., & Welling, M. (2016). Semi-supervised classification with
     graph convolutional networks. arXiv preprint arXiv:1609.02907.

[11] Cho, K., Van Merriënboer, B., Gulçehre, Ç., Bahdanau, D., Bougares, F.,
      Schwenk, H., & Bengio, Y. (2014, October). Learning phrase
      representations using RNN encoder–decoder for statistical machine
      translation. In Proceedings of the 2014 conference on empirical methods
      in natural language processing (EMNLP) (pp. 1724-1734).

[12] Kingma, D. P., & Ba, J. (2014). Adam: A method for stochastic
     optimization. arXiv preprint arXiv:1412.6980.




                                                                                7