# CSC413_Project

## Model

### Architecture

We use an encoder-only Transformer that reads a 30-day window of features for one stock and predicts that stock's 5-day return. The forward pass is shown below.

![Model architecture](csc413_model_architecture.png)

- **Input:** a window of shape (30, 8): 30 trading days, 8 features per day (daily return, adjusted-close return, log return, ratios of price to its 10-day and 20-day moving averages, 20-day rolling volatility, relative volume, and 14-day RSI).
- **Linear embedding:** each day's 8 features are projected into a 16-dimensional vector.
- **Positional encoding:** fixed sinusoidal encodings are added so the model knows the order of the days. Dropout (0.3) is applied afterwards.
- **Transformer encoder layer:** 4-head self-attention, followed by a feed-forward network (16 to 64 to 16, ReLU). Each block has a residual connection and layer normalization.
- **Last-day vector:** the encoder output for day 30, which has attended to the whole window, is taken as the summary of the window.
- **Linear output layer:** produces one standardized value.

### Number of parameters

Each model has 3,441 trainable parameters (10,323 for the 3 model ensemble).

- **Embedding (8 to 16):** 8 x 16 + 16 = 144
- **Attention:** four 16 x 16 layers, each 16 x 16 + 16 = 272, so 1,088
- **Feed-forward (16 to 64 to 16):** (16 x 64 + 64) + (64 x 16 + 16) = 2,128
- **Layer norms:** 2 x 32 = 64
- **Output:** 16 + 1 = 17

Total: 144 + 1,088 + 2,128 + 64 + 17 = 3,441.

### Model examples

Both examples come from the test set. The successful example is the sample with the smallest error and the correct predicted direction. The unsuccessful example is the sample with the largest error.

**Successful example: GOOGL**

- Prediction date: 2026-11-02 
- Target date: 2026-11-09
- Predicted 5-day return: +3.87%
- Actual 5-day return: +3.28%

The model predicted a rise of about 3.9% and the stock rose about 3.3%, so the direction was right and the error was only about 0.6 percentage points.

**Unsuccessful example: NFLX**

- Prediction date: 2026-02-23
- Target date: 2026-03-02
- Predicted 5-day return: +0.71%
- Actual 5-day return: +27.72%

The model predicted an almost flat week, but the stock rose by about 27.7%, an error of about 27 percentage points. The model's inputs are only past price and volume features, such as returns, moving-average ratios, volatility, volume and RSI. It has no access to news, earnings or other events, so a sudden jump driven by new information cannot be anticipated from those features. This is an example of the limitation of the model.


## Training
The model was trained with Huber loss using delta equal to 1. We used AdamW with a learning rate of 0.001, weight decay of 0.0001, and a batch size of 64. Training ran for at most 50 epochs, with early stopping based on validation MSE and a patience of 10 epochs. The checkpoint with the lowest validation MSE was retained.
!Training and validation Huber loss for seeds 0, 1, and 2
The curves show training and validation Huber loss. Early stopping and checkpoint selection were based on validation MSE, so the selected checkpoint does not necessarily correspond to the lowest point on the Huber-loss curve.

## Hyperparameter tuning
Tuning used only the training and validation sets. We compared MSE, Huber loss, and mean absolute error; learning rates of 0.0005, 0.001, 0.002, and 0.005 in different stages; dropout probabilities of 0.2, 0.3, and 0.4; different weight-decay values; a smaller model dimension; a 10-day input window; mean pooling; and several feature sets.
The most important change was removing the five company one-hot features. The original 13-feature setting obtained a validation MSE of 0.8100. A retuned 13-feature three-seed ensemble obtained 0.8013. The final eight-feature three-seed ensemble obtained a validation MSE of 0.7963, Pearson correlation of 0.146, and sign accuracy of 51.5%.

## Results
The main quantitative measure is mean squared error on standardized five-day returns. We also report Pearson correlation and sign accuracy. The training-mean baseline, which predicts the same return for every example, obtained a validation MSE of 0.8113. The final ensemble obtained a validation MSE of 0.7963, which is an improvement of about 1.8%.
The improvement over the baseline is small, and sign accuracy is only slightly above chance. This is reasonable given the difficulty of predicting short-term stock returns from historical price and volume features alone. The model appears to learn a weak signal, but it should not be treated as a reliable stock-selection or trading system.

## Ethical considerations
The project uses publicly available market data and does not contain personally identifiable information. The data are not redistributed in this repository.
The main ethical risk is over-reliance on uncertain predictions. Presenting the highest-ranked stock as a recommendation could encourage overconfidence and high-risk investing. The model is therefore presented only as an academic evaluation, not as financial advice. The five companies studied are large and similar technology firms, so the results may not generalize to the wider market. Chronological splitting, training-only normalization, validation-based tuning, and a separate test set were used to reduce leakage and misleading backtest results.

## Authors
Gautam Sajan: Data preprocessing, feature engineering, dataset construction, and chronological splitting. \
Angelin Romieo: Transformer model implementation and training code. \
Jeeya Mehta: Hyperparameter tuning, feature ablation, validation analysis, final model configuration, and ensemble training. \
Pankti Patel: Final testing, evaluation metrics, plots, and test-set examples.
