# CSC413_Project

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
