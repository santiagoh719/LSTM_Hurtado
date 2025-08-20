library(tidyverse)
library(tsibble)
library(keras)
install_keras()

create_lstm_dataset <- function(data, lookback = 5) {
  X <- array(NA, dim = c(nrow(data) - lookback, lookback, ncol(data)))
  Y <- data[(lookback + 1):nrow(data), ]
  
  for (i in 1:(nrow(data) - lookback)) {
    X[i,,] <- data[i:(i + lookback - 1), ]
  }
  
  list(X = X, Y = Y)
}
LSTM_predict <- function(df,prediction_steps = 23){
  df <- as.data.frame(df[,colnames(df) != "Fechas"])
  data_scaled <- scale(df)
  
  lstm_data <- create_lstm_dataset(data_scaled, lookback = 13)
  X <- lstm_data$X
  Y <- lstm_data$Y
  
  model <- keras_model_sequential() %>%
    layer_lstm(units = 50, 
               input_shape = c(dim(X)[2], dim(X)[3]), 
               return_sequences = FALSE) %>%
    layer_dense(units = ncol(Y))
  
  model %>% compile(
    loss = 'mse',
    optimizer = optimizer_adam(),
    metrics = c('mae')
  )
  
  model %>% fit(
    x = X,
    y = Y,
    epochs = 10,
    batch_size = 32,
    validation_split = 0.2,
    verbose = 1 
  )
  # Take the last 10 time steps
  last_seq <- tail(data_scaled, 13)
  x_input <- array(last_seq, dim = c(1, dim(last_seq)))
  
  # Predict
  pred_scaled <- numeric(prediction_steps)
  
  for (i in 1:prediction_steps) {
    pred <- model %>% predict(x_input)
    pred_scaled[i] <- pred[,1]
    x_input[1,,] <- rbind(x_input[1,-1,], pred)  # roll window
  }
  
  # Inverse scale
  return(pred_scaled * 
           attr(data_scaled, 'scaled:scale')[1] +
           attr(data_scaled, 'scaled:center')[1])
}
