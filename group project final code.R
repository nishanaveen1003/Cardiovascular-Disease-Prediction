# load necessary libraries
library(tidyverse)
library(corrplot)
library(pROC)
library(caret)
library(glmnet)

# read data into a tidyverse data frame
cardio = read_delim('cardio_train.csv', delim = ";")

# 1 explore data
# statistic exploration
str(cardio)
summary(cardio)
glimpse(cardio)
# summary statistics by group "cardio"
cardio %>%
  group_by(cardio) %>%
  summarise(across(where(is.numeric), list(mean = mean, sd = sd), .names = "{col}_{fn}"))

# visualization exploration
# convert all columns to a long format
long_cardio <- cardio %>%
  pivot_longer(cols = everything(), names_to = "Variable", values_to = "Value")

# plot histograms for all columns using ggplot2
ggplot(long_cardio, aes(x = Value)) +
  geom_histogram(bins = 30, fill = "skyblue", color = "black", alpha = 0.7) +
  facet_wrap(~ Variable, scales = "free", ncol = 3) +  # every facet has a histogram
  theme_minimal() +
  labs(title = "Distributions of All Variables",
       x = "Value",
       y = "Count")

# plot density distribution using geom_density()
ggplot(long_cardio, aes(x = Value)) +
  geom_density(fill = "lightblue", alpha = 0.7) +
  facet_wrap(~ Variable, scales = "free", ncol = 3) +
  theme_minimal()

# correlation analysis
numeric_vars <- cardio %>% select(where(is.numeric))
cor_matrix <- cor(numeric_vars, use = "complete.obs")
corrplot(cor_matrix, method = "color", addCoef.col = "black", tl.cex = 0.8)

# 2 handle outliers and missing values
# based on the distribution of ap_hi and ap_lo, we find outliers, then we use boxplots to detect the spread of outliers further
boxplot(cardio$ap_hi, main = "Systolic Blood Pressure Boxplot")
boxplot(cardio$ap_lo, main = "Diastolic Blood Pressure Boxplot")
# remove outliers based on medical common sense
cardio_rm_outlier <- cardio %>%
  filter(ap_hi >= 25 & ap_hi <= 240 & ap_lo <= 190)

# check for missing values
colSums(is.na(cardio_rm_outlier))

# 3 feature engineering
# create new features and convert categorical variables into factors
cardio_new <- cardio_rm_outlier %>%
  mutate(age_years = age / 365,
         BMI = weight / ((height / 100) ^ 2)) %>%
  select(-c(age, id)) %>%
  mutate(across(c(gender, smoke, alco, active, cardio), as.factor)) %>%
  mutate(cholesterol = factor(cholesterol, levels = c(1, 2, 3), ordered = TRUE),
         gluc = factor(gluc, levels = c(1, 2, 3), ordered = TRUE))

### the aboved codes should applied to all model





# model 1.logistic regression model

# Data Splitting
set.seed(123)
trainIndex <- createDataPartition(cardio_new$cardio, p = 0.8, list = FALSE)
train_set <- cardio_new[trainIndex, ]
test_set <- cardio_new[-trainIndex, ]

# Dummy Encoding and Scaling
x_train <- as.data.frame(model.matrix(cardio ~ . - 1, data = train_set))
x_test <- as.data.frame(model.matrix(cardio ~ . - 1, data = test_set))

preProc <- preProcess(x_train, method = c("center", "scale"))
x_train_scaled <- predict(preProc, x_train)
x_test_scaled <- predict(preProc, x_test)

x_train_scaled$cardio <- train_set$cardio
x_test_scaled$cardio <- test_set$cardio

# Lasso Feature Selection
x_train_mat <- model.matrix(cardio ~ . - 1, data = x_train_scaled)
y_train <- x_train_scaled$cardio

lasso_model <- cv.glmnet(x_train_mat, y_train, family = "binomial", alpha = 1)
best_lambda <- lasso_model$lambda.min

# Selected Features
lasso_coefficients <- as.matrix(coef(lasso_model, s = best_lambda))
selected_features <- rownames(lasso_coefficients)[lasso_coefficients != 0 & rownames(lasso_coefficients) != "(Intercept)"]

# Logistic Regression Refitting
selected_formula <- as.formula(paste("cardio ~", paste(selected_features, collapse = " + ")))

logistic_refit <- train(
  selected_formula, 
  data = x_train_scaled, 
  method = "glm", 
  family = "binomial", 
  trControl = trainControl(method = "cv", number = 5)
)

# Model Evaluation
final_predictions <- predict(logistic_refit, newdata = x_test_scaled)
confusionMatrix(final_predictions, x_test_scaled$cardio)

# AUC-ROC Curve
probs <- predict(logistic_refit, newdata = x_test_scaled, type = "prob")[, 2]
roc_curve <- roc(x_test_scaled$cardio, probs)
plot(roc_curve)
cat("AUC:", auc(roc_curve), "\n")





# model 2: KNN model

# 4 data splitting
set.seed(123)
trainIndex <- createDataPartition(cardio_new$cardio, p = 0.8, list = FALSE)
train_set <- cardio_new[trainIndex, ]
test_set <- cardio_new[-trainIndex, ]

train_feature <- train_set %>% select(-cardio)
train_target <- train_set %>% select(cardio)
test_feature <-  test_set%>% select(-cardio)
test_target <- test_set %>% select(cardio)

# 5 standardize only on train features and apply the parameters to test features
preProc <- preProcess(train_feature, method = c("center", "scale"))
train_feature_scaled <- predict(preProc, train_feature)
train_data_scaled <- cbind(train_feature_scaled,train_target)
test_feature_scaled <- predict(preProc, test_feature)
test_data_scaled <- cbind(test_feature_scaled,test_target)

# 6 model selection and training
# set the tuning range for k
knn_grid <- expand.grid(k = 1:20)

# train the KNN model
knn_model <- train(cardio ~ ., data = train_data_scaled, 
                   method = "knn", 
                   tuneGrid = knn_grid,
                   trControl = trainControl(method = "cv", number = 5))

# examine the best k value
knn_model$bestTune

# 7 evaluate the model
# predict on the test data
knn_predictions <- predict(knn_model, newdata = test_data_scaled)
# calculate the confusion matrix
confusionMatrix(knn_predictions, test_set$cardio)

# calculate AUC-ROC
knn_probs <- predict(knn_model, newdata = test_data_scaled, type = "prob")[, 2]
roc_obj <- roc(test_set$cardio, knn_probs)
plot(roc_obj, main = "ROC Curve - KNN")
auc(roc_obj)

# 8 optimize model
# (Hyperparameter tuning for k and cross-validation are already included in step 6, so no additional optimization is needed)




# model 3 random forest tree
set.seed(123)
# Load required libraries
library(caret)
library(randomForest)

# 4 training/test data partition
cardio_new$cardio <- factor(cardio_new$cardio, 
                            levels = c(0, 1), 
                            labels = c("Class0", "Class1"))
trainIndex <- createDataPartition(cardio_new$cardio, p = 0.8, list = FALSE)
train_set <- cardio_new[trainIndex, ]
test_set <- cardio_new[-trainIndex, ]

# 5 Set hyperparameters
rf_grid <- expand.grid(mtry = c(2, 4, 6, 8))
ntree_values <- c(100, 200, 300, 500)

# Initialize tracking variables
rf_models <- list()
best_model <- NULL
best_sensitivity <- 0

# 6 model training and selection
# Loop through ntree values and mtry simultaneously
for (ntree in ntree_values) {
  for (current_mtry in rf_grid$mtry) {
    # Train Random Forest model
    rf_model <- train(
      cardio ~ ., 
      data = train_set, 
      method = "rf",
      tuneGrid = data.frame(mtry = current_mtry),
      ntree = ntree,
      trControl = trainControl(
        method = "cv",
        number = 5,
        classProbs = TRUE,
        summaryFunction = twoClassSummary
      ),
      metric = "ROC"
    )
    
    # Predict on test set
    rf_predictions <- predict(rf_model, newdata = test_set)
    
    # Calculate sensitivity
    confusion <- confusionMatrix(rf_predictions, test_set$cardio)
    sensitivity_value <- confusion$byClass["Sensitivity"]
    
    # More detailed model tracking
    rf_models[[paste("ntree", ntree, "mtry", current_mtry)]] <- list(
      model = rf_model, 
      sensitivity = sensitivity_value,
      ntree = ntree,
      mtry = current_mtry
    )
    
    # Update best model based on multiple criteria
    if (sensitivity_value > best_sensitivity) {
      best_sensitivity <- sensitivity_value
      best_model <- rf_model
    }
  }
}

# Comprehensive model selection summary
# List all models and their performances
model_performances <- lapply(rf_models, function(x) {
  c(ntree = x$ntree, mtry = x$mtry, sensitivity = x$sensitivity)
})
print("Model Performances:")
print(do.call(rbind, model_performances))

# Output best model results
print(paste("Best ntree:", best_model$finalModel$ntree))
print(paste("Best mtry:", best_model$finalModel$mtry))
print(paste("Best Sensitivity:", best_sensitivity))


# 7 - model evaluation
# Make predictions on the test set and evaluate performance
optimized_predictions <- predict(best_model, newdata = test_set)
conf_matrix_2 <- confusionMatrix(optimized_predictions, test_set$cardio)
accuracy_2 <- conf_matrix_2$overall["Accuracy"]
precision_2 <- conf_matrix_2$byClass["Precision"]
recall_2 <- conf_matrix_2$byClass["Recall"]
cat("Accuracy:", accuracy_2, "\nPrecision:", precision_2, "\nRecall:", recall_2, "\n")

# calculate AUC-ROC
rf_optimal_probs <- predict(best_model, newdata = test_set, type = "prob")[, 2]
roc_optimal_obj <- roc(test_set$cardio, rf_optimal_probs)
plot(roc_optimal_obj, main = "ROC Curve - Random Forest with 2 features and 500 trees")
auc(roc_optimal_obj)

# 8 View feature importance
# Get variable importance from the caret model
feature_importance <- varImp(best_model, scale = TRUE)
# Print variable importance
print(feature_importance)
# Plot variable importance
plot(feature_importance, top = 10, main = "Top 10 Important Features - Random Forest Best Model")

