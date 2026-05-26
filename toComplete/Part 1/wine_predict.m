%DO NOT CHANGES
%%% Section 1.3
load lab1winedata.mat

% Select the first, third and eighth features from the training set
Xtrain = X(:,[1 3 8]);

% Get number of points
m = numel(y);

% Obtain test points
id = [1, 4, 55, 126, 213, 275];
Xtest = Xtrain(id, :);
Ytest = y(id);

% --------------------- TO DO --------------------------------
% Implement multivariable regression
% predict wine quality
% add feature normalization
% experiment with different learning rate
% --------------------- TO DO --------------------------------
% Add column of ones
Xtrain_aug = [ones(m,1) Xtrain];

% Initialize theta
init_theta = zeros(size(Xtrain_aug,2),1);

% Set learning rate and iterations
alpha_val = 0.01;
N = 500;

% Train model
[theta, costs] = multivar_regression(Xtrain_aug, y, init_theta, alpha_val, N);
disp('Theta (No normalization):');
disp(theta);
figure;
plot_costs(costs);
xlabel('Iterations');
ylabel('Cost');
title('Cost vs Iterations (No Normalization)');


% Prepare test data
Xtest_aug = [ones(size(Xtest,1),1) Xtest];

% Predict
predictions = Xtest_aug * theta;

% Compare with true values
disp('Section 1.3 Predictions vs True:');
disp([predictions Ytest]);

% Complete the rest of this section by using your multivariate linear
% regression function and creating a prediction model with the inputs
% specified in the lab document.


% Make sure you add a column of ones to the data before training
% if you are using the linear algebra approach


% After, use the test input points specified in the document to perform
% your predictions then compare these with the true quality seen in the
% dataset.

%%% Section 1.4
% Normalize training features
[Xnorm, mu, sigma] = normalize_features(Xtrain);

% Add ones AFTER normalization
Xnorm_aug = [ones(m,1) Xnorm];

% Train again
init_theta = zeros(size(Xnorm_aug,2),1);
alpha_val = 0.01;
N = 500;


[theta_norm, costs_norm] = multivar_regression(Xnorm_aug, y, init_theta, alpha_val, N);
disp('Theta (Normalized):');
disp(theta_norm);

figure(2);                      % Explicit figure number
plot_costs(costs_norm);          % Make sure plot_costs has 'plot(costs, ...)'
xlabel('Iterations');
ylabel('Cost');
title('Cost vs Iterations (Normalized)');
grid on;
drawnow;
% Normalize test data
Xtest_norm = normalize_input(Xtest, mu, sigma);
Xtest_norm_aug = [ones(size(Xtest_norm,1),1) Xtest_norm];

% Predict
predictions_norm = Xtest_norm_aug * theta_norm;

disp('Section 1.4 Predictions vs True:');
disp([predictions_norm Ytest]);
% True vs Predicted Wine Quality (Normalized)
figure(4);
plot(Ytest, 'bo-', 'LineWidth', 2);         % True values
hold on;
plot(predictions_norm, 'r*-', 'LineWidth', 2); % Predicted values
legend('True Quality', 'Predicted Quality');
xlabel('Test Sample Index');
ylabel('Wine Quality');
title('True vs Predicted Wine Quality (Normalized)');
grid on;

% Use the same data points in the previous section to normalize the
% features

% Make sure you add a column of ones to the data before training and AFTER
% you normalize if you are using the linear algebra approach

% Rerun multivariate linear regression with these new points.

% Again make the predictions like you did in Section 1.3 with the
% NORMALIZED test data then compare these with the true quality seen in the
% dataset and those seen in Section 1.3.

%%% Section 1.5
alpha = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30];
final_costs = zeros(length(alpha),1);

for i = 1:length(alpha)
    init_theta = zeros(size(Xnorm_aug,2),1);
    [theta_temp, costs_temp] = multivar_regression(Xnorm_aug, y, init_theta, alpha(i), N);

    final_costs(i) = costs_temp(end);
end

figure;
semilogy(alpha,final_costs,'-o'); % plot final cost vs alpha
xlabel('Learning rate');
ylabel('Final Cost');
title('Final Cost vs Learning Rate');

disp('Learning rates and final costs:');
disp([alpha' final_costs]);

% Choose best alpha (smallest cost)
[~, idx] = min(final_costs);
best_alpha = alpha(idx);

fprintf('Best learning rate: %f\n', best_alpha);

% Train with best alpha
[theta_best, costs_best] = multivar_regression(Xnorm_aug, y, init_theta, best_alpha, N);
disp('Theta (Best alpha):');
disp(theta_best);

% Predict again
pred_best = Xtest_norm_aug * theta_best;

disp('Section 1.5 Predictions vs True:');
disp([pred_best Ytest]);

% For each value in alpha, calculate the multivariate linear regression
% parameters using the NORMALIZED version of the training set and determine
% the final cost to use these parameters (i.e. look at the END of the cost
% array).

% From the end costs of each of the learning rates, choose which
% one is the best learning rate then use these parameters to predict the
% qualities given the test data points seen in the lab. Compare these with
% the previous two steps.

