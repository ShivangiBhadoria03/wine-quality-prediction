clearvars;
load lab1poly.mat
close all;

% Set up - Make sure you use poly_features and normalize_features to
% create polynomial features and ensure they're normalized before running
% multivariable linear regression with regularization
p = 8;
m = numel(X);

% Create polynomial features and normalize them here
X_poly = poly_features(X, p);
% Normalize features
[X_poly_norm, mu, sigma] = normalize_features(X_poly);
% Don't forget to add the column of ones if you are
X_aug = [ones(m,1) X_poly_norm];
% using the linear algebra approach
init_theta = zeros(size(X_aug,2),1);
% Set learning rate and number of iterations
alpha = 0.1;   % Learning rate
N = 500;       % Iterations
%%%%%
% Perform multivariate regression with lambda = 0
lambda = 0;  % Regularization parameter
% Train model
[theta0, costs0] = multivar_regression_reg(X_aug, y, init_theta, alpha, lambda, N);
% Generating 100 points for plotting fitted curve
% Predict for plotting
xx = linspace(min(X) - 15, max(X) + 15).';  % X-axis points
xx_poly = poly_features(xx, p);             % Polynomial features
xx_poly_norm = normalize_input(xx_poly, mu, sigma); % Normalize using training mu and sigma
xx_aug = [ones(size(xx_poly_norm,1),1) xx_poly_norm];

yy0 = xx_aug * theta0;  % Predicted outputs
% Plot line of best fit with original data points
figure;
plot(X, y, 'rx', 'MarkerSize', 8);  % Original data
hold on;
plot(xx, yy0, 'b-', 'LineWidth', 2); % Fitted curve
title('Polynomial Regression (lambda = 0)');
xlabel('Change in Water Level');
ylabel('Water Flow');
grid on;

% Plot cost vs iterations
;
plot_costs(costs0);
title('Cost vs Iterations (lambda = 0)');



% Make sure you generate the polynomial features then normalize these new
% points by using the mean and standard deviation
% Don't forget to add the column of ones if you are
% using the linear algebra approach

% Predict new values and use plot_line_and_points as a template to plot
% the predicted values (a.k.a. the line of best fit) with the original data
% points

% Plot the costs too

%%%%%
% Repeat the above for lambda = 1
lambda = 1;  % Regularization parameter

[theta1, costs1] = multivar_regression_reg(X_aug, y, init_theta, alpha, lambda, N);

yy1 = xx_aug * theta1;

figure;
plot(X, y, 'rx', 'MarkerSize', 8);
hold on;
plot(xx, yy1, 'g-', 'LineWidth', 2);
title('Polynomial Regression (lambda = 1)');
xlabel('Change in Water Level');
ylabel('Water Flow');
grid on;

;
plot_costs(costs1);
title('Cost vs Iterations (lambda = 1)');

%%%%%
% Repeat but for lambda = 100
lambda = 100;  % Regularization parameter

[theta100, costs100] = multivar_regression_reg(X_aug, y, init_theta, alpha, lambda, N);

yy100 = xx_aug * theta100;

figure;
plot(X, y, 'rx', 'MarkerSize', 8);
hold on;
plot(xx, yy100, 'm-', 'LineWidth', 2);
title('Polynomial Regression (lambda = 100)');
xlabel('Change in Water Level');
ylabel('Water Flow');
grid on;

;
plot_costs(costs100);
title('Cost vs Iterations (lambda = 100)');

